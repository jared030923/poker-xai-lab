"""RQ1 아이디어: 행동마다 걸러내기 (베이즈 갱신, 5B.29).

본 결과 모델(169 유형 확률)은 같은 유형의 조합에 확률을 똑같이 나눈다. 그래서 보드와 맞는지(플러시·스트레이트 등)를 못 본다.
여기서는 상대가 플롭 이후 한 행동마다, 봇 모델(bot_lgbm, 보드와 자기 패를 보고 행동을 고름)에게
"이 조합이었으면 이 행동을 했을 확률 L(c)"을 물어 조합 확률에 곱한다:
  P(c) ∝ P_model(유형(c)) / 유형 조합 수 × Π_행동 g(c),  g(c) = (L(c) / 같은 유형 평균 L)^β   ("within": 유형 합은 거의 그대로)
                                                          g(c) = L(c)^β                         ("full": 유형 확률도 바뀜)
- 봇은 bot_train(Pluribus 프로 행동)으로만 학습했으므로 range_calib 평가와 겹치지 않는다. 새 학습 없음.
- 기본 범위 = 본 결과 4개 모델의 range_calib 교차 검증 예측 평균(*_cvP.npy, 5B.12와 같은 8.4%).
- β는 핸드 단위 5조각 중첩 교차 검증으로 고른다(4조각에서 최선 β → 남은 조각 채점). rq1_eval은 보지 않는다.

사용: py -3.14 scripts/bayes_range.py <DATASET>/processed   (봇 확률 캐시는 models/bayes_L_calib.npz)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from build_range_eval import COMBO169, NCOMBO, hand_rows, load, score, summarize
from build_tables import rows
from eval_rq1 import MAIN
from features import STREETS, hole_features, situation
from range_baseline import predict as freq_predict
from train_bot import COLS, hand_feats, label

from engine.cards import ALL_COMBOS, card_str

HOLES = [card_str(a) + card_str(b) for a, b in ALL_COMBOS]
BETAS = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


def calib_decisions(src: Path, ev: dict):
    """npz 줄마다 (그 줄의 결정, 같은 핸드에서 그 사람이 그때까지 한 결정들)."""
    split = {d["hand_id"]: d["split"] for d in rows(src / "pluribus_split.csv")}
    holes = {d["hand_id"]: d["holes"].split() for d in rows(src / "pluribus_hands.csv")}
    decs = defaultdict(list)
    for d in rows(src / "pluribus_decisions.csv"):
        decs[d["hand_id"]].append(d)
    out = []
    for h in decs:
        if split[h] != "range_calib":
            continue
        for i, d in enumerate(decs[h]):
            if hand_rows(holes[h], [d]):  # build_range_eval과 같은 줄 거르기
                out.append([e for e in decs[h][:i + 1] if e["actor"] == d["actor"]])
    assert len(out) == len(ev["X"]), (len(out), len(ev["X"]))
    for r, ds in enumerate(out[:200]):
        assert ds[-1]["hand_id"] == ev["hand_id"][r]
    return out


def bot_L(booster, d: dict) -> np.ndarray:
    """결정 d에서 1,326 조합 각각이 실제 행동(5묶음)을 할 봇 확률. 보드와 겹치는 조합은 1."""
    board = d["board"]
    bset = {board[i:i + 2] for i in range(0, len(board), 2)}
    live = np.array([h[:2] not in bset and h[2:] not in bset for h in HOLES])
    sit = situation(d["street"], board, d["position"], d["stack_bb"], d["pot_bb"], d["to_call_bb"], d["history"])
    X = np.array([sit + hole_features(h) + hand_feats(h, board) for h, ok in zip(HOLES, live) if ok], dtype=np.float64)
    L = np.ones(1326)
    L[live] = booster.predict(X, num_threads=2)[:, label(d["action"], float(d["size_pot"]))]
    return L


def class_norm(L: np.ndarray) -> np.ndarray:
    """L / 같은 유형(169) 평균 L (보드와 겹친 조합 1은 평균에서 뺄 수 없어 근사로 둠)."""
    m = np.bincount(COMBO169, weights=L, minlength=169) / NCOMBO
    return L / m[COMBO169]


if __name__ == "__main__":
    import lightgbm as lgb
    src = Path(sys.argv[1])
    models = src.parent / "models"
    ev = load(src / "range_eval" / "pluribus_calib.npz")
    P0 = np.mean([np.load(models / f"{n}_cvP.npy").astype(np.float64) for n in MAIN], 0)
    base = P0[:, COMBO169] / NCOMBO[COMBO169]  # (줄, 1326)

    cache = models / "bayes_L_calib.npz"
    if cache.exists():
        z = np.load(cache)
        logL, logLn = z["logL"], z["logLn"]
    else:
        dl = calib_decisions(src, ev)
        booster = lgb.Booster(model_file=str(models / "bot_lgbm.txt"))
        memo = {}
        logL, logLn = np.zeros((len(dl), 1326)), np.zeros((len(dl), 1326))
        for r, ds in enumerate(dl):
            for d in ds:
                if d["street"] == "preflop":
                    continue
                k = (d["hand_id"], d["street"], d["history"], d["actor"])
                if k not in memo:
                    memo[k] = bot_L(booster, d)
                L = np.clip(memo[k], 1e-4, 1)
                logL[r] += np.log(L)
                logLn[r] += np.log(class_norm(L))
            if r % 1000 == 0:
                print(f"  줄 {r}/{len(dl)}, 봇 계산 {len(memo)}", flush=True)
        np.savez_compressed(cache, logL=logL.astype(np.float32), logLn=logLn.astype(np.float32))

    ft = json.load(open(models / "range_freq_table.json"))
    fd = summarize(score(freq_predict(ev, np.array(ft["basic"]), np.array(ft["detail"]))["freq_detail"], ev))
    hid = ev["hand_id"][ev["prow"]]
    hands = np.unique(ev["hand_id"])
    fold_of = dict(zip(np.random.default_rng(2026).permutation(hands), np.arange(len(hands)) % 5))
    pf = np.array([fold_of[h] for h in hid])

    def P_of(var, beta):
        lg = (logLn if var == "within" else logL) * beta
        P = base * np.exp(lg - lg.max(1, keepdims=True))
        return P / P.sum(1, keepdims=True)

    sq = {}
    for var in ("within", "full"):
        for b in BETAS:
            sq[var, b] = score(P_of(var, b), ev)["err"] ** 2
            r = summarize(score(P_of(var, b), ev))
            red = {s: round(100 * (1 - r[s]["mse"] / fd[s]["mse"]), 1) for s in fd}
            print(var, b, red, "logloss", round(r["all"]["logloss"], 3), flush=True)

    # 중첩 교차 검증: 조각 k 밖에서 MSE가 가장 낮은 (방식, β) → 조각 k 채점
    err = np.empty(len(hid))
    picks = []
    for k in range(5):
        best = min(sq, key=lambda c: sq[c][pf != k].mean())
        picks.append(best)
        err[pf == k] = sq[best][pf == k]
    st = ev["X"][ev["prow"], 0].astype(int)
    red = {"all": round(100 * (1 - err.mean() / fd["all"]["mse"]), 1)}
    red.update({STREETS[i]: round(100 * (1 - err[st == i].mean() / fd[STREETS[i]]["mse"]), 1) for i in range(4)})
    print("중첩 교차 검증", red, "고른 것", picks, flush=True)
    json.dump({"grid": {f"{v}_{b}": round(100 * (1 - sq[v, b].mean() / fd["all"]["mse"]), 2) for v, b in sq},
               "nested_cv_reduction": red, "picks": [list(p) for p in picks]},
              open(models / "bayes_range_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
