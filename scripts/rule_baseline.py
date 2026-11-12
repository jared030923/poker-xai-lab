"""규칙 기반(엔진 데모용) 모델과 학습 모델 비교.

- 범위: engine HeuristicRangeModel과 같은 계산(균등에서 시작해 상대의 행동마다 behavior.likelihood를 곱함)을
  결정 기록으로 다시 돌려 pluribus_calib, handhq_val 평가 줄마다 1,326 조합 확률을 만든 뒤 build_range_eval.score로 채점.
- 폴드: engine FoldModel과 같은 계산(위 규칙 범위 + behavior.response_probs)으로 HandHQ val 폴드 줄의 폴드 확률을 내고
  최종 LightGBM(fold_lgbm_player_final.txt)과 비교. val 중 조기 종료에 쓴 100만 줄은 빼고, val 핸드 100개 중 1개만 쓴다.
- 차이의 95% 구간은 핸드 단위 부트스트랩(1,000번, 시드 2026).

사용: py -3.12 scripts/rule_baseline.py <DATASET>/processed   (HandHQ 결정 8GB를 한 번 훑음, 약 20~30분)
결과: models/rule_baseline_report.json, 중간 결과 models/rule_range_{pluribus_calib,handhq_val}_P.npy, models/rule_fold_val.npz
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from build_range_eval import load, score, summarize
from range_baseline import predict as freq_predict
from split_handhq import split_of
from train_fold import SEED
from train_range import POT, eval_inputs, load_mlp

from engine import behavior
from engine.cards import parse_card
from engine.range_model import strength_vec

T = 0.09  # engine/config.py range_temperature 기본값
STREET_I = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}
CAL = ["range_mlp_p_fteq_cal", "range_mlp_p_fteq_cal_s1", "range_mlp_p_fteq_cal_s2", "range_mlp_ph_fteq_cal"]


def board_of(s: str) -> tuple:
    return tuple(parse_card(s[i:i + 2]) for i in range(0, len(s), 2))


def replay(path: Path, want: set, fold_pick=None):
    """want 핸드의 결정을 순서대로 다시 돌린다.
    → ranges {(hand, 좌석, 스트리트, float32 팟): 정규화된 1,326 가중치}, folds [(fold_val 줄 번호, 규칙 폴드 확률, 정답)]"""
    ranges, folds = {}, []
    fold_i = -1  # val 폴드 줄 번호 (build_tables.py와 같은 순서)
    cur, split, w, contrib, raises, st_prev, n_hand = None, None, {}, {}, 0, None, 0
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        c = {k: i for i, k in enumerate(next(r))}
        H, ST, BO, AC, PO, HO, PT, TC, A, AM = (c[k] for k in ("hand_id", "street", "board", "actor", "position", "hole",
                                                                "pot_bb", "to_call_bb", "action", "amount_bb"))
        for row in r:
            h = row[H]
            if h != cur:
                cur = h
                split = split_of(h) if fold_pick else None
                pick_f = split == "val" and fold_pick(h)
                active = h in want or pick_f
                w, st_prev, n_hand = {}, None, n_hand + 1
            facing = float(row[TC])
            is_fold_row = split == "val" and facing > 0
            if is_fold_row:
                fold_i += 1
            if not active:
                continue
            st, pos, act, pot = row[ST], row[PO], row[A], float(row[PT])
            if st != st_prev:
                st_prev, raises = st, 0
                contrib = {"SB": 0.5, "BB": 1.0} if st == "preflop" else {}
            s = strength_vec(board_of(row[BO]))
            wa = w.setdefault(pos, np.ones(len(s)))
            if is_fold_row and pick_f:
                ws = np.where(s >= 0, wa, 0.0)
                p_fold = behavior.response_probs(s, ws, st, behavior.size_ratio(facing, pot), pos, raises, T,
                                                 facing_bb=facing, required_equity=facing / max(pot + facing, 1e-9))[0]
                folds.append((fold_i, p_fold, int(act == "fold"), n_hand))
            if act != "fold":
                amt = float(row[AM])
                ratio = behavior.size_ratio(amt - contrib.get(pos, 0.0) if act in ("bet", "raise") else facing, pot)
                L = behavior.likelihood(act, s, st, ratio, pos, raises, T, facing_bb=facing, amount_bb=amt)
                wa *= np.where(s >= 0, L, 0.0)
                if wa.sum() <= 0:  # 엔진과 같이: 다 0이 되면 균등으로 되돌림
                    wa[:] = 1.0
                if h in want and row[HO]:
                    ws = np.where(s >= 0, wa, 0.0)
                    ranges[(h, int(row[c["actor"]]), STREET_I[st], float(np.float32(pot)))] = (ws / ws.sum()).astype(np.float32)
            if act in ("bet", "raise"):
                raises += 1
                contrib[pos] = float(row[AM])
            elif act == "call":
                contrib[pos] = contrib.get(pos, 0.0) + facing
    return ranges, folds


def align(ev: dict, ranges: dict) -> np.ndarray:
    keys = [(h, int(a), int(x[0]), float(x[POT])) for h, a, x in zip(ev["hand_id"], ev["seat"], ev["X"])]
    miss = sum(k not in ranges for k in keys)
    assert miss == 0, f"규칙 범위와 못 맞춘 줄 {miss}/{len(keys)}"
    return np.stack([ranges[k] for k in keys])


def boot_idx(hid: np.ndarray):
    _, hix = np.unique(hid, return_inverse=True)
    n = hix.max() + 1
    cnt = np.stack([np.bincount(b, minlength=n) for b in np.random.default_rng(2026).integers(0, n, (1000, n))])
    return hix, cnt


def range_compare(ev: dict, Ps: dict) -> dict:
    """빈도표 detail 대비 감소율과, 학습 모델 - 규칙 감소율 차이의 95% 구간."""
    scs = {k: score(P, ev) for k, P in Ps.items()}
    hix, cnt = boot_idx(ev["hand_id"][ev["prow"]])
    se = {k: cnt @ np.bincount(hix, sc["err"] ** 2) for k, sc in scs.items()}
    fd = summarize(scs["freq_detail"])
    out = {"n_pairs": len(hix), "n_hands": int(hix.max() + 1)}
    for k, sc in scs.items():
        r = summarize(sc)
        red_b = 100 * (1 - se[k] / se["freq_detail"])
        out[k] = {"reduction": {s: round(100 * (1 - r[s]["mse"] / fd[s]["mse"]), 1) for s in fd},
                  "reduction_ci95": [round(float(np.percentile(red_b, q)), 1) for q in (2.5, 97.5)],
                  "logloss": round(r["all"]["logloss"], 3), "ece": round(r["all"]["ece"], 4)}
        if k != "rule":
            d = red_b - 100 * (1 - se["rule"] / se["freq_detail"])
            out[k]["minus_rule_ci95"] = [round(float(np.percentile(d, q)), 1) for q in (2.5, 97.5)]
        print(k, out[k], flush=True)
    return out


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def main():
    src = Path(sys.argv[1])
    models = src.parent / "models"
    rep = {}

    # ---------- 범위 ----------
    for name, dec, extra in [("pluribus_calib", "pluribus_decisions.csv", None),
                             ("handhq_val", "handhq_decisions.csv", "fold")]:
        ev = load(src / "range_eval" / f"{name}.npz")
        fP = models / f"rule_range_{name}_P.npy"
        fF = models / "rule_fold_val.npz"
        if not fP.exists() or (extra and not fF.exists()):
            pick = (lambda h: int(hashlib.md5(h.encode()).hexdigest()[:4], 16) % 100 == 0) if extra else None
            ranges, folds = replay(src / dec, set(ev["hand_id"]), pick)
            np.save(fP, align(ev, ranges))
            if extra:
                i, p, y, hn = map(np.array, zip(*folds))
                np.savez(fF, idx=i, p_rule=p, y=y, hand=hn)
        Pr = np.load(fP)
        ft = json.load(open(models / "range_freq_table.json"))
        Ps = freq_predict(ev, np.array(ft["basic"]), np.array(ft["detail"]))
        _, Xp = eval_inputs(src, name, (True, False))
        Ps["range_mlp_p"] = load_mlp(models / "range_mlp_p.pt")(Xp)
        if name == "pluribus_calib":  # 교차 검증 예측 (range_calib만으로 조정한 본 결과)
            Ps["range_calib 4개 평균(CV)"] = np.mean([np.load(models / f"{n}_cvP.npy").astype(np.float64) for n in CAL], 0)
        Ps["rule"] = Pr
        print(f"== {name}", flush=True)
        rep[f"range_{name}"] = range_compare(ev, Ps)

    # ---------- 폴드 ----------
    import lightgbm as lgb
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from train_fold_player import CAT, EXTRA
    from features import FEATURES
    z = np.load(models / "rule_fold_val.npz")
    n_val = 6356600
    es = set(np.random.default_rng(SEED).permutation(n_val)[:min(1_000_000, n_val // 3)].tolist())
    keep = np.array([i not in es for i in z["idx"]])
    idx, p_rule, y, hand = z["idx"][keep], z["p_rule"][keep], z["y"][keep], z["hand"][keep]
    want = set(idx.tolist())
    va = pd.read_csv(src / "tables" / "fold2_val.csv", dtype="float32", skiprows=lambda i: i > 0 and (i - 1) not in want)
    assert len(va) == len(idx) and (va["fold"].to_numpy() == y).all(), "fold2_val 줄과 정답이 안 맞음"
    va[CAT] = va[CAT].astype("int32")
    p_lgb = lgb.Booster(model_file=str(models / "fold_lgbm_player_final.txt")).predict(va[FEATURES + EXTRA])
    tr_rate = float(y.mean())  # 단순 기준선: 이 표본의 폴드 비율 하나 (기준선에 유리한 쪽)
    preds = {"rule": p_rule, "lgbm_player_final": p_lgb, "mean_rate": np.full(len(y), tr_rate)}
    hix, cnt = boot_idx(hand)
    out = {"n_rows": int(len(y)), "fold_rate": round(tr_rate, 4)}
    for k, p in preds.items():
        lls = logloss(y, p)
        out[k] = {"log_loss": round(float(lls.mean()), 4),
                  "auc": round(float(roc_auc_score(y, p)), 4) if k != "mean_rate" else 0.5,
                  "mean_pred": round(float(p.mean()), 4)}
        if k != "rule":
            d = (cnt @ np.bincount(hix, lls) - cnt @ np.bincount(hix, logloss(y, p_rule))) / (cnt @ np.bincount(hix))  # 뽑힌 줄 수로 나눔
            out[k]["minus_rule_ci95"] = [round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)]
        print(k, out[k], flush=True)
    rep["fold_handhq_val"] = out
    json.dump(rep, open(models / "rule_baseline_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
