"""RQ1 프로별 맞추기 (5B.45): 본 결과(MAIN 4개 평균) 예측을 행동한 사람마다 기울인다.

Pluribus 기록은 모든 홀카드가 보이므로, 학습 조각에서 "이 사람이 실제로 든 유형"과 "모델이 예상한 유형"을 비교할 수 있다.
사람 p, 유형 t마다 O = 실제로 든 줄 수, E = 모델 확률의 합. 기울기 r = (O + a) / (E + a) (a = 줄여 잡는 값, 클수록 1에 가까움).
채점 조각 줄의 확률에 r을 곱하고 다시 합 1로 맞춘다. 학습 조각 = 본 결과와 같은 5조각(핸드 단위, 시드 2026)의 나머지 4조각.
O는 채점 조각을 안 본다. 다만 학습 조각 줄의 E(_cvP)를 만든 모델은 보정 때 채점 조각을 봤다(간접적인 겹침, 결과를 좋게 보이게 할 수 있는 쪽).

사용: py -3.14 scripts/range_player_tilt.py <DATASET>/processed
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_range_eval import COMBO169, load, score
from eval_rq1 import MAIN
from ft_range_bot import pluribus_flag
from range_baseline import predict as freq_predict

A_GRID = (1, 3, 10, 30, 100)


def tilt(P, t, who, train, a):
    """train 줄로 사람별 (O+a)/(E+a)를 정해 모든 줄에 곱한다 (채점에는 train 아닌 줄만 씀)."""
    out = P.copy()
    for p in np.unique(who):
        tr = train & (who == p)
        r = (np.bincount(t[tr], minlength=169) + a) / (P[tr].sum(0) + a)
        out[who == p] *= r
    return out / out.sum(1, keepdims=True)


# 확인: 모델이 이미 맞으면(E=O 기대값) 기울기 ≈ 1, a가 크면 원래 확률 그대로
_P = np.full((4, 169), 1 / 169)
assert np.allclose(tilt(_P, np.zeros(4, int), np.zeros(4, int), np.ones(4, bool), 1e9), _P)

if __name__ == "__main__":
    src = Path(sys.argv[1])
    models = src.parent / "models"
    ev = load(src / "range_eval" / "pluribus_calib.npz")
    P = np.mean([np.load(models / f"{n}_cvP.npy").astype(np.float64) for n in MAIN], 0)
    t = COMBO169[ev["combo"]].astype(np.int64)

    names = {h: s.split() for h, s in pd.read_csv(src / "pluribus_hands.csv", usecols=["hand_id", "players"]).values}
    who = np.array([names[h][int(s) - 1] for h, s in zip(ev["hand_id"], ev["seat"])])
    bot = pluribus_flag(src, ev["hand_id"], ev["seat"])[:, 0] > 0
    assert ((who == "Pluribus") == bot).all(), "좌석 → 이름 대응이 틀림"

    hands = np.unique(ev["hand_id"])  # ft_range_eq.py와 같은 조각 나누기
    fold_of = dict(zip(np.random.default_rng(2026).permutation(hands), np.arange(len(hands)) % 5))
    fold = np.array([fold_of[h] for h in ev["hand_id"]])

    ft = json.load(open(models / "range_freq_table.json"))
    f2 = score(freq_predict(ev, np.array(ft["basic"]), np.array(ft["detail"]))["freq_detail"], ev)["err"] ** 2
    pro = ~bot[ev["prow"]]
    st = ev["street"][ev["prow"]] if "street" in ev else score(P, ev)["street"]

    def red(Q):
        e2 = score(Q, ev)["err"] ** 2
        r = lambda m: round(100 * (1 - e2[m].sum() / f2[m].sum()), 1)
        return {"all": r(np.ones(len(e2), bool)), "pro": r(pro), "bot": r(~pro),
                **{s: r(st == i) for i, s in enumerate(["preflop", "flop", "turn", "river"])}}

    rep = {"main_mean": red(P), "rows_per_player": dict(zip(*map(lambda x: x.tolist(), np.unique(who, return_counts=True))))}
    print("본 결과", rep["main_mean"], flush=True)
    for a in A_GRID:
        Q = np.empty_like(P)
        for k in range(5):
            m = fold == k
            Q[m] = tilt(P, t, who, ~m, a)[m]
        rep[f"tilt_a{a}"] = red(Q)
        print("a", a, rep[f"tilt_a{a}"], flush=True)
    json.dump(rep, open(models / "range_player_tilt_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
