"""학습 폴드 모델(HandHQ 사람 기준)을 Pluribus 프로 선수의 폴드에 맞게 보정한다.

- 줄: Pluribus 프로(is_pluribus=0)가 베팅을 마주한 줄. bot_train 중 holdout 800핸드를 뺀 줄로 보정하고 holdout으로 평가한다.
- 입력: 엔진(LearnedFoldModel)과 같은 31칸. 사이트·판돈은 엔진과 같은 고정값, 성향은 build_fold_player.walk로 앞 핸드만 센 값.
- 보정: p' = 시그모이드(a × logit(p) + c). 두 숫자만 고르므로 모델 자체는 그대로다.

사용: py -3.14 scripts/calib_fold_pluribus.py <DATASET>/processed   (약 1분)
결과: models/fold_pluribus_calib.json → 엔진이 있으면 자동으로 쓴다.
     <DATASET>/processed26 (결정 표에 n_seats 칸)이면 2~6인 모델 → models/fold_pluribus_calib26.json
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from build_fold_player import walk
from build_tables import feats, n_seats, rows, seats_cols
from features import POS

from engine.learned_models import MODEL_SETS, SITE, STAKES


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit(z, y, iters=50):
    """y ~ 시그모이드(a z + c) 를 뉴턴법으로. (a, c) 반환."""
    X = np.c_[z, np.ones_like(z)]
    w = np.array([1.0, 0.0])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2)
        w -= np.linalg.solve(H, X.T @ (p - y))
    return float(w[0]), float(w[1])


def ll(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def build(src: Path, sc: list):
    split = {d["hand_id"]: d["split"] for d in rows(src / "pluribus_split.csv")}
    ho = {d["hand_id"] for d in rows(src / "tables" / "pluribus_bot_holdout.csv")}
    seats = {d["hand_id"]: d["players"].split() for d in rows(src / "pluribus_hands.csv")}
    X, y, part, street = [], [], [], []
    for d, players, prof in walk(rows(src / "pluribus_decisions.csv"), seats, lambda h: "", defaultdict(lambda: [0] * 9)):
        h = d["hand_id"]
        if float(d["to_call_bb"]) <= 0 or d["is_pluribus"] != "0" or split[h] != "bot_train":
            continue
        last = d["history"].split("/")[-1].split()
        aggr = [t.split(":")[0] for t in last if t.split(":")[1][0] in "br"]
        b = prof(players[POS.index(aggr[-1])]) if aggr else [math.nan] * 6
        X.append(feats(d) + [n_seats(d)] * len(sc) + [SITE, STAKES] + prof(players[POS.index(d["position"])]) + [b[0], b[2], b[5]])
        y.append(d["action"] == "fold")
        part.append(h in ho)
        street.append(d["street"])
    return np.array(X, np.float64), np.array(y, float), np.array(part), np.array(street)


def main():
    import lightgbm as lgb
    src = Path(sys.argv[1])
    models = src.parent / "models"
    sc = seats_cols(src / "pluribus_decisions.csv")
    _, fold_model, out = MODEL_SETS["2to6" if sc else "6max"]
    X, y, ho, st = build(src, sc)
    booster = lgb.Booster(model_str=(models / fold_model).read_text(encoding="utf-8"))
    assert booster.num_feature() == X.shape[1], (fold_model, booster.num_feature(), X.shape[1])
    p = booster.predict(X)
    z = logit(p)
    a, c = fit(z[~ho], y[~ho])
    pc = 1 / (1 + np.exp(-(a * z + c)))
    base = y[~ho].mean()
    t = ho
    rep = {"a": round(a, 4), "c": round(c, 4), "n_fit": int((~ho).sum()), "n_holdout": int(t.sum()),
           "holdout": {"base_rate": {"logloss": round(ll(np.full(t.sum(), base), y[t]), 4)},
                       "raw": {"logloss": round(ll(p[t], y[t]), 4), "mean_pred": round(float(p[t].mean()), 3)},
                       "calibrated": {"logloss": round(ll(pc[t], y[t]), 4), "mean_pred": round(float(pc[t].mean()), 3)},
                       "real_fold_rate": round(float(y[t].mean()), 3)},
           "by_street": {s: {"real": round(float(y[t & (st == s)].mean()), 3),
                             "raw": round(float(p[t & (st == s)].mean()), 3),
                             "calibrated": round(float(pc[t & (st == s)].mean()), 3)}
                         for s in ("preflop", "flop", "turn", "river")}}
    json.dump(rep, open(models / out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    z = np.random.default_rng(0).normal(size=5000)
    yy = (np.random.default_rng(1).random(5000) < 1 / (1 + np.exp(-(0.5 * z - 1)))).astype(float)
    a_, c_ = fit(z, yy)
    assert abs(a_ - 0.5) < 0.1 and abs(c_ + 1) < 0.1, (a_, c_)  # 자체 검사: 알려진 a, c를 되찾는다
    main()
