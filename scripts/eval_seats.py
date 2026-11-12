"""2~6인 모델(processed26으로 학습) vs 6인 모델: 시작 인원(2~6)별 test 점수.
사용: python scripts/eval_seats.py <DATASET>/processed26 [--n 200000]
- 범위: range_test 줄(폴드 제외)에서 인원별 최대 n줄, 엔진과 같은 4개 모델 평균의 169 유형 log-loss.
- 폴드: fold2_test 전체, 폴드 확률 log-loss·Brier·AUC (Pluribus 보정 없이 모델 그대로).
- 6인 모델은 엔진에서 지금 받는 입력 그대로 채점한다: 인원을 모르고 6인으로 셈하므로
  n_active에 빈자리 수가 더해지고, n_behind에 내 뒤의 빈 포지션이 더해진다(old_feats).
출력: <DATASET>/models/seats26_eval_report.json
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_range_player import HIST, PROFILE
from build_fold_player import PLAYER
from features import FEATURES, POS, order, positions
from train_fold import score
from train_range import encode, hand_boards, ll, load_mlp

OLD_RANGE = ["range_mlp_p_fteq_cal", "range_mlp_p_fteq_cal_s1", "range_mlp_p_fteq_cal_s2", "range_mlp_ph_fteq_cal"]
NEW_RANGE = [n.replace("range_", "range26_") for n in OLD_RANGE]
OLD_FOLD, NEW_FOLD = "fold_lgbm_player_final.txt", "fold_lgbm_player26_final.txt"
EXTRA = [c for c in PLAYER if c != "new_player"]


def old_feats(t: pd.DataFrame) -> pd.DataFrame:
    """2~6인 줄의 특징을 6인 셈법으로 바꾼다 (엔진이 6인 모델에 넣던 값)."""
    t = t.copy()
    n, s, p = t.n_seats.astype(int), np.minimum(t.street.astype(int), 1), t.pos.astype(int)
    add = {}
    for k in range(2, 7):
        absent = set(POS) - set(positions(k))
        for st in (0, 1):
            seq = order(6, st)
            for me in positions(k):
                add[k, st, POS.index(me)] = sum(q in absent for q in seq[seq.index(me) + 1:])
    t["n_active"] = t.n_active + (6 - n)
    t["n_behind"] = t.n_behind + np.array([add[k] for k in zip(n, s, p)])
    return t


def range_eval(src: Path, models: Path, n_max: int) -> dict:
    t = pd.read_csv(src / "tables" / "range_test.csv")
    t2 = pd.read_csv(src / "tables" / "range2_test.csv", usecols=["hand_id"] + PROFILE + HIST)
    assert (t2.hand_id.to_numpy() == t.hand_id.to_numpy()).all(), "range2 줄 순서가 다름"
    t[PROFILE + HIST] = t2[PROFILE + HIST].to_numpy()
    t = t[t.action != 0]
    t = t.sample(frac=1, random_state=2026)
    t = t[t.groupby("n_seats").cumcount() < n_max]  # 인원별 최대 n_max줄
    hb = hand_boards(src / "handhq_hands.csv", set(t.hand_id))
    boards = [hb[h][:2 * int(k)] for h, k in zip(t.hand_id, t.n_board)]
    flag = np.zeros((len(t), 1), np.float32)
    P, H = t[PROFILE].to_numpy(np.float32), t[HIST].to_numpy(np.float32)
    act, size = t.action.to_numpy(), t.size_pot.to_numpy()
    X = {"new": encode(t[FEATURES].to_numpy(), act, size, boards, t.n_seats.to_numpy()),
         "old": encode(old_feats(t)[FEATURES].to_numpy(), act, size, boards)}
    y, seats = t.hand_class.to_numpy(), t.n_seats.to_numpy()
    out = {}
    for which, names in (("old", OLD_RANGE), ("new", NEW_RANGE)):
        Ps = [load_mlp(models / f"{m}.pt")(np.hstack([X[which], P, H, flag] if "_ph_" in m else [X[which], P, flag]))
              for m in names]
        Pm = np.mean(Ps, 0)
        for k in sorted(set(seats)):
            m = seats == k
            out.setdefault(int(k), {"rows": int(m.sum())})[which] = round(ll(Pm[m], y[m]), 4)
            out[int(k)][which + "_each"] = [round(ll(p[m], y[m]), 4) for p in Ps]
    return out


def fold_eval(src: Path, models: Path) -> dict:
    t = pd.read_csv(src / "tables" / "fold2_test.csv", dtype="float32")
    y, seats = t["fold"].to_numpy("int8"), t.n_seats.to_numpy().astype(int)
    pred = {}
    for which, name, cols, df in (("old", OLD_FOLD, FEATURES + EXTRA, old_feats(t)),
                                  ("new", NEW_FOLD, FEATURES + ["n_seats"] + EXTRA, t)):
        b = lgb.Booster(model_str=(models / name).read_text(encoding="utf-8"))
        assert b.num_feature() == len(cols), (name, b.num_feature(), len(cols))
        pred[which] = b.predict(df[cols].to_numpy(np.float64))
    out = {}
    for k in sorted(set(seats)):
        m = seats == k
        out[int(k)] = {"rows": int(m.sum()), "fold_rate": round(float(y[m].mean()), 4),
                       **{w: {a: round(v, 4) for a, v in score(y[m], p[m]).items()} for w, p in pred.items()}}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--n", type=int, default=200_000, help="범위: 인원별 최대 줄 수")
    a = ap.parse_args()
    models = a.src.parent / "models"
    rep = {"range_logloss_169": range_eval(a.src, models, a.n), "fold": fold_eval(a.src, models)}
    (models / "seats26_eval_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print("인원 | 범위 줄 | 범위 LL 6인→2~6인 | 폴드 줄 | 폴드 LL 6인→2~6인 | 폴드 AUC 6인→2~6인")
    for k in sorted(rep["fold"]):
        r, f = rep["range_logloss_169"].get(k, {}), rep["fold"][k]
        print(f"{k} | {r.get('rows', 0):,} | {r.get('old')} → {r.get('new')} | {f['rows']:,} | "
              f"{f['old']['log_loss']} → {f['new']['log_loss']} | {f['old']['auc']} → {f['new']['auc']}")
