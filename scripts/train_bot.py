"""봇 모델: Pluribus 프로 선수(is_pluribus=0)의 bot_train 행동을 흉내 내는 LightGBM.

- 정답 5종류: 0 폴드, 1 체크·콜, 2 작은 벳·레이즈(팟의 0.55 이하), 3 중간(0.9 이하), 4 큰 벳·레이즈(0.9 초과, 올인 포함)
- 입력: 공통 상황 20칸 + 자기 패 5칸 + 패 강도 5칸(BOT_HAND: 보드 기준 강도, 프리플롭 강도, 플러시 드로우, 양방 스트레이트 드로우, 족보 분류)
- 데이터 나눔: bot_train 중 pluribus_bot_holdout(800핸드)은 최종 평가에만 쓴다.
  나머지 3,200핸드로 핸드 단위 5조각 교차 검증을 해서 반복 횟수를 고른 뒤, 전부로 다시 학습한다.
- 비교: 상황별 빈도(스트리트 × 베팅 마주침 여부의 행동 비율), 패 정보 없는 LightGBM.

사용: py -3.14 scripts/train_bot.py <DATASET>/processed   (약 2~5분)
결과: models/bot_lgbm.txt, bot_lgbm_report.json (크기 묶음별 대표 크기 포함)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from features import FEATURES, HOLE_FEATURES, STREETS, hole_features, situation

from engine.cards import parse_card
from engine.strength import MADE_CLASSES, classify, has_flush_draw, has_oesd, preflop_strength, strength

SEED = 2026
SIZE_EDGES = (0.55, 0.9)  # 작은/중간/큰 베팅 경계 (팟 대비)
CLASSES = ["fold", "passive", "agg_small", "agg_mid", "agg_big"]
BOT_HAND = ["hand_strength", "pre_strength", "flush_draw", "oesd", "made_class"]
COLS = FEATURES + HOLE_FEATURES + BOT_HAND
PARAMS = {"objective": "multiclass", "num_class": 5, "learning_rate": 0.05, "num_leaves": 31,
          "min_data_in_leaf": 40, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
          "lambda_l2": 1.0, "verbose": -1, "seed": SEED}


def hand_feats(hole: str, board: str) -> list:
    """엔진에서도 같은 함수로 만든다 (engine/learned_models.LearnedBot)."""
    h = [parse_card(hole[:2]), parse_card(hole[2:])]
    b = [parse_card(board[i:i + 2]) for i in range(0, len(board), 2)]
    made = classify(h, b)[0] if b else None
    return [strength(h, b), preflop_strength(*sorted(h)), int(bool(b) and has_flush_draw(h, b)),
            int(bool(b) and has_oesd(h, b)), MADE_CLASSES.index(made) if made in MADE_CLASSES else -1]


def label(action: str, size: float) -> int:
    if action == "fold":
        return 0
    if action in ("check", "call"):
        return 1
    return 2 + (size > SIZE_EDGES[0]) + (size > SIZE_EDGES[1])


def build(src: Path) -> pd.DataFrame:
    d = pd.read_csv(src / "pluribus_decisions.csv", dtype=str, keep_default_na=False)
    sp = pd.read_csv(src / "pluribus_split.csv", dtype=str)
    d = d.merge(sp, on="hand_id")
    d = d[(d.split == "bot_train") & (d.is_pluribus == "0")].reset_index(drop=True)
    ho = set(pd.read_csv(src / "tables" / "pluribus_bot_holdout.csv", dtype=str).hand_id)
    X = [situation(r.street, r.board, r.position, r.stack_bb, r.pot_bb, r.to_call_bb, r.history)
         + hole_features(r.hole) + hand_feats(r.hole, r.board) for r in d.itertuples()]
    out = pd.DataFrame(X, columns=COLS)
    out["y"] = [label(a, float(s)) for a, s in zip(d.action, d.size_pot)]
    out["size_pot"] = d.size_pot.astype(float)
    out["hand_id"] = d.hand_id
    out["holdout"] = d.hand_id.isin(ho).astype(int)
    return out


def logloss(y, P):
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1))))


def freq_baseline(tr: pd.DataFrame, te: pd.DataFrame) -> np.ndarray:
    """스트리트 × (베팅 마주침) 별 행동 비율, 라플라스 1 더함."""
    key = lambda df: df.street.astype(int) * 2 + (df.to_call > 0)
    cnt = np.ones((8, 5))
    np.add.at(cnt, (key(tr).to_numpy(), tr.y.to_numpy()), 1)
    return (cnt / cnt.sum(1, keepdims=True))[key(te).to_numpy()]


def fit_cv(df: pd.DataFrame, cols: list[str]):
    """핸드 단위 5조각 교차 검증 → (조각별 최적 반복 평균, CV log-loss)."""
    import lightgbm as lgb
    hands = df.hand_id.unique()
    fold_of = dict(zip(np.random.default_rng(SEED).permutation(hands), np.arange(len(hands)) % 5))
    f = df.hand_id.map(fold_of).to_numpy()
    its, P = [], np.zeros((len(df), 5))
    for k in range(5):
        tr, va = df[f != k], df[f == k]
        b = lgb.train(PARAMS, lgb.Dataset(tr[cols], tr.y), 2000, valid_sets=[lgb.Dataset(va[cols], va.y)],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        its.append(b.best_iteration)
        P[f == k] = b.predict(va[cols], num_iteration=b.best_iteration)
    return int(np.mean(its)), logloss(df.y.to_numpy(), P)


def main():
    import lightgbm as lgb
    src = Path(sys.argv[1])
    models = src.parent / "models"
    df = build(src)
    tr, te = df[df.holdout == 0], df[df.holdout == 1]
    print(f"학습 줄 {len(tr)} ({tr.hand_id.nunique()}핸드), 평가 줄 {len(te)} ({te.hand_id.nunique()}핸드)", flush=True)
    print("정답 비율", np.bincount(tr.y, minlength=5) / len(tr), flush=True)
    rep = {"n_train": len(tr), "n_holdout": len(te), "classes": CLASSES, "size_edges": SIZE_EDGES, "cols": COLS}

    sit = FEATURES  # 패 정보 없는 비교 모델
    res = {}
    for name, cols in [("lgbm", COLS), ("lgbm_no_hand", sit)]:
        it, cv = fit_cv(tr, cols)
        b = lgb.train(PARAMS, lgb.Dataset(tr[cols], tr.y), it)
        P = b.predict(te[cols])
        res[name] = {"iterations": it, "cv_logloss": round(cv, 4), "holdout_logloss": round(logloss(te.y.to_numpy(), P), 4),
                     "holdout_acc": round(float((P.argmax(1) == te.y).mean()), 4)}
        if name == "lgbm":
            b.save_model(str(models / "bot_lgbm.txt"))
            Pm = P
        print(name, res[name], flush=True)
    Pf = freq_baseline(tr, te)
    res["freq"] = {"holdout_logloss": round(logloss(te.y.to_numpy(), Pf), 4),
                   "holdout_acc": round(float((Pf.argmax(1) == te.y).mean()), 4)}
    print("freq", res["freq"], flush=True)

    # 행동별 예측 비율 vs 실제 (스트리트별) — 봇이 너무 접거나 너무 공격하지 않는지
    by = {}
    for s in range(4):
        m = (te.street == s).to_numpy()
        by[STREETS[s]] = {"real": np.round(np.bincount(te.y[m], minlength=5) / m.sum(), 3).tolist(),
                          "pred": np.round(Pm[m].mean(0), 3).tolist()}
    res["by_street"] = by
    # 엔진에서 쓸 묶음별 대표 크기 = 학습 줄의 스트리트별 중앙값
    rep["size_median"] = {STREETS[s]: [round(float(tr[(tr.street == s) & (tr.y == c)].size_pot.median()), 3)
                                       if ((tr.street == s) & (tr.y == c)).any() else None for c in (2, 3, 4)]
                          for s in range(4)}
    rep.update(res)
    json.dump(rep, open(models / "bot_lgbm_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: rep[k] for k in ("size_median", "by_street")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
