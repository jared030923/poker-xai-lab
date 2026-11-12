"""③ 폴드 모델: 기준선 3개와 LightGBM을 val에서 비교한다.
사용:
  python scripts/train_fold.py <DATASET>/processed [--n 3000000]
출력 (<DATASET>/models/): fold_lgbm.txt (LightGBM 모델), fold_report.json (점수, 캘리브레이션 표, 중요 특징)
test는 여기서 보지 않는다. 최종 모델을 고른 뒤 따로 한 번만 평가한다.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).parent))  # python -I로 돌려도 같은 폴더 모듈을 찾게
from features import FEATURES

CAT = ["street", "pos"]
SEED = 2026


def load(path: Path, n: int | None = None):
    df = pd.read_csv(path, dtype="float32")
    if n and n < len(df):
        df = df.sample(n=n, random_state=SEED)
    X = df[FEATURES].copy()
    X[CAT] = X[CAT].astype("int32")
    return X, df["fold"].to_numpy("int8")


def calib(y, p, bins=10):
    """예측 확률 구간별 [구간 시작, 줄 수, 평균 예측, 실제 폴드 비율]."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return [[b / bins, int(m.sum()), float(p[m].mean()), float(y[m].mean())]
            for b in range(bins) if (m := idx == b).any()]


def ece(y, p, bins=10) -> float:
    """캘리브레이션 오차: 구간마다 |평균 예측 - 실제 비율|을 줄 수 비율로 가중 평균. 0이면 확률이 정확하다."""
    return sum(n / len(y) * abs(mp - my) for _, n, mp, my in calib(y, p, bins))


def score(y, p) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"log_loss": log_loss(y, p), "brier": brier_score_loss(y, p), "auc": roc_auc_score(y, p),
            "acc": float(((p > 0.5) == y).mean()), "ece": ece(y, p)}


def pot_odds_table(x_tr, y_tr, x, bins=50):
    """팟 오즈만 보기: 팟 오즈를 50구간으로 나눠 train의 구간별 폴드 비율을 그대로 예측으로 쓴다."""
    edges = np.unique(np.quantile(x_tr, np.linspace(0, 1, bins + 1)[1:-1]))
    rate = pd.Series(y_tr).groupby(np.searchsorted(edges, x_tr)).mean()
    return rate.reindex(range(len(edges) + 1)).fillna(y_tr.mean()).to_numpy()[np.searchsorted(edges, x)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("processed")
    ap.add_argument("--n", type=int, default=3_000_000, help="train에서 뽑을 줄 수 (0이면 전부)")
    a = ap.parse_args()
    src = Path(a.processed) / "tables"
    out = Path(a.processed).parent / "models"
    out.mkdir(exist_ok=True)

    t = time.time()
    Xtr, ytr = load(src / "fold_train.csv", a.n)
    Xva, yva = load(src / "fold_val.csv")
    print(f"load {time.time() - t:.0f}s  train {len(ytr):,}  val {len(yva):,}  fold rate {ytr.mean():.3f}", flush=True)

    preds = {"always_rate": np.full(len(yva), ytr.mean()),
             "pot_odds_only": pot_odds_table(Xtr["pot_odds"].to_numpy(), ytr, Xva["pot_odds"].to_numpy())}

    t = time.time()
    num = [c for c in FEATURES if c not in CAT]
    lr = make_pipeline(
        ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                           ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num)]),
        LogisticRegression(max_iter=1000))
    preds["logistic"] = lr.fit(Xtr, ytr).predict_proba(Xva)[:, 1]
    print(f"logistic {time.time() - t:.0f}s", flush=True)

    # 조기 종료는 val 일부(100만 줄)로 판단한다. val은 원래 모델 고르기용이고 test는 건드리지 않는다.
    t = time.time()
    es = np.random.default_rng(SEED).choice(len(yva), min(len(yva), 1_000_000), replace=False)
    gbm = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.05, num_leaves=127, min_child_samples=200,
                             random_state=SEED, verbose=-1)
    gbm.fit(Xtr, ytr, eval_set=[(Xva.iloc[es], yva[es])], categorical_feature=CAT,
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])
    preds["lightgbm"] = gbm.predict_proba(Xva)[:, 1]
    print(f"lightgbm {time.time() - t:.0f}s  trees {gbm.best_iteration_}", flush=True)
    gbm.booster_.save_model(str(out / "fold_lgbm.txt"))

    report = {"n_train": len(ytr), "n_val": len(yva), "train_fold_rate": float(ytr.mean()),
              "scores": {k: score(yva, p) for k, p in preds.items()},
              "calibration_lightgbm": calib(yva, preds["lightgbm"]),
              "importance_gain": dict(sorted(zip(FEATURES, gbm.booster_.feature_importance("gain").round().tolist()),
                                             key=lambda kv: -kv[1])),
              "lightgbm_params": {**gbm.get_params(), "best_iteration": gbm.best_iteration_}}
    (out / "fold_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'model':<15}" + "".join(f"{k:>10}" for k in report["scores"]["lightgbm"]))
    for k, s in report["scores"].items():
        print(f"{k:<15}" + "".join(f"{v:>10.4f}" for v in s.values()))


if __name__ == "__main__":
    _y, _p = np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])
    assert ece(_y, _p) == 0 and abs(ece(_y, np.array([0.1, 0.1, 0.1, 0.1])) - 0.4) < 1e-9  # 자체 검사
    main()
