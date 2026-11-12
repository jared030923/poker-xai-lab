"""③ 폴드 모델 설정 비교: LightGBM 10개, MLP 8개 설정을 같은 300만 줄로 학습해 val에서 비교한다.
사용:
  python scripts/tune_fold.py <DATASET>/processed [--n 3000000]
val을 둘로 나눈다: 100만 줄은 조기 종료에만, 나머지로만 점수를 매긴다(설정을 많이 돌려 val에 우연히 맞추는 것을 줄이려고).
MLP 상위 2개는 시드를 바꿔 2번 더 돌려 학습 운에 따른 흔들림을 본다.
출력: <DATASET>/models/fold_tune.json (실행마다 덮어써서 중간에 멈춰도 그때까지 결과가 남는다)
test는 보지 않는다.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # python -I로 돌려도 같은 폴더 모듈을 찾게
from train_fold import CAT, SEED, load, score
from train_fold_mlp import Prep, fit, predict

LGBM = [  # 첫 줄이 train_fold.py 기본 설정
    dict(num_leaves=127, min_child_samples=200),
    dict(num_leaves=31, min_child_samples=200),
    dict(num_leaves=255, min_child_samples=200),
    dict(num_leaves=127, min_child_samples=50),
    dict(num_leaves=127, min_child_samples=1000),
    dict(num_leaves=127, min_child_samples=200, colsample_bytree=0.8),
    dict(num_leaves=255, min_child_samples=1000),
    dict(num_leaves=63, min_child_samples=500),
    dict(num_leaves=127, min_child_samples=200, colsample_bytree=0.8, reg_lambda=10),
    dict(num_leaves=511, min_child_samples=1000),
]
MLP = [  # 첫 줄이 train_fold_mlp.py 기본 설정
    dict(hidden=(256, 256, 128), lr=1e-3),
    dict(hidden=(128, 128), lr=1e-3),
    dict(hidden=(512, 512, 256), lr=1e-3),
    dict(hidden=(256, 256, 128), lr=3e-3),
    dict(hidden=(256, 256, 128), lr=1e-3, dropout=0.1),
    dict(hidden=(256, 256, 128), lr=3e-3, bs=16384),
    dict(hidden=(512, 512, 256), lr=1e-3, dropout=0.1),
    dict(hidden=(256, 256, 256, 128), lr=1e-3),
]


def row_ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def paired(y, pa, pb) -> dict:
    """같은 줄에서 두 모델의 log-loss 차이(a - b)의 평균과 95% 구간. 구간이 0을 안 걸치면 차이가 우연이 아니다."""
    d = row_ll(y, pa) - row_ll(y, pb)
    se = d.std() / np.sqrt(len(d))
    return {"diff": float(d.mean()), "ci95": [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("processed")
    ap.add_argument("--n", type=int, default=3_000_000)
    ap.add_argument("--quick", action="store_true", help="설정 앞 2개씩, MLP 2에폭만 (작동 확인용)")
    a = ap.parse_args()
    src = Path(a.processed) / "tables"
    out = Path(a.processed).parent / "models"
    out.mkdir(exist_ok=True)
    lgbm_cfgs, mlp_cfgs = (LGBM[:2], MLP[:2]) if a.quick else (LGBM, MLP)
    epochs = 2 if a.quick else 15

    t = time.time()
    Xtr, ytr = load(src / "fold_train.csv", a.n)
    Xva, yva = load(src / "fold_val.csv")
    perm = np.random.default_rng(SEED).permutation(len(yva))
    es, ev = perm[:min(1_000_000, len(yva) // 3)], perm[min(1_000_000, len(yva) // 3):]
    prep = Prep(Xtr)
    xtr, xva = prep(Xtr), prep(Xva)
    print(f"load {time.time() - t:.0f}s  train {len(ytr):,}  early-stop {len(es):,}  score {len(ev):,}", flush=True)

    runs, best_p = [], {}

    def record(kind, cfg, seed, p, secs, extra):
        r = {"model": kind, "cfg": {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()},
             "seed": seed, "secs": round(secs), **extra, **score(yva[ev], p)}
        runs.append(r)
        if kind not in best_p or r["log_loss"] < best_p[kind][0]:
            best_p[kind] = (r["log_loss"], p)
        print(f"{kind:<5} {json.dumps(r['cfg']):<70} seed {seed}  ll {r['log_loss']:.5f}  auc {r['auc']:.4f}  "
              f"ece {r['ece']:.4f}  {r['secs']}s", flush=True)
        (out / "fold_tune.json").write_text(json.dumps({"runs": runs}, indent=1), encoding="utf-8")

    for cfg in lgbm_cfgs:
        t = time.time()
        g = lgb.LGBMClassifier(n_estimators=5000, learning_rate=0.05, random_state=SEED, verbose=-1, **cfg)
        g.fit(Xtr, ytr, eval_set=[(Xva.iloc[es], yva[es])], categorical_feature=CAT,
              callbacks=[lgb.early_stopping(50, verbose=False)])
        record("lgbm", cfg, SEED, g.predict_proba(Xva.iloc[ev])[:, 1], time.time() - t, {"trees": g.best_iteration_})

    def run_mlp(cfg, seed):
        t = time.time()
        m, _ = fit(xtr, ytr, xva[es], yva[es], epochs=epochs, decay=0.8, seed=seed, log=lambda s: None, **cfg)
        record("mlp", cfg, seed, predict(m, xva[ev]), time.time() - t, {})

    for cfg in mlp_cfgs:
        run_mlp(cfg, SEED)
    top = sorted((r for r in runs if r["model"] == "mlp"), key=lambda r: r["log_loss"])[:2]
    for r in top:  # 시드만 바꿔 다시 돌린다
        cfg = {k: tuple(v) if k == "hidden" else v for k, v in r["cfg"].items()}
        for seed in (1, 2):
            run_mlp(cfg, seed)

    result = {"runs": runs, "n_train": len(ytr), "n_early_stop": len(es), "n_score": len(ev),
              "lgbm_minus_mlp": paired(yva[ev], best_p["lgbm"][1], best_p["mlp"][1])}
    (out / "fold_tune.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("\nbest lgbm - best mlp (log-loss, 음수면 LightGBM이 낫다):", result["lgbm_minus_mlp"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # 윈도우 콘솔(cp949)에서 한글 출력이 깨지지 않게
    _y = np.array([0, 1, 0, 1])
    _r = paired(_y, np.array([.5, .5, .5, .5]), np.array([.5, .5, .5, .5]))
    assert _r["diff"] == 0 and _r["ci95"] == [0, 0]  # 자체 검사: 같은 예측이면 차이 0
    assert abs(row_ll(np.array([1]), np.array([.5]))[0] - np.log(2)) < 1e-9
    main()
