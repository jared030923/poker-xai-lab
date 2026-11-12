"""③ 폴드 모델: 상대 성향 특징을 넣은 LightGBM vs 지금 특징만 쓴 LightGBM (fold2 표).
사용:
  python scripts/train_fold_player.py <DATASET>/processed [--n 3000000]
- '처음 보는 사람'(new_player=1, 플레이어의 10%) 줄은 두 모델 모두 train에서 뺀다. val에서 그 사람들 점수를 따로 본다.
- 본 판 수 구간(0, 1~10, 11~100, 101+)별 점수도 따로 본다.
출력 (<DATASET>/models/): fold_lgbm_player.txt, fold_player_report.json. test는 보지 않는다.
2~6인 데이터(processed26, fold2 표에 n_seats 칸)면 두 모델 모두 FEATURES 뒤에 n_seats를 넣고
이름에 26을 붙인다 (fold_lgbm_player26_final.txt) → 6인 모델을 덮어쓰지 않는다.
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

sys.path.insert(0, str(Path(__file__).parent))  # python -I로 돌려도 같은 폴더 모듈을 찾게
from build_fold_player import PLAYER
from features import FEATURES
from train_fold import SEED, score
from tune_fold import paired

BEST = dict(num_leaves=127, min_child_samples=200, colsample_bytree=0.8, reg_lambda=10)  # tune_fold.py 결과
CAT = ["street", "pos", "site"]
EXTRA = [c for c in PLAYER if c != "new_player"]
BUCKETS = [(0, 0), (1, 10), (11, 100), (101, 10**9)]


def load(path, n=None, drop_new=False):
    # 조각으로 읽으며 거름: 한 번에 읽고 거르면 2~6인 표(5천만+ 줄)에서 사본 때문에 메모리가 두 배. 인덱스가 이어져 sample 결과는 같다
    chunks = pd.read_csv(path, dtype="float32", chunksize=2_000_000)
    df = pd.concat([c[c.new_player == 0] if drop_new else c for c in chunks])
    if n and n < len(df):
        df = df.sample(n=n, random_state=SEED)
    df[CAT] = df[CAT].astype("int32")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("processed")
    ap.add_argument("--n", type=int, default=3_000_000, help="train에서 뽑을 줄 수 (0이면 전부)")
    ap.add_argument("--test", action="store_true", help="최종 1회용: val 대신 test 전체로 점수를 낸다")
    a = ap.parse_args()
    tag = Path(a.processed).resolve().name.removeprefix("processed") + ("_final" if a.test else "")
    src = Path(a.processed) / "tables"
    out = Path(a.processed).parent / "models"
    out.mkdir(exist_ok=True)

    t = time.time()
    tr = load(src / "fold2_train.csv", a.n or None, drop_new=True)
    va = load(src / "fold2_val.csv")
    perm = np.random.default_rng(SEED).permutation(len(va))
    k = min(1_000_000, len(va) // 3)
    es, ev = va.iloc[perm[:k]], va.iloc[perm[k:]]
    if a.test:
        ev = load(src / "fold2_test.csv")
    del va
    y = ev["fold"].to_numpy("int8")
    print(f"load {time.time() - t:.0f}s  train {len(tr):,}  early-stop {len(es):,}  score {len(ev):,}", flush=True)

    preds, models = {}, {}
    seats = ["n_seats"] if "n_seats" in tr.columns else []
    for name, cols in [("base", FEATURES + seats), ("player", FEATURES + seats + EXTRA)]:
        t = time.time()
        cat = [c for c in CAT if c in cols]
        g = lgb.LGBMClassifier(n_estimators=5000, learning_rate=0.05, random_state=SEED, verbose=-1, **BEST)
        g.fit(tr[cols], tr["fold"], eval_set=[(es[cols], es["fold"])], categorical_feature=cat,
              callbacks=[lgb.early_stopping(50, verbose=False)])
        preds[name], models[name] = g.predict_proba(ev[cols])[:, 1], g
        print(f"{name} {time.time() - t:.0f}s trees {g.best_iteration_}", flush=True)
    # save_model은 실행 환경에 따라 한글 경로에 못 씀(6.5시간 학습을 잃은 적 있음) → 문자열로 받아 파이썬이 씀
    (out / f"fold_lgbm_player{tag}.txt").write_text(models["player"].booster_.model_to_string(), encoding="utf-8")

    seen = np.expm1(ev["p_hands"].to_numpy()).round()
    groups = {"all": np.ones(len(ev), bool), "new_player": ev["new_player"].to_numpy() == 1,
              "known_player": ev["new_player"].to_numpy() == 0}
    groups |= {f"hands_{lo}-{hi if hi < 10**9 else '+'}": (seen >= lo) & (seen <= hi) for lo, hi in BUCKETS}
    report = {"n_train": len(tr), "n_score": len(ev), "scored_on": "test" if a.test else "val", "params": BEST,
              "trees": {name: g.best_iteration_ for name, g in models.items()}, "groups": {}}
    print(f"\n{'group':<18}{'rows':>10}  {'model':<7}" + "".join(f"{s:>9}" for s in ("log_loss", "brier", "auc", "acc", "ece")))
    for gname, m in groups.items():
        r = {"rows": int(m.sum()), **{name: score(y[m], p[m]) for name, p in preds.items()},
             "player_minus_base": paired(y[m], preds["player"][m], preds["base"][m])}
        report["groups"][gname] = r
        for name in preds:
            print(f"{gname:<18}{r['rows']:>10,}  {name:<7}" + "".join(f"{v:>9.4f}" for v in r[name].values()))
        print(f"{'':<18}{'':>10}  diff   {r['player_minus_base']['diff']:+.5f}  ci95 "
              f"[{r['player_minus_base']['ci95'][0]:+.5f}, {r['player_minus_base']['ci95'][1]:+.5f}]")
    report["importance_gain"] = dict(sorted(zip(FEATURES + seats + EXTRA, models["player"].booster_.feature_importance("gain")
                                                .round().tolist()), key=lambda kv: -kv[1]))
    (out / f"fold_player_report{tag}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\ntop features:", list(report["importance_gain"])[:10])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
