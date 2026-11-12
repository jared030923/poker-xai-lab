"""RQ1 범위 모델 평균 내기: ft_range_eq.py가 저장한 교차 검증 예측(*_cvP.npy)을 평균 내 Pluribus calib에서 채점한다.

여러 모델의 169 유형 확률을 단순 평균한다. 각 예측은 같은 5조각 교차 검증이므로 평균도 공정한 교차 검증 점수다.

사용: python scripts/ens_range.py <DATASET>/processed range_mlp_p_fteq range_mlp_p_fteq_s1 ...
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_range_eval import load, score, summarize
from range_baseline import predict as freq_predict

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--out", default="range_ens_report.json")
    a = ap.parse_args()
    models = a.src.parent / "models"
    ev = load(a.src / "range_eval" / "pluribus_calib.npz")
    ft = json.load(open(models / "range_freq_table.json"))
    fd = summarize(score(freq_predict(ev, np.array(ft["basic"]), np.array(ft["detail"]))["freq_detail"], ev))
    Ps = {n: np.load(models / f"{n}_cvP.npy").astype(np.float64) for n in a.names}
    out = {}
    for k in range(1, len(Ps) + 1):
        for c in combinations(a.names, k):
            r = summarize(score(np.mean([Ps[n] for n in c], 0), ev))
            red = {s: round(100 * (1 - r[s]["mse"] / fd[s]["mse"]), 1) for s in fd}
            out[" + ".join(c)] = {"reduction": red, "logloss": r["all"]["logloss"], "ece": r["all"]["ece"]}
            print(" + ".join(c), red, "logloss", round(r["all"]["logloss"], 3), flush=True)
    json.dump(out, open(models / a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
