"""RQ1 최종 평가: Pluribus rq1_eval(pluribus_eval.npz)을 한 번만 채점한다.

비교 대상
- 기준선: 균등, 빈도표 basic, 빈도표 detail (HandHQ train으로 만든 range_freq_table.json)
- 본 결과(기획서 방식): range_calib만으로 미세 조정한 4개 모델 평균 (_fteq_cal, _cal_s1, _cal_s2, ph_fteq_cal)
- 추가 실험: range_calib + bot_train 80%로 미세 조정한 4개 모델 평균 (_fteq, _s1, _s2, ph_fteq)
- 참고: Pluribus 미세 조정 전 range_mlp_p

빈도표 detail 대비 감소율의 95% 구간은 핸드 단위 부트스트랩(1,000번, 시드 2026)으로 낸다.
결과 파일 models/rq1_eval_report.json이 이미 있으면 다시 채점하지 않는다(1회 원칙).

사용: python scripts/eval_rq1.py <DATASET>/processed
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_range_eval import score, summarize
from calib_range import showdown_seats
from ft_range_bot import pluribus_flag
from range_baseline import predict as freq_predict
from train_range import eval_inputs, load_mlp

MAIN = ["range_mlp_p_fteq_cal", "range_mlp_p_fteq_cal_s1", "range_mlp_p_fteq_cal_s2", "range_mlp_ph_fteq_cal"]
EXTRA = ["range_mlp_p_fteq", "range_mlp_p_fteq_s1", "range_mlp_p_fteq_s2", "range_mlp_ph_fteq"]

if __name__ == "__main__":
    src = Path(sys.argv[1])
    models = src.parent / "models"
    out_f = models / "rq1_eval_report.json"
    if out_f.exists():
        sys.exit(f"이미 채점함: {out_f} (rq1_eval은 1회만)")

    ev, Xp = eval_inputs(src, "pluribus_eval", (True, False))
    _, Xph = eval_inputs(src, "pluribus_eval", (True, True))
    sp = pd.read_csv(src / "pluribus_split.csv")
    assert set(ev["hand_id"]) <= set(sp.hand_id[sp.split == "rq1_eval"]), "rq1_eval 아닌 핸드가 섞임"
    flag = pluribus_flag(src, ev["hand_id"], ev["seat"])

    def ens(names):
        return np.mean([load_mlp(models / f"{n}.pt")(np.hstack([Xph if "_ph_" in n else Xp, flag])) for n in names], 0)

    ft = json.load(open(models / "range_freq_table.json"))
    Ps = freq_predict(ev, np.array(ft["basic"]), np.array(ft["detail"]))
    Ps["range_mlp_p (Pluribus 조정 전)"] = load_mlp(models / "range_mlp_p.pt")(Xp)
    Ps["본 결과: range_calib 4개 평균"] = ens(MAIN)
    Ps["추가 실험: + bot_train 4개 평균"] = ens(EXTRA)

    sds = showdown_seats(src)
    sd = np.array([(h, int(s)) in sds for h, s in zip(ev["hand_id"], ev["seat"])])[ev["prow"]]
    hid = ev["hand_id"][ev["prow"]]
    _, hix = np.unique(hid, return_inverse=True)
    boot = np.random.default_rng(2026).integers(0, hix.max() + 1, (1000, hix.max() + 1))
    cnt = np.stack([np.bincount(b, minlength=hix.max() + 1) for b in boot])  # (1000, 핸드 수) 뽑힌 횟수

    scs = {k: score(P, ev) for k, P in Ps.items()}
    fd = summarize(scs["freq_detail"])
    fd_h = np.bincount(hix, scs["freq_detail"]["err"] ** 2)
    out = {"n_pairs": len(hid), "n_hands": int(hix.max() + 1)}
    for k, sc in scs.items():
        r = summarize(sc)
        red = {s: round(100 * (1 - r[s]["mse"] / fd[s]["mse"]), 1) for s in fd}
        ci = 100 * (1 - cnt @ np.bincount(hix, sc["err"] ** 2) / (cnt @ fd_h))
        out[k] = {"all": r, "reduction": red, "reduction_ci95": [round(float(np.percentile(ci, q)), 1) for q in (2.5, 97.5)],
                  "showdown": summarize(sc, sd)["all"], "no_showdown": summarize(sc, ~sd)["all"]}
        print(k, red, "95%", out[k]["reduction_ci95"], "logloss", round(r["all"]["logloss"], 3),
              "ECE", round(r["all"]["ece"], 4), flush=True)
    json.dump(out, open(out_f, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
