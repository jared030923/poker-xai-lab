"""RQ1 비교 기준선: 균등 분포, 빈도표 2종 (기획서 4.3).

- 균등(uniform): 남은 1,326 조합에 같은 확률.
- 빈도표(basic): HandHQ train 쇼다운 줄에서 (스트리트, 행동)마다 169 유형 비율을 센다.
- 빈도표(detail): (스트리트, 포지션, 행동, 판 전체 벳·레이즈 수 0/1/2/3+)마다 센다. 그 칸의 줄이 50개 미만이면 basic 값을 쓴다.
보드는 보지 않는다(빈도표의 한계). val에서 더 나은 쪽을 공식 빈도표 기준선으로 쓴다.

사용: python scripts/range_baseline.py <DATASET>/processed
출력: <DATASET>/models/range_freq_table.json (빈도표), range_baseline_report.json (점수)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_range_eval import NCOMBO, load, score, summarize
from features import FEATURES

MIN_N = 50
I = {c: FEATURES.index(c) for c in ("street", "pos", "n_raise_total", "stack")}


def basic_key(street, action):
    return street * 5 + action


def detail_key(street, pos, action, nrt):
    return ((street * 6 + pos) * 5 + action) * 4 + np.minimum(nrt, 3)


def fit(tr: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """→ basic 표 (20, 169), detail 표 (480, 169), detail 칸별 줄 수."""
    kb = basic_key(tr.street, tr.action).to_numpy()
    kd = detail_key(tr.street, tr.pos, tr.action, tr.n_raise_total).to_numpy()
    y = tr.hand_class.to_numpy()
    cb = np.bincount(kb * 169 + y, minlength=20 * 169).reshape(20, 169).astype(float)
    cd = np.bincount(kd * 169 + y, minlength=480 * 169).reshape(480, 169).astype(float)
    nd = cd.sum(1)
    pb = cb / np.maximum(cb.sum(1, keepdims=True), 1)
    k = np.arange(480)
    back = pb[basic_key(k // 120, (k // 4) % 5)]  # detail 칸 → 같은 (스트리트, 행동)의 basic 칸
    pd_ = np.where((nd >= MIN_N)[:, None], cd / np.maximum(nd, 1)[:, None], back)
    return pb, pd_, nd


def predict(ev: dict, pb, pdt) -> dict[str, np.ndarray]:
    X, a = ev["X"], ev["action"].astype(int)
    st, pos, nrt = (X[:, I[c]].astype(int) for c in ("street", "pos", "n_raise_total"))
    return {"uniform": np.tile(NCOMBO / 1326, (len(X), 1)),
            "freq_basic": pb[basic_key(st, a)],
            "freq_detail": pdt[detail_key(st, pos, a, nrt)]}


def stack_bucket(stack: np.ndarray) -> np.ndarray:
    """0 <50BB, 1 50~100, 2 100~150, 3 150+, 4 기록 없음(iPoker)."""
    return np.where(np.isnan(stack), 4, np.digitize(np.nan_to_num(stack), [50, 100, 150]))


if __name__ == "__main__":
    src = Path(sys.argv[1])
    models = src.parent / "models"
    tr = pd.read_csv(src / "tables" / "range_train.csv", usecols=["street", "pos", "n_raise_total", "action", "hand_class"])
    pb, pdt, nd = fit(tr)
    print(f"train 줄 {len(tr)}, detail 칸 {int((nd > 0).sum())}개 중 {int((nd >= MIN_N).sum())}개가 {MIN_N}줄 이상")
    json.dump({"basic": pb.round(6).tolist(), "detail": pdt.round(6).tolist(), "detail_n": nd.astype(int).tolist(),
               "key": "basic = street*5+action, detail = ((street*6+pos)*5+action)*4+min(n_raise_total,3)"},
              open(models / "range_freq_table.json", "w"))

    report = {}
    # rq1_eval(pluribus_eval)은 최종 평가 때 한 번만 본다 → 여기서는 채점하지 않는다
    for name in ("handhq_val", "pluribus_calib"):
        path = src / "range_eval" / f"{name}.npz"
        if not path.exists():
            print("없음:", path)
            continue
        ev = load(path)
        rep = report[name] = {}
        sb = stack_bucket(ev["X"][ev["prow"], I["stack"]])
        for model, P in predict(ev, pb, pdt).items():
            sc = score(P, ev)
            rep[model] = summarize(sc)
            if name == "handhq_val":
                rep[model]["by_stack"] = {b: summarize(sc, sb == i)["all"] for i, b in
                                          enumerate(["<50", "50-100", "100-150", "150+", "none"]) if (sb == i).any()}
            print(name, model, {k: (v["n"], round(v["rmse"], 4), round(v["logloss"], 3), round(v["ece"], 4))
                                for k, v in rep[model].items() if k != "by_stack"}, flush=True)
    json.dump(report, open(models / "range_baseline_report.json", "w"), indent=1, ensure_ascii=False)
