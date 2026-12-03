"""봇 모델 스트리트별 정확도 · macro-F1 산출 (계획서 6.1 시연 지표).

기존에 학습된 bot_lgbm.txt(덮어쓰기 없음)로 pluribus_bot_holdout(800핸드, 6,090줄)을 평가하고,
스트리트별 빈도 기준선(freq), 전역 최빈 행동(majority_global), 스트리트별 최빈 행동(majority_street)과 비교한다.

사용:
  python scripts/eval_bot_metrics.py ../DATASET/processed
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.config import ROOT  # noqa: E402
from train_bot import CLASSES, COLS, STREETS, build, freq_baseline, logloss  # noqa: E402

CLASSES_3 = ["fold", "passive", "aggr"]


def compute_cls_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int], names: list[str], P: np.ndarray | None = None) -> dict:
    acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    mf1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)) if len(y_true) else 0.0
    per_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0) if len(y_true) else [0.0] * len(labels)
    out = {
        "n": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_f1": round(mf1, 4),
        "per_class_f1": {names[i]: round(float(per_f1[i]), 4) for i in range(len(labels))},
    }
    if P is not None and len(y_true):
        out["logloss"] = round(logloss(y_true, P), 4)
    return out


def eval_all(y_true: np.ndarray, streets: np.ndarray, pred_map: dict[str, tuple[np.ndarray, np.ndarray | None]]) -> dict:
    out = {}
    y3 = np.where(y_true >= 2, 2, y_true)
    for name, (yp, P) in pred_map.items():
        yp3 = np.where(yp >= 2, 2, yp)
        res = {
            "all": compute_cls_metrics(y_true, yp, list(range(5)), CLASSES, P),
            "all_3class": compute_cls_metrics(y3, yp3, [0, 1, 2], CLASSES_3),
            "by_street": {},
            "by_street_3class": {},
        }
        for s_idx, s_name in enumerate(STREETS):
            m = (streets == s_idx)
            res["by_street"][s_name] = compute_cls_metrics(y_true[m], yp[m], list(range(5)), CLASSES, P[m] if P is not None else None)
            res["by_street_3class"][s_name] = compute_cls_metrics(y3[m], yp3[m], [0, 1, 2], CLASSES_3)
        out[name] = res
    return out


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT.parent / "DATASET" / "processed")
    model_path = src.parent / "models" / "bot_lgbm.txt"
    if not model_path.exists():
        model_path = ROOT / "models" / "bot_lgbm.txt"

    df = build(src)
    tr, te = df[df.holdout == 0].reset_index(drop=True), df[df.holdout == 1].reset_index(drop=True)
    y_tr = tr.y.to_numpy()
    y_te = te.y.to_numpy()
    st_te = te.street.to_numpy().astype(int)

    booster = lgb.Booster(model_str=model_path.read_text(encoding="utf-8"))
    P_bot = booster.predict(te[COLS])
    P_freq = freq_baseline(tr, te)

    maj_global_cls = int(np.bincount(y_tr, minlength=5).argmax())
    yp_maj_global = np.full(len(te), maj_global_cls, dtype=int)

    maj_st_cls = {s: int(np.bincount(y_tr[tr.street.to_numpy().astype(int) == s], minlength=5).argmax()) for s in range(4)}
    yp_maj_street = np.array([maj_st_cls[int(s)] for s in st_te], dtype=int)

    report = {
        "n_train": int(len(tr)),
        "n_holdout": int(len(te)),
        "majority_global_class": CLASSES[maj_global_cls],
        "majority_street_classes": {STREETS[k]: CLASSES[v] for k, v in maj_st_cls.items()},
        "models": eval_all(y_te, st_te, {
            "bot_lgbm": (P_bot.argmax(1), P_bot),
            "freq": (P_freq.argmax(1), P_freq),
            "majority_street": (yp_maj_street, None),
            "majority_global": (yp_maj_global, None),
        }),
    }

    out_path = ROOT / "results" / "bot_metrics_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장 완료 → {out_path}")
    for mname, md in report["models"].items():
        a = md["all"]
        print(f"  {mname:16s} | acc={a['accuracy']:.4f}  macro_f1={a['macro_f1']:.4f}  "
              f"3cls_acc={md['all_3class']['accuracy']:.4f}  3cls_f1={md['all_3class']['macro_f1']:.4f}")
        for st in STREETS:
            s = md["by_street"][st]
            print(f"    {st:8s} n={s['n']:4d} acc={s['accuracy']:.4f} macro_f1={s['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
