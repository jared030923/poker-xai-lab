"""decisions.csv → 모델별 학습 표 (features.py의 공통 특징 + 모델별 정답).
사용:
  python scripts/build_tables.py <DATASET>/processed
출력 (<DATASET>/processed/tables/):
  fold_{train,val,test}.csv    HandHQ, 베팅을 마주한 줄 → 정답 fold(1/0)
  range_{train,val,test}.csv   HandHQ, 패가 보이는 줄 → 정답 hand_class(0~168)
  pluribus.csv                 Pluribus 전체 줄 + split, 봇·범위 보정·RQ1 평가는 여기서 split으로 골라 쓴다
decisions에 n_seats 칸이 있으면(processed26, 2~6인) 모든 표에 FEATURES 바로 뒤 n_seats 칸을 붙인다.
"""
from __future__ import annotations
import csv
import math
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # python -I로 돌려도 같은 폴더 모듈을 찾게
from features import ACTIONS, FEATURES, HOLE_FEATURES, hand_class, hole_features, situation
from split_handhq import split_of


def num(x) -> str:
    return "" if isinstance(x, float) and math.isnan(x) else f"{x:.4g}" if isinstance(x, float) else str(x)


def rows(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        col = {c: i for i, c in enumerate(next(r))}
        for row in r:
            yield {c: row[i] for c, i in col.items()}


def seats_cols(path: Path) -> list:
    """decisions에 n_seats가 있으면 ["n_seats"] (표에 붙일 칸), 없으면 [] (예전 6인 표와 같은 모양)."""
    with open(path, newline="", encoding="utf-8") as f:
        return ["n_seats"] if "n_seats" in next(csv.reader(f)) else []


def n_seats(d) -> int:
    return int(d.get("n_seats") or 6)


def feats(d) -> list:
    return situation(d["street"], d["board"], d["position"], d["stack_bb"], d["pot_bb"], d["to_call_bb"], d["history"],
                     n_seats(d))


def handhq(src: Path, out: Path):
    n = Counter()
    sc = seats_cols(src / "handhq_decisions.csv")
    with ExitStack() as es:
        w = {}
        for kind, cols in [("fold", FEATURES + sc + ["fold"]),
                           ("range", ["hand_id"] + FEATURES + sc + ["action", "size_pot", "hand_class"])]:
            for s in ("train", "val", "test"):
                w[kind, s] = csv.writer(es.enter_context(open(out / f"{kind}_{s}.csv", "w", newline="", encoding="utf-8")))
                w[kind, s].writerow(cols)
        for i, d in enumerate(rows(src / "handhq_decisions.csv")):
            s = split_of(d["hand_id"])
            f = [num(x) for x in feats(d)] + [n_seats(d)] * len(sc)
            if float(d["to_call_bb"]) > 0:
                w["fold", s].writerow(f + [int(d["action"] == "fold")])
                n["fold", s] += 1
            if d["hole"]:
                w["range", s].writerow([d["hand_id"]] + f + [ACTIONS.index(d["action"]), d["size_pot"], hand_class(d["hole"])])
                n["range", s] += 1
            if i % 5_000_000 == 0:
                print(i, "rows", flush=True)
    for k, v in sorted(n.items()):
        print(*k, v)


def pluribus(src: Path, out: Path):
    split = {d["hand_id"]: d["split"] for d in rows(src / "pluribus_split.csv")}
    n = Counter()
    sc = seats_cols(src / "pluribus_decisions.csv")
    with open(out / "pluribus.csv", "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(["hand_id", "split", "is_pluribus"] + FEATURES + sc + HOLE_FEATURES + ["action", "size_pot", "hand_class"])
        for d in rows(src / "pluribus_decisions.csv"):
            w.writerow([d["hand_id"], split[d["hand_id"]], d["is_pluribus"]] + [num(x) for x in feats(d)] + [n_seats(d)] * len(sc)
                       + hole_features(d["hole"]) + [ACTIONS.index(d["action"]), d["size_pot"], hand_class(d["hole"])])
            n[split[d["hand_id"]], d["is_pluribus"]] += 1
    for k, v in sorted(n.items()):
        print("pluribus", *k, v)


if __name__ == "__main__":
    src = Path(sys.argv[1])
    out = src / "tables"
    out.mkdir(exist_ok=True)
    pluribus(src, out)
    if "--pluribus-only" not in sys.argv:
        handhq(src, out)
