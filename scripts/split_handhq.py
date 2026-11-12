"""HandHQ 핸드 단위 분할: train 70 / val 15 / test 15.
사용:
  python scripts/split_handhq.py <out_dir>    # <out_dir>/handhq_hands.csv → <out_dir>/handhq_split.csv
hand_id의 해시로 정해서 섞을 필요가 없고(메모리 거의 안 씀), 누가 돌려도 같은 결과가 나온다.
"""
from __future__ import annotations
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

SEED = "2026"


def split_of(hand_id: str) -> str:
    """같은 hand_id는 항상 같은 쪽으로 간다. 모델 코드에서 바로 불러 써도 된다."""
    k = int(hashlib.md5((SEED + hand_id).encode()).hexdigest()[:8], 16) % 100
    return "train" if k < 70 else "val" if k < 85 else "test"


def main(out: str):
    out_dir = Path(out)
    n = Counter()
    with open(out_dir / "handhq_hands.csv", newline="", encoding="utf-8") as fi, \
         open(out_dir / "handhq_split.csv", "w", newline="", encoding="utf-8") as fo:
        r, w = csv.reader(fi), csv.writer(fo)
        next(r)
        w.writerow(["hand_id", "split", "showdown"])
        for row in r:
            s = split_of(row[0])
            sd = int(row[4] != "0")
            w.writerow([row[0], s, sd])
            n[s] += 1
            n[s + "_sd"] += sd
    total = sum(n[s] for s in ("train", "val", "test"))
    for s in ("train", "val", "test"):
        print(f"{s:5} {n[s]:>9} ({n[s] / total:.1%})  showdown {n[s + '_sd']:>8}")


if __name__ == "__main__":
    assert split_of("x") == split_of("x") and {split_of(str(i)) for i in range(1000)} == {"train", "val", "test"}
    main(sys.argv[1])
