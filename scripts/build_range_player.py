"""범위 표 줄(패가 보이는 줄)마다 행동한 사람의 성향 6칸 → processed/tables/range2_{train,val,test,pluribus}.csv

성향은 폴드 모델과 같은 방식(build_fold_player.walk)으로, 그 핸드보다 앞 핸드의 '행동'만으로 센다 (공개된 패는 쓰지 않는다).
HandHQ 파일은 range_{split}.csv와 줄 순서가 같다. range_eval npz 줄은 (hand_id, actor, street, pot)으로 찾는다.
Pluribus는 플레이어 이름 그대로 1만 핸드를 순서대로 센다.
같이 쓰는 HIST 14칸 = 행동한 사람이 '이번 핸드에서 지금까지' 한 행동 (history 문자열에서 셈, hist_feats 참고).

사용: python scripts/build_range_player.py <DATASET>/processed   (HandHQ 전체를 한 번 훑음)
"""
from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_fold_player import site_prefix, walk
from build_tables import num, rows
from features import STREETS
from split_handhq import split_of

PROFILE = ["p_hands", "p_vpip", "p_pfr", "p_f2b_pre", "p_f2b_post", "p_agg"]
HIST = [f"h_{s}_{a}" for s in ("pre", "flop", "turn", "river") for a in ("check", "call", "aggr")] + ["h_pre_raise_lv", "h_pre_call_lv"]
COLS = ["hand_id", "street", "actor", "pot"] + PROFILE + HIST


def hist_feats(history: str, me: str) -> list:
    """행동한 사람(me = 포지션)이 이번 핸드에서 지금 행동 전까지 한 행동.
    스트리트마다 체크·콜·벳/레이즈 횟수 (지금 스트리트는 이번 행동 앞부분만) 12칸
    + 프리플롭 마지막 레이즈가 몇 번째 레이즈인지 (1 오픈, 2 쓰리벳, ...; 없으면 0)
    + 프리플롭 마지막 콜 때 앞에 레이즈가 몇 번 있었는지 (0 림프, 1 오픈 콜, 2 쓰리벳 콜; 콜 없으면 -1)."""
    out = [0] * 12 + [0, -1]
    for k, part in enumerate(history.split("/") if history else []):
        n_r = 0
        for t in part.split():
            p, a = t.split(":")
            if k == 0 and a[0] in "br":
                n_r += 1
            if p != me:
                continue
            j = "xcbr".index(a[0]) if a[0] != "f" else None
            if j is not None:
                out[k * 3 + min(j, 2)] += 1
            if k == 0 and a[0] in "br":
                out[12] = n_r
            if k == 0 and a[0] == "c":
                out[13] = n_r
    return out


assert hist_feats("UTG:f HJ:r2.1 CO:f BTN:f SB:c BB:f / SB:x HJ:x / SB:x HJ:x / SB:b2.3", "HJ") == [0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, -1]
assert hist_feats("UTG:f HJ:r2.1 CO:f BTN:f SB:c BB:f / SB:x HJ:x / SB:x HJ:x / SB:b2.3", "SB") == [0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1]
assert hist_feats("UTG:c HJ:r3 BTN:r9 UTG:c", "UTG") == [0, 2, 0] + [0] * 9 + [0, 2]
assert hist_feats("", "UTG") == [0] * 12 + [0, -1]


def write(decisions, seats, prefix, split, out: Path, names):
    n = Counter()
    with ExitStack() as es:
        w = {}
        for s in names:
            w[s] = csv.writer(es.enter_context(open(out / f"range2_{s}.csv", "w", newline="", encoding="utf-8")))
            w[s].writerow(COLS)
        for i, (d, players, prof) in enumerate(walk(decisions, seats, prefix, defaultdict(lambda: [0] * 9))):
            if d["hole"]:  # build_tables.handhq 의 range 줄과 같은 조건 → 같은 순서
                s = split(d["hand_id"])
                w[s].writerow([d["hand_id"], STREETS.index(d["street"]), d["actor"], d["pot_bb"]]
                              + [num(x) for x in prof(players[int(d["actor"]) - 1])]
                              + hist_feats(d["history"], d["position"]))
                n[s] += 1
            if i % 5_000_000 == 0:
                print(i, "rows", dict(n), flush=True)
    print(dict(n), flush=True)


if __name__ == "__main__":
    src = Path(sys.argv[1])
    out = src / "tables"
    seats = {d["hand_id"]: d["players"].split() for d in rows(src / "pluribus_hands.csv")}
    write(rows(src / "pluribus_decisions.csv"), seats, lambda h: "", lambda h: "pluribus", out, ["pluribus"])
    print("loading players", flush=True)
    seats = {d["hand_id"]: d["players"].split() for d in rows(src / "handhq_hands.csv")}
    write(rows(src / "handhq_decisions.csv"), seats, site_prefix, split_of, out, ["train", "val", "test"])
