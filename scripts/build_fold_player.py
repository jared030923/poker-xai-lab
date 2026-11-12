"""폴드 표 + 상대 성향·사이트·판돈 특징 → processed/tables/fold2_{train,val,test}.csv
사용:
  python scripts/build_fold_player.py <DATASET>/processed
성향은 그 핸드보다 앞에 기록된 핸드만으로 센다. 한 핸드의 행동은 그 핸드가 끝난 뒤에 통계에 더하므로
어떤 줄도 자기 자신의 정답(폴드 여부)을 보지 않는다.
shortcut: "앞"은 CSV 순서(폴더·파일 순)다. 같은 사이트의 다른 판돈 폴더끼리는 실제 시간 순서가 아닐 수 있다. 정확한 시각이 필요하면 원본 PHH의 시각 칸을 쓴다.
"""
from __future__ import annotations
import csv
import hashlib
import math
import re
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # python -I로 돌려도 같은 폴더 모듈을 찾게
from build_tables import feats, n_seats, num, rows, seats_cols
from features import FEATURES, positions
from split_handhq import split_of

SITES = ["PS", "IPN", "PTY", "ABS", "FTP", "ONG"]
M = 10  # 판 수가 적을 때 전체 평균 쪽으로 당기는 세기 (가상의 평균 판 10판을 더한 것처럼)
# 통계 칸: 판 수, VPIP, PFR, 프리플롭 벳 마주침·폴드, 플롭 이후 벳 마주침·폴드, 플롭 이후 행동·공격
H, VPIP, PFR, FB_PRE, FF_PRE, FB_POST, FF_POST, ACT_POST, AGG_POST = range(9)
PLAYER = ["site", "stakes", "p_hands", "p_vpip", "p_pfr", "p_f2b_pre", "p_f2b_post", "p_agg",
          "b_hands", "b_pfr", "b_agg", "new_player"]


def rate(st, g, k, n) -> float:
    """(셈 + 전체 비율×M) / (판 수 + M). 처음 보는 사람은 전체 평균이 된다."""
    prior = g[k] / g[n] if g[n] else 0.5
    return (st[k] + prior * M) / (st[n] + M)


def profile(st, g) -> list:
    return [math.log1p(st[H]), rate(st, g, VPIP, H), rate(st, g, PFR, H),
            rate(st, g, FF_PRE, FB_PRE), rate(st, g, FF_POST, FB_POST), rate(st, g, AGG_POST, ACT_POST)]


def new_player(key: str) -> int:
    """플레이어의 10%를 '처음 보는 사람' 평가용으로 뗀다. 이 사람들의 줄은 train에서 빼고 학습한다."""
    return int(int(hashlib.md5(("2026" + key).encode()).hexdigest(), 16) % 10 == 0)


def stakes_of(hand_id: str) -> tuple[int, int]:
    top = hand_id.split("/")[0]
    return SITES.index(top.split("-")[0]), int(re.search(r"_(\d+)NLH", top).group(1))


def walk(decisions, seats: dict, prefix, stats: dict):
    """decisions 줄을 순서대로 돌며 (줄, 그 핸드 좌석 순서 플레이어, prof) 를 낸다.
    prof(플레이어) = 그 핸드보다 앞 핸드만으로 센 성향 6칸. 한 핸드의 행동은 핸드가 끝난 뒤 통계에 더한다.
    prefix(hand_id) = 통계 키 앞부분 (HandHQ는 사이트별로 따로 센다)."""
    g = [0] * 9  # 전체 합 (평균 계산용)
    cur, pending = None, []

    def close_hand():
        if cur is None:
            return
        touched = {}
        for k in seats[cur]:
            touched[k] = [0] * 9
            touched[k][H] = 1
        for k, street, action, faced in pending:
            t = touched[k]
            aggr = action in ("bet", "raise")
            if street == "preflop":
                t[VPIP] |= action in ("call", "bet", "raise")
                t[PFR] |= aggr
                t[FB_PRE] += faced
                t[FF_PRE] += faced and action == "fold"
            else:
                t[FB_POST] += faced
                t[FF_POST] += faced and action == "fold"
                t[ACT_POST] += 1
                t[AGG_POST] += aggr
        pre = prefix(cur)
        for k, t in touched.items():
            st = stats[pre + k]
            for i in range(9):
                st[i] += t[i]
                g[i] += t[i]

    for d in decisions:
        if d["hand_id"] != cur:
            close_hand()
            cur, pending = d["hand_id"], []
            pre = prefix(cur)
        players = seats[cur]
        me = players[int(d["actor"]) - 1]
        pending.append((me, d["street"], d["action"], float(d["to_call_bb"]) > 0))
        yield d, players, (lambda k, _pre=pre: profile(stats[_pre + k], g))
    close_hand()


def site_prefix(hand_id: str) -> str:
    return hand_id.split("-")[0] + ":"


def main():
    src = Path(sys.argv[1])
    out = src / "tables"
    print("loading players", flush=True)
    seats = {d["hand_id"]: d["players"].split() for d in rows(src / "handhq_hands.csv")}
    stats = defaultdict(lambda: [0] * 9)
    n = Counter()
    sc = seats_cols(src / "handhq_decisions.csv")  # 2~6인 데이터면 ["n_seats"]
    with ExitStack() as es:
        w = {}
        for s in ("train", "val", "test"):
            w[s] = csv.writer(es.enter_context(open(out / f"fold2_{s}.csv", "w", newline="", encoding="utf-8")))
            w[s].writerow(FEATURES + sc + PLAYER + ["fold"])
        for i, (d, players, prof) in enumerate(walk(rows(src / "handhq_decisions.csv"), seats, site_prefix, stats)):
            if float(d["to_call_bb"]) > 0:
                cur = d["hand_id"]
                site_i, stakes = stakes_of(cur)
                me = players[int(d["actor"]) - 1]
                last = d["history"].split("/")[-1].split()
                aggr = [t.split(":")[0] for t in last if t.split(":")[1][0] in "br"]
                b = prof(players[positions(n_seats(d)).index(aggr[-1])]) if aggr else [math.nan] * 6
                s = split_of(cur)
                w[s].writerow([num(x) for x in feats(d)] + [n_seats(d)] * len(sc) + [site_i, stakes]
                              + [num(x) for x in prof(me)]
                              + [num(b[0]), num(b[2]), num(b[5]), new_player(site_prefix(cur) + me), int(d["action"] == "fold")])
                n[s] += 1
            if i % 5_000_000 == 0:
                print(i, "rows", dict(n), flush=True)
    print("players", len(stats), dict(n))


if __name__ == "__main__":
    _g = [0] * 9
    _g[H], _g[VPIP] = 100, 25
    _st = [0] * 9
    assert rate(_st, _g, VPIP, H) == 0.25  # 처음 보는 사람 = 전체 평균
    _st[H], _st[VPIP] = 10, 10
    assert abs(rate(_st, _g, VPIP, H) - (10 + 2.5) / 20) < 1e-12  # 10판 다 들어와도 100%가 아니라 평균 쪽으로 당겨짐
    assert stakes_of("ABS-2009-07-01_2009-07-23_1000NLH_OBFU/10/x#0") == (3, 1000)
    main()
