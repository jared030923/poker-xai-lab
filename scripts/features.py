"""공통 상황 특징: decisions.csv 한 줄 → 숫자 칸들.
범위·폴드·봇 모델이 모두 이 함수를 쓴다. 서비스에서 엔진을 돌릴 때도 같은 형식(history 문자열 등)을 만들어 이 함수에 넣는다.
칸 설명은 docs/data_format.md "학습 표" 절에 있다.
"""
from __future__ import annotations

RANKS = "23456789TJQKA"
STREETS = ["preflop", "flop", "turn", "river"]
POS = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]


def positions(n: int) -> list:
    """n인 핸드의 PHH 좌석 순서(p1, p2, ...) 포지션 이름. SB·BB 다음은 BTN에서 거꾸로 BTN, CO, HJ, UTG.
    헤즈업은 pokerkit이 p1=BB, p2=버튼(SB 겸함)으로 두므로 [BB, BTN]."""
    return ["BB", "BTN"] if n == 2 else ["SB", "BB"] + POS[2:][6 - n:]


def order(n: int, street: int) -> list:
    """행동 순서. 프리플롭은 BB 다음 사람부터, 플롭 이후는 BTN 다음 사람부터 (헤즈업 프리플롭은 BTN 먼저)."""
    p = positions(n)
    if n == 2:
        return p[::-1] if street == 0 else p
    return p[2:] + p[:2] if street == 0 else p
ACTIONS = ["fold", "check", "call", "bet", "raise"]

FEATURES = ["street", "pos", "n_active", "n_behind",
            "pot", "to_call", "pot_odds", "stack", "spr",
            "n_raise_street", "n_call_street", "n_raise_total", "was_aggressor", "invested",
            "n_board", "max_suit", "paired", "high_rank", "connected", "n_broadway"]


def situation(street: str, board: str, position: str, stack: str, pot: str, to_call: str, history: str,
              n_seats: int = 6) -> list:
    """그 순간 테이블에 앉은 사람이 볼 수 있는 정보만 쓴다 (다른 사람 패 X). n_seats = 이 핸드를 시작한 인원.
    n_seats 자체는 돌려주지 않는다(20칸 유지, 6인 모델과 호환). 2~6인 모델은 표의 n_seats 칸을 따로 붙인다."""
    s = STREETS.index(street)
    me = position
    parts = [p.split() for p in history.split("/")] if history else [[]]
    toks = [t.split(":") for p in parts for t in p]
    folded = {p for p, a in toks if a[0] == "f"}
    seq = order(n_seats, min(s, 1))
    behind = seq[seq.index(me) + 1:]
    cur = [t.split(":") for t in parts[-1]]
    prev = [t.split(":") for t in parts[-2]] if len(parts) > 1 else []
    prev_aggr = [p for p, a in prev if a[0] in "br"]

    pot_f, call_f = float(pot), float(to_call)
    stack_f = float(stack) if stack else float("nan")  # iPoker는 스택 미기록

    cards = [board[i:i + 2] for i in range(0, len(board), 2)]
    ranks = sorted({RANKS.index(c[0]) for c in cards})
    suits = [c[1] for c in cards]
    wheel = set(ranks) | ({-1} if 12 in ranks else set())  # A는 5-high 스트레이트에서 1로도 쓴다
    connected = max((sum(r in wheel for r in range(lo, lo + 5)) for lo in range(-1, 9)), default=0) if cards else 0

    return [s, POS.index(me), n_seats - len(folded), sum(p not in folded for p in behind),
            pot_f, call_f, call_f / (pot_f + call_f), stack_f, stack_f / pot_f,
            sum(a[0] in "br" for _, a in cur), sum(a[0] == "c" for _, a in cur),
            sum(a[0] in "br" for _, a in toks), int(bool(prev_aggr) and prev_aggr[-1] == me),
            int(any(p == me and a[0] in "cbr" for p, a in toks)),
            len(cards), max((suits.count(x) for x in set(suits)), default=0), int(len(ranks) < len(cards)),
            max(ranks, default=-1), connected, sum(r >= 8 for r in ranks)]


def hand_class(hole: str) -> int:
    """패 4글자(예: Ah4h) → 169종류 번호 = 13x13 표의 행*13+열. A가 0행, 수딧은 오른쪽 위 (engine/range_model.grid_labels와 같은 배치)."""
    a, b = 12 - RANKS.index(hole[0]), 12 - RANKS.index(hole[2])
    hi, lo = min(a, b), max(a, b)
    return hi * 13 + lo if hole[1] == hole[3] or a == b else lo * 13 + hi


def hole_features(hole: str) -> list:
    """봇 입력용 자기 패 특징: 높은 카드, 낮은 카드, 수딧, 페어, 두 카드 간격."""
    a, b = RANKS.index(hole[0]), RANKS.index(hole[2])
    return [max(a, b), min(a, b), int(hole[1] == hole[3]), int(a == b), abs(a - b)]
    # shortcut: 보드와 합친 족보(메이드 핸드·드로우)는 아직 없음, 봇 성능이 낮으면 engine/strength.classify로 추가


HOLE_FEATURES = ["hole_hi", "hole_lo", "suited", "pair", "gap"]


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
    from engine.range_model import grid_labels
    g = [l for row in grid_labels() for l in row]
    for h, lab in [("AhAs", "AA"), ("AhKh", "AKs"), ("KdAc", "AKo"), ("2c3d", "32o"), ("7h2h", "72s")]:
        assert g[hand_class(h)] == lab, (h, g[hand_class(h)])
    # 100/0.phh 리버 SB 행동 직전 상황 (data_format.md 예시)
    f = dict(zip(FEATURES, situation("river", "7d5h9d7cQh", "SB", "97.9", "5.2", "2.3",
                                     "UTG:f HJ:r2.1 CO:f BTN:f SB:c BB:f / SB:x HJ:x / SB:x HJ:x / SB:x HJ:b2.3")))
    assert (f["n_active"], f["n_behind"], f["n_raise_street"], f["n_raise_total"]) == (2, 1, 1, 2), f
    assert (f["was_aggressor"], f["invested"], f["paired"], f["max_suit"], f["high_rank"]) == (0, 1, 1, 2, 10), f
    assert f["connected"] == 3 and abs(f["pot_odds"] - 2.3 / 7.5) < 1e-9, f  # 5·7·9 (+Q 밖)
    # 5인: UTG 없음. 플롭에서 BB 뒤는 HJ CO BTN (6인 순서로 세면 UTG까지 4명)
    f = dict(zip(FEATURES, situation("flop", "7d5h9d", "BB", "50", "6", "0", "HJ:r2 CO:f BTN:c SB:f BB:c /", 5)))
    assert (f["n_active"], f["n_behind"]) == (3, 2), f
    f = dict(zip(FEATURES, situation("preflop", "", "BTN", "99", "1.5", "0.5", "", 2)))  # 헤즈업 BTN 먼저
    assert (f["n_active"], f["n_behind"], f["pos"]) == (2, 1, 5), f
    assert [positions(n) for n in (2, 3, 4, 5)] == [["BB", "BTN"], ["SB", "BB", "BTN"], ["SB", "BB", "CO", "BTN"],
                                                   ["SB", "BB", "HJ", "CO", "BTN"]] and positions(6) == POS
    print("ok")
