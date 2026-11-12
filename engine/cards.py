"""카드 표현과 7장 핸드 판정기.

카드는 0~51 정수로 표현한다.  rank = c >> 2 (0='2' ... 12='A'), suit = c & 3.
PokerKit으로 교체할 때는 `evaluate()` 와 `card_str()` 만 같은 시그니처로 바꾸면 된다.
"""
from __future__ import annotations

from itertools import combinations

RANKS = "23456789TJQKA"
SUITS = "shdc"  # spade, heart, diamond, club
SUIT_SYMBOL = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}

CATEGORY_NAMES = [
    "하이카드", "원페어", "투페어", "트립스", "스트레이트",
    "플러시", "풀하우스", "포카드", "스트레이트 플러시",
]


def rank_of(c: int) -> int:
    return c >> 2


def suit_of(c: int) -> int:
    return c & 3


def card_str(c: int) -> str:
    return RANKS[c >> 2] + SUITS[c & 3]


def parse_card(s: str) -> int:
    return RANKS.index(s[0].upper()) * 4 + SUITS.index(s[1].lower())


FULL_DECK = list(range(52))
ALL_COMBOS: list[tuple[int, int]] = [(a, b) for a, b in combinations(range(52), 2)]  # 1,326개
COMBO_INDEX = {c: i for i, c in enumerate(ALL_COMBOS)}


def combo_index(a: int, b: int) -> int:
    return COMBO_INDEX[(a, b) if a < b else (b, a)]


# --------------------------------------------------------------------------- 판정기

_B = 13


def _straight_high(mask: int) -> int:
    """rank 비트마스크에서 스트레이트 최고 랭크를 반환(-1이면 없음). A-5 휠 포함."""
    for high in range(12, 3, -1):
        need = 0b11111 << (high - 4)
        if mask & need == need:
            return high
    # 휠: A,2,3,4,5 => ranks 12,0,1,2,3
    wheel = (1 << 12) | 0b1111
    if mask & wheel == wheel:
        return 3
    return -1


def evaluate(cards) -> int:
    """5~7장 카드의 강도 점수(클수록 강함). 범주는 score // 13**5."""
    rc = [0] * 13
    sc = [0, 0, 0, 0]
    smask = [0, 0, 0, 0]
    for c in cards:
        r = c >> 2
        s = c & 3
        rc[r] += 1
        sc[s] += 1
        smask[s] |= 1 << r

    for s in range(4):
        if sc[s] >= 5:
            m = smask[s]
            sh = _straight_high(m)
            if sh >= 0:
                return 8 * 371293 + sh
            top = [r for r in range(12, -1, -1) if m >> r & 1][:5]
            return 5 * 371293 + _kick(top)

    quads = trips = -1
    trips2 = -1
    pairs = []
    singles = []
    mask = 0
    for r in range(12, -1, -1):
        n = rc[r]
        if n:
            mask |= 1 << r
        if n == 4:
            quads = r
        elif n == 3:
            if trips < 0:
                trips = r
            elif trips2 < 0:
                trips2 = r
        elif n == 2:
            pairs.append(r)
        elif n == 1:
            singles.append(r)

    if quads >= 0:
        kick = max([r for r in range(13) if rc[r] and r != quads])
        return 7 * 371293 + quads * 13 + kick
    if trips >= 0 and (pairs or trips2 >= 0):
        p = max(pairs[0] if pairs else -1, trips2)
        return 6 * 371293 + trips * 13 + p
    sh = _straight_high(mask)
    if sh >= 0:
        return 4 * 371293 + sh
    if trips >= 0:
        k = [r for r in singles if r != trips][:2]
        return 3 * 371293 + _kick([trips] + k)
    if len(pairs) >= 2:
        rest = sorted(singles + pairs[2:], reverse=True)[:1]
        return 2 * 371293 + _kick(pairs[:2] + rest)
    if len(pairs) == 1:
        return 1 * 371293 + _kick(pairs + singles[:3])
    return _kick(singles[:5])


def _kick(rs) -> int:
    v = 0
    for r in rs:
        v = v * _B + r
    # 길이를 5자리로 맞춘다 (범주 간 비교 보장을 위해 371293 = 13**5 미만 유지)
    for _ in range(5 - len(rs)):
        v *= _B
    return v


def category(score: int) -> int:
    return score // 371293


def hand_type_169(a: int, b: int) -> str:
    """두 장을 169 유형 라벨(AKs, QQ, T9o)로 변환."""
    ra, rb = a >> 2, b >> 2
    if ra < rb:
        ra, rb = rb, ra
        a, b = b, a
    if ra == rb:
        return RANKS[ra] * 2
    return RANKS[ra] + RANKS[rb] + ("s" if (a & 3) == (b & 3) else "o")


def grid_pos(label: str) -> tuple[int, int]:
    """13x13 차트 좌표 (row, col). 위쪽 삼각형=suited, 아래=offsuit, 대각=pair."""
    hi = 12 - RANKS.index(label[0])
    lo = 12 - RANKS.index(label[1])
    if len(label) == 2:
        return hi, hi
    if label[2] == "s":
        return hi, lo
    return lo, hi
