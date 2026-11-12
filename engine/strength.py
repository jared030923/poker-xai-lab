"""패 강도 계산과 핸드 분류(계획서 4.1(5)).

- preflop_strength: 169 유형의 승률표를 조합 수 가중 백분위(0~1)로 변환
- board_strength_table: 보드가 주어졌을 때 1,326 조합 각각의 강도(백분위 + 드로우 보너스)
- classify: 화면 표시용 족보 분류 / 드로우 여부
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .cards import ALL_COMBOS, category, evaluate, hand_type_169, rank_of, suit_of

_DATA = Path(__file__).parent / "data" / "preflop_equity.json"
PREFLOP_EQUITY: dict[str, float] = json.loads(_DATA.read_text())


def _combo_count(label: str) -> int:
    return 6 if len(label) == 2 else (4 if label[2] == "s" else 12)


def _build_percentiles() -> dict[str, float]:
    order = sorted(PREFLOP_EQUITY, key=lambda k: PREFLOP_EQUITY[k])
    total = sum(_combo_count(k) for k in order)
    acc = 0
    pct = {}
    for k in order:
        n = _combo_count(k)
        pct[k] = (acc + n / 2) / total  # 중앙값 기준 백분위
        acc += n
    return pct


PREFLOP_PCT = _build_percentiles()
COMBO_LABELS = [hand_type_169(a, b) for a, b in ALL_COMBOS]
PREFLOP_STRENGTH = [PREFLOP_PCT[l] for l in COMBO_LABELS]


def preflop_strength(a: int, b: int) -> float:
    return PREFLOP_PCT[hand_type_169(a, b)]


# --------------------------------------------------------------------------- 드로우

def has_flush_draw(hole, board) -> bool:
    cards = list(hole) + list(board)
    for s in range(4):
        n = sum(1 for c in cards if suit_of(c) == s)
        if n == 4 and any(suit_of(c) == s for c in hole):
            return True
    return False


def has_oesd(hole, board) -> bool:
    ranks = {rank_of(c) for c in list(hole) + list(board)}
    hole_r = {rank_of(c) for c in hole}
    for lo in range(0, 9):  # 연속 4장, 양쪽이 열려 있어야 함 (lo-1, lo+4 존재 가능)
        run = set(range(lo, lo + 4))
        if run <= ranks and run & hole_r and lo - 1 >= 0 and lo + 4 <= 12:
            if (lo - 1) not in ranks and (lo + 4) not in ranks:
                return True
    return False


# --------------------------------------------------------------------------- 보드 강도표

@lru_cache(maxsize=256)
def board_strength_table(board: tuple[int, ...], draw_bonus_fd: float = 0.18,
                         draw_bonus_oesd: float = 0.12) -> list[float]:
    """보드 위에서 각 조합(1,326)의 강도. 보드와 겹치는 조합은 -1."""
    bset = set(board)
    scores = []
    for a, b in ALL_COMBOS:
        if a in bset or b in bset:
            scores.append(None)
        else:
            scores.append(evaluate((a, b) + board))
    live = sorted(s for s in scores if s is not None)
    n = len(live)
    # 점수 → 백분위 (동점은 평균 순위)
    rank_of_score: dict[int, float] = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and live[j + 1] == live[i]:
            j += 1
        rank_of_score[live[i]] = ((i + j) / 2 + 0.5) / n
        i = j + 1
    out = []
    can_draw = len(board) < 5
    for (a, b), s in zip(ALL_COMBOS, scores):
        if s is None:
            out.append(-1.0)
            continue
        v = rank_of_score[s]
        if can_draw and category(s) < 4:
            bonus = 0.0
            if has_flush_draw((a, b), board):
                bonus += draw_bonus_fd
            if has_oesd((a, b), board):
                bonus += draw_bonus_oesd
            if bonus:
                v = min(0.97, v + bonus * (1 - v) * 1.6)
        out.append(v)
    return out


def strength(hole, board) -> float:
    a, b = sorted(hole)
    if not board:
        return preflop_strength(a, b)
    from .cards import combo_index
    return board_strength_table(tuple(board))[combo_index(a, b)]


# --------------------------------------------------------------------------- 분류

MADE_CLASSES = ["하이카드", "미들페어 이하", "탑페어 이상", "투페어", "트립스",
                "스트레이트", "플러시", "풀하우스", "포카드 이상"]


def classify(hole, board) -> tuple[str, bool]:
    """(족보 분류, 드로우 여부). 프리플롭에서는 169 유형 라벨을 돌려준다."""
    if not board:
        return hand_type_169(*hole), False
    s = evaluate(list(hole) + list(board))
    cat = category(s)
    if cat == 0:
        made = "하이카드"
    elif cat == 1:
        pair_rank = (s - 371293) // 13 ** 4
        top_board = max(rank_of(c) for c in board)
        made = "탑페어 이상" if pair_rank >= top_board else "미들페어 이하"
    elif cat == 2:
        made = "투페어"
    elif cat == 3:
        made = "트립스"
    elif cat == 4:
        made = "스트레이트"
    elif cat == 5:
        made = "플러시"
    elif cat == 6:
        made = "풀하우스"
    else:
        made = "포카드 이상"
    draw = False
    if len(board) < 5 and cat < 4:
        draw = has_flush_draw(hole, board) or has_oesd(hole, board)
    return made, draw
