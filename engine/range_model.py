"""① 상대 패 범위 추정 (1,326 조합 확률 분포).

`RangeModel` 인터페이스만 지키면 학습된 PyTorch 모델로 교체할 수 있다.
데모용 `HeuristicRangeModel` 은 균등 사전분포에서 시작해 상대의 각 행동마다
behavior.likelihood() 를 곱하는 베이즈 갱신을 한다.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from functools import lru_cache
from math import log

import numpy as np

from . import behavior
from .cards import ALL_COMBOS, RANKS, grid_pos
from .strength import COMBO_LABELS, MADE_CLASSES, PREFLOP_STRENGTH, board_strength_table, classify

N = len(ALL_COMBOS)
_PREFLOP_S = np.array(PREFLOP_STRENGTH)
STREET_BOARD = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}
_LABEL_IDX: dict[str, list[int]] = {}
for _i, _l in enumerate(COMBO_LABELS):
    _LABEL_IDX.setdefault(_l, []).append(_i)


@lru_cache(maxsize=512)
def strength_vec(board: tuple[int, ...]) -> np.ndarray:
    if not board:
        return _PREFLOP_S
    return np.array(board_strength_table(board))


@lru_cache(maxsize=128)
def class_vec(board: tuple[int, ...]) -> tuple[list[str], list[bool]]:
    made, draw = [], []
    bset = set(board)
    for a, b in ALL_COMBOS:
        if a in bset or b in bset:
            made.append(""), draw.append(False)
            continue
        m, d = classify((a, b), board)
        made.append(m), draw.append(d)
    return made, draw


def dead_mask(dead: list[int]) -> np.ndarray:
    m = np.ones(N)
    ds = set(dead)
    for i, (a, b) in enumerate(ALL_COMBOS):
        if a in ds or b in ds:
            m[i] = 0.0
    return m


class RangeEstimate:
    def __init__(self, seat: int, weights: np.ndarray, board: list[int], low_confidence: bool = False):
        tot = weights.sum()
        self.seat = seat
        self.w = weights / tot if tot > 0 else weights
        self.board = list(board)
        self.low_confidence = low_confidence

    # ---------------------------------------------------------------- 요약
    def entropy_norm(self) -> float:
        p = self.w[self.w > 0]
        n_live = int((self.w > 0).sum())
        if n_live <= 1:
            return 0.0
        return float(-(p * np.log(p)).sum() / log(n_live if n_live < 1225 else 1225))

    def grid(self) -> list[list[float]]:
        """13x13 상대 빈도(최대=1). 행/열은 A→2 순서."""
        g = [[0.0] * 13 for _ in range(13)]
        for label, idx in _LABEL_IDX.items():
            v = float(self.w[idx].mean())
            r, c = grid_pos(label)
            g[r][c] = v
        mx = max(max(row) for row in g) or 1.0
        return [[round(v / mx, 3) for v in row] for row in g]

    def type_probs(self) -> dict[str, float]:
        return {label: float(self.w[idx].sum()) for label, idx in _LABEL_IDX.items()}

    def class_dist(self) -> dict:
        if not self.board:
            from .strength import PREFLOP_EQUITY
            tp = self.type_probs()
            dens = {k: float(self.w[_LABEL_IDX[k]].mean()) for k in tp}
            order = sorted(tp, key=lambda k: (-round(dens[k] / (max(dens.values()) or 1), 2), -PREFLOP_EQUITY[k]))
            return {"top_types": [(k, round(tp[k], 4)) for k in order[:10]]}
        made, draw = class_vec(tuple(self.board))
        dist = {c: 0.0 for c in MADE_CLASSES}
        draw_p = 0.0
        for i in np.nonzero(self.w)[0]:
            dist[made[i]] += self.w[i]
            if draw[i]:
                draw_p += self.w[i]
        return {"classes": {k: round(float(v), 4) for k, v in dist.items()},
                "draw": round(float(draw_p), 4)}

    def prob_of_actual(self, hole: list[int]) -> dict:
        """사후 검증: 실제 패가 추정 범위에서 어느 정도 확률이었는지."""
        from .cards import combo_index, hand_type_169
        a, b = hole
        lab = hand_type_169(a, b)
        p_type = float(self.w[_LABEL_IDX[lab]].sum())
        out = {"type": lab, "p_type": round(p_type, 4),
               "p_combo": round(float(self.w[combo_index(a, b)]), 5)}
        if self.board:
            made, _ = class_vec(tuple(self.board))
            cls = made[combo_index(a, b)]
            out["class"] = cls
            out["p_class"] = round(float(sum(self.w[i] for i in np.nonzero(self.w)[0] if made[i] == cls)), 4)
        # 범위 내 강도 백분위: 실제 패보다 약한 조합의 확률 합
        s = strength_vec(tuple(self.board))
        si = s[combo_index(a, b)]
        out["strength_pct_in_range"] = round(float(self.w[s < si].sum()), 3)
        return out


class RangeModel(ABC):
    @abstractmethod
    def estimate(self, hand, target_seat: int, dead: list[int]) -> RangeEstimate: ...


class HeuristicRangeModel(RangeModel):
    def __init__(self, temperature: float = 0.09, low_conf_raises: int = 3, low_conf_stack_bb: float = 200):
        self.T = temperature
        self.low_conf_raises = low_conf_raises
        self.low_conf_stack_bb = low_conf_stack_bb

    def estimate(self, hand, target_seat: int, dead: list[int]) -> RangeEstimate:
        w = dead_mask(dead + hand.board)
        raises = {st: 0 for st in STREET_BOARD}
        max_raises = 0
        target = hand.p(target_seat)
        for rec in hand.history:
            if rec.kind == "post":
                continue
            st = rec.street
            if rec.seat == target_seat and rec.kind != "fold":
                board_k = tuple(hand.board[:STREET_BOARD[st]])
                s = strength_vec(board_k)
                if rec.kind in ("bet", "raise"):
                    ratio = behavior.size_ratio(rec.amount, rec.pot_before)
                else:
                    ratio = behavior.size_ratio(rec.facing, rec.pot_before)
                L = behavior.likelihood(rec.kind, s, st, ratio, target.position, raises[st], self.T,
                                        facing_bb=rec.facing / 100, amount_bb=rec.to / 100)
                w = w * np.where(s >= 0, L, 0.0)
            if rec.kind in ("bet", "raise"):
                raises[st] += 1
                max_raises = max(max_raises, raises[st])
        eff_stack = (target.stack + target.contributed) / 100
        low = max_raises >= self.low_conf_raises or eff_stack >= self.low_conf_stack_bb
        if w.sum() <= 0:
            w = dead_mask(dead + hand.board)
        return RangeEstimate(target_seat, w, hand.board, low_confidence=low)


def grid_labels() -> list[list[str]]:
    out = []
    for r in range(13):
        row = []
        for c in range(13):
            hi, lo = RANKS[12 - min(r, c)], RANKS[12 - max(r, c)]
            row.append(hi + lo if r == c else (hi + lo + ("s" if r < c else "o")))
        out.append(row)
    return out
