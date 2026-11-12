"""AI 상대(봇) 정책. 계획서 4.1(4): 기본 / 타이트 / 루즈 / 공격적.

데모의 `HeuristicBot` 은 자기 패 강도 + 공개 정보로 행동한다(상대 패를 보지 않음).
Pluribus 프로 선수 행동으로 학습한 봇은 `engine/learned_models.LearnedBot` (설정 bots.policy = learned).
엔진(EV 엔진/범위 모델)은 이 모듈의 style 정보를 절대 참조하지 않는다.
"""
from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass

from .behavior import OPEN_THRESHOLD
from .game import Hand
from .strength import strength

STYLE_KO = {"base": "기본", "tight": "타이트", "loose": "루즈", "aggressive": "공격적"}


@dataclass
class StyleParams:
    open_shift: float = 0.0     # 오픈 기준 이동(+면 타이트)
    call_shift: float = 0.0     # 콜 기준 이동(-면 루즈)
    raise_shift: float = 0.0    # 레이즈 기준 이동(-면 공격적)
    bluff: float = 0.07         # 블러프 빈도
    size_mult: float = 1.0      # 베팅 크기 배율
    noise: float = 0.05         # 판단 잡음(혼합 전략)


def style_params(style: str, k: float) -> StyleParams:
    p = StyleParams()
    if style == "tight":
        p.open_shift, p.call_shift, p.bluff = 0.12 * k, 0.10 * k, 0.07 * (1 - 0.6 * k)
    elif style == "loose":
        p.open_shift, p.call_shift = -0.20 * k, -0.18 * k
    elif style == "aggressive":
        p.raise_shift, p.bluff, p.size_mult, p.open_shift = -0.12 * k, 0.07 + 0.18 * k, 1 + 0.4 * k, -0.06 * k
    return p


class BotPolicy(ABC):
    @abstractmethod
    def act(self, hand: Hand, seat: int, rng: random.Random) -> tuple[str, int | None]: ...


class HeuristicBot(BotPolicy):
    def __init__(self, style: str = "base", strength_k: float = 0.6):
        self.style = style
        self.p = style_params(style, strength_k)

    def act(self, hand: Hand, seat: int, rng: random.Random):
        me = hand.p(seat)
        lg = hand.legal(seat)
        p = self.p
        s = strength(me.hole, hand.board) + rng.gauss(0, p.noise)
        pot = hand.pot
        to_call = lg["to_call"]
        street = hand.street
        nr = hand.raises_this_street

        def raise_to(frac: float) -> int:
            if lg["is_bet"]:
                t = hand.current_bet + frac * pot * p.size_mult
            else:
                t = hand.current_bet + frac * (pot + to_call) * p.size_mult
            if street == "preflop":
                # 프리플롭 오픈 2.5BB, 3벳 3배, 4벳 이상 2.5배
                t = 250 if hand.current_bet <= 100 else hand.current_bet * (3 if nr <= 1 else 2.5)
                t *= p.size_mult if self.style == "aggressive" else 1
            return int(max(lg["min_to"], min(lg["max_to"], round(t / 10) * 10)))

        if street == "preflop":
            open_th = OPEN_THRESHOLD.get(me.position, 0.72) + p.open_shift
            if nr <= 0 or hand.current_bet <= 100:  # 아무도 레이즈하지 않음
                if s >= open_th and lg["can_raise"]:
                    return "raise", raise_to(0)
                if rng.random() < p.bluff * 0.6 and lg["can_raise"] and s > 0.3:
                    return "raise", raise_to(0)
                if to_call == 0:
                    return "check", None
                if me.position == "SB" and s >= open_th - 0.12 + p.call_shift:
                    return "call", None
                return "fold", None
            # 레이즈를 받음
            three_th = (0.90 if nr <= 1 else 0.955 if nr == 2 else 0.985) + p.raise_shift * (1 if nr <= 1 else 0.3)
            call_th = open_th + 0.04 + 0.03 * nr
            if nr >= 2:  # 3벳 이상에 콜하는 범위는 좁다
                call_th = max(call_th, 0.86 + 0.05 * (nr - 2))
            call_th += p.call_shift * (1 if nr <= 1 else 0.4)
            to_call_bb = to_call / 100
            if to_call_bb > 6:  # 큰 금액(쇼브 등)에 콜할수록 더 강한 패가 필요
                call_th = min(0.955, call_th + 0.05 * math.log2(to_call_bb / 6))
                three_th = max(three_th, min(0.985, call_th + 0.02))
            if me.position == "BB":
                call_th -= 0.08
            if s >= three_th and lg["can_raise"]:
                return "raise", raise_to(0)
            if s >= call_th:
                return "call", None
            if rng.random() < p.bluff * 0.4 and lg["can_raise"] and nr == 1:
                return "raise", raise_to(0)
            return "fold", None

        # 플롭 이후
        ratio = to_call / max(pot, 1)
        if to_call == 0:
            bet_th = (0.66 if street == "flop" else 0.72) + p.raise_shift
            if s >= bet_th and lg["can_raise"]:
                return "bet", raise_to(rng.choice([0.5, 0.66, 0.75]))
            if rng.random() < p.bluff and lg["can_raise"]:
                return "bet", raise_to(rng.choice([0.33, 0.5]))
            return "check", None
        street_add = {"flop": 0.0, "turn": 0.05, "river": 0.08}[street]
        cont_th = 0.42 + 0.17 * min(ratio, 2.5) + street_add + p.call_shift + 0.08 * max(nr - 1, 0)
        raise_th = max(cont_th + 0.25, 0.86) + p.raise_shift + 0.05 * nr
        if s >= raise_th and lg["can_raise"]:
            return "raise", raise_to(0.75)
        if s >= cont_th:
            return "call", None
        if rng.random() < p.bluff * 0.5 and lg["can_raise"] and nr <= 1:
            return "raise", raise_to(0.75)
        return "fold", None


class PotOddsHero(BotPolicy):
    """비교 기준: 승률 vs 팟 오즈 (배치 시뮬레이션용)."""

    def __init__(self, analyze_fn):
        self.analyze_fn = analyze_fn

    def act(self, hand, seat, rng):
        res = self.analyze_fn(hand, seat)
        return key_to_action(res["opinion_action"], res)


def key_to_action(key: str, res: dict) -> tuple[str, int | None]:
    for a in res["actions"]:
        if a["key"] == key:
            kind = a["kind"]
            to = int(round(a["to_bb"] * 100)) if a["to_bb"] is not None else None
            if kind in ("bet", "raise"):
                return "raise", to
            if kind == "allin":
                return "allin", to
            return kind, None
    return "check", None
