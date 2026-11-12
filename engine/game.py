"""6인 노리밋 텍사스 홀덤 규칙 처리 (팟·사이드팟·쇼다운 포함).

칩 단위: 1BB = 100칩 (소수 BB를 정수로 다루기 위함). 화면과 로그는 BB로 변환해 표시한다.
연구 단계에서는 PokerKit으로 교체할 수 있도록 `Hand` 의 공개 메서드만 세션이 사용한다.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

from .cards import CATEGORY_NAMES, card_str, category, evaluate

BB = 100
STREETS = ["preflop", "flop", "turn", "river"]
STREET_KO = {"preflop": "프리플롭", "flop": "플롭", "turn": "턴", "river": "리버", "showdown": "쇼다운"}


def to_bb(chips: float) -> float:
    return round(chips / BB, 2)


@dataclass
class Player:
    seat: int
    name: str
    is_human: bool
    stack: int
    hole: list[int] = field(default_factory=list)
    folded: bool = False
    allin: bool = False
    sitting_out: bool = False
    bet: int = 0               # 이번 스트리트 투입액
    contributed: int = 0       # 이번 핸드 총 투입액
    acted: bool = False
    position: str = ""

    @property
    def in_hand(self) -> bool:
        return not self.folded and not self.sitting_out

    @property
    def can_act(self) -> bool:
        return self.in_hand and not self.allin


@dataclass
class ActionRecord:
    seat: int
    street: str
    kind: str          # fold / check / call / bet / raise / post
    amount: int        # 이번 행동으로 새로 넣은 칩
    to: int            # 행동 후 이번 스트리트 총 베팅액
    pot_before: int
    facing: int        # 행동 전 콜해야 했던 금액
    allin: bool = False

    def as_dict(self):
        return {
            "seat": self.seat, "street": self.street, "kind": self.kind,
            "amount_bb": to_bb(self.amount), "to_bb": to_bb(self.to),
            "pot_before_bb": to_bb(self.pot_before), "facing_bb": to_bb(self.facing),
            "allin": self.allin,
        }


POSITIONS_6 = ["BTN", "SB", "BB", "UTG", "HJ", "CO"]


class Hand:
    def __init__(self, players: list[Player], button: int, sb_chips: int, rng: random.Random,
                 hand_no: int = 0):
        self.players = players
        self.n = len(players)
        self.button = button
        self.sb = sb_chips
        self.bb = BB
        self.rng = rng
        self.hand_no = hand_no
        self.board: list[int] = []
        self.street = "preflop"
        self.history: list[ActionRecord] = []
        self.current_bet = 0
        self.min_raise = BB
        self.raises_this_street = 0
        self.to_act: Optional[int] = None
        self.finished = False
        self.result: Optional[dict] = None
        self.deck: list[int] = []

    # ------------------------------------------------------------------ helpers
    def active_seats_from(self, start: int) -> list[int]:
        order = [(start + i) % self.n for i in range(self.n)]
        return [s for s in order if not self.players[s].sitting_out]

    @property
    def pot(self) -> int:
        return sum(p.contributed for p in self.players)

    def p(self, seat: int) -> Player:
        return self.players[seat]

    def in_hand_seats(self) -> list[int]:
        return [p.seat for p in self.players if p.in_hand]

    # ------------------------------------------------------------------ start
    def start(self):
        for p in self.players:
            p.hole, p.folded, p.allin, p.bet, p.contributed, p.acted = [], False, False, 0, 0, False
            p.sitting_out = p.stack <= 0
        seats = self.active_seats_from(self.button)
        if len(seats) < 2:
            raise RuntimeError("플레이 가능한 인원이 2명 미만입니다")
        # 포지션 라벨
        if len(seats) == 2:
            labels = ["BTN/SB", "BB"]
        else:
            labels = POSITIONS_6[:3] + POSITIONS_6[3:][-(len(seats) - 3):] if len(seats) > 3 else POSITIONS_6[:3]
            labels = labels[:len(seats)]
        for s, lab in zip(seats, labels):
            self.players[s].position = lab
        for p in self.players:
            if p.sitting_out:
                p.position = "-"

        self.deck = list(range(52))
        self.rng.shuffle(self.deck)
        for _ in range(2):
            for s in seats:
                self.players[s].hole.append(self.deck.pop())
        for s in seats:
            self.players[s].hole.sort(reverse=True)

        if len(seats) == 2:
            sb_seat, bb_seat = seats[0], seats[1]
        else:
            sb_seat, bb_seat = seats[1], seats[2]
        self._post(sb_seat, self.sb)
        self._post(bb_seat, self.bb)
        self.current_bet = self.bb
        self.min_raise = self.bb
        self.sb_seat, self.bb_seat = sb_seat, bb_seat
        first = (bb_seat + 1) % self.n
        self.to_act = self._next_actor(first, inclusive=True)
        if self.to_act is None:
            self._end_street()

    def _post(self, seat: int, amount: int):
        p = self.players[seat]
        amt = min(amount, p.stack)
        pot_before = self.pot
        p.stack -= amt
        p.bet += amt
        p.contributed += amt
        if p.stack == 0:
            p.allin = True
        self.history.append(ActionRecord(seat, "preflop", "post", amt, p.bet, pot_before, 0, p.allin))

    # ------------------------------------------------------------------ queries
    def legal(self, seat: int) -> dict:
        p = self.players[seat]
        to_call = max(0, self.current_bet - p.bet)
        call_amt = min(to_call, p.stack)
        max_to = p.bet + p.stack
        min_to = self.current_bet + self.min_raise if self.current_bet > 0 else self.bb
        # 다른 사람이 모두 올인/폴드면 레이즈 불가
        others_can_act = any(q.can_act for q in self.players if q.seat != seat)
        can_raise = p.stack > to_call and others_can_act
        return {
            "can_fold": to_call > 0,
            "can_check": to_call == 0,
            "to_call": call_amt,
            "can_raise": can_raise,
            "min_to": min(min_to, max_to),
            "max_to": max_to,
            "is_bet": self.current_bet == 0,
        }

    def _next_actor(self, start: int, inclusive: bool = False) -> Optional[int]:
        for i in range(0 if inclusive else 1, self.n + (1 if inclusive else 1)):
            s = (start + i) % self.n
            q = self.players[s]
            if q.can_act and (not q.acted or q.bet < self.current_bet):
                return s
        return None

    # ------------------------------------------------------------------ actions
    def act(self, seat: int, kind: str, raise_to: Optional[int] = None) -> ActionRecord:
        if self.finished or seat != self.to_act:
            raise ValueError("지금은 이 좌석의 차례가 아닙니다")
        p = self.players[seat]
        lg = self.legal(seat)
        pot_before = self.pot
        facing = lg["to_call"]
        if kind == "check" and not lg["can_check"]:
            kind = "call"
        if kind == "call" and lg["can_check"]:
            kind = "check"

        if kind == "fold":
            p.folded = True
            rec = ActionRecord(seat, self.street, "fold", 0, p.bet, pot_before, facing)
        elif kind == "check":
            rec = ActionRecord(seat, self.street, "check", 0, p.bet, pot_before, 0)
        elif kind == "call":
            amt = lg["to_call"]
            p.stack -= amt
            p.bet += amt
            p.contributed += amt
            if p.stack == 0:
                p.allin = True
            rec = ActionRecord(seat, self.street, "call", amt, p.bet, pot_before, facing, p.allin)
        elif kind in ("bet", "raise", "allin"):
            if not lg["can_raise"]:
                return self.act(seat, "call" if facing else "check")
            target = lg["max_to"] if kind == "allin" or raise_to is None and kind == "allin" else raise_to
            if target is None:
                target = lg["min_to"]
            target = int(max(lg["min_to"], min(target, lg["max_to"])))
            amt = target - p.bet
            raise_size = target - self.current_bet
            if raise_size >= self.min_raise:
                self.min_raise = raise_size
            was_bet = self.current_bet == 0
            if target > self.current_bet:
                self.current_bet = target
                self.raises_this_street += 1
                for q in self.players:
                    if q.seat != seat:
                        q.acted = False
            p.stack -= amt
            p.bet += amt
            p.contributed += amt
            if p.stack == 0:
                p.allin = True
            rec = ActionRecord(seat, self.street, "bet" if was_bet else "raise", amt, p.bet,
                               pot_before, facing, p.allin)
        else:
            raise ValueError(f"알 수 없는 행동: {kind}")
        p.acted = True
        self.history.append(rec)
        self._after_action(seat)
        return rec

    def _after_action(self, seat: int):
        alive = self.in_hand_seats()
        if len(alive) == 1:
            self._award_uncontested(alive[0])
            return
        nxt = self._next_actor(seat)
        if nxt is None:
            self._end_street()
        else:
            self.to_act = nxt

    def _end_street(self):
        for p in self.players:
            p.bet = 0
            p.acted = False
        self.current_bet = 0
        self.min_raise = self.bb
        self.raises_this_street = 0
        actors = [p for p in self.players if p.can_act]
        if self.street == "river":
            self._showdown()
            return
        # 다음 스트리트 카드
        nxt = STREETS[STREETS.index(self.street) + 1]
        self.street = nxt
        self.deck.pop()  # burn
        self.board += [self.deck.pop() for _ in range(3 if nxt == "flop" else 1)]
        if len(actors) <= 1:
            # 더 이상 베팅할 사람이 없으면 보드를 끝까지 깐다
            self._end_street()
            return
        first = self._next_actor(self.button)
        self.to_act = first
        if first is None:
            self._end_street()

    # ------------------------------------------------------------------ settlement
    def _award_uncontested(self, seat: int):
        pot = self.pot
        self.players[seat].stack += pot
        self.to_act = None
        self.finished = True
        self.result = {
            "type": "uncontested",
            "pots": [{"amount_bb": to_bb(pot), "winners": [seat]}],
            "winners": [seat],
            "shown": {},
            "net": self._net({seat: pot}),
        }

    def _showdown(self):
        self.street = "showdown"
        self.to_act = None
        alive = self.in_hand_seats()
        scores = {s: evaluate(self.players[s].hole + self.board) for s in alive}
        won, pot_out = self._split(scores, alive)
        for s, amt in won.items():
            self.players[s].stack += amt
        self.finished = True
        self.result = {
            "type": "showdown",
            "pots": pot_out,
            "winners": sorted(won),
            "shown": {s: {"cards": [card_str(c) for c in self.players[s].hole],
                          "hand": CATEGORY_NAMES[category(scores[s])]} for s in alive},
            "net": self._net(won),
        }

    def _split(self, scores: dict[int, int], alive: list[int]):
        """족보 점수 → (좌석별 받은 칩, 팟 목록). 사이드팟과 나머지 칩 규칙 포함."""
        # 사이드팟 계산
        levels = sorted({p.contributed for p in self.players if p.contributed > 0})
        pots = []
        prev = 0
        for lv in levels:
            amount = sum(min(p.contributed, lv) - min(p.contributed, prev) for p in self.players)
            eligible = [s for s in alive if self.players[s].contributed >= lv]
            if amount > 0:
                if eligible:
                    pots.append((amount, eligible))
                elif pots:
                    pots[-1] = (pots[-1][0] + amount, pots[-1][1])
            prev = lv
        won: dict[int, int] = {}
        pot_out = []
        for amount, elig in pots:
            best = max(scores[s] for s in elig)
            ws = [s for s in elig if scores[s] == best]
            share, rem = divmod(amount, len(ws))
            # 나머지 칩은 버튼 왼쪽부터
            order = sorted(ws, key=lambda s: (s - self.button - 1) % self.n)
            for i, s in enumerate(order):
                won[s] = won.get(s, 0) + share + (1 if i < rem else 0)
            pot_out.append({"amount_bb": to_bb(amount), "winners": ws})
        return won, pot_out

    def allin_ev_net(self, seat: int, rng: random.Random, n_max: int = 1000) -> float:
        """끝난 핸드에서 seat의 '올인 기대값' 손익(BB). RQ2에서 운(남은 보드 카드)을 빼는 데 쓴다.

        베팅이 끝난 뒤 보드가 자동으로 깔린 쇼다운이면, 그 시점에 남은 보드를 모두(많으면 n_max개 표본) 깔아 본
        평균으로 받은 칩을 바꾼다. 그 밖(폴드로 끝남, 리버까지 베팅, seat가 접음)은 실제 손익 그대로다.
        """
        net = self.result["net"][seat]
        alive = self.in_hand_seats()
        acts = [a for a in self.history if a.kind != "post"]
        if self.result["type"] != "showdown" or seat not in alive or not acts:
            return net
        k = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}[acts[-1].street]
        if k == 5:
            return net
        known = self.board[:k]
        dead = set(known) | {c for s in alive for c in self.players[s].hole}
        rest = [c for c in range(52) if c not in dead]
        need = 5 - k
        from itertools import combinations
        from math import comb
        outs = combinations(rest, need) if comb(len(rest), need) <= n_max else             (rng.sample(rest, need) for _ in range(n_max))
        tot = cnt = 0
        for o in outs:
            b = known + list(o)
            won, _ = self._split({s: evaluate(self.players[s].hole + b) for s in alive}, alive)
            tot += won.get(seat, 0)
            cnt += 1
        return to_bb(tot / cnt - self.players[seat].contributed)

    def _net(self, won: dict[int, int]) -> dict[int, float]:
        return {p.seat: to_bb(won.get(p.seat, 0) - p.contributed) for p in self.players if not p.sitting_out}

    # ------------------------------------------------------------------ public view
    def actions_this_street(self) -> list[ActionRecord]:
        return [a for a in self.history if a.street == self.street and a.kind != "post"]
