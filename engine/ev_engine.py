"""③ 행동 결정 엔진: 폴드 확률 모델 + 범위 기반 승률로 행동별 EV(BB)를 계산한다.

데모 단순화(계획서 4.1(3) 대비):
- 현재 스트리트의 상대 반응(폴드/콜/레이즈)은 모델로 나누어 계산
- 콜/레이즈한 상대는 '응답 범위'로 다시 좁혀 승률을 재계산 (승률 과대평가 방지)
- 이후 스트리트 롤아웃은 생략하고 '승률 × 팟 × 실현 계수'로 근사 → analysis.equity_realization 로 조정
EV는 '지금 이 결정 이후 내 스택 변화의 기대값'(이미 넣은 칩은 매몰 비용)으로 정의한다.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from . import behavior
from .config import ExperimentConfig
from .equity import estimate_equity
from .game import BB, Hand, to_bb
from .range_model import RangeEstimate, RangeModel, strength_vec

KIND_KO = {"fold": "폴드", "check": "체크", "call": "콜", "bet": "베팅", "raise": "레이즈", "allin": "올인"}


@dataclass
class ActionEV:
    key: str
    kind: str
    label: str
    to: int | None
    cost: int
    ev: float                 # 칩 단위
    comp: dict = field(default_factory=dict)
    responses: list = field(default_factory=list)

    def as_dict(self):
        return {
            "key": self.key, "kind": self.kind, "label": self.label,
            "to_bb": to_bb(self.to) if self.to is not None else None,
            "cost_bb": to_bb(self.cost), "ev_bb": round(self.ev / BB, 2),
            "responses": self.responses,
            "comp": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.comp.items()},
        }


class FoldModel:
    """폴드 확률 모델 인터페이스. 학습 모델로 교체 시 respond()만 구현하면 된다."""

    def __init__(self, temperature: float):
        self.T = temperature

    def respond(self, hand: Hand, opp_seat: int, rng_est: RangeEstimate, facing: int, pot_before: int,
                raises_before: int, th_shift: float = 0.0):
        s = strength_vec(tuple(hand.board))
        w = np.where(s >= 0, rng_est.w, 0.0)
        ratio = behavior.size_ratio(facing, pot_before)
        req = facing / max(pot_before + facing, 1)
        return behavior.response_probs(s, w, hand.street, ratio, hand.p(opp_seat).position,
                                       raises_before, self.T, facing_bb=facing / BB, required_equity=req, th_shift=th_shift)


def ev_from_comp(c: dict, d_eq: float = 0.0, fold_scale: float = 1.0) -> float:
    """구성요소로 EV를 다시 계산 (바꿔보기 테스트용: 승률/폴드 확률을 흔들어 본다)."""
    R = c.get("R", 1.0)
    clip = lambda x: min(1.0, max(0.0, x + d_eq))
    t = c["type"]
    if t == "fold":
        return 0.0
    if t == "passive":
        return clip(c["eq"]) * R * c["pot"] - c["cost"]
    p_af = min(1.0, c["p_af"] * fold_scale)
    rest = c["p_c"] + c["p_r"]
    scale = (1 - p_af) / rest if rest > 0 else 0.0
    p_c, p_r = c["p_c"] * scale, c["p_r"] * scale
    ev_af = (clip(c["eq_af"]) * R * c["pot"]) if c.get("eq_af") is not None else c["pot"]
    ev_c = clip(c["eq_c"]) * R * c["pot_c"] - c["cost"]
    ev_r = max(-c["cost"], clip(c["eq_r"]) * R * c["pot_r"] - c["cost"] - c["extra"]) if p_r > 0 else 0.0
    return p_af * ev_af + p_c * ev_c + p_r * ev_r


def _round_chips(x: float) -> int:
    return int(round(x / 10.0)) * 10


def candidate_sizes(hand: Hand, seat: int, cfg: ExperimentConfig) -> list[tuple[str, str, int]]:
    lg = hand.legal(seat)
    if not lg["can_raise"]:
        return []
    pot = hand.pot
    out: dict[int, tuple[str, str, int]] = {}
    kind = "bet" if lg["is_bet"] else "raise"
    if hand.street == "preflop":
        if hand.current_bet <= BB:
            sizes = [(f"raise:{x}bb", f"{x:g}BB 레이즈", _round_chips(x * BB)) for x in cfg.analysis.preflop_open_bb]
        else:
            sizes = [(f"raise:{x}x", f"{x:g}배 레이즈", _round_chips(x * hand.current_bet))
                     for x in cfg.analysis.preflop_reraise_mult]
        for key, label, to in sizes:
            to = max(lg["min_to"], min(to, lg["max_to"]))
            if to < lg["max_to"]:
                out.setdefault(to, (key, label, to))
        cap = cfg.analysis.preflop_allin_max_bb
        others = [hand.p(s).bet + hand.p(s).stack for s in hand.in_hand_seats() if s != seat]
        deep = cap > 0 and hand.raises_this_street < 3 and min(lg["max_to"], max(others, default=0)) > cap * BB
        if (cfg.analysis.include_allin and not deep) or not out:
            out[lg["max_to"]] = ("allin", "올인", lg["max_to"])
        return [out[k] for k in sorted(out)]
    for f in cfg.analysis.bet_sizes:
        if lg["is_bet"]:
            to = _round_chips(f * pot)
        else:
            to = hand.current_bet + _round_chips(f * (pot + lg["to_call"]))
        to = max(lg["min_to"], min(to, lg["max_to"]))
        if to == lg["max_to"]:
            continue
        label = f"팟 {int(round(f * 100))}% {KIND_KO[kind]}"
        out.setdefault(to, (f"{kind}:{f}", label, to))
    if cfg.analysis.include_allin or not out:
        out[lg["max_to"]] = ("allin", "올인", lg["max_to"])
    return [out[k] for k in sorted(out)]


def _realization(hand: Hand, hero: int, seats, a) -> float:
    """프리플롭 콜·대결 가지의 승률 실현 계수. 플롭 이후 이 상대들보다 먼저 행동하면(OOP) 덜 챙긴다 (5B.47).
    shortcut: 핸드 세기와 무관한 상수 하나 — 강한 핸드는 OOP에서도 실제로 더 챙긴다. 프리플롭 롤아웃을 붙이면 대체."""
    if hand.street != "preflop":
        return a.equity_realization  # 플롭 이후는 롤아웃이 포지션을 직접 반영
    order = lambda s: (s - hand.button - 1) % hand.n  # 플롭 이후 행동 순서 (클수록 나중)
    oop = any(order(s) > order(hero) for s in seats)
    return a.equity_realization * (a.preflop_oop_realization if oop else 1.0)


def analyze(hand: Hand, hero: int, cfg: ExperimentConfig, model: RangeModel, rng: random.Random) -> dict:
    a = cfg.analysis
    me = hand.p(hero)
    opps = [s for s in hand.in_hand_seats() if s != hero]
    ranges = {s: model.estimate(hand, s, dead=list(me.hole)) for s in opps}
    board = list(hand.board)
    eq = estimate_equity(me.hole, board, [ranges[s].w for s in opps], a.equity_sims, rng)
    lg = hand.legal(hero)
    pot = hand.pot
    to_call = lg["to_call"]
    pot_odds = to_call / (pot + to_call) if to_call else 0.0
    from .learned_models import make_fold_model
    fm = make_fold_model(a, getattr(model, "stats", None))
    actions: list[ActionEV] = []

    if to_call > 0:
        actions.append(ActionEV("fold", "fold", "폴드", None, 0, 0.0, {"type": "fold"}))
        c = {"type": "passive", "eq": eq, "pot": pot + to_call, "cost": to_call, "R": _realization(hand, hero, opps, a)}
        actions.append(ActionEV("call", "call", f"콜 {to_bb(to_call)}BB", me.bet + to_call, to_call,
                                ev_from_comp(c), c))
    else:
        c = {"type": "passive", "eq": eq, "pot": pot, "cost": 0, "R": _realization(hand, hero, opps, a)}
        actions.append(ActionEV("check", "check", "체크", None, 0, ev_from_comp(c), c))

    responders = [s for s in opps if hand.p(s).can_act]
    allin_opps = [s for s in opps if hand.p(s).allin]
    for key, label, to in candidate_sizes(hand, hero, cfg):
        cost = to - me.bet
        hero_allin = to >= lg["max_to"]
        pot_after = pot + cost
        resp = []
        p_af = 1.0
        p_no_raise = 1.0
        call_ranges, callers_cost, callers = [], 0, []
        raiser, best_pr, raiser_w = None, -1.0, None
        for s in responders:
            q = hand.p(s)
            facing = min(to - q.bet, q.stack)
            pf, pc, pr, w_call, w_raise = fm.respond(hand, s, ranges[s], facing, pot_after,
                                                      hand.raises_this_street + 1)
            if hero_allin or q.stack <= facing:
                pc, pr = pc + pr, 0.0
                w_call = w_call + w_raise
            resp.append({"seat": s, "p_fold": round(pf, 3), "p_call": round(pc, 3), "p_raise": round(pr, 3)})
            p_af *= pf
            p_no_raise *= (1 - pr)
            if 1 - pf >= 0.15:
                call_ranges.append(w_call if w_call.sum() > 0 else ranges[s].w)
                callers_cost += facing
                callers.append(s)
            if pr > best_pr:
                best_pr, raiser, raiser_w = pr, s, w_raise
        if not call_ranges and responders:
            # 아무도 15% 이상 계속하지 않으면 가장 계속 확률이 높은 상대 1명과 대결한다고 본다
            s = max(responders, key=lambda x: next(r for r in resp if r["seat"] == x)["p_call"])
            _, _, _, w_call, _ = fm.respond(hand, s, ranges[s], min(to - hand.p(s).bet, hand.p(s).stack),
                                            pot_after, hand.raises_this_street + 1)
            call_ranges.append(w_call if w_call.sum() > 0 else ranges[s].w)
            callers_cost += min(to - hand.p(s).bet, hand.p(s).stack)
            callers.append(s)
        p_r = 1 - p_no_raise
        p_c = max(0.0, 1 - p_af - p_r)
        allin_ranges = [ranges[s].w for s in allin_opps]
        eq_c = estimate_equity(me.hole, board, call_ranges + allin_ranges, a.ev_sims, rng)
        eq_af = (estimate_equity(me.hole, board, allin_ranges, a.ev_sims, rng) if allin_ranges else None)
        comp = {"type": "aggr", "R": _realization(hand, hero, callers + allin_opps, a), "pot": pot, "cost": cost, "p_af": p_af, "p_c": p_c, "p_r": p_r,
                "eq_af": eq_af, "eq_c": eq_c, "pot_c": pot_after + callers_cost,
                "eq_r": 0.0, "pot_r": 0, "extra": 0}
        if p_r > 0.001 and raiser is not None:
            q = hand.p(raiser)
            opp_to = min(to * 3, q.bet + q.stack)
            extra = min(opp_to - to, me.stack - cost)
            comp["eq_r"] = estimate_equity(me.hole, board, [raiser_w] + allin_ranges, max(80, a.ev_sims // 2), rng) \
                if raiser_w is not None and raiser_w.sum() > 0 else 0.3
            comp["pot_r"] = pot_after + (opp_to - q.bet) + extra
            comp["extra"] = extra
        kind = "allin" if hero_allin else ("bet" if lg["is_bet"] else "raise")
        actions.append(ActionEV(key, kind, f"{label} ({to_bb(to)}BB)" if kind != "allin" else f"올인 ({to_bb(to)}BB)",
                                to, cost, ev_from_comp(comp), comp, resp))

    opinion = potodds_opinion(actions, eq, pot_odds, to_call)  # 기준선은 롤아웃 전 전체 후보로 판단
    rolled = a.rollout_n > 0 and (hand.street != "preflop" or a.rollout_preflop)
    stats = getattr(model, "stats", None)
    opp_style = {}
    if rolled:
        actions = _apply_rollout(hand, hero, ranges, actions, a, rng, opinion, stats)
        if a.rollout_tilt and stats is not None:  # 설명용: 롤아웃 상대 봇을 기울인 근거(좌석 통계)
            from .learned_models import seat_tilt
            for s in ranges:
                f, g = seat_tilt(stats, s)
                opp_style[s] = {"fold_to_bet": stats.profile(s)[4], "fold_tilt": f, "aggr_tilt": g}
    best = max((x for x in actions if not x.comp.get("rollout_extra")), key=lambda x: x.ev)
    wide = [s for s, r in ranges.items() if r.entropy_norm() >= a.wide_range_entropy]
    lowc = [s for s, r in ranges.items() if r.low_confidence]
    return {
        "street": hand.street,
        "pot_bb": to_bb(pot), "to_call_bb": to_bb(to_call), "pot_odds": round(pot_odds, 4),
        "equity": round(eq, 4),
        "actions": [x.as_dict() for x in actions],
        "engine_action": best.key,
        "opinion_action": opinion,
        "conflict": opinion is not None and _kind_of(opinion) != _kind_of(best.key),
        "rollout_n": a.rollout_n if rolled else 0,
        "opp_style": opp_style,
        "ranges": {s: _range_view(r, hand, a.wide_range_entropy) for s, r in ranges.items()},
        "flags": {"wide_range_seats": wide, "low_confidence_seats": lowc},
        "_ranges_obj": ranges,
        "_actions_obj": actions,
    }


def _apply_rollout(hand, hero, ranges, actions, a, rng, keep=None, stats=None):
    """(플롭 이후, rollout_preflop이면 프리플롭도) 폴드·체크/콜·EV 상위 공격 후보 rollout_top개를 롤아웃 EV로 바꾼다. 나머지 공격 후보는 목록에서 뺀다."""
    from .learned_models import LearnedBot, model_dir, seat_tilt
    from .rollout import rollout_evs
    passive = [x for x in actions if x.kind in ("fold", "check", "call")]
    aggr = sorted((x for x in actions if x not in passive), key=lambda x: -x.ev)[:a.rollout_top]
    extra = [x for x in actions if x.key == keep and x not in passive + aggr]
    for x in extra:
        x.comp["rollout_extra"] = True  # 기준선 의견 행동은 보여 주기만 하고 엔진은 고르지 않음 (2만 판 실험과 같은 선택)
    pick = passive + aggr + extra
    md = model_dir(a.model_dir)
    base = LearnedBot(md)
    bots = {p.seat: base for p in hand.players}
    if a.rollout_tilt and stats is not None:
        bots.update({s: LearnedBot(md, tilt=seat_tilt(stats, s)) for s in ranges})
    evs, af, done = rollout_evs(hand, hero, ranges, pick, a.rollout_n, rng, bots)
    for x, v, k in zip(pick, evs, af):
        x.comp["ev_formula"] = x.ev
        x.ev = v
        if x.comp.get("type") == "aggr" and done:  # p_af(공식)는 바꿔보기 계산에 쓰여 그대로 둔다
            x.comp.update(af_count=k, rollout_runs=done, af_rollout=k / done)
    return [x for x in actions if x in pick]


def _kind_of(key: str) -> str:
    k = key.split(":")[0]
    return "aggr" if k in ("bet", "raise", "allin") else k


def potodds_opinion(actions: list[ActionEV], eq: float, pot_odds: float, to_call: int) -> str:
    """비교 기준 '승률 vs 팟 오즈' 판단 (RQ2 기준선 / RQ4에서 LLM 자체 판단의 대용)."""
    keys = [a.key for a in actions]
    aggr = [a for a in actions if a.kind in ("bet", "raise", "allin")]
    def _dist(a):
        k = a.key.split(":")[1] if ":" in a.key else ""
        try:
            return abs(float(k) - 0.5)
        except ValueError:  # 프리플롭 후보(2.5bb, 3x): 두 번째로 작은 크기를 기준선 크기로 사용
            return abs(aggr.index(a) - 1)
    half = min(aggr, key=_dist) if aggr and any(":" in a.key for a in aggr) else (aggr[0] if aggr else None)
    if to_call > 0:
        if eq < pot_odds:
            return "fold"
        if eq > 0.65 and half:
            return half.key
        return "call"
    if eq > 0.58 and half:
        return half.key
    return "check" if "check" in keys else keys[0]


def _range_view(r: RangeEstimate, hand: Hand, wide_thr: float) -> dict:
    ent = r.entropy_norm()
    return {
        "seat": r.seat, "position": hand.p(r.seat).position,
        "entropy": round(ent, 3), "wide": ent >= wide_thr, "low_confidence": r.low_confidence,
        "grid": r.grid(), "dist": r.class_dist(),
    }
