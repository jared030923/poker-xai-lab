"""시연 세션: 사람 1명 + 봇 5명, 스택 유지·오토 톱업·누적 기록·결정 지점 로그.

웹 API(app/main.py)와 배치 시뮬레이터(scripts/simulate.py)가 모두 이 모듈을 사용한다.
"""
from __future__ import annotations

import json
import random
import time
import uuid
from pathlib import Path

from .bots import STYLE_KO
from .cards import card_str
from .config import ROOT, ExperimentConfig
from .equity import true_equity
from .ev_engine import analyze, ev_from_comp, _kind_of
from .explain import SEAT_NAMES, generate
from .game import BB, STREET_KO, Hand, Player, to_bb
from .learned_models import make_bots, make_range_model
from .verify import verify
try:
    from app.db import save_event
except Exception:
    save_event = None

HERO = 0


class Session:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
        seed = cfg.game.seed if cfg.game.seed is not None else random.randrange(1 << 30)
        self.seed = seed
        self.rng = random.Random(seed)          # 카드/봇
        self.calc_rng = random.Random(seed + 1)  # 분석용 (카드 흐름과 분리해 재현성 유지)
        start = int(round(cfg.game.start_stack_bb * BB))
        self.players = [Player(i, SEAT_NAMES[i], i == HERO, start) for i in range(6)]
        self.model = make_range_model(cfg.analysis)
        self.bots = make_bots(cfg, self.model.stats)
        self.button = self.rng.randrange(6)
        self.hand: Hand | None = None
        self.hand_no = 0
        self.ledger = {i: {"net_bb": 0.0, "topups_bb": 0.0, "won": 0} for i in range(6)}
        self.history: list[dict] = []     # 핸드 요약
        self.decisions: list[dict] = []   # 현재 핸드 결정 지점
        self.current: dict | None = None  # 현재 결정 지점 (분석+설명)
        self.last_review: list[dict] = []
        self.log_path = None
        if cfg.log.enabled:
            d = ROOT / cfg.log.dir
            d.mkdir(parents=True, exist_ok=True)
            self.log_path = d / f"session-{self.id}.jsonl"
            self._log({"type": "session", "id": self.id, "seed": seed, "config": cfg.model_dump()})

    # ------------------------------------------------------------------ 로그
    def _log(self, rec: dict):
        if not self.cfg.log.enabled:
            return
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        if save_event is not None:
            save_event(rec)

    # ------------------------------------------------------------------ 진행
    def start_hand(self) -> list[dict]:
        g = self.cfg.game
        start = int(round(g.start_stack_bb * BB))
        events = []
        for p in self.players:
            if g.reset_stacks_each_hand:
                p.stack = start
            elif g.auto_topup and p.stack < g.topup_below_bb * BB:
                add = start - p.stack
                if add > 0:
                    self.ledger[p.seat]["topups_bb"] += to_bb(add)
                    events.append({"type": "topup", "seat": p.seat, "amount_bb": to_bb(add)})
                    p.stack = start
        self.hand_no += 1
        self.button = (self.button + 1) % 6
        self.hand = Hand(self.players, self.button, int(round(g.small_blind_bb * BB)), self.rng, self.hand_no)
        self.hand.start()
        self.decisions = []
        self.current = None
        events.append({"type": "hand_start", "hand_no": self.hand_no, "button": self.button})
        return events + self._run_until_hero()

    def _run_until_hero(self) -> list[dict]:
        events = []
        h = self.hand
        last_street = h.street
        while not h.finished and h.to_act != HERO:
            seat = h.to_act
            kind, to = self.bots[seat].act(h, seat, self.rng)
            rec = h.act(seat, kind, to)
            events.append({"type": "action", **rec.as_dict(), "state": self.public_state()})
            if h.street != last_street and not h.finished:
                events.append({"type": "street", "street": h.street,
                               "board": [card_str(c) for c in h.board], "state": self.public_state()})
                last_street = h.street
        if h.finished:
            events.append(self._finish_hand())
        else:
            self._prepare_decision()
        return events

    def _prepare_decision(self):
        h = self.hand
        t0 = time.time()
        res = analyze(h, HERO, self.cfg, self.model, self.calc_rng)
        t_an = time.time() - t0
        exp = generate(res, h.p(HERO).hole, h.board, self.cfg.explain, verify) if self.cfg.mode.show_explanation \
            or self.cfg.mode.play_mode == "review" else None
        self.current = {
            "hand_no": self.hand_no,
            "street": h.street,
            "board": list(h.board),
            "hero_cards": list(h.p(HERO).hole),
            "opp_holes": {s: list(h.p(s).hole) for s in h.in_hand_seats() if s != HERO},
            "analysis": res,
            "explanation": exp,
            "timing": {"analysis_s": round(t_an, 3), "total_s": round(time.time() - t0, 3)},
        }

    def hero_action(self, kind: str, amount_bb: float | None = None) -> list[dict]:
        h = self.hand
        if h is None or h.finished or h.to_act != HERO:
            raise ValueError("지금은 내 차례가 아닙니다")
        cur = self.current
        res = cur["analysis"]
        chosen_key, original = None, None
        to = None
        if kind == "custom":
            # 정해지지 않은 베팅 크기 → 가장 가까운 후보로 바꿔 계산, 원래 금액은 기록 (계획서 예외처리)
            original = amount_bb
            target = int(round(amount_bb * BB))
            aggr = [a for a in res["actions"] if a["to_bb"] is not None and a["kind"] in ("bet", "raise", "allin")]
            if not aggr:
                kind = "call" if h.legal(HERO)["to_call"] else "check"
            else:
                near = min(aggr, key=lambda a: abs(a["to_bb"] * BB - target))
                chosen_key = near["key"]
                kind, to = ("allin", None) if near["kind"] == "allin" else ("raise", target)
        elif kind.startswith("key:"):
            chosen_key = kind[4:]
            a = next(x for x in res["actions"] if x["key"] == chosen_key)
            kind = a["kind"]
            if kind in ("bet", "raise"):
                kind, to = "raise", int(round(a["to_bb"] * BB))
        if chosen_key is None:
            chosen_key = {"fold": "fold", "check": "check", "call": "call", "allin": "allin"}.get(kind, kind)
        rec = h.act(HERO, kind, to)
        ev_map = {a["key"]: a["ev_bb"] for a in res["actions"]}
        best = res["engine_action"]
        dp = {
            "hand_no": self.hand_no, "street": cur["street"],
            "board": [card_str(c) for c in cur["board"]],
            "hero_cards": [card_str(c) for c in cur["hero_cards"]],
            "hero_action": rec.as_dict(), "hero_key": chosen_key,
            "custom_amount_bb": original,
            "engine_action": best, "engine_label": _label(res, best),
            "hero_label": _label(res, chosen_key) if chosen_key in ev_map else rec.kind,
            "ev_loss_bb": round(ev_map[best] - ev_map.get(chosen_key, ev_map[best]), 3) if chosen_key in ev_map else None,
            "same_as_engine": _kind_of(chosen_key) == _kind_of(best),
            "est_equity": res["equity"],
            "_cur": cur,
        }
        self.decisions.append(dp)
        events = [{"type": "action", **rec.as_dict(), "state": self.public_state()}]
        if h.street != cur["street"] and not h.finished:
            events.append({"type": "street", "street": h.street, "board": [card_str(c) for c in h.board],
                           "state": self.public_state()})
        self.current = None
        return events + self._run_until_hero()

    # ------------------------------------------------------------------ 핸드 종료 / 사후 검증
    def _style_ko(self, seat: int) -> str:
        s = STYLE_KO[self.cfg.bots.seats[seat - 1].style]
        return f"프로(학습)·{s}" if self.cfg.bots.policy == "learned" else s

    def _finish_hand(self) -> dict:
        h = self.hand
        res = h.result
        self.model.stats.add_hand(h)  # 다음 핸드부터 이 핸드 행동을 성향에 반영
        for s, v in res["net"].items():
            self.ledger[s]["net_bb"] = round(self.ledger[s]["net_bb"] + v, 2)
            if v > 0:
                self.ledger[s]["won"] += 1
        review = []
        for dp in self.decisions:
            cur = dp.pop("_cur")
            opp = cur["opp_holes"]
            teq = true_equity(cur["hero_cards"], cur["board"], list(opp.values()), self.calc_rng)
            ranges = cur["analysis"]["_ranges_obj"]
            opp_rows = []
            for s, hole in opp.items():
                pa = ranges[s].prob_of_actual(hole)
                opp_rows.append({"seat": s, "name": SEAT_NAMES[s], "position": h.p(s).position,
                                 "actual": [card_str(c) for c in hole], **pa,
                                 "wide": cur["analysis"]["ranges"][s]["wide"],
                                 "grid": cur["analysis"]["ranges"][s]["grid"]})
            dp.update({"true_equity": round(teq, 4), "equity_error": round(dp["est_equity"] - teq, 4),
                       "opponents": opp_rows,
                       "actions": cur["analysis"]["actions"],
                       "explanation": _slim_exp(cur["explanation"]),
                       "timing": cur["timing"]})
            review.append(dp)
            self._log({"type": "decision", "session": self.id, **dp})
        self.last_review = review
        summary = {
            "hand_no": self.hand_no, "button": self.button,
            "board": [card_str(c) for c in h.board],
            "net": res["net"], "result_type": res["type"], "pots": res["pots"],
            "holes": {p.seat: [card_str(c) for c in p.hole] for p in self.players if p.hole},
            "folded": [p.seat for p in self.players if p.folded],
            "actions": [a.as_dict() for a in h.history],
            "hero_decisions": len(review),
        }
        self.history.append({"hand_no": self.hand_no, "hero_net": res["net"].get(HERO, 0.0)})
        self._log({"type": "hand", "session": self.id, **summary})
        return {"type": "hand_end", "result": {**res, "net": {int(k): v for k, v in res["net"].items()}},
                "state": self.public_state(reveal=True)}

    # ------------------------------------------------------------------ 실험 도구
    def reexplain(self, overrides: dict) -> dict:
        """같은 결정 지점에서 설명 설정만 바꿔 다시 생성 (RQ3 정보량·프롬프트 / RQ4 의견 분리 비교)."""
        if not self.current:
            raise ValueError("현재 결정 지점이 없습니다")
        ec = self.cfg.explain.model_copy(update=overrides)
        exp = generate(self.current["analysis"], self.current["hero_cards"], self.current["board"], ec, verify)
        self._log({"type": "reexplain", "session": self.id, "hand_no": self.hand_no,
                   "street": self.current["street"], "settings": exp["settings"], "verify": exp["verify"],
                   "text": exp["text"]})
        return exp

    def counterfactual(self, d_eq: float = 0.0, fold_scale: float = 1.0) -> dict:
        """바꿔보기 테스트: 승률/폴드 확률을 흔들었을 때 엔진 결론과 설명 결론이 함께 바뀌는지."""
        if not self.current:
            raise ValueError("현재 결정 지점이 없습니다")
        res = self.current["analysis"]
        new_actions = []
        for a, obj in zip(res["actions"], res["_actions_obj"]):
            # 흔든 만큼의 공식 EV 변화를 실제 EV(롤아웃이면 롤아웃 값)에 더한다 → 안 흔들면 원래 결론 그대로
            ev = (obj.ev + ev_from_comp(obj.comp, d_eq, fold_scale) - ev_from_comp(obj.comp)) / BB
            new_actions.append({**a, "ev_bb": round(ev, 2)})
        mod = dict(res)
        mod["actions"] = new_actions
        mod["equity"] = min(1.0, max(0.0, res["equity"] + d_eq))
        mod["engine_action"] = max(new_actions, key=lambda x: x["ev_bb"])["key"]
        mod["conflict"] = _kind_of(mod["opinion_action"]) != _kind_of(mod["engine_action"])
        exp = generate(mod, self.current["hero_cards"], self.current["board"], self.cfg.explain, verify)
        changed_engine = _kind_of(mod["engine_action"]) != _kind_of(res["engine_action"])
        orig_exp = self.current["explanation"] or {}
        orig_kind = (orig_exp.get("verify") or {}).get("conclusion_kind")
        new_kind = exp["verify"]["conclusion_kind"]
        changed_expl = _group(orig_kind) != _group(new_kind)
        out = {
            "perturbation": {"d_equity": d_eq, "fold_scale": fold_scale},
            "original_engine": _label(res, res["engine_action"]),
            "new_engine": _label(mod, mod["engine_action"]),
            "engine_changed": changed_engine, "explanation_changed": changed_expl,
            "consistent": changed_engine == changed_expl and exp["verify"]["conclusion_ok"],
            "actions": new_actions, "explanation": _slim_exp(exp),
        }
        self._log({"type": "counterfactual", "session": self.id, "hand_no": self.hand_no, **out})
        return out

    # ------------------------------------------------------------------ 뷰
    def public_state(self, reveal: bool = False) -> dict:
        h = self.hand
        seats = []
        for p in self.players:
            show = p.is_human or (reveal and h and h.finished and h.result and h.result["type"] == "showdown"
                                  and p.in_hand)
            seats.append({
                "seat": p.seat, "name": p.name, "is_human": p.is_human,
                "position": p.position, "stack_bb": to_bb(p.stack), "bet_bb": 0 if (h and h.finished) else to_bb(p.bet),
                "folded": p.folded, "allin": p.allin, "sitting_out": p.sitting_out,
                "cards": [card_str(c) for c in p.hole] if show else (["??", "??"] if p.hole and not p.folded else []),
                "style": (self._style_ko(p.seat) if not p.is_human and
                          self.cfg.bots.reveal_styles else None),
            })
        st = {
            "hand_no": self.hand_no, "button": self.button, "seats": seats,
            "board": [card_str(c) for c in h.board] if h else [],
            "pot_bb": to_bb(h.pot) if h else 0, "street": h.street if h else None,
            "street_ko": STREET_KO.get(h.street, "") if h else "",
            "to_act": h.to_act if h else None, "finished": h.finished if h else True,
        }
        return st

    def decision_view(self) -> dict | None:
        if not self.current:
            return None
        res = self.current["analysis"]
        m = self.cfg.mode
        hints = m.play_mode == "realtime"
        lg = self.hand.legal(HERO)
        view = {
            "legal": {"can_fold": lg["can_fold"], "can_check": lg["can_check"], "to_call_bb": to_bb(lg["to_call"]),
                      "can_raise": lg["can_raise"], "min_to_bb": to_bb(lg["min_to"]), "max_to_bb": to_bb(lg["max_to"])},
            "options": [{"key": a["key"], "kind": a["kind"], "label": a["label"], "to_bb": a["to_bb"]}
                        for a in res["actions"]],
            "hints": hints,
            "timing": self.current["timing"],
        }
        if hints:
            view["analysis"] = {
                "pot_bb": res["pot_bb"], "to_call_bb": res["to_call_bb"], "pot_odds": res["pot_odds"],
                "equity": res["equity"] if m.show_equity else None,
                "actions": res["actions"] if m.show_ev else None,
                "engine_action": res["engine_action"] if m.show_ev else None,
                "ranges": res["ranges"] if m.show_range else None,
                "flags": res["flags"], "conflict": res["conflict"], "opinion_action": res["opinion_action"],
            }
            view["explanation"] = _slim_exp(self.current["explanation"]) if m.show_explanation else None
        return view

    def ledger_view(self) -> dict:
        n = max(self.hand_no, 1)
        rows = []
        for i in range(6):
            L = self.ledger[i]
            rows.append({"seat": i, "name": SEAT_NAMES[i],
                         "style": None if i == HERO else (self._style_ko(i)
                                                         if self.cfg.bots.reveal_styles else "비공개"),
                         "net_bb": L["net_bb"], "bb_per_100": round(L["net_bb"] / n * 100, 1),
                         "topups_bb": L["topups_bb"], "stack_bb": to_bb(self.players[i].stack)})
        return {"hands": self.hand_no, "rows": rows,
                "hero_curve": [round(sum(x["hero_net"] for x in self.history[:k + 1]), 2)
                               for k in range(len(self.history))],
                "session_id": self.id, "seed": self.seed,
                "log_file": str(self.log_path.relative_to(ROOT)) if self.log_path else None}


def _label(res: dict, key: str) -> str:
    for a in res["actions"]:
        if a["key"] == key:
            return a["label"]
    return key


def _group(k):
    return "aggr" if k in ("bet", "raise") else k


def _slim_exp(exp: dict | None) -> dict | None:
    if not exp:
        return None
    return {k: exp[k] for k in ("source", "text", "sections", "verify", "prompt", "opinion", "settings", "log", "facts")}
