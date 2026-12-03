"""RQ3·RQ4 고정 평가셋 생성기 (100% 로컬 엔진 실행, API 호출 없음).

생성 파일:
- results/eval_set_rq3.jsonl       : 스트리트당 250건 = 1,000결정 + 바꿔보기(counterfactual) 쌍
- results/eval_set_rq4_pairs.jsonl : 단일 입력 교란으로 엔진 결론이 바뀐 1,200후보 쌍 + Hand 스냅샷

다른 PC에서도 그대로 재사용할 수 있도록 13x13 grid 배열을 제거해 경량화한다.
사용 예:
  python scripts/build_llm_eval_set.py --dry-run 30
  python scripts/build_llm_eval_set.py --rq3-per-street 250 --rq4-total 1200 --workers 4
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.bots import key_to_action  # noqa: E402
from engine.config import ROOT, apply_overrides, load_config  # noqa: E402
from engine.ev_engine import _kind_of, analyze, ev_from_comp  # noqa: E402
from engine.explain import SEAT_NAMES  # noqa: E402
from engine.game import BB, ActionRecord, Hand, Player, STREETS, to_bb  # noqa: E402
from engine.learned_models import SeatStats, make_bots, make_range_model  # noqa: E402

PERTURBATIONS = [
    (0.0, 0.4),
    (0.0, 0.6),
    (0.0, 1.5),
    (0.0, 2.2),
    (-0.12, 1.0),
    (0.12, 1.0),
    (-0.20, 1.0),
    (0.20, 1.0),
]

CF_PROBES = [
    (0.10, 1.0),
    (-0.10, 1.0),
    (0.0, 1.5),
    (0.0, 0.5),
]


def slim_analysis(res: dict) -> dict:
    """build_facts()·verify()에 필요한 필드만 남기고 무거운 객체·13x13 grid를 제거한다."""
    ranges = {}
    for s, r in res["ranges"].items():
        ranges[str(s)] = {k: v for k, v in r.items() if k != "grid"}
    opp_style = {str(k): v for k, v in (res.get("opp_style") or {}).items()}
    return {
        "street": res["street"],
        "pot_bb": res["pot_bb"],
        "to_call_bb": res["to_call_bb"],
        "pot_odds": res["pot_odds"],
        "equity": res["equity"],
        "actions": copy.deepcopy(res["actions"]),
        "engine_action": res["engine_action"],
        "opinion_action": res["opinion_action"],
        "conflict": res["conflict"],
        "rollout_n": res.get("rollout_n", 0),
        "opp_style": opp_style,
        "ranges": ranges,
        "flags": res.get("flags", {}),
    }


def _recompute_action_dict(a: dict, ev_chips: float, d_eq: float, fold_scale: float) -> dict:
    na = copy.deepcopy(a)
    na["ev_bb"] = round(ev_chips / BB, 2)
    c = na["comp"]
    if c.get("type") == "aggr":
        if "p_af" in c:
            c["p_af"] = round(min(1.0, max(0.0, c["p_af"] * fold_scale)), 4)
        if "af_rollout" in c and c.get("rollout_runs"):
            runs = int(c["rollout_runs"])
            cnt = min(runs, max(0, int(round(c["af_count"] * fold_scale))))
            c["af_count"] = cnt
            c["af_rollout"] = round(cnt / runs, 4)
    elif c.get("type") == "passive" and "eq" in c:
        c["eq"] = round(min(1.0, max(0.0, c["eq"] + d_eq)), 4)
    return na


def perturb_analysis(res: dict, d_eq: float = 0.0, fold_scale: float = 1.0) -> dict | None:
    """단일 입력 교란 후 상호 정합한 엔진 분석 dict를 반환한다."""
    slim = slim_analysis(res) if "_actions_obj" in res else copy.deepcopy(res)
    objs = res.get("_actions_obj")
    new_actions = []
    for idx, a in enumerate(slim["actions"]):
        comp = objs[idx].comp if objs is not None else a["comp"]
        base_ev = objs[idx].ev if objs is not None else a["ev_bb"] * BB
        ev_chips = base_ev + ev_from_comp(comp, d_eq, fold_scale) - ev_from_comp(comp)
        new_actions.append(_recompute_action_dict(a, ev_chips, d_eq, fold_scale))
    cands = [a for a in new_actions if not a.get("comp", {}).get("rollout_extra")]
    if not cands:
        return None
    best = max(cands, key=lambda x: x["ev_bb"])
    slim["actions"] = new_actions
    slim["equity"] = round(min(1.0, max(0.0, slim["equity"] + d_eq)), 4)
    slim["engine_action"] = best["key"]
    slim["conflict"] = slim.get("opinion_action") is not None and _kind_of(slim["opinion_action"]) != _kind_of(best["key"])
    return slim


def best_margin_bb(analysis: dict) -> float:
    cands = sorted(
        (a for a in analysis["actions"] if not a.get("comp", {}).get("rollout_extra")),
        key=lambda x: -x["ev_bb"],
    )
    if len(cands) < 2:
        return 999.0
    g0 = _kind_of(cands[0]["key"])
    diff = [a for a in cands[1:] if _kind_of(a["key"]) != g0]
    if not diff:
        return cands[0]["ev_bb"] - cands[1]["ev_bb"]
    return round(cands[0]["ev_bb"] - diff[0]["ev_bb"], 3)


def public_context(hand: Hand, hero: int = 0) -> dict:
    hist = []
    for rec in hand.history:
        if rec.kind == "post":
            continue
        who = SEAT_NAMES[rec.seat]
        pos = hand.p(rec.seat).position
        if rec.kind in ("bet", "raise"):
            act = f"{rec.kind} {to_bb(rec.to)}BB"
        elif rec.kind == "call":
            act = f"call {to_bb(rec.amount)}BB"
        else:
            act = rec.kind
        hist.append(f"{rec.street}:{who}({pos}) {act}")
    return {
        "position": hand.p(hero).position,
        "stack_bb": to_bb(hand.p(hero).stack),
        "active_players": len(hand.in_hand_seats()),
        "history": hist[-12:],
    }


def legal_labels(analysis: dict) -> list[str]:
    return [a["label"] for a in analysis["actions"] if not a.get("comp", {}).get("rollout_extra")]


def serialize_hand(hand: Hand, stats: SeatStats) -> dict:
    return {
        "button": hand.button,
        "sb": hand.sb,
        "hand_no": hand.hand_no,
        "street": hand.street,
        "board": list(hand.board),
        "current_bet": hand.current_bet,
        "min_raise": hand.min_raise,
        "raises_this_street": hand.raises_this_street,
        "to_act": hand.to_act,
        "sb_seat": getattr(hand, "sb_seat", (hand.button + 1) % hand.n),
        "bb_seat": getattr(hand, "bb_seat", (hand.button + 2) % hand.n),
        "deck": list(hand.deck),
        "players": [
            {
                "seat": p.seat, "name": p.name, "is_human": p.is_human, "stack": p.stack,
                "hole": list(p.hole), "folded": p.folded, "allin": p.allin, "sitting_out": p.sitting_out,
                "bet": p.bet, "contributed": p.contributed, "acted": p.acted, "position": p.position,
            }
            for p in hand.players
        ],
        "history": [
            {
                "seat": r.seat, "street": r.street, "kind": r.kind, "amount": r.amount,
                "to": r.to, "pot_before": r.pot_before, "facing": r.facing, "allin": r.allin,
            }
            for r in hand.history
        ],
        "seat_stats": {
            "decay": stats.decay,
            "st": {str(k): list(v) for k, v in stats.st.items()},
            "rec": {str(k): list(v) for k, v in stats.rec.items()},
        },
    }


def deserialize_hand(snap: dict, rng: random.Random | None = None) -> tuple[Hand, SeatStats]:
    players = [Player(**pd) for pd in snap["players"]]
    h = Hand(players, snap["button"], snap["sb"], rng or random.Random(0), snap["hand_no"])
    h.street = snap["street"]
    h.board = list(snap["board"])
    h.current_bet = snap["current_bet"]
    h.min_raise = snap["min_raise"]
    h.raises_this_street = snap["raises_this_street"]
    h.to_act = snap["to_act"]
    h.sb_seat = snap["sb_seat"]
    h.bb_seat = snap["bb_seat"]
    h.deck = list(snap["deck"])
    h.history = [ActionRecord(**hd) for hd in snap["history"]]
    ss_raw = snap["seat_stats"]
    stats = SeatStats(decay=float(ss_raw.get("decay", 1.0)))
    stats.st = {int(k): list(v) for k, v in ss_raw["st"].items()}
    stats.rec = {int(k): list(v) for k, v in ss_raw["rec"].items()}
    return h, stats


def _find_rq4_flip(res: dict) -> tuple[dict, dict] | None:
    orig_g = _kind_of(res["engine_action"])
    for d_eq, f_sc in PERTURBATIONS:
        adj = perturb_analysis(res, d_eq=d_eq, fold_scale=f_sc)
        if adj is None:
            continue
        if _kind_of(adj["engine_action"]) != orig_g and best_margin_bb(adj) >= 0.05:
            return adj, {"d_equity": d_eq, "fold_scale": f_sc}
    return None


def _pick_cf_probe(res: dict, want_change: bool) -> dict | None:
    orig_g = _kind_of(res["engine_action"])
    for d_eq, f_sc in CF_PROBES:
        cf = perturb_analysis(res, d_eq=d_eq, fold_scale=f_sc)
        if cf is None:
            continue
        changed = _kind_of(cf["engine_action"]) != orig_g
        if changed == want_change:
            return {
                "d_equity": d_eq,
                "fold_scale": f_sc,
                "engine_changed": changed,
                "analysis": cf,
            }
    return None


def _run_chunk(task: tuple) -> tuple[list[dict], list[dict], int]:
    start_hand, end_hand, warmup, seed, cfg_dict, rq3_cap, rq4_cap = task
    cfg = load_config()
    cfg = cfg.model_validate(cfg_dict)
    model = make_range_model(cfg.analysis)
    bots = make_bots(cfg, model.stats)
    rq3_items, rq4_items = [], []
    rq3_cnt = {s: 0 for s in STREETS}
    rq4_cnt = {s: 0 for s in STREETS}
    start_val = int(round(cfg.game.start_stack_bb * BB))

    for i in range(max(0, start_hand - warmup), end_hand):
        rng = random.Random(seed * 100003 + i)
        calc_rng = random.Random(seed * 7 + i)
        players = [Player(s, SEAT_NAMES[s], s == 0, start_val) for s in range(6)]
        h = Hand(players, i % 6, int(round(cfg.game.small_blind_bb * BB)), rng, i)
        h.start()
        while not h.finished:
            s = h.to_act
            if s == 0:
                res = analyze(h, 0, cfg, model, calc_rng)
                if i >= start_hand:
                    st = h.street
                    ctx = public_context(h, 0)
                    llabs = legal_labels(res)
                    if rq3_cnt[st] < rq3_cap:
                        want_change = (rq3_cnt[st] % 2 == 0)
                        cf = _pick_cf_probe(res, want_change) or _pick_cf_probe(res, not want_change)
                        if cf is not None:
                            rq3_items.append({
                                "id": f"rq3-{i}-{st}-{rq3_cnt[st]}",
                                "hand_no": i,
                                "street": st,
                                "hero_cards": list(h.p(0).hole),
                                "board": list(h.board),
                                "public_ctx": ctx,
                                "legal_labels": llabs,
                                "analysis": slim_analysis(res),
                                "counterfactual": cf,
                            })
                            rq3_cnt[st] += 1
                    if rq4_cnt[st] < rq4_cap and 0.05 <= res["equity"] <= 0.95:
                        flipped = _find_rq4_flip(res)
                        if flipped is not None:
                            adj, pert = flipped
                            rq4_items.append({
                                "id": f"rq4-{i}-{st}-{rq4_cnt[st]}",
                                "hand_no": i,
                                "street": st,
                                "hero_cards": list(h.p(0).hole),
                                "board": list(h.board),
                                "public_ctx": ctx,
                                "legal_labels": llabs,
                                "orig": slim_analysis(res),
                                "adj": adj,
                                "perturbation": pert,
                                "hand_snap": serialize_hand(h, model.stats),
                            })
                            rq4_cnt[st] += 1
                kind, to = key_to_action(res["engine_action"], res)
                h.act(0, kind, to)
            else:
                kind, to = bots[s].act(h, s, rng)
                h.act(s, kind, to)
        model.stats.add_hand(h)
        if all(rq3_cnt[s] >= rq3_cap for s in STREETS) and sum(rq4_cnt.values()) >= rq4_cap * 4:
            break
    return rq3_items, rq4_items, end_hand - start_hand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--rq3-per-street", type=int, default=250)
    ap.add_argument("--rq4-total", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk-hands", type=int, default=400)
    ap.add_argument("--max-hands", type=int, default=16000)
    ap.add_argument("--dry-run", type=int, default=0, help="0보다 크면 지정 핸드 수만 돌리고 속도만 측정")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(), args.set)
    cfg.game.reset_stacks_each_hand = True
    cfg_dict = cfg.model_dump()

    if args.dry_run > 0:
        t0 = time.time()
        r3, r4, nh = _run_chunk((0, args.dry_run, 0, args.seed, cfg_dict, 999, 999))
        dt = time.time() - t0
        c3 = {s: sum(1 for x in r3 if x["street"] == s) for s in STREETS}
        c4 = {s: sum(1 for x in r4 if x["street"] == s) for s in STREETS}
        print(f"dry-run {nh}핸드 {dt:.1f}s ({dt / max(nh, 1) * 1000:.0f}ms/hand) | RQ3={c3} | RQ4={c4}")
        return

    t0 = time.time()
    rq3_target = {s: args.rq3_per_street for s in STREETS}
    # 리버/턴 빈도를 반영해 5,000~6,000핸드 내 1,200쌍이 차도록 스트리트 상한 설정 (합 1,200+)
    rq4_target = {
        "preflop": max(1, int(args.rq4_total * 0.35)),
        "flop": max(1, int(args.rq4_total * 0.35)),
        "turn": max(1, int(args.rq4_total * 0.22)),
        "river": max(1, args.rq4_total - int(args.rq4_total * 0.35) * 2 - int(args.rq4_total * 0.22)),
    }
    rq3_pool, rq4_pool = [], []
    rq3_cnt = {s: 0 for s in STREETS}
    rq4_cnt = {s: 0 for s in STREETS}

    # 워커 청크를 순차 배치로 실행하고 쿼터가 차면 중단
    cursor = 0
    batch_size = max(1, args.workers) * args.chunk_hands
    while cursor < args.max_hands:
        tasks = []
        for w in range(max(1, args.workers)):
            s0 = cursor + w * args.chunk_hands
            s1 = min(args.max_hands, s0 + args.chunk_hands)
            if s0 >= s1:
                break
            rem3 = max(rq3_target[st] - rq3_cnt[st] for st in STREETS)
            rem4 = max(rq4_target[st] - rq4_cnt[st] for st in STREETS)
            tasks.append((s0, s1, 50 if s0 > 0 else 0, args.seed, cfg_dict, rem3, rem4))
        cursor += batch_size
        if not tasks:
            break
        if args.workers <= 1:
            results = [_run_chunk(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                results = list(ex.map(_run_chunk, tasks))
        for r3, r4, _ in results:
            for item in r3:
                st = item["street"]
                if rq3_cnt[st] < rq3_target[st]:
                    rq3_cnt[st] += 1
                    rq3_pool.append(item)
            for item in r4:
                st = item["street"]
                if rq4_cnt[st] < rq4_target[st] and len(rq4_pool) < args.rq4_total:
                    rq4_cnt[st] += 1
                    rq4_pool.append(item)
        print(
            f"[progress {cursor} hands, {time.time() - t0:.1f}s] RQ3={rq3_cnt} (sum={len(rq3_pool)}) "
            f"RQ4={rq4_cnt} (sum={len(rq4_pool)})",
            flush=True,
        )
        if all(rq3_cnt[s] >= rq3_target[s] for s in STREETS) and len(rq4_pool) >= args.rq4_total:
            break

    args.out_dir.mkdir(parents=True, exist_ok=True)
    p3 = args.out_dir / "eval_set_rq3.jsonl"
    p4 = args.out_dir / "eval_set_rq4_pairs.jsonl"
    with open(p3, "w", encoding="utf-8") as f:
        for idx, item in enumerate(rq3_pool):
            item["idx"] = idx
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with open(p4, "w", encoding="utf-8") as f:
        for idx, item in enumerate(rq4_pool):
            item["idx"] = idx
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(
        f"완료 ({time.time() - t0:.1f}s): {p3} ({len(rq3_pool)}건, {p3.stat().st_size / 1e6:.2f}MB), "
        f"{p4} ({len(rq4_pool)}쌍, {p4.stat().st_size / 1e6:.2f}MB)"
    )


if __name__ == "__main__":
    main()
