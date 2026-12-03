"""RQ2 결정별 EV 손실 측정 (계획서 6.1(2): 표본 1,000개 오라클 롤아웃 평가).

eval_set_rq4_pairs.jsonl 의 1,200개 결정 지점 중 스트리트 균형 1,000개(프리플롭 320, 플롭 320,
턴 264, 리버 96)를 복원하고, 모든 합법 후보에 대해 추정 범위에서 상대 패를 뽑는 공통 난수 롤아웃
(N회)을 돌려 최선 행동 대비 엔진·팟오즈 기준선의 EV 손실(BB)과 최적 행동 적중률을 구한다.

사용:
  python scripts/eval_rq2_ev_loss.py [--n 1000] [--rollouts 80] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_llm_eval_set import deserialize_hand  # noqa: E402
from engine.config import ROOT, load_config  # noqa: E402
from engine.ev_engine import ActionEV, _kind_of, candidate_sizes  # noqa: E402
from engine.game import BB, STREETS, to_bb  # noqa: E402
from engine.learned_models import LearnedBot, make_range_model, model_dir, seat_tilt  # noqa: E402
from engine.rollout import rollout_evs  # noqa: E402


def _all_legal_action_objs(hand, hero: int, cfg) -> list[ActionEV]:
    lg = hand.legal(hero)
    me = hand.p(hero)
    to_call = lg["to_call"]
    objs: list[ActionEV] = []
    if to_call > 0:
        objs.append(ActionEV("fold", "fold", "폴드", None, 0, 0.0))
        objs.append(ActionEV("call", "call", f"콜 {to_bb(to_call)}BB", me.bet + to_call, to_call, 0.0))
    else:
        objs.append(ActionEV("check", "check", "체크", None, 0, 0.0))
    for key, label, to in candidate_sizes(hand, hero, cfg):
        cost = to - me.bet
        kind = "allin" if key == "allin" else "raise"
        objs.append(ActionEV(key, kind, label, to, cost, 0.0))
    return objs


def _eval_chunk(task: tuple) -> list[dict]:
    items, rollouts, seed, cfg_dict = task
    cfg = load_config().model_validate(cfg_dict)
    model = make_range_model(cfg.analysis)
    md = model_dir(cfg.analysis.model_dir)
    base_bot = LearnedBot(md)
    out = []
    for it in items:
        hand, stats = deserialize_hand(it["hand_snap"])
        model.stats = stats
        opps = [s for s in hand.in_hand_seats() if s != 0]
        ranges = {s: model.estimate(hand, s, dead=list(hand.p(0).hole)) for s in opps}
        bots = {p.seat: base_bot for p in hand.players}
        if cfg.analysis.rollout_tilt:
            bots.update({s: LearnedBot(md, tilt=seat_tilt(stats, s)) for s in ranges})
        cands = _all_legal_action_objs(hand, 0, cfg)
        rng = random.Random(seed + int(it["idx"]))
        evs, _, done = rollout_evs(hand, 0, ranges, cands, rollouts, rng, bots)
        ev_map = {c.key: e / BB for c, e in zip(cands, evs)}
        best_key = max(ev_map, key=lambda k: ev_map[k])
        best_ev = ev_map[best_key]
        eng_key = it["orig"]["engine_action"]
        po_key = it["orig"]["opinion_action"]
        eng_ev = ev_map.get(eng_key, best_ev)
        po_ev = ev_map.get(po_key, best_ev)
        out.append({
            "id": it["id"],
            "street": it["street"],
            "done": done,
            "best_key": best_key,
            "eng_key": eng_key,
            "po_key": po_key,
            "engine_loss_bb": round(best_ev - eng_ev, 4),
            "potodds_loss_bb": round(best_ev - po_ev, 4),
            "mean_loss_bb": round(best_ev - sum(ev_map.values()) / len(ev_map), 4),
            "engine_top1": eng_key == best_key,
            "potodds_top1": po_key == best_key,
            "engine_kind_match": _kind_of(eng_key) == _kind_of(best_key),
            "potodds_kind_match": _kind_of(po_key) == _kind_of(best_key),
        })
    return out


def _mean_ci(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(n - 1, 1))
    return round(m, 4), round(1.96 * sd / math.sqrt(n), 4)


def _agg(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    el = [r["engine_loss_bb"] for r in rows]
    pl = [r["potodds_loss_bb"] for r in rows]
    ml = [r["mean_loss_bb"] for r in rows]
    diff = [p - e for p, e in zip(pl, el)]
    em, eci = _mean_ci(el)
    pm, pci = _mean_ci(pl)
    mm, _ = _mean_ci(ml)
    dm, dci = _mean_ci(diff)
    return {
        "n": n,
        "engine_ev_loss_bb": em,
        "engine_ev_loss_ci95": eci,
        "potodds_ev_loss_bb": pm,
        "potodds_ev_loss_ci95": pci,
        "uniform_random_ev_loss_bb": mm,
        "potodds_minus_engine_loss_bb": dm,
        "diff_ci95": dci,
        "engine_top1_rate": round(sum(r["engine_top1"] for r in rows) / n, 4),
        "potodds_top1_rate": round(sum(r["potodds_top1"] for r in rows) / n, 4),
        "engine_kind_match_rate": round(sum(r["engine_kind_match"] for r in rows) / n, 4),
        "potodds_kind_match_rate": round(sum(r["potodds_kind_match"] for r in rows) / n, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", type=Path, default=ROOT / "results" / "eval_set_rq4_pairs.jsonl")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--rollouts", type=int, default=80)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "rq2_ev_loss_1000.json")
    args = ap.parse_args()

    by_st = defaultdict(list)
    with open(args.eval_set, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                it = json.loads(ln)
                by_st[it["street"]].append(it)
    # 1,000개 균형 배분: river/turn 전부 + 나머지 preflop/flop 균등
    picked = []
    if args.n >= 1000 and len(by_st["river"]) + len(by_st["turn"]) < args.n:
        picked.extend(by_st["river"])
        picked.extend(by_st["turn"])
        rem = args.n - len(picked)
        picked.extend(by_st["flop"][: rem // 2])
        picked.extend(by_st["preflop"][: args.n - len(picked)])
    else:
        per = max(1, args.n // 4)
        for s in STREETS:
            picked.extend(by_st[s][:per])
        picked = picked[: args.n]

    cfg = load_config()
    cfg_dict = cfg.model_dump()
    t0 = time.time()
    n_w = max(1, args.workers)
    chunks = [picked[i::n_w] for i in range(n_w) if picked[i::n_w]]
    tasks = [(ch, args.rollouts, args.seed, cfg_dict) for ch in chunks]
    print(f"RQ2 결정별 EV 손실 측정 시작: {len(picked)}건 · rollouts={args.rollouts} · workers={n_w}", flush=True)
    if n_w <= 1:
        rows = [r for t in tasks for r in _eval_chunk(t)]
    else:
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            rows = [r for res in ex.map(_eval_chunk, tasks) for r in res]

    report = {
        "n_decisions": len(rows),
        "rollouts_per_action": args.rollouts,
        "elapsed_s": round(time.time() - t0, 1),
        "all": _agg(rows),
        "by_street": {s: _agg([r for r in rows if r["street"] == s]) for s in STREETS},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    a = report["all"]
    print(f"완료 ({report['elapsed_s']}s) → {args.out}")
    print(f"  전체: engine={a['engine_ev_loss_bb']}BB (±{a['engine_ev_loss_ci95']}), "
          f"potodds={a['potodds_ev_loss_bb']}BB (±{a['potodds_ev_loss_ci95']}), "
          f"차이={a['potodds_minus_engine_loss_bb']:+.4f}BB (±{a['diff_ci95']})")
    for s in STREETS:
        d = report["by_street"][s]
        print(f"  {s:8s} n={d['n']:3d} engine={d['engine_ev_loss_bb']:.3f}BB  potodds={d['potodds_ev_loss_bb']:.3f}BB  "
              f"diff={d['potodds_minus_engine_loss_bb']:+.3f}BB  top1={d['engine_top1_rate']:.1%} vs {d['potodds_top1_rate']:.1%}")


if __name__ == "__main__":
    main()
