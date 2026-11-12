"""RQ2 배치 시뮬레이션: 엔진 1명(좌석 0) + 봇 5명, 매 핸드 100BB.

같은 시드(같은 카드 순서)로 정책별 대전을 반복하는 '짝지은 비교'로 bb/100과 95% 신뢰구간을 낸다.

예)
  python scripts/simulate.py --hands 500 --policies engine,potodds
  python scripts/simulate.py --hands 300 --set analysis.equity_sims=300 --set bots.seats.0.style=loose
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.bots import HeuristicBot, key_to_action  # noqa: E402
from engine.config import ROOT, apply_overrides, load_config  # noqa: E402
from engine.ev_engine import analyze  # noqa: E402
from engine.game import BB, Hand, Player  # noqa: E402
from engine.learned_models import make_bots, make_range_model  # noqa: E402


def make_policy(name, cfg, model, calc_rng):
    if name in ("engine", "potodds"):
        def act(hand, seat, rng):
            res = analyze(hand, seat, cfg, model, calc_rng)
            key = res["engine_action"] if name == "engine" else res["opinion_action"]
            return key_to_action(key, res), res
        return act
    if name.startswith("bot:"):  # 비교용: 봇 정책을 좌석 0에 앉힘 (예: bot:base)
        b = HeuristicBot(name[4:], 0.0)
        return lambda hand, seat, rng: (b.act(hand, seat, rng), None)
    raise ValueError(name)


def play_hand(i, base_seed, cfg, policy, model):
    rng = random.Random(base_seed * 100003 + i)
    calc_rng = random.Random(base_seed * 7 + i)
    start = int(round(cfg.game.start_stack_bb * BB))
    players = [Player(s, str(s), s == 0, start) for s in range(6)]
    bots = make_bots(cfg, model.stats)
    pol = make_policy(policy, cfg, model, calc_rng)
    h = Hand(players, i % 6, int(round(cfg.game.small_blind_bb * BB)), rng, i)
    h.start()
    ev_loss, n_dec = 0.0, 0
    while not h.finished:
        s = h.to_act
        if s == 0:
            (kind, to), res = pol(h, s, rng)
            if res is not None:
                evs = {a["key"]: a["ev_bb"] for a in res["actions"]}
                chosen = res["engine_action"] if policy == "engine" else res["opinion_action"]
                ev_loss += max(evs.values()) - evs.get(chosen, max(evs.values()))
                n_dec += 1
            h.act(s, kind, to)
        else:
            kind, to = bots[s].act(h, s, rng)
            h.act(s, kind, to)
    model.stats.add_hand(h)  # 좌석별 봇은 핸드마다 같은 스타일이라 좌석으로 성향을 이어 셈
    return h.result["net"][0], h.allin_ev_net(0, random.Random(base_seed * 13 + i)), ev_loss, n_dec


def mean_ci(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(n - 1, 1))
    return m, 1.96 * sd / math.sqrt(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", type=int, default=200)
    ap.add_argument("--policies", default="engine,potodds")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], help="설정 덮어쓰기 key=value")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tag", default="", help="결과 파일 이름에 붙일 이름표 (동시에 여러 개 돌릴 때)")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.set)
    model = make_range_model(cfg.analysis)
    pols = args.policies.split(",")
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S") + (f"-{args.tag}" if args.tag else "")
    per_hand = {p: [] for p in pols}
    per_ev = {p: [] for p in pols}  # 올인 기대값 손익: 올인 뒤 남은 보드 운을 뺀 값
    meta = {}
    for p in pols:
        t0 = time.time()
        loss = dec = 0
        for i in range(args.hands):
            net, aiev, l, d = play_hand(i, args.seed, cfg, p, model)
            per_hand[p].append(net)
            per_ev[p].append(aiev)
            loss += l
            dec += d
            if (i + 1) % 500 == 0:
                print(f"  [{p}] {i + 1}/{args.hands} 핸드", file=sys.stderr)
        m, ci = mean_ci(per_hand[p])
        me, cie = mean_ci(per_ev[p])
        meta[p] = {"bb_per_100": round(m * 100, 2), "ci95": round(ci * 100, 2),
                   "allin_ev_bb_per_100": round(me * 100, 2), "allin_ev_ci95": round(cie * 100, 2),
                   "decisions": dec, "avg_model_ev_loss_bb": round(loss / dec, 4) if dec else None,
                   "seconds": round(time.time() - t0, 1)}
        print(f"{p:10s} {m * 100:+8.2f} bb/100  (±{ci * 100:.2f}, 95% CI)  올인 기대값 {me * 100:+.2f} (±{cie * 100:.2f})"
              f"  결정 {dec}개  {meta[p]['seconds']}s")
    if len(pols) >= 2:
        a, b = pols[0], pols[1]
        diff = [x - y for x, y in zip(per_hand[a], per_hand[b])]
        m, ci = mean_ci(diff)
        meta["paired_diff"] = {"a": a, "b": b, "bb_per_100": round(m * 100, 2), "ci95": round(ci * 100, 2)}
        print(f"짝지은 차이 {a} - {b}: {m * 100:+.2f} bb/100 (±{ci * 100:.2f})")
    with open(out_dir / f"sim-{stamp}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hand"] + pols + [f"{p}_allin_ev" for p in pols])
        for i in range(args.hands):
            w.writerow([i] + [per_hand[p][i] for p in pols] + [per_ev[p][i] for p in pols])
    (out_dir / f"sim-{stamp}.json").write_text(json.dumps(
        {"hands": args.hands, "seed": args.seed, "summary": meta, "config": cfg.model_dump()},
        ensure_ascii=False, indent=1))
    print(f"→ results/sim-{stamp}.csv / .json")


if __name__ == "__main__":
    main()
