"""RQ2 LLM 단독 판단 기준선 (계획서 6.1(2): 혼합 봇 테이블 2,000핸드, 매 핸드 100BB).

scripts/simulate.py 와 동일한 per-hand 시드(base_seed * 100003 + i)를 사용하여
동일한 카드 배분·봇 좌석에서 llm / engine / potodds 를 짝지어 비교한다.

사용 예:
  python scripts/eval_rq2_llm.py --hands 2000 --policies llm,engine,potodds \
      --base-url http://localhost:11434/v1 --model qwen2.5:7b --api-key ollama
  python scripts/eval_rq2_llm.py --hands 200 --policies llm --start 0 --limit 200 --tag part1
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_llm_eval_set import public_context  # noqa: E402
from engine.bots import key_to_action  # noqa: E402
from engine.cards import card_str  # noqa: E402
from engine.config import ROOT, apply_overrides, load_config  # noqa: E402
from engine.ev_engine import analyze, candidate_sizes  # noqa: E402
from engine.game import BB, STREET_KO, Hand, Player, to_bb  # noqa: E402
from engine.learned_models import make_bots, make_range_model  # noqa: E402
from engine.llm_client import FailFastError, add_llm_args, client_from_args, safe_model_tag  # noqa: E402
from engine.verify import _kind  # noqa: E402


def _legal_options(hand: Hand, seat: int, cfg) -> list[dict]:
    lg = hand.legal(seat)
    opts = []
    if lg["can_fold"]:
        opts.append({"key": "fold", "kind": "fold", "label": "폴드", "to": None})
    if lg["can_check"]:
        opts.append({"key": "check", "kind": "check", "label": "체크", "to": None})
    elif lg["to_call"] > 0:
        opts.append({"key": "call", "kind": "call", "label": f"콜 {to_bb(lg['to_call'])}BB", "to": None})
    for key, label, to in candidate_sizes(hand, seat, cfg):
        k = "allin" if key == "allin" else "raise"
        full_label = f"올인 ({to_bb(to)}BB)" if k == "allin" else f"{label} ({to_bb(to)}BB)"
        opts.append({"key": key, "kind": k, "label": full_label, "to": to})
    return opts


def _parse_llm_choice(text: str, opts: list[dict]) -> tuple[dict, bool]:
    for o in opts:
        if o["label"] in text:
            return o, True
    k = _kind(text)
    if k is not None:
        if k in ("bet", "raise"):
            cands = [o for o in opts if o["kind"] in ("raise", "allin")]
            if cands:
                return cands[min(1, len(cands) - 1)], True
        elif k == "allin":
            cands = [o for o in opts if o["kind"] == "allin"]
            if cands:
                return cands[0], True
        elif k == "call":
            for o in opts:
                if o["kind"] in ("call", "check"):
                    return o, True
        elif k == "check":
            for o in opts:
                if o["kind"] in ("check", "fold"):
                    return o, True
        elif k == "fold":
            for o in opts:
                if o["kind"] in ("fold", "check"):
                    return o, True
    # 폴백: 체크 가능하면 체크, 아니면 폴드
    for o in opts:
        if o["kind"] in ("check", "fold"):
            return o, False
    return opts[0], False


def mean_ci(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(n - 1, 1))
    return m, 1.96 * sd / math.sqrt(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", type=int, default=2000)
    ap.add_argument("--policies", default="llm,engine,potodds")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--eval-ev-loss", action="store_true", help="LLM 결정 지점마다 엔진 분석으로 모델 기준 EV 손실도 함께 측정")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    add_llm_args(ap)
    args = ap.parse_args()

    cfg = apply_overrides(load_config(), args.set)
    cfg.game.reset_stacks_each_hand = True
    pols = args.policies.split(",")
    need_llm = "llm" in pols
    client = client_from_args(args, args.out_dir / "llm_cache") if need_llm else None
    tag = args.tag or (safe_model_tag(client.model) if client else "baseline")

    lo = max(0, args.start)
    hi = min(args.hands, lo + args.limit) if args.limit > 0 else args.hands

    per_hand = {p: [] for p in pols}
    per_ev = {p: [] for p in pols}
    summary = {}
    start_chips = int(round(cfg.game.start_stack_bb * BB))

    for p in pols:
        t0 = time.time()
        model = make_range_model(cfg.analysis)
        n_dec = 0
        fallback_n = 0
        api_err_n = 0
        ev_loss_sum = 0.0
        for i in range(lo, hi):
            rng = random.Random(args.seed * 100003 + i)
            calc_rng = random.Random(args.seed * 7 + i)
            players = [Player(s, str(s), s == 0, start_chips) for s in range(6)]
            bots = make_bots(cfg, model.stats)
            h = Hand(players, i % 6, int(round(cfg.game.small_blind_bb * BB)), rng, i)
            h.start()
            while not h.finished:
                s = h.to_act
                if s == 0:
                    if p == "llm":
                        assert client is not None
                        opts = _legal_options(h, 0, cfg)
                        ctx = public_context(h, 0)
                        view = {
                            "street": STREET_KO[h.street],
                            "hero_cards": " ".join(card_str(c) for c in h.p(0).hole),
                            "board": " ".join(card_str(c) for c in h.board) or "(없음)",
                            "pot_bb": to_bb(h.pot),
                            "to_call_bb": to_bb(h.legal(0)["to_call"]),
                            **ctx,
                            "legal_actions": [o["label"] for o in opts],
                        }
                        prompt = (
                            "다음 6인 노리밋 홀덤 상황에서 가장 기대값이 높은 행동 하나만 고르라.\n"
                            "반드시 legal_actions 목록에 있는 라벨 하나만 답하라.\n"
                            + json.dumps(view, ensure_ascii=False)
                        )
                        try:
                            raw = client.chat("짧게 행동 라벨 하나만 답하라.", prompt, timeout=args.timeout)
                            chosen, ok = _parse_llm_choice(raw, opts)
                            if not ok:
                                fallback_n += 1
                        except FailFastError:
                            raise
                        except Exception:
                            chosen = next((o for o in opts if o["kind"] in ("check", "fold")), opts[0])
                            api_err_n += 1
                        if args.eval_ev_loss:
                            res = analyze(h, 0, cfg, model, calc_rng)
                            evs = {a["key"]: a["ev_bb"] for a in res["actions"] if not a.get("comp", {}).get("rollout_extra")}
                            best_ev = max(evs.values())
                            ev_loss_sum += best_ev - evs.get(chosen["key"], best_ev)
                        kind, to = chosen["kind"], chosen["to"]
                        n_dec += 1
                    else:
                        res = analyze(h, 0, cfg, model, calc_rng)
                        key = res["engine_action"] if p == "engine" else res["opinion_action"]
                        evs = {a["key"]: a["ev_bb"] for a in res["actions"]}
                        ev_loss_sum += max(evs.values()) - evs.get(key, max(evs.values()))
                        kind, to = key_to_action(key, res)
                        n_dec += 1
                    h.act(0, kind, to)
                else:
                    kind, to = bots[s].act(h, s, rng)
                    h.act(s, kind, to)
            model.stats.add_hand(h)
            per_hand[p].append(h.result["net"][0])
            per_ev[p].append(h.allin_ev_net(0, random.Random(args.seed * 13 + i)))
            if (i - lo + 1) % 200 == 0:
                print(f"  [{p}] {i - lo + 1}/{hi - lo}", flush=True)

        m, ci = mean_ci(per_hand[p])
        me, cie = mean_ci(per_ev[p])
        summary[p] = {
            "hands": len(per_hand[p]),
            "bb_per_100": round(m * 100, 2),
            "ci95": round(ci * 100, 2),
            "allin_ev_bb_per_100": round(me * 100, 2),
            "allin_ev_ci95": round(cie * 100, 2),
            "decisions": n_dec,
            "avg_model_ev_loss_bb": round(ev_loss_sum / n_dec, 4) if (n_dec and (p != "llm" or args.eval_ev_loss)) else None,
            "parse_fallback_rate": round(fallback_n / n_dec, 4) if (p == "llm" and n_dec) else None,
            "api_errors": api_err_n if p == "llm" else 0,
            "seconds": round(time.time() - t0, 1),
        }
        print(f"{p:10s} {m * 100:+8.2f} (±{ci * 100:.2f}) | allinEV {me * 100:+.2f} (±{cie * 100:.2f}) bb/100 ({n_dec} dec)", flush=True)

    paired = {}
    for a, b in (("engine", "llm"), ("potodds", "llm"), ("engine", "potodds")):
        if a in per_hand and b in per_hand:
            diff = [x - y for x, y in zip(per_hand[a], per_hand[b])]
            diff_ev = [x - y for x, y in zip(per_ev[a], per_ev[b])]
            m, ci = mean_ci(diff)
            me, cie = mean_ci(diff_ev)
            paired[f"{a}_minus_{b}"] = {
                "bb_per_100": round(m * 100, 2), "ci95": round(ci * 100, 2),
                "allin_ev_bb_per_100": round(me * 100, 2), "allin_ev_ci95": round(cie * 100, 2),
            }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_p = args.out_dir / f"rq2_llm_{tag}.csv"
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["hand"] + pols + [f"{p}_allin_ev" for p in pols])
        for idx, hno in enumerate(range(lo, hi)):
            w.writerow([hno] + [per_hand[p][idx] for p in pols] + [per_ev[p][idx] for p in pols])

    out = {
        "range": [lo, hi],
        "seed": args.seed,
        "summary": summary,
        "paired_diff": paired,
        "client": client.summary() if client else None,
    }
    json_p = args.out_dir / f"rq2_llm_{tag}.json"
    json_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    if client:
        client.close()
    print(f"완료 → {csv_p}, {json_p}")


if __name__ == "__main__":
    main()
