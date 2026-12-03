"""한 턴 엔진 응답 시간 벤치마크 (계획서 6.1 시연 목표: 5초 이내).

저장된 고정 평가셋(eval_set_rq4_pairs.jsonl)에서 스트리트별로 균형 추출한 지점을 복원해
analyze() 및 template 설명 생성 지연시간(평균·중앙값·p95·p99·최대·5초 이하 비율)을 실측한다.

사용:
  python scripts/bench_latency.py [--per-street 100]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_llm_eval_set import deserialize_hand  # noqa: E402
from engine.config import ROOT, load_config  # noqa: E402
from engine.ev_engine import analyze  # noqa: E402
from engine.explain import generate  # noqa: E402
from engine.game import STREETS  # noqa: E402
from engine.learned_models import make_range_model  # noqa: E402
from engine.verify import verify  # noqa: E402


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def _stats(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    s = sorted(xs)
    return {
        "n": len(s),
        "mean_ms": round(sum(s) / len(s), 1),
        "median_ms": round(_pct(s, 0.50), 1),
        "p95_ms": round(_pct(s, 0.95), 1),
        "p99_ms": round(_pct(s, 0.99), 1),
        "max_ms": round(s[-1], 1),
        "under_5s_rate": round(sum(1 for x in s if x <= 5000.0) / len(s), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", type=Path, default=ROOT / "results" / "eval_set_rq4_pairs.jsonl")
    ap.add_argument("--per-street", type=int, default=100)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "latency_bench.json")
    args = ap.parse_args()

    cfg = load_config()
    model = make_range_model(cfg.analysis)

    by_st = defaultdict(list)
    with open(args.eval_set, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            it = json.loads(ln)
            st = it["street"]
            if len(by_st[st]) < args.per_street:
                by_st[st].append(it)
            if all(len(by_st[s]) >= args.per_street for s in STREETS):
                break
    items = [it for s in STREETS for it in by_st[s]]

    # 워밍업 (모델·조회표 최초 로딩 제외)
    h0, st0 = deserialize_hand(items[0]["hand_snap"])
    model.stats = st0
    analyze(h0, 0, cfg, model, random.Random(0))

    rec_an: dict[str, list[float]] = defaultdict(list)
    rec_tot: dict[str, list[float]] = defaultdict(list)
    for idx, it in enumerate(items):
        h, stats = deserialize_hand(it["hand_snap"])
        model.stats = stats
        rng = random.Random(2026 + idx)
        t0 = time.perf_counter()
        res = analyze(h, 0, cfg, model, rng)
        t1 = time.perf_counter()
        generate(res, h.p(0).hole, h.board, cfg.explain, verify)
        t2 = time.perf_counter()
        an_ms = (t1 - t0) * 1000.0
        tot_ms = (t2 - t0) * 1000.0
        rec_an[it["street"]].append(an_ms)
        rec_tot[it["street"]].append(tot_ms)
        if (idx + 1) % 100 == 0:
            print(f"  [bench] {idx + 1}/{len(items)}", flush=True)

    all_an = [x for s in STREETS for x in rec_an[s]]
    all_tot = [x for s in STREETS for x in rec_tot[s]]
    all_summary = _stats(all_tot)
    report = {
        "config": {
            "model_set": cfg.analysis.model_set,
            "equity_sims": cfg.analysis.equity_sims,
            "ev_sims": cfg.analysis.ev_sims,
            "rollout_n": cfg.analysis.rollout_n,
            "rollout_top": cfg.analysis.rollout_top,
            "rollout_tilt": cfg.analysis.rollout_tilt,
        },
        "overall": {
            "analysis_only": _stats(all_an),
            "analysis_plus_template": all_summary,
            "llm_budget_at_p95_ms": round(5000.0 - all_summary["p95_ms"], 1),
        },
        "by_street": {
            s: {"analysis_only": _stats(rec_an[s]), "analysis_plus_template": _stats(rec_tot[s])}
            for s in STREETS if rec_tot[s]
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장 완료 → {args.out}")
    print(f"전체(n={all_summary['n']}): mean={all_summary['mean_ms']}ms, p95={all_summary['p95_ms']}ms, "
          f"max={all_summary['max_ms']}ms (LLM 여유={report['overall']['llm_budget_at_p95_ms']}ms)")
    for s in STREETS:
        d = report["by_street"][s]["analysis_plus_template"]
        print(f"  {s:8s} n={d['n']:3d} mean={d['mean_ms']:6.1f}ms p95={d['p95_ms']:6.1f}ms max={d['max_ms']:6.1f}ms")


if __name__ == "__main__":
    main()
