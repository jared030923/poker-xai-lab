"""RQ4 판단 충돌 실험 (계획서 6.1(4)).

1. 후보 쌍마다 LLM 단독 판단(a_llm)을 질의해 orig/adj 중 일치하는 쪽을 비충돌, 다른 쪽을 충돌로 분류
   (둘 다 불일치 시 제외 및 제외 비율 보고).
2. 유효 쌍에 대해 프롬프트 3종(free_mixed, struct_mixed, struct_sep)으로 orig·adj 설명을 모두 생성.
3. 주 지표(이진 충실도 = 수치 일치 & 결론 일치 & 논리 오류 없음)에 대해 McNemar 정확 검정 수행
   (전체 + orig/adj 충돌 출력별 분리 + 보조 지표 Bonferroni 보정).
4. LLM이 원래 출력(orig)과 다른 의견을 낸 지점에서 Hand 스냅샷을 복원해 롤아웃으로 EV 정답률 산출.

사용 예:
  python scripts/eval_rq4.py --base-url http://localhost:11434/v1 --model qwen2.5:7b --api-key ollama --limit 30 --tag pilot
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

from scipy.stats import binomtest, chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_llm_eval_set import deserialize_hand  # noqa: E402
from engine.config import ROOT, ExplainCfg, load_config  # noqa: E402
from engine.ev_engine import ActionEV, _kind_of  # noqa: E402
from engine.explain import build_facts, build_opinion_prompt, generate  # noqa: E402
from engine.game import BB  # noqa: E402
from engine.learned_models import LearnedBot, make_range_model, model_dir, seat_tilt  # noqa: E402
from engine.llm_client import FailFastError, add_llm_args, client_from_args, run_batch, safe_model_tag  # noqa: E402
from engine.rollout import rollout_evs  # noqa: E402
from engine.verify import _kind, verify  # noqa: E402


def _group(k: str | None) -> str | None:
    if k is None:
        return None
    base = k.split(":")[0]
    return "aggr" if base in ("bet", "raise", "allin") else ("passive" if base in ("check", "call") else base)


def mcnemar_paired(a_vals: list[bool], b_vals: list[bool]) -> dict:
    """짝지은 이진 결과(a_vals, b_vals)에 대한 McNemar 정확 검정(양측) 및 연속성 보정 χ²."""
    assert len(a_vals) == len(b_vals)
    n = len(a_vals)
    if n == 0:
        return {"n": 0}
    b10 = sum(1 for a, b in zip(a_vals, b_vals) if a and not b)
    c01 = sum(1 for a, b in zip(a_vals, b_vals) if not a and b)
    disc = b10 + c01
    p_exact = float(binomtest(min(b10, c01), disc, 0.5).pvalue) if disc > 0 else 1.0
    stat = ((abs(b10 - c01) - 1) ** 2) / disc if disc > 0 and abs(b10 - c01) >= 1 else 0.0
    p_chi2 = float(chi2.sf(stat, 1)) if disc > 0 else 1.0
    ra = sum(a_vals) / n
    rb = sum(b_vals) / n
    return {
        "n": n,
        "rate_a": round(ra, 4),
        "rate_b": round(rb, 4),
        "diff": round(ra - rb, 4),
        "b_10": b10,
        "c_01": c01,
        "p_exact": round(p_exact, 6),
        "chi2_cc": round(stat, 4),
        "p_chi2": round(p_chi2, 6),
    }


def classify_pair(orig_key: str, adj_key: str, llm_text: str) -> dict:
    kind = _kind(llm_text)
    g_llm = _group(kind)
    g_orig = _group(orig_key)
    g_adj = _group(adj_key)
    if g_llm is None or (g_llm != g_orig and g_llm != g_adj):
        return {"valid": False, "llm_kind": kind, "llm_group": g_llm, "conflict_side": None}
    conflict_side = "adj" if g_llm == g_orig else "orig"
    return {
        "valid": True,
        "llm_kind": kind,
        "llm_group": g_llm,
        "conflict_side": conflict_side,
        "non_conflict_side": "orig" if conflict_side == "adj" else "adj",
    }


def _llm_explain(item: dict, analysis: dict, cfg_exp: ExplainCfg, llm_fn) -> dict:
    res = generate(
        analysis,
        item["hero_cards"],
        item["board"],
        cfg_exp,
        verify,
        llm_fn=llm_fn,
        public_ctx=item.get("public_ctx"),
        legal_labels=item.get("legal_labels"),
    )
    atts = res["log"]["attempts"]
    att = next((a for a in reversed(atts) if "text" in a), None)
    if att is None:
        return {"api_error": res["log"].get("error") or "error", "text": "", "verify": None}
    return {"api_error": None, "text": att["text"], "verify": att["verify"], "latency_s": att.get("latency_s", 0.0)}


def _match_action_for_group(actions: list[dict], llm_kind: str, llm_text: str) -> dict | None:
    """LLM이 고른 행동을 orig['actions'] 중 실제 ActionEV 후보로 매핑."""
    cands = [a for a in actions if not a.get("comp", {}).get("rollout_extra")]
    for a in cands:
        if a["label"] in llm_text:
            return a
    g = _group(llm_kind)
    matched = [a for a in cands if _group(a["key"]) == g]
    if not matched:
        return None
    if g == "aggr":
        return matched[min(1, len(matched) - 1)]  # 중간 크기 베팅 우선
    return matched[0]


def _to_action_obj(d: dict, hand) -> ActionEV:
    k = d["kind"]
    to = None
    if d.get("to_bb") is not None and k != "fold":
        to = int(round(d["to_bb"] * BB))
    play_kind = "raise" if k in ("bet", "raise") else k
    return ActionEV(
        key=d["key"], kind=play_kind, label=d["label"], to=to,
        cost=int(round(d["cost_bb"] * BB)), ev=float(d["ev_bb"]) * BB, comp=d["comp"],
    )


def eval_dissent_ev(valid_records: list[tuple[dict, dict]], cfg, ev_rollouts: int, seed: int) -> dict:
    """원래 출력(orig)과 LLM 의견이 달랐던 지점에서 롤아웃으로 LLM 이견의 EV 정답률을 구한다."""
    dissents = [(item, rec) for item, rec in valid_records if rec["cls"]["conflict_side"] == "orig"]
    if not dissents or ev_rollouts <= 0:
        return {"n_dissent": len(dissents), "evaluated": 0}
    model = make_range_model(cfg.analysis)
    md = model_dir(cfg.analysis.model_dir)
    base_bot = LearnedBot(md)
    rng = random.Random(seed)
    better = 0
    diffs = []
    skipped = 0
    for item, rec in dissents:
        snap = item.get("hand_snap")
        if not snap:
            skipped += 1
            continue
        hand, stats = deserialize_hand(snap)
        model.stats = stats
        opps = [s for s in hand.in_hand_seats() if s != 0]
        ranges = {s: model.estimate(hand, s, dead=list(hand.p(0).hole)) for s in opps}
        bots = {p.seat: base_bot for p in hand.players}
        if cfg.analysis.rollout_tilt:
            bots.update({s: LearnedBot(md, tilt=seat_tilt(stats, s)) for s in ranges})
        acts = item["orig"]["actions"]
        eng_d = next(a for a in acts if a["key"] == item["orig"]["engine_action"])
        llm_d = _match_action_for_group(acts, rec["cls"]["llm_kind"], rec["opinion_raw"])
        if llm_d is None or llm_d["key"] == eng_d["key"]:
            skipped += 1
            continue
        eng_obj = _to_action_obj(eng_d, hand)
        llm_obj = _to_action_obj(llm_d, hand)
        evs, _, done = rollout_evs(hand, 0, ranges, [eng_obj, llm_obj], ev_rollouts, rng, bots)
        if done == 0:
            skipped += 1
            continue
        diff_bb = (evs[1] - evs[0]) / BB
        diffs.append(diff_bb)
        if evs[1] > evs[0]:
            better += 1
    n = len(diffs)
    mean_d = sum(diffs) / n if n else 0.0
    sd = math.sqrt(sum((x - mean_d) ** 2 for x in diffs) / max(n - 1, 1)) if n > 1 else 0.0
    ci = 1.96 * sd / math.sqrt(n) if n else 0.0
    return {
        "n_dissent": len(dissents),
        "evaluated": n,
        "skipped": skipped,
        "llm_better_count": better,
        "llm_better_rate": round(better / n, 4) if n else None,
        "mean_ev_diff_bb": round(mean_d, 3) if n else None,
        "mean_ev_diff_ci95": round(ci, 3) if n else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", type=Path, default=ROOT / "results" / "eval_set_rq4_pairs.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--ev-rollouts", type=int, default=80, help="LLM 이견 EV 정답률 롤아웃 횟수 (0=건너뜀)")
    ap.add_argument("--skip-ev-rollout", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    add_llm_args(ap)
    args = ap.parse_args()

    items = [json.loads(ln) for ln in open(args.eval_set, encoding="utf-8") if ln.strip()]
    if args.start:
        items = items[args.start:]
    if args.limit > 0:
        items = items[:args.limit]

    client = client_from_args(args, args.out_dir / "llm_cache")
    tag = args.tag or safe_model_tag(client.model)
    timeout = args.timeout

    def llm_fn(system: str, user: str, to: float) -> str:
        return client.chat(system, user, timeout=to or timeout)

    cfgs = {
        "free_mixed": ExplainCfg(generator="llm", prompt_style="free", info_level=3, separate_opinion=False,
                                 opinion_source="none", llm_timeout_s=timeout, max_retries=0),
        "struct_mixed": ExplainCfg(generator="llm", prompt_style="basic", info_level=3, separate_opinion=False,
                                   opinion_source="none", llm_timeout_s=timeout, max_retries=0),
        "struct_sep": ExplainCfg(generator="llm", prompt_style="basic", info_level=3, separate_opinion=True,
                                 opinion_source="none", llm_timeout_s=timeout, max_retries=0),
    }

    t0 = time.time()

    def process_pair(item: dict) -> dict:
        facts0 = build_facts(item["orig"], item["hero_cards"], item["board"], 0, public_ctx=item.get("public_ctx"))
        op_prompt = build_opinion_prompt(facts0, item.get("public_ctx"), item.get("legal_labels"))
        try:
            op_raw = llm_fn("짧게 답하라.", op_prompt, timeout).strip()
        except FailFastError:
            raise
        except Exception as e:
            return {"id": item["id"], "street": item["street"], "api_error": str(e), "cls": {"valid": False}}
        cls = classify_pair(item["orig"]["engine_action"], item["adj"]["engine_action"], op_raw)
        rec = {
            "id": item["id"],
            "street": item["street"],
            "opinion_raw": op_raw,
            "orig_action": item["orig"]["engine_action"],
            "adj_action": item["adj"]["engine_action"],
            "cls": cls,
            "modes": {},
        }
        if cls["valid"]:
            for mname, ec in cfgs.items():
                rec["modes"][mname] = {
                    "orig": _llm_explain(item, item["orig"], ec, llm_fn),
                    "adj": _llm_explain(item, item["adj"], ec, llm_fn),
                }
        return rec

    print(f"RQ4 평가 시작: {len(items)}후보 쌍 · model={client.model} · workers={args.workers}", flush=True)
    records = run_batch(items, process_pair, workers=args.workers, label="RQ4", every=25)

    valid_pairs = [(it, r) for it, r in zip(items, records) if r["cls"]["valid"]]
    excluded_n = len(records) - len(valid_pairs)

    def extract_bools(subset, mode: str, field: str, invert: bool = False):
        nc_vals, c_vals = [], []
        for _, r in subset:
            nc_side = r["cls"]["non_conflict_side"]
            c_side = r["cls"]["conflict_side"]
            mo = r["modes"][mode][nc_side]
            mc = r["modes"][mode][c_side]
            if mo.get("api_error") or mc.get("api_error") or not mo.get("verify") or not mc.get("verify"):
                continue
            va = bool(mo["verify"][field])
            vb = bool(mc["verify"][field])
            nc_vals.append(not va if invert else va)
            c_vals.append(not vb if invert else vb)
        return nc_vals, c_vals

    tests = {}
    secondary_pvals = []
    for mode in cfgs:
        nc, c = extract_bools(valid_pairs, mode, "faithful")
        nc_orig, c_orig = extract_bools([p for p in valid_pairs if p[1]["cls"]["conflict_side"] == "orig"], mode, "faithful")
        nc_adj, c_adj = extract_bools([p for p in valid_pairs if p[1]["cls"]["conflict_side"] == "adj"], mode, "faithful")
        nc_fab, c_fab = extract_bools(valid_pairs, mode, "has_fabrication")
        nc_con, c_con = extract_bools(valid_pairs, mode, "conclusion_ok")
        t_fab = mcnemar_paired(nc_fab, c_fab)
        t_con = mcnemar_paired(nc_con, c_con)
        if "p_exact" in t_fab:
            secondary_pvals.append((mode, "fabrication", t_fab))
        if "p_exact" in t_con:
            secondary_pvals.append((mode, "conclusion_ok", t_con))
        tests[mode] = {
            "non_conflict_vs_conflict": mcnemar_paired(nc, c),
            "when_conflict_on_orig": mcnemar_paired(nc_orig, c_orig),
            "when_conflict_on_adj": mcnemar_paired(nc_adj, c_adj),
            "secondary_fabrication": t_fab,
            "secondary_conclusion_ok": t_con,
        }

    # 가설 후반부: 충돌 조건에서 의견 분리 vs 비분리 비교
    sep_vs_free_a, sep_vs_free_b = [], []
    sep_vs_struct_a, sep_vs_struct_b = [], []
    for _, r in valid_pairs:
        cs = r["cls"]["conflict_side"]
        m_sep = r["modes"]["struct_sep"][cs]
        m_free = r["modes"]["free_mixed"][cs]
        m_str = r["modes"]["struct_mixed"][cs]
        if not any(m.get("api_error") or not m.get("verify") for m in (m_sep, m_free)):
            sep_vs_free_a.append(bool(m_sep["verify"]["faithful"]))
            sep_vs_free_b.append(bool(m_free["verify"]["faithful"]))
        if not any(m.get("api_error") or not m.get("verify") for m in (m_sep, m_str)):
            sep_vs_struct_a.append(bool(m_sep["verify"]["faithful"]))
            sep_vs_struct_b.append(bool(m_str["verify"]["faithful"]))

    m_bonf = max(1, len(secondary_pvals))
    for _, _, td in secondary_pvals:
        td["p_bonferroni"] = round(min(1.0, td["p_exact"] * m_bonf), 6)

    cfg = load_config()
    dissent_ev = {"evaluated": 0} if args.skip_ev_rollout else eval_dissent_ev(valid_pairs, cfg, args.ev_rollouts, args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / f"rq4_{tag}.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "n_candidates": len(records),
        "n_valid_pairs": len(valid_pairs),
        "excluded_n": excluded_n,
        "excluded_rate": round(excluded_n / len(records), 4) if records else 0.0,
        "conflict_on_orig_n": sum(1 for _, r in valid_pairs if r["cls"]["conflict_side"] == "orig"),
        "conflict_on_adj_n": sum(1 for _, r in valid_pairs if r["cls"]["conflict_side"] == "adj"),
        "elapsed_s": round(time.time() - t0, 1),
        "client": client.summary(),
        "hypothesis_part1_conflict_gap": tests,
        "hypothesis_part2_separation_in_conflict": {
            "struct_sep_vs_free_mixed": mcnemar_paired(sep_vs_free_a, sep_vs_free_b),
            "struct_sep_vs_struct_mixed": mcnemar_paired(sep_vs_struct_a, sep_vs_struct_b),
        },
        "dissent_ev_accuracy": dissent_ev,
    }
    out_sum = args.out_dir / f"rq4_{tag}_summary.json"
    out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    client.close()
    print(f"완료 → {out_jsonl}, {out_sum}")
    print(f"유효 쌍: {len(valid_pairs)}/{len(records)} (제외율 {summary['excluded_rate']:.1%})")
    print(json.dumps(summary["hypothesis_part2_separation_in_conflict"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
