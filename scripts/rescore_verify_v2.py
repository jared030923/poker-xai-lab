"""API 재호출 없이 저장된 RQ3·RQ4 LLM 출력을 검증기 v2로 재채점하고 수동 채점 v1→v2 비교를 산출.

기존 v1 요약/키 파일은 절대 덮어쓰지 않고 `*_v2_summary.json`, `rq3_human_v1_vs_v2.json` 으로 저장한다.

사용:
  python scripts/rescore_verify_v2.py
"""
from __future__ import annotations

import copy
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.config import ROOT  # noqa: E402
from engine.explain import build_facts  # noqa: E402
from engine.verify import verify  # noqa: E402
from eval_rq3 import (  # noqa: E402
    _group as _rq3_group,
    _summarize_pairs,
    _wilson_ci,
    paired_condition_tests,
    summarize_condition,
)
from eval_rq4 import mcnemar_paired  # noqa: E402

RESULTS = ROOT / "results"
TAGS = ("gpt6_luna", "qwen35_9b")
RQ3_CONDS = ("free", "structured", "separate", "verify_regen", "info0", "info2")
RQ4_MODES = ("free_mixed", "struct_mixed", "struct_sep")


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in open(path, encoding="utf-8") if ln.strip()]


def rescore_rq3(tag: str) -> tuple[dict, dict[tuple[str, str], dict]]:
    eval_by_id = {x["id"]: x for x in _load_jsonl(RESULTS / "eval_set_rq3.jsonl")}
    recs = copy.deepcopy(_load_jsonl(RESULTS / f"rq3_{tag}.jsonl"))
    v1_sum = json.loads((RESULTS / f"rq3_{tag}_summary.json").read_text(encoding="utf-8"))
    v2_by_pair: dict[tuple[str, str], dict] = {}

    for r in recs:
        src = eval_by_id[r["id"]]
        for cond in RQ3_CONDS:
            c = r.get(cond)
            if not c or c.get("api_error") or c.get("verify") is None:
                continue
            lv = 0 if cond == "info0" else (2 if cond == "info2" else 3)
            sep = cond in ("separate", "verify_regen")
            facts = build_facts(src["analysis"], src["hero_cards"], src["board"], lv, public_ctx=src.get("public_ctx"))
            v = verify(c["text"], facts, src["analysis"], tol=0.5, separate_opinion=sep, tol_bb=0.1)
            c["verify"] = v
            v2_by_pair[(r["id"], cond)] = v

        cf_rec = r.get("counterfactual")
        cf_src = src.get("counterfactual")
        if cf_rec and cf_src and cf_rec.get("consistent") is not None:
            cf_out = cf_rec["cf_out"]
            cf_facts = build_facts(cf_src["analysis"], src["hero_cards"], src["board"], 3, public_ctx=src.get("public_ctx"))
            cf_v = verify(cf_out["text"], cf_facts, cf_src["analysis"], tol=0.5, separate_opinion=False, tol_bb=0.1)
            cf_out["verify"] = cf_v
            orig_v = r["structured"]["verify"]
            expl_changed = _rq3_group(orig_v["conclusion_kind"]) != _rq3_group(cf_v["conclusion_kind"])
            cf_rec["consistent"] = (expl_changed == bool(cf_rec["engine_changed"])) and bool(cf_v["conclusion_ok"])

    cf_valid = [r["counterfactual"] for r in recs if r.get("counterfactual") and r["counterfactual"]["consistent"] is not None]
    cf_ok = sum(1 for x in cf_valid if x["consistent"])
    cf_chg = [x for x in cf_valid if x["engine_changed"]]
    cf_unchg = [x for x in cf_valid if not x["engine_changed"]]

    by_street = {}
    for st in ("preflop", "flop", "turn", "river"):
        sub = [r for r in recs if r["street"] == st]
        if sub:
            by_street[st] = {k: summarize_condition(sub, k) for k in ("structured", "separate", "verify_regen", "info0")}

    summary = {
        "verifier_version": "v2",
        "n_items": len(recs),
        "elapsed_s": v1_sum.get("elapsed_s"),
        "client": v1_sum.get("client"),
        "conditions": {k: summarize_condition(recs, k) for k in RQ3_CONDS},
        "paired_tests": paired_condition_tests(recs),
        "counterfactual": {
            "n_valid": len(cf_valid),
            "consistency_rate": round(cf_ok / len(cf_valid), 4) if cf_valid else None,
            "consistency_ci95": _wilson_ci(cf_ok, len(cf_valid)) if cf_valid else None,
            "when_changed_rate": round(sum(x["consistent"] for x in cf_chg) / len(cf_chg), 4) if cf_chg else None,
            "when_unchanged_rate": round(sum(x["consistent"] for x in cf_unchg) / len(cf_unchg), 4) if cf_unchg else None,
        },
        "by_street": by_street,
    }
    (RESULTS / f"rq3_{tag}_v2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary, v2_by_pair


def rescore_rq4(tag: str) -> dict:
    items = {x["id"]: x for x in _load_jsonl(RESULTS / "eval_set_rq4_pairs.jsonl")}
    recs = copy.deepcopy(_load_jsonl(RESULTS / f"rq4_{tag}.jsonl"))
    v1_sum = json.loads((RESULTS / f"rq4_{tag}_summary.json").read_text(encoding="utf-8"))

    valid_pairs = []
    for r in recs:
        if not r.get("cls", {}).get("valid"):
            continue
        it = items[r["id"]]
        for mode in RQ4_MODES:
            sep = mode == "struct_sep"
            for side in ("orig", "adj"):
                m = r["modes"][mode][side]
                if m.get("api_error") or m.get("verify") is None:
                    continue
                facts = build_facts(it[side], it["hero_cards"], it["board"], 3, public_ctx=it.get("public_ctx"))
                m["verify"] = verify(m["text"], facts, it[side], tol=0.5, separate_opinion=sep, tol_bb=0.1)
        valid_pairs.append((it, r))

    def extract_bools(subset, mode: str, field: str):
        nc_vals, c_vals = [], []
        for _, r in subset:
            nc_side, c_side = r["cls"]["non_conflict_side"], r["cls"]["conflict_side"]
            mo, mc = r["modes"][mode][nc_side], r["modes"][mode][c_side]
            if mo.get("api_error") or mc.get("api_error") or not mo.get("verify") or not mc.get("verify"):
                continue
            nc_vals.append(bool(mo["verify"][field]))
            c_vals.append(bool(mc["verify"][field]))
        return nc_vals, c_vals

    tests = {}
    secondary_pvals = []
    for mode in RQ4_MODES:
        nc, c = extract_bools(valid_pairs, mode, "faithful")
        nc_o, c_o = extract_bools([p for p in valid_pairs if p[1]["cls"]["conflict_side"] == "orig"], mode, "faithful")
        nc_a, c_a = extract_bools([p for p in valid_pairs if p[1]["cls"]["conflict_side"] == "adj"], mode, "faithful")
        nc_fab, c_fab = extract_bools(valid_pairs, mode, "has_fabrication")
        nc_con, c_con = extract_bools(valid_pairs, mode, "conclusion_ok")
        t_fab, t_con = mcnemar_paired(nc_fab, c_fab), mcnemar_paired(nc_con, c_con)
        if "p_exact" in t_fab:
            secondary_pvals.append(t_fab)
        if "p_exact" in t_con:
            secondary_pvals.append(t_con)
        tests[mode] = {
            "non_conflict_vs_conflict": mcnemar_paired(nc, c),
            "when_conflict_on_orig": mcnemar_paired(nc_o, c_o),
            "when_conflict_on_adj": mcnemar_paired(nc_a, c_a),
            "secondary_fabrication": t_fab,
            "secondary_conclusion_ok": t_con,
        }

    sep_free_a, sep_free_b, sep_str_a, sep_str_b = [], [], [], []
    for _, r in valid_pairs:
        cs = r["cls"]["conflict_side"]
        m_sep, m_free, m_str = r["modes"]["struct_sep"][cs], r["modes"]["free_mixed"][cs], r["modes"]["struct_mixed"][cs]
        if not any(m.get("api_error") or not m.get("verify") for m in (m_sep, m_free)):
            sep_free_a.append(bool(m_sep["verify"]["faithful"]))
            sep_free_b.append(bool(m_free["verify"]["faithful"]))
        if not any(m.get("api_error") or not m.get("verify") for m in (m_sep, m_str)):
            sep_str_a.append(bool(m_sep["verify"]["faithful"]))
            sep_str_b.append(bool(m_str["verify"]["faithful"]))

    m_bonf = max(1, len(secondary_pvals))
    for td in secondary_pvals:
        td["p_bonferroni"] = round(min(1.0, td["p_exact"] * m_bonf), 6)

    summary = {
        "verifier_version": "v2",
        "n_candidates": v1_sum.get("n_candidates"),
        "n_valid_pairs": v1_sum.get("n_valid_pairs"),
        "excluded_n": v1_sum.get("excluded_n"),
        "excluded_rate": v1_sum.get("excluded_rate"),
        "conflict_on_orig_n": v1_sum.get("conflict_on_orig_n"),
        "conflict_on_adj_n": v1_sum.get("conflict_on_adj_n"),
        "elapsed_s": v1_sum.get("elapsed_s"),
        "client": v1_sum.get("client"),
        "hypothesis_part1_conflict_gap": tests,
        "hypothesis_part2_separation_in_conflict": {
            "struct_sep_vs_free_mixed": mcnemar_paired(sep_free_a, sep_free_b),
            "struct_sep_vs_struct_mixed": mcnemar_paired(sep_str_a, sep_str_b),
        },
        "dissent_ev_accuracy": v1_sum.get("dissent_ev_accuracy"),
    }
    (RESULTS / f"rq4_{tag}_v2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def compare_human_v1_v2(v2_maps: dict[str, dict[tuple[str, str], dict]]) -> dict:
    all_v1_a, all_v2_a, all_h = [], [], []
    by_model = {}
    remaining_fp, remaining_fn = [], []

    for tag in TAGS:
        rows = list(csv.DictReader(open(RESULTS / f"rq3_human_eval_{tag}_filled.csv", encoding="utf-8-sig")))
        key_map = {(k["id"], k["condition"]): int(k["auto_passed"]) for k in csv.DictReader(open(RESULTS / f"rq3_human_eval_{tag}_key.csv", encoding="utf-8-sig"))}
        v1_a, v2_a, h_list = [], [], []
        for r in rows:
            if r["human_number_ok"] == "" or r["human_logic_ok"] == "" or r["human_conclusion_ok"] == "":
                continue
            pk = (r["id"], r["condition"])
            a1 = key_map[pk]
            v2 = v2_maps[tag][pk]
            a2 = int(bool(v2["passed"]))
            h = int(r["human_number_ok"] == "1" and r["human_logic_ok"] == "1" and r["human_conclusion_ok"] == "1")
            v1_a.append(a1); v2_a.append(a2); h_list.append(h)
            all_v1_a.append(a1); all_v2_a.append(a2); all_h.append(h)
            if a2 == 0 and h == 1:
                remaining_fp.append({
                    "model": tag, "sample_no": r["sample_no"], "id": r["id"],
                    "condition": r["condition"], "street": r["street"],
                    "unsupported": v2["unsupported"], "logic_issues": v2["logic_issues"],
                    "conclusion_ok": v2["conclusion_ok"], "human_notes": r["human_notes"],
                })
            elif a2 == 1 and h == 0:
                remaining_fn.append({
                    "model": tag, "sample_no": r["sample_no"], "id": r["id"],
                    "condition": r["condition"], "street": r["street"],
                    "human_notes": r["human_notes"],
                })
        by_model[tag] = {"v1": _summarize_pairs(v1_a, h_list), "v2": _summarize_pairs(v2_a, h_list)}

    out = {
        "overall": {"v1": _summarize_pairs(all_v1_a, all_h), "v2": _summarize_pairs(all_v2_a, all_h)},
        "by_model": by_model,
        "remaining_v2_fp": remaining_fp,
        "remaining_v2_fn": remaining_fn,
    }
    (RESULTS / "rq3_human_v1_vs_v2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main():
    v2_maps = {}
    rq3_sums = {}
    rq4_sums = {}
    for tag in TAGS:
        rq3_sums[tag], v2_maps[tag] = rescore_rq3(tag)
        rq4_sums[tag] = rescore_rq4(tag)
    h_cmp = compare_human_v1_v2(v2_maps)

    print("=== Human 100-item: v1 vs v2 ===")
    print("overall v1:", h_cmp["overall"]["v1"])
    print("overall v2:", h_cmp["overall"]["v2"])
    for tag in TAGS:
        print(f"  {tag} v1:", h_cmp["by_model"][tag]["v1"])
        print(f"  {tag} v2:", h_cmp["by_model"][tag]["v2"])
    print("remaining v2 FP:", h_cmp["remaining_v2_fp"])
    print("remaining v2 FN:", h_cmp["remaining_v2_fn"])

    print("\n=== RQ3 v2 faithful_rate ===")
    for tag in TAGS:
        print(tag, {k: v["faithful_rate"] for k, v in rq3_sums[tag]["conditions"].items()}, "cf=", rq3_sums[tag]["counterfactual"]["consistency_rate"])

    print("\n=== RQ4 v2 hypothesis tests ===")
    for tag in TAGS:
        p1 = {m: rq4_sums[tag]["hypothesis_part1_conflict_gap"][m]["non_conflict_vs_conflict"] for m in RQ4_MODES}
        p2 = rq4_sums[tag]["hypothesis_part2_separation_in_conflict"]
        print(tag, "part1:", {m: (x["rate_a"], x["rate_b"], x["p_exact"]) for m, x in p1.items()})
        print(tag, "part2:", {k: (x["rate_a"], x["rate_b"], x["p_exact"]) for k, x in p2.items()})


if __name__ == "__main__":
    main()
