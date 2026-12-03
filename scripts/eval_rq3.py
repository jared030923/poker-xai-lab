"""RQ3 설명 충실도 배치 평가 · 수동 채점표 내보내기/집계.

실험 축 (계획서 6.1(3)):
1. 프롬프트 4종 (info_level=3):
   - free         : 자유 설명형 (separate_opinion=False, max_retries=0)
   - structured   : 구조화 basic (separate_opinion=False, max_retries=0)
   - separate     : 구조화 + 의견 분리 (separate_opinion=True, max_retries=0)
   - verify_regen : 구조화 + 의견 분리 + 검증 지적 기반 재생성 (max_retries=2)
2. 정보량 3단계 (prompt_style=basic, separate_opinion=False, max_retries=0):
   - level 0 : 상황 + 엔진 결론만 (수치 미제공 → 근거 생성률 측정)
   - level 2 : + 승률·팟오즈·행동별 EV·폴드 확률
   - level 3 : + 상대 범위 요약·성향 (위 structured 재사용)
3. 바꿔보기 일관성 (structured, 최대 500쌍):
   - 승률/폴드 확률 교란 시 엔진 결론 변화에 맞춰 설명 결론도 바뀌는지 측정

주의: LLM 호출 실패/검증 실패 시 템플릿으로 대체하지 않고 실제 LLM 출력(attempt[0], attempt[-1])만 채점한다.

사용 예:
  python scripts/eval_rq3.py --base-url http://localhost:11434/v1 --model qwen2.5:7b --api-key ollama --limit 30 --tag pilot
  python scripts/eval_rq3.py --export-human results/rq3_human_eval_100.csv --input results/rq3_qwen2.5_7b.jsonl
  python scripts/eval_rq3.py --score-human results/rq3_human_eval_100_filled.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

from scipy.stats import binomtest, chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.config import ROOT, ExplainCfg  # noqa: E402
from engine.ev_engine import _kind_of  # noqa: E402
from engine.explain import build_facts, build_prompt, generate  # noqa: E402
from engine.llm_client import FailFastError, add_llm_args, client_from_args, run_batch, safe_model_tag  # noqa: E402
from engine.verify import verify  # noqa: E402


def _group(k: str | None) -> str | None:
    return "aggr" if k in ("bet", "raise", "allin") else k


def _wilson_ci(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.96
    p = k / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return [round(max(0.0, cen - half), 4), round(min(1.0, cen + half), 4)]


def _run_llm_explain(item: dict, cfg_exp: ExplainCfg, llm_fn) -> dict:
    """템플릿 대체 없이 순수 LLM 응답(attempts)을 기록한다."""
    res = generate(
        item["analysis"],
        item["hero_cards"],
        item["board"],
        cfg_exp,
        verify,
        llm_fn=llm_fn,
        public_ctx=item.get("public_ctx"),
        legal_labels=item.get("legal_labels"),
    )
    atts = res["log"]["attempts"]
    final_att = None
    for a in reversed(atts):
        if "text" in a:
            final_att = a
            break
    if final_att is None:
        return {
            "api_error": res["log"].get("error") or "empty_attempts",
            "text": "",
            "verify": None,
            "attempts": len(atts),
            "latency_s": sum(a.get("latency_s", 0.0) for a in atts),
        }
    return {
        "api_error": None,
        "text": final_att["text"],
        "verify": final_att["verify"],
        "attempts": len(atts),
        "latency_s": round(sum(a.get("latency_s", 0.0) for a in atts), 3),
        "attempt0_passed": bool(atts[0].get("ok")),
    }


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


def paired_condition_tests(records: list[dict]) -> dict:
    """동일 결정 지점에서 프롬프트·정보량 조건 쌍 간 McNemar + Bonferroni 검정."""
    pairs = [
        ("structured_vs_free", "structured", "free"),
        ("separate_vs_structured", "separate", "structured"),
        ("verify_regen_vs_separate", "verify_regen", "separate"),
        ("verify_regen_vs_free", "verify_regen", "free"),
        ("info2_vs_info0", "info2", "info0"),
        ("info3_vs_info2", "structured", "info2"),
        ("info3_vs_info0", "structured", "info0"),
    ]
    out: dict[str, dict] = {}
    all_tests: list[dict] = []
    for label, ka, kb in pairs:
        fa, fb, ha, hb = [], [], [], []
        for r in records:
            ca, cb = r.get(ka), r.get(kb)
            if not ca or not cb or ca.get("api_error") or cb.get("api_error"):
                continue
            va, vb = ca.get("verify"), cb.get("verify")
            if not va or not vb:
                continue
            fa.append(bool(va["faithful"]))
            fb.append(bool(vb["faithful"]))
            ha.append(bool(va["has_fabrication"]))
            hb.append(bool(vb["has_fabrication"]))
        tf = mcnemar_paired(fa, fb)
        th = mcnemar_paired(ha, hb)
        out[label] = {"faithful": tf, "has_fabrication": th}
        if "p_exact" in tf:
            all_tests.append(tf)
        if "p_exact" in th:
            all_tests.append(th)
    m_bonf = max(1, len(all_tests))
    for t in all_tests:
        t["p_bonferroni"] = round(min(1.0, t["p_exact"] * m_bonf), 6)
    return out


def summarize_condition(rows: list[dict], key: str) -> dict:
    n_all = len(rows)
    valid = [r for r in rows if r[key] and not r[key]["api_error"] and r[key]["verify"] is not None]
    n = len(valid)
    if n == 0:
        return {"n_total": n_all, "n_valid": 0, "api_errors": n_all}
    num_found = sum(r[key]["verify"]["numbers_found"] for r in valid)
    num_matched = sum(r[key]["verify"]["numbers_matched"] for r in valid)
    macro_match = sum(r[key]["verify"]["match_rate"] for r in valid) / n
    fab = sum(1 for r in valid if r[key]["verify"]["has_fabrication"])
    concl = sum(1 for r in valid if r[key]["verify"]["conclusion_ok"])
    logic = sum(1 for r in valid if not r[key]["verify"]["logic_issues"])
    passed = sum(1 for r in valid if r[key]["verify"]["passed"])
    lats = sorted(r[key]["latency_s"] for r in valid)
    return {
        "n_total": n_all,
        "n_valid": n,
        "api_errors": n_all - n,
        "faithful_rate": round(passed / n, 4),
        "faithful_ci95": _wilson_ci(passed, n),
        "number_match_macro": round(macro_match, 4),
        "number_match_micro": round(num_matched / num_found, 4) if num_found else 1.0,
        "fabrication_rate": round(fab / n, 4),
        "conclusion_ok_rate": round(concl / n, 4),
        "logic_ok_rate": round(logic / n, 4),
        "mean_latency_s": round(sum(lats) / n, 3),
        "p95_latency_s": round(lats[min(n - 1, int(0.95 * n))], 3),
    }


def export_human_csv(jsonl_path: Path, eval_set_path: Path, out_csv: Path, n_samples: int = 100, seed: int = 2026):
    """자동 채점기 신뢰성 확인을 위한 100개 층화 표본(스트리트×통과/실패) CSV를 만든다."""
    eval_by_id = {x["id"]: x for x in (json.loads(ln) for ln in open(eval_set_path, encoding="utf-8") if ln.strip())}
    rows = [json.loads(ln) for ln in open(jsonl_path, encoding="utf-8") if ln.strip()]
    pool = []
    for r in rows:
        for cond in ("free", "structured", "separate", "verify_regen", "info0", "info2"):
            c = r.get(cond)
            if c and not c.get("api_error") and c.get("verify"):
                pool.append((r, cond, c))
    rng = random.Random(seed)
    by_bucket = defaultdict(list)
    for rec in pool:
        r, cond, c = rec
        if cond in ("structured", "separate", "free"):
            by_bucket[(r["street"], bool(c["verify"]["passed"]))].append(rec)
    picked = []
    per_st = max(1, n_samples // 4)
    for st in ("preflop", "flop", "turn", "river"):
        fails = by_bucket[(st, False)]
        passes = by_bucket[(st, True)]
        rng.shuffle(fails); rng.shuffle(passes)
        take_f = fails[: min(len(fails), per_st // 2)]
        take_p = passes[: per_st - len(take_f)]
        picked.extend(take_f + take_p)
    picked = picked[:n_samples]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "id", "street", "condition", "engine_action", "facts_json", "llm_text",
            "auto_passed", "auto_unsupported", "auto_logic_issues", "grading_guide",
            "human_number_ok", "human_logic_ok", "human_conclusion_ok", "human_notes",
        ])
        for r, cond, c in picked:
            src = eval_by_id[r["id"]]
            lv = 0 if cond == "info0" else (2 if cond == "info2" else 3)
            facts = build_facts(src["analysis"], src["hero_cards"], src["board"], lv, src.get("public_ctx"))
            v = c["verify"]
            w.writerow([
                r["id"], r["street"], cond, facts["engine_action"],
                json.dumps(facts, ensure_ascii=False), c["text"],
                int(bool(v["passed"])), "|".join(v["unsupported"]), "|".join(v["logic_issues"]),
                "단위 없는 숫자(예: 0.58, 3.2 빅블라인드) 오류 및 다른 행동의 EV 오인용이 있으면 human_number_ok=0",
                "", "", "", "",
            ])
    print(f"수동 채점표 저장 완료: {out_csv} ({len(picked)}개)")


def _cohen_kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    agree = sum(x == y for x, y in zip(a, b)) / n
    pa1 = sum(a) / n
    pb1 = sum(b) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return round((agree - pe) / (1 - pe), 4) if pe < 1.0 else 1.0


def score_human_csv(csv_path: Path):
    auto, human = [], []
    with open(csv_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["human_number_ok"] == "" or row["human_logic_ok"] == "" or row["human_conclusion_ok"] == "":
                continue
            a = int(row["auto_passed"])
            h = int(row["human_number_ok"] == "1" and row["human_logic_ok"] == "1" and row["human_conclusion_ok"] == "1")
            auto.append(a)
            human.append(h)
    n = len(auto)
    if n == 0:
        sys.exit("채점된 행이 없습니다 (human_number_ok/logic_ok/conclusion_ok 에 0 또는 1 입력).")
    agree = sum(x == y for x, y in zip(auto, human)) / n
    tp_err = sum(x == 0 and y == 0 for x, y in zip(auto, human))
    fp_err = sum(x == 0 and y == 1 for x, y in zip(auto, human))
    fn_err = sum(x == 1 and y == 0 for x, y in zip(auto, human))
    kappa = _cohen_kappa(auto, human)
    out = {
        "n_scored": n,
        "agreement": round(agree, 4),
        "cohen_kappa": kappa,
        "error_tp": tp_err,
        "error_fp": fp_err,
        "error_fn": fn_err,
        "human_pass_rate": round(sum(human) / n, 4),
        "auto_pass_rate": round(sum(auto) / n, 4),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", type=Path, default=ROOT / "results" / "eval_set_rq3.jsonl")
    ap.add_argument("--cf-limit", type=int, default=500, help="바꿔보기 일관성 평가 최대 쌍 수")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--export-human", type=Path, default=None, help="결과 JSONL에서 100개 수동 채점 CSV 내보내기")
    ap.add_argument("--input", type=Path, default=None, help="--export-human 대상 JSONL 파일")
    ap.add_argument("--score-human", type=Path, default=None, help="작성된 수동 채점 CSV 채점")
    add_llm_args(ap)
    args = ap.parse_args()

    if args.export_human is not None:
        if args.input is None:
            sys.exit("--export-human 사용 시 --input <rq3_*.jsonl> 를 함께 지정하세요.")
        export_human_csv(args.input, args.eval_set, args.export_human)
        return
    if args.score_human is not None:
        score_human_csv(args.score_human)
        return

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
        "free": ExplainCfg(generator="llm", prompt_style="free", info_level=3, separate_opinion=False,
                           opinion_source="none", llm_timeout_s=timeout, max_retries=0),
        "structured": ExplainCfg(generator="llm", prompt_style="basic", info_level=3, separate_opinion=False,
                                 opinion_source="none", llm_timeout_s=timeout, max_retries=0),
        "separate": ExplainCfg(generator="llm", prompt_style="basic", info_level=3, separate_opinion=True,
                               opinion_source="none", llm_timeout_s=timeout, max_retries=0),
        "verify_regen": ExplainCfg(generator="llm", prompt_style="basic", info_level=3, separate_opinion=True,
                                   opinion_source="none", llm_timeout_s=timeout, max_retries=2),
        "info0": ExplainCfg(generator="llm", prompt_style="basic", info_level=0, separate_opinion=False,
                            opinion_source="none", llm_timeout_s=timeout, max_retries=0),
        "info2": ExplainCfg(generator="llm", prompt_style="basic", info_level=2, separate_opinion=False,
                            opinion_source="none", llm_timeout_s=timeout, max_retries=0),
    }

    t0 = time.time()

    def process_item(pair: tuple[int, dict]) -> dict:
        idx, item = pair
        rec = {"id": item["id"], "street": item["street"], "engine_action": item["analysis"]["engine_action"]}
        for name, c in cfgs.items():
            rec[name] = _run_llm_explain(item, c, llm_fn)
        # 바꿔보기 일관성 (structured 조건)
        cf = item.get("counterfactual")
        if cf and idx < args.cf_limit:
            cf_item = {**item, "analysis": cf["analysis"]}
            cf_out = _run_llm_explain(cf_item, cfgs["structured"], llm_fn)
            orig_out = rec["structured"]
            consistent = None
            if not orig_out["api_error"] and not cf_out["api_error"] and orig_out["verify"] and cf_out["verify"]:
                g0 = _group(orig_out["verify"]["conclusion_kind"])
                g1 = _group(cf_out["verify"]["conclusion_kind"])
                expl_changed = (g0 != g1)
                consistent = (expl_changed == bool(cf["engine_changed"])) and bool(cf_out["verify"]["conclusion_ok"])
            rec["counterfactual"] = {
                "engine_changed": bool(cf["engine_changed"]),
                "consistent": consistent,
                "cf_out": cf_out,
            }
        return rec

    print(f"RQ3 평가 시작: {len(items)}건 · model={client.model} · workers={args.workers}", flush=True)
    records = run_batch(list(enumerate(items)), process_item, workers=args.workers, label="RQ3", every=25)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / f"rq3_{tag}.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cf_valid = [r["counterfactual"] for r in records if r.get("counterfactual") and r["counterfactual"]["consistent"] is not None]
    cf_ok = sum(1 for x in cf_valid if x["consistent"])
    cf_changed = [x for x in cf_valid if x["engine_changed"]]
    cf_unchanged = [x for x in cf_valid if not x["engine_changed"]]

    by_street = {}
    for st in ("preflop", "flop", "turn", "river"):
        sub = [r for r in records if r["street"] == st]
        if sub:
            by_street[st] = {k: summarize_condition(sub, k) for k in ("structured", "separate", "verify_regen", "info0")}

    summary = {
        "n_items": len(records),
        "elapsed_s": round(time.time() - t0, 1),
        "client": client.summary(),
        "conditions": {k: summarize_condition(records, k) for k in cfgs},
        "paired_tests": paired_condition_tests(records),
        "counterfactual": {
            "n_valid": len(cf_valid),
            "consistency_rate": round(cf_ok / len(cf_valid), 4) if cf_valid else None,
            "consistency_ci95": _wilson_ci(cf_ok, len(cf_valid)) if cf_valid else None,
            "when_changed_rate": round(sum(x["consistent"] for x in cf_changed) / len(cf_changed), 4) if cf_changed else None,
            "when_unchanged_rate": round(sum(x["consistent"] for x in cf_unchanged) / len(cf_unchanged), 4) if cf_unchanged else None,
        },
        "by_street": by_street,
    }
    out_sum = args.out_dir / f"rq3_{tag}_summary.json"
    out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    client.close()
    print(f"완료 → {out_jsonl}, {out_sum}")
    print(json.dumps(summary["conditions"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
