"""RQ1 LLM 단독 범위 추정 기준선 (계획서 6.1(1)).

3단계 분리 구조로 DATASET 없는 팀원 PC에서도 LLM 추론(--infer)만 바로 실행할 수 있다.
1. --extract : 이 PC(DATASET 보유)에서 pluribus_eval 1,000줄 층화 표본(스트리트당 250줄) 추출
2. --infer   : 어느 PC에서나 results/eval_set_rq1_1000.jsonl 로 LLM 범위 추론 실행
3. --score   : 이 PC(DATASET 보유)에서 동일 1,000줄 위 균등·빈도표·MLP앙상블·LLM 성적 비교

사용 예:
  python scripts/eval_rq1_llm.py --extract --data ../DATASET/processed
  python scripts/eval_rq1_llm.py --infer --base-url http://localhost:11434/v1 --model qwen2.5:7b --api-key ollama
  python scripts/eval_rq1_llm.py --score --data ../DATASET/processed --preds results/rq1_llm_preds_qwen2.5_7b.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_range_eval import EPS, NCOMBO, cards, hand_rows, load as load_eval, score, summarize  # noqa: E402
from build_tables import rows  # noqa: E402
from engine.config import ROOT  # noqa: E402
from engine.fasteval import board_classes  # noqa: E402
from engine.llm_client import FailFastError, add_llm_args, client_from_args, run_batch, safe_model_tag  # noqa: E402
from engine.range_model import grid_labels  # noqa: E402
from engine.strength import MADE_CLASSES  # noqa: E402
from features import ACTIONS, POS, STREETS  # noqa: E402
from ft_range_bot import pluribus_flag  # noqa: E402
from range_baseline import predict as freq_predict  # noqa: E402
from train_range import eval_inputs, load_mlp  # noqa: E402

RANK_ORDER = "AKQJT98765432"
RANK_IDX = {r: i for i, r in enumerate(RANK_ORDER)}
GRID_FLAT = [lab for row in grid_labels() for lab in row]
LABEL_TO_169 = {lab: idx for idx, lab in enumerate(GRID_FLAT)}
MAIN = ["range_mlp_p_fteq_cal", "range_mlp_p_fteq_cal_s1", "range_mlp_p_fteq_cal_s2", "range_mlp_ph_fteq_cal"]


def _expand_pair(r1: str, r2: str, suf: str) -> list[str]:
    if r1 != r2:
        return []
    i1, i2 = RANK_IDX[r1], RANK_IDX[r2]
    lo, hi = min(i1, i2), max(i1, i2)
    return [RANK_ORDER[k] * 2 for k in range(lo, hi + 1)]


def parse_range_169(tokens_or_text) -> tuple[np.ndarray, bool]:
    """포커 레인지 표기(예: ['TT+', 'AQs+', 'AKo', '77-99'])를 169유형 확률 분포로 변환한다."""
    if isinstance(tokens_or_text, str):
        s = tokens_or_text.strip()
        if s.startswith("{") or s.startswith("[") or s.startswith("```"):
            try:
                clean = s.strip("`").removeprefix("json").strip()
                obj = json.loads(clean)
                tokens = obj.get("range", obj) if isinstance(obj, dict) else obj
            except Exception:
                tokens = re.split(r"[\s,;]+", s)
        else:
            tokens = re.split(r"[\s,;]+", s)
    elif isinstance(tokens_or_text, dict):
        tokens = tokens_or_text.get("range", [])
    else:
        tokens = list(tokens_or_text)

    if isinstance(tokens, str):
        tokens = re.split(r"[\s,;]+", tokens)

    selected: set[int] = set()
    for raw in tokens:
        tok = str(raw).strip().strip('"\'.,')
        if not tok:
            continue
        low = tok.lower()
        if low in ("any", "all", "random", "100%", "any2"):
            selected.update(range(169))
            continue
        # 범위: XX-YY 또는 XYs-XZs
        m_rng = re.fullmatch(r"([AKQJT98765432]{2})([so]?)-([AKQJT98765432]{2})([so]?)", tok)
        if m_rng:
            a1, a2, sa = m_rng.group(1)[0], m_rng.group(1)[1], m_rng.group(2)
            b1, b2, sb = m_rng.group(3)[0], m_rng.group(3)[1], m_rng.group(4)
            suf = sa or sb
            if a1 == a2 and b1 == b2:
                i1, i2 = sorted((RANK_IDX[a1], RANK_IDX[b1]))
                for k in range(i1, i2 + 1):
                    selected.add(LABEL_TO_169[RANK_ORDER[k] * 2])
                continue
            if a1 == b1 and a1 != a2 and b1 != b2:
                i1, i2 = sorted((RANK_IDX[a2], RANK_IDX[b2]))
                sufs = [suf] if suf in ("s", "o") else ["s", "o"]
                for k in range(i1, i2 + 1):
                    if RANK_IDX[a1] < k:
                        for sf in sufs:
                            lab = a1 + RANK_ORDER[k] + sf
                            if lab in LABEL_TO_169:
                                selected.add(LABEL_TO_169[lab])
                continue
        # 단일 / + 표기
        m = re.fullmatch(r"([AKQJT98765432])([AKQJT98765432])([so]?)(\+?)", tok)
        if not m:
            continue
        r1, r2, sf, plus = m.group(1), m.group(2), m.group(3), m.group(4)
        if RANK_IDX[r1] > RANK_IDX[r2]:
            r1, r2 = r2, r1
        if r1 == r2:
            if plus:
                for k in range(0, RANK_IDX[r1] + 1):
                    selected.add(LABEL_TO_169[RANK_ORDER[k] * 2])
            else:
                selected.add(LABEL_TO_169[r1 + r2])
        else:
            sufs = [sf] if sf in ("s", "o") else ["s", "o"]
            if plus:
                for k in range(RANK_IDX[r1] + 1, RANK_IDX[r2] + 1):
                    for sfx in sufs:
                        lab = r1 + RANK_ORDER[k] + sfx
                        if lab in LABEL_TO_169:
                            selected.add(LABEL_TO_169[lab])
            else:
                for sfx in sufs:
                    lab = r1 + r2 + sfx
                    if lab in LABEL_TO_169:
                        selected.add(LABEL_TO_169[lab])

    if not selected:
        return np.full(169, 1.0 / 169.0, dtype=np.float64), False
    w = np.zeros(169, dtype=np.float64)
    for idx in selected:
        w[idx] = NCOMBO[idx]
    w /= w.sum()
    return w, True


def parse_postflop_classes(raw_text: str) -> tuple[np.ndarray, bool]:
    """플롭 이후 9개 족보 분류 확률 JSON을 파싱한다."""
    t = raw_text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S).strip()
    m = re.search(r"\{.*\}", t, flags=re.S)
    if not m:
        return np.full(9, 1.0 / 9.0, dtype=np.float64), False
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return np.full(9, 1.0 / 9.0, dtype=np.float64), False
    if not isinstance(obj, dict):
        return np.full(9, 1.0 / 9.0, dtype=np.float64), False

    vec = np.zeros(9, dtype=np.float64)
    hits = 0
    for i, cname in enumerate(MADE_CLASSES):
        val = obj.get(cname)
        if val is None:
            for k, v in obj.items():
                if cname.replace(" ", "") in str(k).replace(" ", ""):
                    val = v
                    break
        if val is not None:
            try:
                num = float(str(val).rstrip("%"))
                if num > 0:
                    vec[i] = num
                hits += 1
            except ValueError:
                pass
    tot = vec.sum()
    if hits == 0 or tot <= 0:
        return np.full(9, 1.0 / 9.0, dtype=np.float64), False
    return vec / tot, True


def postflop_classes_to_1326(class_probs: np.ndarray, board_str: str) -> np.ndarray:
    """계획서 6.1(1): 각 분류의 확률을 그 분류에 속한 생존 조합들에 균등 분배해 1,326 분포로 바꾼다."""
    bc = board_classes(cards(board_str))
    live = bc >= 0
    made = np.where(live, bc // 2, -1)
    counts = np.bincount(made[live], minlength=9)
    # 확률이 배정된 분류 중 보드상 불가능한 분류는 남은 가능 분류로 재정규화
    usable = np.where(counts > 0, class_probs, 0.0)
    if usable.sum() <= 0:
        out = np.where(live, 1.0, 0.0)
        return out / out.sum()
    usable /= usable.sum()
    out = np.zeros(1326, dtype=np.float64)
    for m_idx in range(9):
        if counts[m_idx] > 0:
            out[made == m_idx] = usable[m_idx] / counts[m_idx]
    return out


def extract_subset(data_dir: Path, out_path: Path, per_street: int = 250, seed: int = 2026):
    ev = load_eval(data_dir / "range_eval" / "pluribus_eval.npz")
    split = {d["hand_id"]: d["split"] for d in rows(data_dir / "pluribus_split.csv")}
    holes = {d["hand_id"]: d["holes"].split() for d in rows(data_dir / "pluribus_hands.csv")}
    decs = defaultdict(list)
    for d in rows(data_dir / "pluribus_decisions.csv"):
        decs[d["hand_id"]].append(d)

    # build_range_eval.pluribus()와 동일한 순서로 행을 재구성해 1:1 매칭 검증
    meta_rows = []
    for h in decs:
        if split[h] != "rq1_eval":
            continue
        ho = holes[h]
        for d in decs[h]:
            if d["action"] == "fold" or not d["hole"]:
                continue
            toks = [t.split(":") for t in d["history"].replace("/", " ").split()]
            folded = {p for p, a in toks if a[0] == "f"}
            has_hero = any(p != d["position"] and p not in folded and ho[i] != "-" for i, p in enumerate(POS))
            if has_hero:
                meta_rows.append(d)

    assert len(meta_rows) == len(ev["X"]), (len(meta_rows), len(ev["X"]))
    for i, d in enumerate(meta_rows):
        assert d["hand_id"] == str(ev["hand_id"][i]), (i, d["hand_id"], ev["hand_id"][i])
        assert int(d["actor"]) == int(ev["seat"][i]), (i, d["actor"], ev["seat"][i])
        assert ACTIONS.index(d["action"]) == int(ev["action"][i]), (i, d["action"], ev["action"][i])

    # (줄, 나) 쌍이 존재하는 줄만 대상으로 스트리트별 층화 추출
    valid_rows = set(int(r) for r in ev["prow"])
    by_st = defaultdict(list)
    for i, d in enumerate(meta_rows):
        if i in valid_rows:
            by_st[d["street"]].append(i)

    rng = random.Random(seed)
    picked = []
    for st in STREETS:
        pool = list(by_st[st])
        rng.shuffle(pool)
        picked.extend(sorted(pool[:per_street]))
    picked.sort()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r_idx in picked:
            d = meta_rows[r_idx]
            rec = {
                "row_idx": r_idx,
                "hand_id": d["hand_id"],
                "street": d["street"],
                "position": d["position"],
                "board": d["board"],
                "stack_bb": d["stack_bb"],
                "pot_bb": d["pot_bb"],
                "to_call_bb": d["to_call_bb"],
                "history": d["history"],
                "action": d["action"],
                "amount_bb": d["amount_bb"],
                "size_pot": d["size_pot"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    cnt = {st: sum(1 for r in picked if meta_rows[r]["street"] == st) for st in STREETS}
    print(f"추출 완료: {out_path} ({len(picked)}줄, {cnt})")


def _build_rq1_prompt(item: dict) -> tuple[str, str]:
    sys_msg = "너는 6인 노리밋 텍사스 홀덤 범위 분석기다. 요구한 JSON 형식만 정확히 출력하라."
    info = {
        "street": item["street"],
        "actor_position": item["position"],
        "board": item["board"] or "(none)",
        "stack_bb": item["stack_bb"],
        "pot_bb": item["pot_bb"],
        "to_call_bb": item["to_call_bb"],
        "history": item["history"] or "(none)",
        "actor_action": item["action"],
        "actor_amount_bb": item["amount_bb"],
        "size_pot": item["size_pot"],
    }
    if item["street"] == "preflop":
        user = (
            "다음 상황에서 행동을 취한 플레이어(actor_position)의 가능한 핸드 범위를 "
            "표준 포커 레인지 표기법(예: AA, TT+, AQs+, AKo, 77-99, KJs) 리스트로 추정하라.\n"
            "반드시 다음 JSON 하나만 출력하라: {\"range\": [\"...\", \"...\"]}\n"
            + json.dumps(info, ensure_ascii=False)
        )
    else:
        user = (
            "다음 상황에서 행동을 취한 플레이어(actor_position)가 들고 있을 족보 분포(%)를 추정하라.\n"
            f"반드시 아래 9개 키를 모두 포함한 JSON 하나만 출력하라(합 100):\n{json.dumps(MADE_CLASSES, ensure_ascii=False)}\n"
            + json.dumps(info, ensure_ascii=False)
        )
    return sys_msg, user


def run_infer(args):
    items = [json.loads(ln) for ln in open(args.eval_set, encoding="utf-8") if ln.strip()]
    if args.start:
        items = items[args.start:]
    if args.limit > 0:
        items = items[:args.limit]

    client = client_from_args(args, args.out_dir / "llm_cache")
    tag = args.tag or safe_model_tag(client.model)

    def one(item: dict) -> dict:
        sys_msg, user = _build_rq1_prompt(item)
        try:
            raw = client.chat(sys_msg, user, timeout=args.timeout)
        except FailFastError:
            raise
        except Exception as e:
            return {"row_idx": item["row_idx"], "street": item["street"], "api_error": str(e), "format_ok": False}
        if item["street"] == "preflop":
            w, ok = parse_range_169(raw)
            parsed = [round(float(x), 6) for x in w] if ok else None
        else:
            c, ok = parse_postflop_classes(raw)
            parsed = [round(float(x), 6) for x in c] if ok else None
        return {
            "row_idx": item["row_idx"],
            "street": item["street"],
            "board": item["board"],
            "raw": raw,
            "format_ok": ok,
            "parsed": parsed,
            "api_error": None,
        }

    print(f"RQ1 LLM 추론 시작: {len(items)}줄 · model={client.model} · workers={args.workers}", flush=True)
    preds = run_batch(items, one, workers=args.workers, label="RQ1-LLM", every=25)
    out_p = args.out_dir / f"rq1_llm_preds_{tag}.jsonl"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    ok_cnt = sum(1 for p in preds if p["format_ok"])
    print(f"추론 완료: {out_p} (형식 성공 {ok_cnt}/{len(preds)} = {ok_cnt / max(len(preds), 1):.1%})")
    print("통계:", client.summary())
    client.close()


def run_score(data_dir: Path, preds_path: Path, out_path: Path):
    ev = load_eval(data_dir / "range_eval" / "pluribus_eval.npz")
    preds = {p["row_idx"]: p for p in (json.loads(ln) for ln in open(preds_path, encoding="utf-8") if ln.strip())}
    keep_rows = sorted(preds.keys())
    keep_set = set(keep_rows)
    row_remap = {old: new for new, old in enumerate(keep_rows)}

    mask_pairs = np.array([int(r) in keep_set for r in ev["prow"]])
    sub_prow = np.array([row_remap[int(r)] for r in ev["prow"][mask_pairs]], dtype=np.int32)
    sub_ev = {
        "X": ev["X"][keep_rows],
        "action": ev["action"][keep_rows],
        "size_pot": ev["size_pot"][keep_rows],
        "seat": ev["seat"][keep_rows],
        "combo": ev["combo"][keep_rows],
        "hand_id": ev["hand_id"][keep_rows],
        "prow": sub_prow,
        "pvec": ev["pvec"][mask_pairs],
        "eq": ev["eq"],
        "cls": ev["cls"],
    }

    # 기존 모델과 기준선을 동일한 1,000줄 부분집합 위에서 채점
    _, Xp = eval_inputs(data_dir, "pluribus_eval", (True, False))
    _, Xph = eval_inputs(data_dir, "pluribus_eval", (True, True))
    flag = pluribus_flag(data_dir, ev["hand_id"], ev["seat"])
    models = data_dir.parent / "models"
    ft = json.load(open(models / "range_freq_table.json", encoding="utf-8"))
    base_ps = freq_predict(sub_ev, np.array(ft["basic"]), np.array(ft["detail"]))

    mlp_p = np.mean([
        load_mlp(models / f"{n}.pt")(np.hstack([(Xph if "_ph_" in n else Xp)[keep_rows], flag[keep_rows]]))
        for n in MAIN
    ], 0)

    from build_range_eval import COMBO169  # noqa: E402
    n_sub = len(keep_rows)
    P_llm_all = np.zeros((n_sub, 1326), dtype=np.float64)
    row_valid = np.zeros(n_sub, dtype=bool)
    for new_i, old_i in enumerate(keep_rows):
        pr = preds[old_i]
        row_valid[new_i] = bool(pr["format_ok"])
        if pr["street"] == "preflop":
            p169 = np.array(pr["parsed"], dtype=np.float64) if pr["format_ok"] else np.full(169, 1.0 / 169.0)
            P_llm_all[new_i] = (p169 / NCOMBO)[COMBO169]
            P_llm_all[new_i] /= P_llm_all[new_i].sum()
        else:
            c9 = np.array(pr["parsed"], dtype=np.float64) if pr["format_ok"] else np.full(9, 1.0 / 9.0)
            P_llm_all[new_i] = postflop_classes_to_1326(c9, pr["board"])

    Ps = {
        "uniform": base_ps["uniform"],
        "freq_detail": base_ps["freq_detail"],
        "mlp_ensemble_main": mlp_p,
        "llm_standalone": P_llm_all,
    }

    hid = sub_ev["hand_id"][sub_ev["prow"]]
    _, hix = np.unique(hid, return_inverse=True)
    boot = np.random.default_rng(2026).integers(0, hix.max() + 1, (1000, hix.max() + 1))
    cnt = np.stack([np.bincount(b, minlength=hix.max() + 1) for b in boot])

    scs = {k: score(P, sub_ev) for k, P in Ps.items()}
    fd = summarize(scs["freq_detail"])
    fd_h = np.bincount(hix, scs["freq_detail"]["err"] ** 2)

    valid_pair_mask = row_valid[sub_ev["prow"]]
    report = {
        "n_rows": n_sub,
        "n_pairs": int(len(sub_prow)),
        "n_hands": int(hix.max() + 1),
        "format_ok_rows": int(row_valid.sum()),
        "format_fail_rate": round(1.0 - float(row_valid.mean()), 4),
        "models": {},
    }
    for k, sc in scs.items():
        r = summarize(sc)
        red = {s: round(100 * (1 - r[s]["mse"] / fd[s]["mse"]), 1) for s in fd}
        ci = 100 * (1 - cnt @ np.bincount(hix, sc["err"] ** 2) / (cnt @ fd_h))
        report["models"][k] = {
            "summary": r,
            "mse_reduction_pct_vs_freq_detail": red,
            "reduction_ci95": [round(float(np.percentile(ci, q)), 1) for q in (2.5, 97.5)],
        }
    if valid_pair_mask.any():
        report["llm_valid_only"] = summarize(scs["llm_standalone"], valid_pair_mask)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"채점 완료 → {out_path}")
    for k, v in report["models"].items():
        print(f"  {k:20s} MSE감소 {v['mse_reduction_pct_vs_freq_detail']} 95%CI {v['reduction_ci95']} "
              f"RMSE={v['summary']['all']['rmse']:.4f} LL={v['summary']['all']['logloss']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--infer", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--data", type=Path, default=ROOT.parent / "DATASET" / "processed")
    ap.add_argument("--eval-set", type=Path, default=ROOT / "results" / "eval_set_rq1_1000.jsonl")
    ap.add_argument("--preds", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--per-street", type=int, default=250)
    ap.add_argument("--seed", type=int, default=2026)
    add_llm_args(ap)
    args = ap.parse_args()

    if args.extract:
        extract_subset(args.data, args.eval_set, per_street=args.per_street, seed=args.seed)
    elif args.infer:
        run_infer(args)
    elif args.score:
        if args.preds is None:
            sys.exit("--score 사용 시 --preds <rq1_llm_preds_*.jsonl> 를 지정하세요.")
        tag = args.tag or args.preds.stem.replace("rq1_llm_preds_", "")
        run_score(args.data, args.preds, args.out_dir / f"rq1_llm_{tag}_report.json")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
