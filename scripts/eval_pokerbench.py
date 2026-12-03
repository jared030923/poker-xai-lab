"""PokerBench 11,000문항 보조 점검 (계획서 6.1 보조 지표: GPT-4 65.54% 비교).

DATASET/preflop_1k_test_set_game_scenario_information.csv (1,000문항)과
DATASET/postflop_10k_test_set_game_scenario_information.csv (10,000문항)을
engine.game.Hand 로 정확히 재구성해 엔진(formula / rollout)·팟오즈 기준선·최빈 기준선의
행동 정확도와 macro-F1을 측정한다.

사용 예:
  python scripts/eval_pokerbench.py --check-only                  # 11,000건 재구성 검증만 (<5초)
  python scripts/eval_pokerbench.py --rollout-n 0 --workers 4     # 11,000건 전수 (공식 EV)
  python scripts/eval_pokerbench.py --rollout-n 50 --postflop-limit 2000 --workers 4
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.cards import parse_card  # noqa: E402
from engine.config import ROOT, load_config  # noqa: E402
from engine.ev_engine import analyze  # noqa: E402
from engine.game import BB, Hand, Player, POSITIONS_6  # noqa: E402
from engine.learned_models import make_range_model  # noqa: E402

POST_ORDER = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]
CLASSES_4 = ["fold", "check", "call", "aggr"]
CLASSES_3 = ["fold", "passive", "aggr"]


def normalize_label(raw: str) -> str:
    tok = raw.strip().lower().split()[0]
    if tok == "fold":
        return "fold"
    if tok == "check":
        return "check"
    if tok == "call":
        return "call"
    return "aggr"  # bet, raise, allin, 3.0bb 등


def engine_key_to_4cls(key: str) -> str:
    base = key.split(":")[0]
    if base == "fold":
        return "fold"
    if base == "check":
        return "check"
    if base == "call":
        return "call"
    return "aggr"


def _setup_hand_for_hero_pos(hero_pos: str, deck_top: list[int] | None = None, rng_seed: int = 0) -> tuple[Hand, dict[str, int]]:
    hero_idx = POSITIONS_6.index(hero_pos)
    button = (0 - hero_idx) % 6
    players = [Player(s, str(s), s == 0, 100 * BB) for s in range(6)]
    h = Hand(players, button, 50, random.Random(rng_seed), 0)
    h.start()
    pos_to_seat = {h.p(s).position: s for s in range(6)}
    if deck_top:
        # deck_top 은 _end_street 에서 pop() 될 카드 목록 (순서대로) → 역순으로 끝에 배치
        used = set(deck_top)
        # 기존 홀카드에 deck_top 이 들어갔으면 겹치지 않는 다른 카드로 교체
        pool = [c for c in range(52) if c not in used and c not in {x for p in h.players for x in p.hole}]
        for p in h.players:
            for k in range(2):
                if p.hole[k] in used:
                    p.hole[k] = pool.pop()
        all_holes = {x for p in h.players for x in p.hole}
        rest = [c for c in range(52) if c not in used and c not in all_holes]
        h.deck = rest + list(reversed(deck_top))
    return h, pos_to_seat


def _apply_tok(h: Hand, seat: int, tok: str):
    t = tok.strip().lower()
    if t == "fold":
        h.act(seat, "fold")
    elif t == "check":
        h.act(seat, "check")
    elif t == "call":
        h.act(seat, "call")
    elif t == "allin":
        h.act(seat, "allin")
    elif t.endswith("bb"):
        to = int(round(float(t[:-2]) * BB))
        h.act(seat, "raise", to)
    else:
        raise ValueError(f"알 수 없는 프리플롭 토큰: {tok}")


def reconstruct_preflop(row: dict) -> tuple[Hand, str] | None:
    h, pos_to_seat = _setup_hand_for_hero_pos(row["hero_pos"].strip())
    line = row["prev_line"].strip()
    if line:
        toks = line.split("/")
        for i in range(0, len(toks), 2):
            pos, act = toks[i].strip(), toks[i + 1].strip()
            target_seat = pos_to_seat[pos]
            guard = 0
            while not h.finished and h.to_act != target_seat:
                h.act(h.to_act, "fold")
                guard += 1
                if guard > 12:
                    return None
            if h.finished or h.to_act != target_seat:
                return None
            _apply_tok(h, target_seat, act)
    guard = 0
    while not h.finished and h.to_act != 0:
        h.act(h.to_act, "fold")
        guard += 1
        if guard > 12:
            return None
    if h.finished or h.to_act != 0 or h.street != "preflop":
        return None
    hs = row["hero_holding"].strip()
    h.p(0).hole = sorted([parse_card(hs[:2]), parse_card(hs[2:])], reverse=True)
    return h, normalize_label(row["correct_decision"])


def _cards_str(s: str) -> list[int]:
    s = s.strip()
    return [parse_card(s[i:i + 2]) for i in range(0, len(s), 2)]


def reconstruct_postflop(row: dict) -> tuple[Hand, str] | None:
    pre_toks = [x.strip() for x in row["preflop_action"].strip().split("/") if x.strip()]
    # 참여 포지션 2개 식별
    involved = []
    for i in range(0, len(pre_toks), 2):
        if pre_toks[i] not in involved:
            involved.append(pre_toks[i])
    if len(involved) != 2:
        return None
    involved_sorted = sorted(involved, key=lambda p: POST_ORDER.index(p))
    oop_pos, ip_pos = involved_sorted[0], involved_sorted[1]
    hero_is_oop = row["hero_position"].strip().upper() == "OOP"
    hero_pos = oop_pos if hero_is_oop else ip_pos

    flop_c = _cards_str(row["board_flop"])
    turn_c = _cards_str(row["board_turn"]) if row["board_turn"].strip() else []
    river_c = _cards_str(row["board_river"]) if row["board_river"].strip() else []
    hole_c = _cards_str(row["holding"])
    used_exact = set(flop_c + turn_c + river_c + hole_c)
    burn_pool = [c for c in range(52) if c not in used_exact]
    # _end_street() 마다 burn 1장 + 보드 카드 pop
    deck_top = [burn_pool.pop()] + flop_c
    if turn_c:
        deck_top += [burn_pool.pop()] + turn_c
    if river_c:
        deck_top += [burn_pool.pop()] + river_c

    h, pos_to_seat = _setup_hand_for_hero_pos(hero_pos, deck_top=deck_top)
    # 1. 프리플롭 재생
    for i in range(0, len(pre_toks), 2):
        pos, act = pre_toks[i], pre_toks[i + 1]
        ts = pos_to_seat[pos]
        guard = 0
        while not h.finished and h.to_act != ts:
            h.act(h.to_act, "fold")
            guard += 1
            if guard > 12:
                return None
        if h.finished:
            return None
        _apply_tok(h, ts, act)
    guard = 0
    while not h.finished and h.street == "preflop":
        h.act(h.to_act, "fold")
        guard += 1
        if guard > 12:
            return None
    if h.finished or h.street != "flop":
        return None

    # 2. 플롭 이후 행동 재생
    oop_seat = pos_to_seat[oop_pos]
    ip_seat = pos_to_seat[ip_pos]
    post_toks = [x.strip() for x in row["postflop_action"].strip().split("/") if x.strip()]
    idx = 0
    while idx < len(post_toks):
        tok = post_toks[idx]
        if tok.lower() == "dealcards":
            idx += 2  # 다음 카드 토큰 건너뜀 (이미 deck_top 에 순서대로 배치)
            continue
        parts = tok.split("_")
        who = parts[0].upper()
        act = parts[1].upper()
        seat = oop_seat if who == "OOP" else ip_seat
        if h.finished or h.to_act != seat:
            return None
        if act == "CHECK":
            h.act(seat, "check")
        elif act == "CALL":
            h.act(seat, "call")
        elif act == "FOLD":
            h.act(seat, "fold")
        elif act in ("BET", "RAISE"):
            to = int(round(float(parts[2]) * BB))
            h.act(seat, "raise", to)
        elif act == "ALLIN":
            h.act(seat, "allin")
        else:
            return None
        idx += 1

    # 내 패 주입 (겹치는 상대 홀카드가 있으면 덱/미사용 카드로 교체)
    h.p(0).hole = sorted(hole_c, reverse=True)
    opp_seat = ip_seat if hero_is_oop else oop_seat
    for k in range(2):
        if h.p(opp_seat).hole[k] in hole_c or h.p(opp_seat).hole[k] in h.board:
            taken = set(hole_c) | set(h.board) | set(h.p(opp_seat).hole)
            h.p(opp_seat).hole[k] = next(c for c in range(52) if c not in taken)
    h.deck = [c for c in range(52) if c not in set(hole_c) and c not in set(h.board) and c not in set(h.p(opp_seat).hole)]

    want_st = row["evaluation_at"].strip().lower()
    if h.finished or h.to_act != 0 or h.street != want_st:
        return None
    return h, normalize_label(row["correct_decision"])


def _eval_worker(task: tuple) -> list[dict]:
    items, is_pre, rollout_n, cfg_dict = task
    cfg = load_config().model_validate(cfg_dict)
    cfg.analysis.rollout_n = rollout_n
    model = make_range_model(cfg.analysis)
    out = []
    for idx, row in items:
        rec = reconstruct_preflop(row) if is_pre else reconstruct_postflop(row)
        if rec is None:
            out.append({"idx": idx, "ok": False, "street": "preflop" if is_pre else row["evaluation_at"].lower()})
            continue
        h, y_true = rec
        res = analyze(h, 0, cfg, model, random.Random(2026 + idx))
        eng = engine_key_to_4cls(res["engine_action"])
        po = engine_key_to_4cls(res["opinion_action"])
        out.append({
            "idx": idx,
            "ok": True,
            "street": h.street,
            "y_true": y_true,
            "engine": eng,
            "potodds": po,
        })
    return out


def _score_rows(rows: list[dict], pred_key: str) -> dict:
    valid = [r for r in rows if r["ok"]]
    if not valid:
        return {"n": 0}
    yt = [r["y_true"] for r in valid]
    yp = [r[pred_key] for r in valid]
    acc4 = sum(a == b for a, b in zip(yt, yp)) / len(valid)
    mf1_4 = float(f1_score(yt, yp, labels=CLASSES_4, average="macro", zero_division=0))
    to3 = lambda x: "passive" if x in ("check", "call") else x
    yt3 = [to3(x) for x in yt]
    yp3 = [to3(x) for x in yp]
    acc3 = sum(a == b for a, b in zip(yt3, yp3)) / len(valid)
    mf1_3 = float(f1_score(yt3, yp3, labels=CLASSES_3, average="macro", zero_division=0))
    return {
        "n": len(valid),
        "acc_4class": round(acc4, 4),
        "macro_f1_4class": round(mf1_4, 4),
        "acc_3class": round(acc3, 4),
        "macro_f1_3class": round(mf1_3, 4),
    }


def _summarize(rows: list[dict]) -> dict:
    valid = [r for r in rows if r["ok"]]
    if valid:
        maj = Counter(r["y_true"] for r in valid).most_common(1)[0][0]
        for r in valid:
            r["majority"] = maj
    by_st = {}
    for st in ("preflop", "flop", "turn", "river"):
        sub = [r for r in rows if r["street"] == st]
        if sub:
            by_st[st] = {
                "recon_ok": sum(r["ok"] for r in sub),
                "total": len(sub),
                "engine": _score_rows(sub, "engine"),
                "potodds": _score_rows(sub, "potodds"),
                "majority": _score_rows(sub, "majority"),
            }
    return {
        "recon_ok": len(valid),
        "total": len(rows),
        "recon_rate": round(len(valid) / max(len(rows), 1), 4),
        "engine": _score_rows(rows, "engine"),
        "potodds": _score_rows(rows, "potodds"),
        "majority": _score_rows(rows, "majority"),
        "by_street": by_st,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT.parent / "DATASET")
    ap.add_argument("--rollout-n", type=int, default=0)
    ap.add_argument("--preflop-limit", type=int, default=0)
    ap.add_argument("--postflop-limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "pokerbench_report.json")
    args = ap.parse_args()

    pre_rows = list(csv.DictReader(open(args.data / "preflop_1k_test_set_game_scenario_information.csv", encoding="utf-8")))
    post_rows = list(csv.DictReader(open(args.data / "postflop_10k_test_set_game_scenario_information.csv", encoding="utf-8")))

    if args.check_only:
        t0 = time.time()
        ok_pre = sum(1 for r in pre_rows if reconstruct_preflop(r) is not None)
        ok_post = sum(1 for r in post_rows if reconstruct_postflop(r) is not None)
        print(f"재구성 확인 ({time.time() - t0:.1f}s): preflop {ok_pre}/{len(pre_rows)}, postflop {ok_post}/{len(post_rows)}")
        return

    if args.preflop_limit > 0:
        pre_rows = pre_rows[: args.preflop_limit]
    if args.postflop_limit > 0:
        # 스트리트 균형 추출 (시드 2026)
        by_st = defaultdict(list)
        for r in post_rows:
            by_st[r["evaluation_at"].strip().lower()].append(r)
        rng = random.Random(2026)
        picked = []
        per = max(1, args.postflop_limit // 3)
        for st in ("flop", "turn", "river"):
            pool = list(by_st[st])
            rng.shuffle(pool)
            picked.extend(pool[:per])
        post_rows = picked[: args.postflop_limit]

    cfg = load_config()
    cfg_dict = cfg.model_dump()
    n_w = max(1, args.workers)
    t0 = time.time()

    def run_group(items, is_pre: bool):
        indexed = list(enumerate(items))
        chunks = [indexed[i::n_w] for i in range(n_w) if indexed[i::n_w]]
        tasks = [(ch, is_pre, args.rollout_n, cfg_dict) for ch in chunks]
        if n_w <= 1:
            return [r for t in tasks for r in _eval_worker(t)]
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            return [r for res in ex.map(_eval_worker, tasks) for r in res]

    print(f"PokerBench 평가 시작: pre={len(pre_rows)}, post={len(post_rows)}, rollout_n={args.rollout_n}, workers={n_w}", flush=True)
    res_pre = run_group(pre_rows, True)
    res_post = run_group(post_rows, False)
    elapsed = round(time.time() - t0, 1)

    report = {
        "rollout_n": args.rollout_n,
        "elapsed_s": elapsed,
        "gpt4_reference_acc": 0.6554,
        "all": _summarize(res_pre + res_post),
        "preflop": _summarize(res_pre),
        "postflop": _summarize(res_post),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"완료 ({elapsed}s) → {args.out}")
    for sec in ("all", "preflop", "postflop"):
        d = report[sec]
        print(f"  [{sec:8s}] recon={d['recon_ok']}/{d['total']} ({d['recon_rate']:.1%}) | "
              f"engine 4cls={d['engine']['acc_4class']:.4f} (F1={d['engine']['macro_f1_4class']:.4f}) | "
              f"potodds={d['potodds']['acc_4class']:.4f} | maj={d['majority']['acc_4class']:.4f}")


if __name__ == "__main__":
    main()
