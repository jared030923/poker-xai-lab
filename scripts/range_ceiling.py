"""RQ1 상한 실험 (5B.32): 상대 전략을 '정확히' 알면 빈도표보다 얼마나 줄일 수 있나.

실제 사람·Pluribus의 전략은 모른다. 그래서 전략을 아는 가상 세계를 만든다:
  6자리 모두 학습 봇(bot_lgbm, base 성향)이 엔진에서 친다 (매 핸드 100BB).
이 세계에서 상대의 범위는 베이즈로 '정답'을 계산할 수 있다:
  P(조합 c) ∝ (보드와 안 겹치면 1) × Π_그 사람이 이번 핸드에 한 행동 π_봇(고른 행동 묶음 | c, 그때 상황)
이것이 이 세계에서 가능한 가장 좋은 범위 추정(상한)이다. 같은 채점(build_range_eval.score)으로
  - 균등, 빈도표 detail(HandHQ로 만든 것 = 본 결과 기준선), 빈도표 detail(이 세계 학습 판으로 다시 센 것 = 공정한 기준선)
과 비교한다. 다른 사람 행동이 주는 카드 제거 정보는 무시한다(아주 작음).

사용: py -3.14 scripts/range_ceiling.py <DATASET>/processed [--eval 1500 --train 20000 --procs 4]
출력: <DATASET>/processed/range_eval/bot_selfplay_eval.npz (형식은 pluribus_calib과 같음),
      <DATASET>/models/range_ceiling_P.npy (평가 줄마다 베이즈 조합 확률), range_ceiling_report.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from build_range_eval import COMBO169, NCOMBO, assemble, hand_rows, load, score, summarize
from features import ACTIONS, FEATURES, POS, STREETS, hand_class, hole_features, situation
from range_baseline import fit, predict as freq_predict
from train_bot import hand_feats

from engine.cards import ALL_COMBOS, card_str
from engine.game import BB, Hand, Player
from engine.learned_models import LearnedBot, board_str, history_before

HOLES = [card_str(a) + card_str(b) for a, b in ALL_COMBOS]
HOLE_F = np.array([hole_features(h) for h in HOLES], dtype=np.float64)
BOARD_F: dict[str, np.ndarray] = {}


def board_feats(board: str) -> np.ndarray:
    if board not in BOARD_F:
        if len(BOARD_F) > 2000:
            BOARD_F.clear()
        BOARD_F[board] = np.array([hand_feats(h, board) for h in HOLES], dtype=np.float64)
    return BOARD_F[board]


def all_probs(bot: LearnedBot, hand, seat: int, F: list, board: str) -> tuple[np.ndarray, np.ndarray]:
    """LearnedBot.probs와 같은 계산을 1,326 조합 전부에 → (조합별 5묶음 확률, 보드와 안 겹치는 조합)."""
    bset = {board[i:i + 2] for i in range(0, len(board), 2)}
    live = np.array([h[:2] not in bset and h[2:] not in bset for h in HOLES])
    X = np.hstack([np.tile(np.array(F, np.float64), (live.sum(), 1)), HOLE_F[live], board_feats(board)[live]])
    P = np.full((1326, 5), 0.2)
    P[live] = bot.booster.predict(X, num_threads=1) * bot.w
    lg = hand.legal(seat)
    if not lg["can_fold"]:
        P[:, 1] += P[:, 0]; P[:, 0] = 0
    if not lg["can_raise"]:
        P[:, 1] += P[:, 2:].sum(1); P[:, 2:] = 0
    return P / P.sum(1, keepdims=True), live


def to_action(bot: LearnedBot, hand, seat: int, c: int):
    """LearnedBot.act의 묶음 → (행동, 금액) 부분과 같다."""
    if c == 0:
        return "fold", None
    if c == 1:
        return "call", None
    lg, q = hand.legal(seat), hand.p(seat)
    to = q.bet + lg["to_call"] + int(round(bot.size_median[hand.street][c - 2] * (hand.pot + lg["to_call"])))
    if to >= lg["max_to"]:
        return "allin", None
    return "raise", max(to, lg["min_to"])


def play(i: int, seed: int, bot: LearnedBot, exact: bool):
    """핸드 하나 → (hand_id, POS 순서 패, 결정 줄들, 결정마다 log π(고른 묶음|조합) 또는 None)."""
    rng = random.Random(seed * 100003 + i)
    players = [Player(s, str(s), False, 100 * BB) for s in range(6)]
    h = Hand(players, i % 6, BB // 2, rng, i)
    h.start()
    holes = ["-"] * 6
    for p in h.players:
        holes[POS.index(p.position)] = "".join(card_str(c) for c in p.hole)
    decs, logL = [], []
    while not h.finished:
        s = h.to_act
        p, lg = h.p(s), h.legal(s)
        board = board_str(h, h.street)
        hole = "".join(card_str(c) for c in p.hole)
        args = (h.street, board, p.position, str(p.stack / BB), str(h.pot / BB), str(lg["to_call"] / BB),
                history_before(h, len(h.history)))
        F = situation(*args)
        if exact:
            P, live = all_probs(bot, h, s, F, board)
            ci = HOLES.index(hole) if hole in HOLES else HOLES.index(hole[2:] + hole[:2])
            c = rng.choices(range(5), weights=P[ci].tolist())[0]
            if len(decs) < 3 and i < 2:  # 자체 확인: 전 조합 계산이 봇 계산과 같다
                assert np.allclose(P[ci], bot.probs(h, s), atol=1e-9)
            L = np.where(live, P[:, c], 1.0)
        else:
            c = rng.choices(range(5), weights=bot.probs(h, s).tolist())[0]
            L = None
        pot_before = h.pot
        rec = h.act(s, *to_action(bot, h, s, c))
        kind = rec.kind if rec.kind != "allin" else ("raise" if rec.facing > 0 else "bet")
        size = (rec.amount - rec.facing) / max(pot_before + rec.facing, 1)
        decs.append(dict(zip(["street", "board", "position", "stack_bb", "pot_bb", "to_call_bb", "history"], args),
                         action=kind, size_pot=max(size, 0.0), hole=hole, actor=s, hand_id=f"bot_{seed}_{i}"))
        logL.append(None if L is None else np.log(np.clip(L, 1e-12, 1)))
    return f"bot_{seed}_{i}", holes, decs, logL


def run(job):
    lo, hi, seed, exact = job
    bot = LearnedBot(MODELS, "base")
    return [play(i, seed, bot, exact) for i in range(lo, hi)]


MODELS = None


def init(models):
    global MODELS
    MODELS = models


def chunks(n, seed, exact, k=50):
    return [(s, min(s + k, n), seed, exact) for s in range(0, n, k)]


def train_table(hands) -> dict:
    """학습 판(전 결정, 패 다 보임) → range_baseline.fit 입력 표."""
    import pandas as pd
    I = {c: FEATURES.index(c) for c in ("street", "pos", "n_raise_total")}
    rows = []
    for _, _, decs, _ in hands:
        for d in decs:
            if d["action"] == "fold":
                continue
            f = situation(d["street"], d["board"], d["position"], d["stack_bb"], d["pot_bb"], d["to_call_bb"], d["history"])
            rows.append((int(f[I["street"]]), int(f[I["pos"]]), int(f[I["n_raise_total"]]),
                         ACTIONS.index(d["action"]), hand_class(d["hole"])))
    return pd.DataFrame(rows, columns=["street", "pos", "n_raise_total", "action", "hand_class"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--eval", type=int, default=1500, help="평가 핸드 수 (시드 7001)")
    ap.add_argument("--train", type=int, default=20000, help="빈도표 다시 세기용 핸드 수 (시드 7002)")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    models = a.src.parent / "models"
    t0 = time.time()
    with Pool(a.procs, initializer=init, initargs=(models,)) as pool:
        ev_hands = [x for r in pool.map(run, chunks(a.eval, 7001, True)) for x in r]
        print(f"평가 핸드 {len(ev_hands)} ({time.time() - t0:.0f}s)", flush=True)
        tr_hands = [x for r in pool.map(run, chunks(a.train, 7002, False)) for x in r]
        print(f"학습 핸드 {len(tr_hands)} ({time.time() - t0:.0f}s)", flush=True)
        out = a.src / "range_eval" / "bot_selfplay_eval.npz"
        assemble([(h, ho, de) for h, ho, de, _ in ev_hands], out, pool)
        print(f"승률 벡터 끝 ({time.time() - t0:.0f}s)", flush=True)

    # 평가 줄(assemble과 같은 거르기)마다 그 사람의 지금까지 log π 합 → 베이즈 조합 확률
    post = []
    for _, holes, decs, logL in ev_hands:
        for k, d in enumerate(decs):
            if hand_rows(holes, [d]):
                lp = sum(logL[j] for j in range(k + 1) if decs[j]["actor"] == d["actor"])
                bset = {d["board"][i:i + 2] for i in range(0, len(d["board"]), 2)}
                live = np.array([x[:2] not in bset and x[2:] not in bset for x in HOLES])
                w = np.exp(lp - lp[live].max()) * live
                post.append((w / w.sum()).astype(np.float32))
    ev = load(out)
    Pb = np.stack(post)
    assert len(Pb) == len(ev["X"]), (len(Pb), len(ev["X"]))
    np.save(models / "range_ceiling_P.npy", Pb)

    ft = json.load(open(models / "range_freq_table.json"))
    pb2, pd2, _ = fit(train_table(tr_hands))
    pd2 = 0.999 * pd2 + 0.001 * NCOMBO / 1326  # 학습 판에 한 번도 안 나온 칸(합 0) 막기
    preds = freq_predict(ev, np.array(ft["basic"]), np.array(ft["detail"]))
    preds["freq_detail_selfplay"] = freq_predict(ev, pb2, pd2)["freq_detail"]
    preds["bayes_exact"] = Pb.astype(np.float64)
    cls = np.stack([np.bincount(COMBO169, weights=r, minlength=169) for r in Pb])
    preds["bayes_class169"] = cls  # 유형 확률만 정답, 같은 유형 안은 똑같이 (본 결과 모델과 같은 형태)

    sc = {k: score(v, ev) for k, v in preds.items()}
    sm = {k: summarize(v) for k, v in sc.items()}
    rep = {"eval_hands": a.eval, "train_hands": a.train, "rows": int(len(ev["X"])), "pairs": int(len(ev["prow"])),
           "rmse": {k: {s: round(v[s]["rmse"], 4) for s in v} for k, v in sm.items()}}
    for base in ("freq_detail", "freq_detail_selfplay", "uniform"):
        rep[f"reduction_vs_{base}"] = {k: {s: round(100 * (1 - sm[k][s]["mse"] / sm[base][s]["mse"]), 1) for s in sm[base]}
                                       for k in sm}
    # 핸드 단위 부트스트랩 95% 구간 (베이즈 vs 이 세계 빈도표)
    hid = ev["hand_id"][ev["prow"]]
    _, hix = np.unique(hid, return_inverse=True)
    nh = hix.max() + 1
    e_b = np.bincount(hix, sc["bayes_exact"]["err"] ** 2, nh)
    e_f = np.bincount(hix, sc["freq_detail_selfplay"]["err"] ** 2, nh)
    rng = np.random.default_rng(2026)
    bs = [1 - e_b[i].sum() / e_f[i].sum() for i in (rng.integers(0, nh, nh) for _ in range(1000))]
    rep["bayes_vs_selfplay_freq_ci95"] = [round(100 * float(np.percentile(bs, x)), 1) for x in (2.5, 97.5)]
    rep["seconds"] = round(time.time() - t0)
    json.dump(rep, open(models / "range_ceiling_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for base in ("freq_detail_selfplay", "freq_detail", "uniform"):
        print("기준", base, flush=True)
        for k, v in rep[f"reduction_vs_{base}"].items():
            print(f"  {k:22s}", v, flush=True)
    print("베이즈 vs 이 세계 빈도표 95% 구간", rep["bayes_vs_selfplay_freq_ci95"])
