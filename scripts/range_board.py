"""RQ1 아이디어: 쇼다운 치우침 없는 데이터로만 '보드 층'을 배우기 (5B.30).

5B.9는 보드 특징 층(u, 숨은 층 512 → 12)을 HandHQ 쇼다운 패로 배워서 실패했다.
여기서는 보드 층을 아주 작게 만들고(상황 묶음별 가중치 θ), 모든 패가 공개된 Pluribus range_calib으로만 배운다.

  조합 점수 = log(본 결과 유형 확률 / 유형 조합 수) + θ[묶음] · φ(조합, 보드)
  - 묶음 = 스트리트(플롭·턴·리버) × 행동(체크, 콜, 작은 벳·레이즈 ≤ 팟 0.75, 큰 벳·레이즈) = 12묶음
  - φ(12칸) = range_combo.feats와 같다: 족보 9 + 드로우 + 강도 백분위 p, p²
  - θ는 12 × 12 = 144개뿐이라 8천 줄로도 배울 수 있다. 프리플롭은 그대로.
- 기본 범위 = 본 결과 4개 모델의 교차 검증 예측 평균(*_cvP.npy, 5B.12의 8.4%).
- 평가: 같은 핸드 5조각. 조각 k 채점용 θ는 나머지 4조각으로만 배운다. L2 세기 λ는 그 4조각 안에서 다시 4조각
  교차 검증으로 고른다(중첩). rq1_eval은 보지 않는다.
- 학습 목표: 실제 조합의 log-loss (+ 선택: 승률 제곱 오차 --eq).

사용: py -3.14 scripts/range_board.py <DATASET>/processed
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from build_range_eval import COMBO169, NCOMBO, cards, load, score, summarize
from eval_rq1 import MAIN
from features import STREETS
from range_baseline import predict as freq_predict
from range_combo import feats, phi_board
from train_range import NB, hand_boards

LAMBDAS = [1e-3, 1e-2, 1e-1]
BIG = 0.75  # 작은/큰 벳 경계 (팟 대비)


def groups(ev: dict) -> np.ndarray:
    """줄마다 묶음 번호 0~11, 프리플롭은 -1. 행동: 1 체크, 2 콜, 3 벳, 4 레이즈."""
    st, a = ev["X"][:, 0].astype(int), ev["action"].astype(int)
    kind = np.where(a == 1, 0, np.where(a == 2, 1, 2 + (ev["size_pot"] > BIG)))
    return np.where(st > 0, (st - 1) * 4 + kind, -1)


def fit(base, ph, g, c, eqw, lam, eq_w=0.0, iters=60):
    """θ (12, 12) 학습. base (n,1326) log 확률(죽은 조합 -inf), ph (n,1326,3) uint8, g 묶음, c 실제 조합."""
    th = torch.zeros(12, 12, requires_grad=True)  # float32: (줄, 1326, 12) 특징이 커서
    F = feats(torch.from_numpy(ph))
    B, G, C = torch.from_numpy(base).float(), torch.from_numpy(g), torch.from_numpy(c)
    opt = torch.optim.LBFGS([th], max_iter=iters, line_search_fn="strong_wolfe")
    n = len(c)

    def closure():
        opt.zero_grad()
        lp = torch.log_softmax(B + (F * th[G][:, None, :]).sum(-1), 1)
        loss = -lp[torch.arange(n), C].mean() + lam * (th ** 2).sum()
        if eq_w:
            E, T, R = eqw  # 쌍마다 (승률 벡터, 실제 승률, 줄 번호)
            p = lp.exp()[R]
            w = p * (~torch.isnan(E))
            est = (w * torch.nan_to_num(E)).sum(1) / w.sum(1)
            loss = loss + eq_w * ((est - T) ** 2).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return th.detach().numpy()


def apply(base, ph, g, th):
    F = feats(torch.from_numpy(ph)).numpy()
    lg = base + np.einsum("rcf,rf->rc", F, th[g].astype(np.float32))
    P = np.exp(lg - lg.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--eq", type=float, default=0.0, help="승률 제곱 오차 손실 무게 (0이면 log-loss만)")
    a = ap.parse_args()
    torch.set_num_threads(4)
    models = a.src.parent / "models"
    ev = load(a.src / "range_eval" / "pluribus_calib.npz")
    P0 = np.mean([np.load(models / f"{n}_cvP.npy").astype(np.float64) for n in MAIN], 0)
    hb = hand_boards(a.src / "pluribus_hands.csv", set(ev["hand_id"]))
    boards = [hb[h][:2 * int(n)] for h, n in zip(ev["hand_id"], ev["X"][:, NB])]

    g = groups(ev)
    post = np.where(g >= 0)[0]
    ph = np.stack([phi_board(tuple(sorted(cards(boards[r])))) for r in post])  # (줄, 1326, 3)
    base = np.log(P0[post][:, COMBO169] / NCOMBO[COMBO169])
    base[ph[..., 0] == 255] = -np.inf  # 보드와 겹치는 조합
    c = ev["combo"][post].astype(np.int64)
    gp = g[post]
    assert np.isfinite(base[np.arange(len(c)), c]).all(), "실제 패가 보드와 겹침"

    hands = np.unique(ev["hand_id"])
    fold_of = dict(zip(np.random.default_rng(2026).permutation(hands), np.arange(len(hands)) % 5))
    f = np.array([fold_of[h] for h in ev["hand_id"][post]])

    # 승률 손실용: 플롭 이후 쌍
    pos_of = -np.ones(len(ev["X"]), np.int64)
    pos_of[post] = np.arange(len(post))
    pr = pos_of[ev["prow"]]
    pm = pr >= 0
    Eall = torch.from_numpy(ev["eq"][ev["pvec"][pm]].astype(np.float32))
    Tall = torch.from_numpy(ev["eq"][ev["pvec"][pm], ev["combo"][ev["prow"][pm]]].astype(np.float32))
    Rall, Fpair = pr[pm], f[pr[pm]]

    def fit_on(mask, lam):
        idx = np.where(mask)[0]
        remap = -np.ones(len(post), np.int64)
        remap[idx] = np.arange(len(idx))
        pk = mask[Rall]
        eqw = (Eall[pk], Tall[pk], torch.from_numpy(remap[Rall[pk]]))
        return fit(base[idx], ph[idx], gp[idx], c[idx], eqw, lam, a.eq)

    Pfull = P0[:, COMBO169] / NCOMBO[COMBO169]
    Pout = Pfull.copy()
    picks = []
    for k in range(5):
        tr = f != k
        # 안쪽 교차 검증으로 λ 고르기 (조각 j 채점은 승률 제곱 오차)
        inner = {}
        for lam in LAMBDAS:
            se = []
            for j in set(range(5)) - {k}:
                th = fit_on(tr & (f != j), lam)
                m = f == j
                Pj = apply(base[m], ph[m], gp[m], th)
                Pt = Pfull.copy()
                Pt[post[m]] = Pj
                sc = score(Pt, ev)
                se.append((sc["err"][np.isin(ev["prow"], post[m])] ** 2).sum())
            inner[lam] = sum(se)
        lam = min(inner, key=inner.get)
        th = fit_on(tr, lam)
        m = f == k
        Pout[post[m]] = apply(base[m], ph[m], gp[m], th)
        picks.append(lam)
        print(f"조각 {k}: λ {lam} (안쪽 {', '.join(f'{l}:{v:.2f}' for l, v in inner.items())})", flush=True)

    ft = json.load(open(models / "range_freq_table.json"))
    fd = summarize(score(freq_predict(ev, np.array(ft["basic"]), np.array(ft["detail"]))["freq_detail"], ev))
    out = {}
    for name, P in [("본 결과 (기본)", Pfull), ("보드 층 θ", Pout)]:
        r = summarize(score(P, ev))
        red = {s: round(100 * (1 - r[s]["mse"] / fd[s]["mse"]), 1) for s in fd}
        out[name] = {"reduction": red, "logloss": round(r["all"]["logloss"], 4), "ece": round(r["all"]["ece"], 4)}
        print(name, red, "logloss", out[name]["logloss"], "ece", out[name]["ece"], flush=True)
    th_all = fit_on(np.ones(len(post), bool), float(np.median(picks)))
    out.update({"lambda_picks": picks, "eq_weight": a.eq, "theta_all": np.round(th_all, 3).tolist(),
                "groups": "(street-1)*4 + [check, call, bet/raise <=0.75 pot, >0.75 pot]",
                "phi": "made one-hot 9 (strength.MADE_CLASSES), draw, p, p^2"})
    tag = f"_eq{a.eq:g}" if a.eq else ""
    np.save(models / f"range_board{tag}_cvP1326.npy", Pout.astype(np.float32))
    json.dump(out, open(models / f"range_board{tag}_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
