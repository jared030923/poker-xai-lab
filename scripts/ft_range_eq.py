"""RQ1 범위 모델 미세 조정에 '승률 오차'를 학습 목표로 직접 넣는다.

지금까지 학습 목표는 정답 패 유형 맞히기(교차 엔트로피)였다. 그런데 채점은 승률 제곱 오차다.
5B.9에서 '패 맞히기'가 좋아져도 '승률 오차'는 나빠질 수 있음을 보았다. 그래서 손실을
  교차 엔트로피 + λ · (추정 승률 - 실제 승률)²
로 바꿔 본다. 승률 칸은 Pluribus range_calib 평가 세트(pluribus_calib.npz)에만 있으므로
제곱 오차 부분은 그 세트의 학습 조각 쌍으로 계산하고, 교차 엔트로피는 ft_range_bot.py 최선
(bot_fit + range_calib, is_pluribus 칸, 8 에포크)과 같은 줄로 계산한다. λ = 0이면 ft_range_bot과 같은 방식이다.

평가: 같은 range_calib 핸드 5조각 교차 검증. 채점 조각 핸드는 두 손실 모두에서 빠진다. rq1_eval은 보지 않는다.
마지막에 최선 λ를 전체로 다시 학습해 models/{모델}_fteq.pt로 저장한다 (입력은 _ftbot과 같은 59칸).

--calib-only면 bot_train 줄을 빼고 range_calib만 쓴다(기획서의 데이터 나눔 그대로, 파일 이름 끝 _cal).
--seed를 바꾸면 무작위 순서만 바꿔 같은 방식을 다시 학습한다(파일 이름 끝 _s{시드}). 평균 내기(ens_range.py)용.
교차 검증 예측(최선 λ)은 models/{모델}_fteq{_s시드}_cvP.npy로 저장한다.

사용: python scripts/ft_range_eq.py <DATASET>/processed [--model range_mlp_p] [--lams 10] [--seed 2026]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_range_eval import COMBO169, NCOMBO, score, summarize
from calib_range import calib_rows, showdown_seats, widen
from ft_range_bot import bot_holdout, pluribus_flag
from range_baseline import predict as freq_predict
from train_range import eval_inputs, load_mlp, mlp_net

LAMS = [0, 3, 10, 30]


def finetune_eq(pt: Path, X, y, Xe, ev, rows, out: Path, lam: float, lr=1e-4, epochs=8, batch=256, seed=2026):
    """(X, y) 교차 엔트로피 + lam · 승률 제곱 오차(ev 줄 중 rows=True 줄의 모든 '나' 쌍) → out 저장, predict 반환."""
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(8)
    ck = widen(torch.load(pt, weights_only=False), X.shape[1])
    net = mlp_net(len(ck["mu"]), ck["hidden"])
    net.load_state_dict(ck["state"])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    norm = lambda A: torch.from_numpy((A - ck["mu"]) / ck["sd"])
    xt, yt, xe = norm(X), torch.from_numpy(y), norm(Xe)
    pairs = np.flatnonzero(rows[ev["prow"]])
    prow, pvec = ev["prow"][pairs], ev["pvec"][pairs]
    eq = ev["eq"][pvec]
    true = torch.from_numpy(eq[np.arange(len(pairs)), ev["combo"][prow].astype(np.int64)])
    live = torch.from_numpy(~np.isnan(eq)).float()
    eq = torch.from_numpy(np.nan_to_num(eq))
    prow = torch.from_numpy(prow.astype(np.int64))
    c169 = torch.from_numpy(COMBO169.astype(np.int64))
    inv = torch.from_numpy(1.0 / NCOMBO[COMBO169]).float()
    steps = -(-len(xt) // batch)
    pb = -(-len(pairs) // steps)  # 한 에포크에 모든 쌍을 한 번씩 보도록
    net.train()
    for _ in range(epochs):
        perm, pp = torch.randperm(len(xt)), torch.randperm(len(pairs))
        for k in range(steps):
            i = perm[k * batch:(k + 1) * batch]
            loss = torch.nn.functional.cross_entropy(net(xt[i]), yt[i])
            j = pp[k * pb:(k + 1) * pb]
            if lam and len(j):
                w = net(xe[prow[j]]).softmax(1)[:, c169] * inv * live[j]
                est = (w * eq[j]).sum(1) / w.sum(1)
                loss = loss + lam * ((est - true[j]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.save({**ck, "state": net.state_dict()}, out)
    return load_mlp(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--model", default="range_mlp_p")
    ap.add_argument("--lams", type=float, nargs="+", default=LAMS)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--calib-only", action="store_true", help="기획서 방식: bot_train 없이 range_calib만 (파일 이름 끝 _cal)")
    a = ap.parse_args()
    tag = ("_cal" if a.calib_only else "") + ("" if a.seed == 2026 else f"_s{a.seed}")
    LAMS = [int(l) if l == int(l) else l for l in a.lams]
    models = a.src.parent / "models"
    pt = models / f"{a.model}.pt"
    sfx = a.model.split("_")[-1]
    ex = ("p" in sfx and sfx != "mlp", "h" in sfx and sfx != "mlp")

    hold = bot_holdout(a.src)
    Xc, yc, hc = calib_rows(a.src, ex, flag=True)
    Xb, yb, hb = calib_rows(a.src, ex, ("bot_train",), flag=True)
    keep = ~np.isin(hb, list(hold))
    keep &= not a.calib_only
    Xb, yb = Xb[keep], yb[keep]
    ev, Xe = eval_inputs(a.src, "pluribus_calib", ex)
    Xe = np.hstack([Xe, pluribus_flag(a.src, ev["hand_id"], ev["seat"])])
    assert not set(ev["hand_id"]) & set(hb[keep]), "평가 핸드가 bot_fit에 섞임"

    hands = np.unique(hc)
    fold_of = dict(zip(np.random.default_rng(2026).permutation(hands), np.arange(len(hands)) % 5))
    f_tr = np.array([fold_of[h] for h in hc])
    f_ev = np.array([fold_of[h] for h in ev["hand_id"]])
    sds = showdown_seats(a.src)
    sd_pair = np.array([(h, int(s)) in sds for h, s in zip(ev["hand_id"], ev["seat"])])[ev["prow"]]

    ft = json.load(open(models / "range_freq_table.json"))
    fd = summarize(score(freq_predict(ev, np.array(ft["basic"]), np.array(ft["detail"]))["freq_detail"], ev))

    def report(P):
        sc = score(P, ev)
        r = summarize(sc)
        return {"all": r, "reduction": {k: round(100 * (1 - r[k]["mse"] / fd[k]["mse"]), 1) for k in fd},
                "showdown": summarize(sc, sd_pair)["all"], "no_showdown": summarize(sc, ~sd_pair)["all"]}

    out = {"freq_detail": fd, "lams": LAMS}
    tmp = models / f"{a.model}_fteq{tag}_cv.pt"
    Ps = {}
    for lam in LAMS:
        P = np.empty((len(Xe), 169))
        for k in range(5):
            P[f_ev == k] = finetune_eq(pt, np.vstack([Xb, Xc[f_tr != k]]), np.r_[yb, yc[f_tr != k]],
                                       Xe, ev, f_ev != k, tmp, lam, seed=a.seed)(Xe[f_ev == k])
        Ps[lam] = P
        r = out[f"lam_{lam}"] = report(P)
        print(f"lam {lam} 감소율", r["reduction"], "logloss", round(r["all"]["all"]["logloss"], 3),
              "ECE", round(r["all"]["all"]["ece"], 4), flush=True)
    tmp.unlink()

    best = min(LAMS, key=lambda l: out[f"lam_{l}"]["all"]["all"]["mse"])
    out["chosen"] = best
    np.save(models / f"{a.model}_fteq{tag}_cvP.npy", Ps[best].astype(np.float32))
    finetune_eq(pt, np.vstack([Xb, Xc]), np.r_[yb, yc], Xe, ev, np.ones(len(Xe), bool), models / f"{a.model}_fteq{tag}.pt", best,
                seed=a.seed)
    json.dump(out, open(models / f"{a.model}_fteq{tag}_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("선택 lam", best, "→", f"{a.model}_fteq{tag}.pt", flush=True)
