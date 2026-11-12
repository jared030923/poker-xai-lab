"""RQ1 순서 모델(5B.37)에 본 결과와 똑같은 Pluribus 보정을 한다 (5B.38).

ft_range_eq.py --calib-only --lams 10 과 같은 방식:
- 학습 줄: Pluribus range_calib 결정 줄(폴드 제외) + is_pluribus 1칸, 교차 엔트로피
- + 10 · 승률 제곱 오차 (pluribus_calib 평가 세트의 학습 조각 쌍)
- lr 1e-4, 8 에포크, 묶음 256, 같은 5조각(핸드 단위, 시드 2026) 교차 검증
다른 점은 모델이 순서 모델이라서, 줄마다 같은 (핸드, 좌석)의 앞선 줄 번호를 같이 넘긴다는 것뿐이다.
앞선 줄은 같은 핸드라 언제나 같은 조각에 있다.

결과: models/range_seq_ph_fteq_cal_cvP.npy (교차 검증 예측), _report.json.
본 결과(MAIN 4개 평균)의 range_mlp_ph_fteq_cal 자리를 이것으로 바꾼 평균도 같이 채점한다.

사용: py -3.14 scripts/ft_range_seq.py <DATASET>/processed [--threads 4]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_range_eval import COMBO169, NCOMBO, score, summarize
from calib_range import calib_rows
from eval_rq1 import MAIN
from ft_range_bot import pluribus_flag
from range_baseline import predict as freq_predict
from train_range import eval_inputs
from train_range_seq import Batcher, keys_of, predict, prev_index, seq_net

LAM, EPOCHS, BATCH, LR = 10, 8, 256, 1e-4


def widen_seq(ck: dict) -> dict:
    """is_pluribus 1칸: x(72) 바로 뒤, GRU 요약(64) 앞에 가중치 0 칸을 끼워 시작은 원래 모델과 같게."""
    import torch
    w = ck["state"]["head.0.weight"]
    n = len(ck["mu"])
    w = torch.cat([w[:, :n], torch.zeros(w.shape[0], 1, dtype=w.dtype), w[:, n:]], 1)
    return {**ck, "mu": np.r_[ck["mu"], 0].astype(ck["mu"].dtype), "sd": np.r_[ck["sd"], 1].astype(ck["sd"].dtype),
            "state": {**ck["state"], "head.0.weight": w}}


def calib_keys(src: Path) -> np.ndarray:
    """calib_rows(range_calib, 폴드 제외) 줄 순서대로 (핸드, 좌석) 묶음 번호."""
    t = pd.read_csv(src / "tables" / "pluribus.csv", usecols=["hand_id", "split", "action"])
    t["actor"] = pd.read_csv(src / "tables" / "range2_pluribus.csv", usecols=["actor"]).actor.to_numpy()
    t = t[t.split.isin(["range_calib"]) & (t.action != 0)]
    return keys_of(t.hand_id.to_numpy(), t.actor.to_numpy())


def finetune(ck, bc, yc, tr_rows, be, ev, ev_rows, seed=2026):
    import torch
    torch.manual_seed(seed)
    net = seq_net(len(ck["mu"]), ck["hidden"])
    net.load_state_dict(ck["state"])
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    yt = torch.from_numpy(yc)
    tr = torch.from_numpy(tr_rows)
    pairs = np.flatnonzero(ev_rows[ev["prow"]])
    prow, pvec = ev["prow"][pairs], ev["pvec"][pairs]
    eq = ev["eq"][pvec]
    true = torch.from_numpy(eq[np.arange(len(pairs)), ev["combo"][prow].astype(np.int64)])
    live = torch.from_numpy(~np.isnan(eq)).float()
    eq = torch.from_numpy(np.nan_to_num(eq))
    prow = torch.from_numpy(prow.astype(np.int64))
    c169 = torch.from_numpy(COMBO169.astype(np.int64))
    inv = torch.from_numpy(1.0 / NCOMBO[COMBO169]).float()
    steps = -(-len(tr) // BATCH)
    pb = -(-len(pairs) // steps)
    net.train()
    for _ in range(EPOCHS):
        perm, pp = tr[torch.randperm(len(tr))], torch.randperm(len(pairs))
        for k in range(steps):
            i = perm[k * BATCH:(k + 1) * BATCH]
            loss = torch.nn.functional.cross_entropy(net(*bc(i)), yt[i])
            j = pp[k * pb:(k + 1) * pb]
            if len(j):
                w = net(*be(prow[j])).softmax(1)[:, c169] * inv * live[j]
                est = (w * eq[j]).sum(1) / w.sum(1)
                loss = loss + LAM * ((est - true[j]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    models = a.src.parent / "models"
    ex = (True, True)

    ck = widen_seq(torch.load(models / "range_seq_ph.pt", weights_only=False))
    Xc, yc, hc = calib_rows(a.src, ex, flag=True)
    Pc = prev_index(calib_keys(a.src))
    assert len(Pc) == len(Xc)
    ev, Xe = eval_inputs(a.src, "pluribus_calib", ex)
    Xe = np.hstack([Xe, pluribus_flag(a.src, ev["hand_id"], ev["seat"])])
    Pe = prev_index(keys_of(ev["hand_id"], ev["seat"]))
    bc, be = Batcher(Xc, Pc, ck["mu"], ck["sd"]), Batcher(Xe, Pe, ck["mu"], ck["sd"])

    # ft_range_eq.py와 같은 조각 나누기
    hands = np.unique(hc)
    fold_of = dict(zip(np.random.default_rng(2026).permutation(hands), np.arange(len(hands)) % 5))
    f_tr = np.array([fold_of[h] for h in hc])
    f_ev = np.array([fold_of[h] for h in ev["hand_id"]])
    for P, f in ((Pc, f_tr), (Pe, f_ev)):  # 앞선 줄은 언제나 같은 조각
        r, c = np.nonzero(P >= 0)
        assert (f[P[r, c]] == f[r]).all()
    print(f"보정 학습 줄 {len(Xc)}, 채점 줄 {len(Xe)}", flush=True)

    ft = json.load(open(models / "range_freq_table.json"))
    fd = summarize(score(freq_predict(ev, np.array(ft["basic"]), np.array(ft["detail"]))["freq_detail"], ev))
    red = lambda P: (lambda r: {s: round(100 * (1 - r[s]["mse"] / fd[s]["mse"]), 1) for s in fd})(summarize(score(P, ev)))

    P = np.empty((len(Xe), 169))
    for k in range(5):
        net = finetune(ck, bc, yc, np.flatnonzero(f_tr != k), be, ev, f_ev != k)
        idx = np.flatnonzero(f_ev == k)
        P[idx] = predict(net, be, len(Xe))[idx]
        print("조각", k, "끝", flush=True)
    np.save(models / "range_seq_ph_fteq_cal_cvP.npy", P.astype(np.float32))

    cv = {n: np.load(models / f"{n}_cvP.npy").astype(np.float64) for n in MAIN}
    swap = [P if n == "range_mlp_ph_fteq_cal" else cv[n] for n in MAIN]
    rep = {"range_mlp_ph_fteq_cal": red(cv["range_mlp_ph_fteq_cal"]), "range_seq_ph_fteq_cal": red(P),
           "main_mean": red(np.mean(list(cv.values()), 0)), "main_mean_ph_to_seq": red(np.mean(swap, 0)),
           "main_plus_seq": red(np.mean(list(cv.values()) + [P], 0))}
    for k, v in rep.items():
        print(k, v, flush=True)
    json.dump(rep, open(models / "range_seq_ph_fteq_cal_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
