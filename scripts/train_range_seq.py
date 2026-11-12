"""RQ1 순서 모델 (5B.37): 행동한 사람이 이번 핸드에서 앞서 한 결정들을 순서대로 읽는 범위 모델.

range_mlp_ph(72칸, 5B.7)의 입력은 앞선 행동을 '횟수'로만 센다. 여기서는 같은 사람(핸드·좌석)의 앞선 결정 줄
(상황 20 + 스택 빈칸 + 행동 4 + size_pot + 보드 26 = 52칸)을 오래된 것부터 GRU로 읽고,
그 요약(64칸)을 지금 줄 72칸 옆에 붙여 같은 MLP(512×3)로 169 유형 확률을 낸다.
→ 앞서 낸 금액, 그때 보드, 그때 상황(몇 명 남았나, 맞은 레이즈 수)까지 들어간다.

- 앞선 결정 줄은 범위 표 안에서 찾는다: 같은 (핸드, 좌석)의 앞 줄. 범위 표 줄은 핸드 안에서 시간순이고,
  폴드 줄은 그 사람의 마지막 행동이라 빼도 앞선 줄이 빠지지 않는다. 원본(handhq_decisions.csv)은 다시 읽지 않는다.
- 학습: range_train_in_ph.npz 전체. 조기 종료: range_val 전체를 인코딩한 것(_full) 중 앞 300,000줄
  (핸드 단위로 이어져 있어 앞선 줄이 빠지지 않는다).
- 채점: handhq_val, pluribus_calib의 보정 전 감소율(빈도표 detail 대비)을 range_mlp_ph와 나란히 찍는다.
  보정 전 성적이 확실히 좋을 때만 미세 조정·Pluribus 보정(ft_range_eq --calib-only)으로 넘어간다.

사용: py -3.14 scripts/train_range_seq.py <DATASET>/processed [--epochs 12] [--threads 4]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_range_eval import score, summarize
from range_baseline import predict as freq_predict
from train_range import eval_inputs, ll, load_mlp, mlp_net, table_inputs

L = 8      # 앞선 결정은 최근 8개까지 (한 사람이 한 핸드에서 8번 넘게 행동하는 일은 드묾)
D = 52     # 결정 한 줄의 기본 칸 (encode 출력, 성향·횟수 칸 앞부분)
H = 64     # GRU 요약 칸


def prev_index(keys: np.ndarray) -> np.ndarray:
    """keys: 줄마다 (핸드, 좌석) 묶음 번호, 줄은 핸드 안에서 시간순.
    → (N, L) 같은 묶음의 앞선 줄 번호. 오래된 것부터 왼쪽→오른쪽, 마지막 칸이 바로 앞 줄, 없으면 -1."""
    order = np.argsort(keys, kind="stable")
    k = keys[order]
    P = np.full((len(keys), L), -1, dtype=np.int64)
    for j in range(1, L + 1):
        same = np.zeros(len(k), bool)
        same[j:] = k[j:] == k[:-j]
        idx = np.flatnonzero(same)
        P[order[idx], L - j] = order[idx - j]
    return P


_t = prev_index(np.array([5, 7, 5, 5, 7]))
assert (_t[:, -2:] == [[-1, -1], [-1, -1], [-1, 0], [0, 2], [-1, 1]]).all() and (_t[:, :-2] == -1).all()


def keys_of(hand_id, seat) -> np.ndarray:
    return pd.factorize(pd.Series(hand_id))[0].astype(np.int64) * 16 + np.asarray(seat, dtype=np.int64)


def table_keys(src: Path, split: str) -> np.ndarray:
    """range_{split}_in_ph*.npz 줄 순서(폴드 뺀 range_{split}.csv)대로 (핸드, 포지션) 묶음 번호."""
    t = pd.read_csv(src / "tables" / f"range_{split}.csv", usecols=["hand_id", "pos", "action"])
    t = t[t.action != 0]
    return keys_of(t.hand_id.to_numpy(), t.pos.to_numpy())


def seq_net(n_in: int, hidden: int):
    import torch
    from torch import nn

    class SeqNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.cell = nn.GRUCell(D + 1, H)  # +1: 이 칸이 진짜 줄인지
            self.head = mlp_net(n_in + H, hidden)

        def forward(self, x, seq, m):
            """x (B, n_in), seq (B, L, D), m (B, L) 진짜 줄=1"""
            h = x.new_zeros(len(x), H)
            for t in range(L):
                nh = self.cell(torch.cat([seq[:, t], m[:, t:t + 1]], 1), h)
                h = torch.where(m[:, t:t + 1] > 0, nh, h)  # 빈칸은 건너뜀
            return self.head(torch.cat([x, h], 1))
    return SeqNet()


class Batcher:
    """정규화한 X와 앞선 줄 번호로 (x, seq, m) 묶음을 만든다."""

    def __init__(self, X, P, mu, sd):
        import torch
        self.x = torch.from_numpy(((X - mu) / sd).astype(np.float32))
        self.P = torch.from_numpy(P)

    def __call__(self, i):
        p = self.P[i]
        m = (p >= 0).float()
        return self.x[i], self.x[p.clamp(min=0), :D] * m[..., None], m  # 빈칸은 0


def predict(net, b: Batcher, n: int) -> np.ndarray:
    import torch
    net.eval()
    with torch.no_grad():
        return torch.cat([net(*b(torch.arange(s, min(s + 20000, n)))).softmax(1)
                          for s in range(0, n, 20000)]).numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n-val", type=int, default=300_000)
    ap.add_argument("--n", type=int, default=0, help="시험용: train 앞 n줄만 (0 = 전체)")
    a = ap.parse_args()
    import torch
    from torch import nn
    torch.manual_seed(2026)
    torch.set_num_threads(a.threads)
    models = a.src.parent / "models"
    ex = (True, True)

    Xtr, ytr = table_inputs(a.src, "train", None, ex)
    Ptr = prev_index(table_keys(a.src, "train"))
    Xva, yva = table_inputs(a.src, "val", None, ex, tail="_full")
    Pva = prev_index(table_keys(a.src, "val"))
    assert len(Ptr) == len(Xtr) and len(Pva) == len(Xva), "묶음 번호 줄 수가 npz와 다름"
    if a.n:
        Xtr, ytr, Ptr = Xtr[:a.n], ytr[:a.n], Ptr[:a.n]
        assert (Ptr < a.n).all()
    nv = min(a.n_val, len(Xva))
    # 앞 nv줄 안에서 끝나는 묶음만 쓰므로 앞선 줄도 앞 nv줄 안에 있다 (줄이 핸드 단위로 이어져 있음)
    assert (Pva[:nv] < nv).all()
    # 앞선 줄의 n_board(14번 칸)는 지금 줄보다 크지 않아야 한다 (시간순 확인)
    q = Ptr[:200000, -1]
    assert (Xtr[q[q >= 0], 14] <= Xtr[:200000][q >= 0, 14]).all(), "앞선 줄이 시간순이 아님"
    print(f"train {Xtr.shape}, val {nv}줄, 앞선 줄 수 분포(train) {np.bincount((Ptr >= 0).sum(1))}", flush=True)

    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    btr, bva = Batcher(Xtr, Ptr, mu, sd), Batcher(Xva, Pva, mu, sd)
    yt = torch.from_numpy(ytr)
    net = seq_net(Xtr.shape[1], 512)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.3, patience=0)
    out = models / ("range_seq_ph.pt" if not a.n else "range_seq_ph_smoke.pt")
    best, bad, log = 9e9, 0, []
    for ep in range(a.epochs):
        t0 = time.time()
        net.train()
        perm = torch.randperm(len(Xtr))
        for s in range(0, len(perm), 2048):
            i = perm[s:s + 2048]
            loss = nn.functional.cross_entropy(net(*btr(i)), yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = ll(predict(net, bva, nv), yva[:nv])
        sched.step(v)
        log.append({"epoch": ep, "val_logloss": round(v, 4), "sec": round(time.time() - t0)})
        print(log[-1], flush=True)
        if v < best - 1e-4:
            best, bad = v, 0
            torch.save({"state": net.state_dict(), "mu": mu, "sd": sd, "hidden": 512, "L": L, "H": H}, out)
        else:
            bad += 1
            if bad >= 2:
                break

    net.load_state_dict(torch.load(out, weights_only=False)["state"])
    old = load_mlp(models / "range_mlp_ph.pt")
    ft = json.load(open(models / "range_freq_table.json"))
    rep = {"log": log, "val_logloss_seq": best, "val_logloss_ph": ll(old(Xva[:nv]), yva[:nv])}
    print("HandHQ val 표 log-loss: 순서", round(best, 4), "/ _ph", round(rep["val_logloss_ph"], 4), flush=True)
    for name in ("handhq_val", "pluribus_calib"):
        ev, Xe = eval_inputs(a.src, name, ex)
        Pe = prev_index(keys_of(ev["hand_id"], ev["seat"]))
        # 플롭 이후 줄은 프리플롭에 한 행동이 있어야 한다 → 채점 세트에도 앞선 줄이 다 들어 있는지 확인
        post = Xe[:, 0] > 0
        print(name, "플롭 이후인데 앞선 줄 없음:", int(((Pe >= 0).sum(1)[post] == 0).sum()), "/", int(post.sum()), flush=True)
        fd = summarize(score(freq_predict(ev, np.array(ft["basic"]), np.array(ft["detail"]))["freq_detail"], ev))
        rep[name] = {}
        for tag, P in (("range_mlp_ph", old(Xe)), ("range_seq_ph", predict(net, Batcher(Xe, Pe, mu, sd), len(Xe)))):
            r = summarize(score(P, ev))
            rep[name][tag] = {s: round(100 * (1 - r[s]["mse"] / fd[s]["mse"]), 1) for s in fd}
            rep[name][tag + "_logloss"] = round(r["all"]["logloss"], 4)
            print(name, tag, "보정 전", rep[name][tag], "logloss", rep[name][tag + "_logloss"], flush=True)
        if name == "pluribus_calib":
            np.save(models / f"{out.stem}_calibP.npy", P.astype(np.float32))
    json.dump(rep, open(models / f"{out.stem}_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
