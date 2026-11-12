"""③ 폴드 모델 MLP(PyTorch). train_fold.py의 LightGBM과 같은 데이터·같은 점수로 비교한다.
사용:
  python scripts/train_fold_mlp.py <DATASET>/processed [--n 3000000] [--epochs 8]
출력 (<DATASET>/models/): fold_mlp.pt (가중치 + 전처리 값), fold_mlp_report.json
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))  # python -I로 돌려도 같은 폴더 모듈을 찾게
from features import FEATURES, POS, STREETS
from train_fold import SEED, calib, load, score

LOG = ["pot", "to_call", "stack", "spr"]  # 꼬리가 긴 금액 칸은 log(1+x)로 줄인다
NUM = [c for c in FEATURES if c not in ("street", "pos")]


class Prep:
    """표 → 신경망 입력. 스트리트·포지션 원-핫, 금액 로그, 빈칸(iPoker 스택)은 중앙값 + 빈칸 표시 칸, 표준화.
    중앙값·평균·표준편차는 train에서만 구한다."""

    def __init__(self, X):
        v = self._num(X)
        self.med = np.nanmedian(v, axis=0)
        v = np.where(np.isnan(v), self.med, v)
        self.mu, self.sd = v.mean(0), v.std(0) + 1e-6

    def _num(self, X):
        v = X[NUM].to_numpy("float32").copy()
        for c in LOG:
            i = NUM.index(c)
            v[:, i] = np.log1p(v[:, i])
        return v

    def __call__(self, X) -> torch.Tensor:
        v = self._num(X)
        miss = np.isnan(v[:, [NUM.index("stack")]]).astype("float32")
        v = (np.where(np.isnan(v), self.med, v) - self.mu) / self.sd
        oh = [np.eye(n, dtype="float32")[X[c].to_numpy()] for c, n in (("street", len(STREETS)), ("pos", len(POS)))]
        out = np.hstack([v, miss] + oh).astype("float32")
        assert not np.isnan(out).any()
        return torch.from_numpy(out)


def net(d: int, hidden=(256, 256, 128), dropout=0.0) -> nn.Module:
    layers = []
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout else [])
        d = h
    return nn.Sequential(*layers, nn.Linear(d, 1))


def fit(xtr, ytr, xes, yes, hidden=(256, 256, 128), lr=1e-3, dropout=0.0, bs=4096, epochs=8, decay=0.7,
        seed=SEED, log=print):
    """조기 종료 세트(xes, yes)의 log-loss가 2번 연속 안 좋아지면 멈추고, 가장 좋았던 에폭의 모델을 돌려준다."""
    torch.manual_seed(seed)
    m = net(xtr.shape[1], hidden, dropout)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    yt = torch.from_numpy(ytr.astype("float32"))
    best, best_state, bad = 9.0, None, 0
    for ep in range(epochs):
        t = time.time()
        m.train()
        for idx in torch.randperm(len(yt)).split(bs):
            opt.zero_grad()
            loss_fn(m(xtr[idx]).squeeze(1), yt[idx]).backward()
            opt.step()
        ll = score(yes, predict(m, xes))["log_loss"]
        log(f"epoch {ep + 1}  val log_loss {ll:.5f}  {time.time() - t:.0f}s")
        if ll < best - 1e-5:
            best, best_state, bad = ll, {k: v.clone() for k, v in m.state_dict().items()}, 0
        elif (bad := bad + 1) >= 2:
            break
        for g in opt.param_groups:  # 매 에폭 학습률을 줄여 끝에서 안정되게
            g["lr"] *= decay
    m.load_state_dict(best_state)
    return m, best


@torch.no_grad()
def predict(m, x, bs=65536) -> np.ndarray:
    m.eval()
    return np.concatenate([torch.sigmoid(m(x[i:i + bs])).squeeze(1).numpy() for i in range(0, len(x), bs)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("processed")
    ap.add_argument("--n", type=int, default=3_000_000, help="train에서 뽑을 줄 수 (0이면 전부)")
    ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    src = Path(a.processed) / "tables"
    out = Path(a.processed).parent / "models"
    out.mkdir(exist_ok=True)

    t = time.time()
    Xtr, ytr = load(src / "fold_train.csv", a.n)
    Xva, yva = load(src / "fold_val.csv")
    prep = Prep(Xtr)
    xtr, xva = prep(Xtr), prep(Xva)
    print(f"load+prep {time.time() - t:.0f}s  train {len(ytr):,}  val {len(yva):,}  input {xtr.shape[1]}", flush=True)

    # 조기 종료는 train_fold.py와 같은 val 100만 줄로 판단한다
    es = np.random.default_rng(SEED).choice(len(yva), min(len(yva), 1_000_000), replace=False)
    m, best = fit(xtr, ytr, xva[es], yva[es], epochs=a.epochs, log=lambda s: print(s, flush=True))

    p = predict(m, xva)
    torch.save({"state_dict": m.state_dict(), "med": prep.med, "mu": prep.mu, "sd": prep.sd,
                "num": NUM, "log": LOG}, out / "fold_mlp.pt")
    report = {"n_train": len(ytr), "n_val": len(yva), "score": score(yva, p), "calibration": calib(yva, p),
              "arch": str(m), "best_es_log_loss": best}
    (out / "fold_mlp_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\nmlp " + "  ".join(f"{k} {v:.4f}" for k, v in report["score"].items()))


if __name__ == "__main__":
    main()
