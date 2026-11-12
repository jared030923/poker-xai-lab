"""RQ1 아이디어: 고액 판돈 HandHQ로 한 번 더 길들이기 (5B.31).

Pluribus 테이블은 프로(고수)와 AI가 친다. HandHQ 전체(판돈 25~1000)로 배운 범위 모델은 저액 판돈 사람이 많다
(25NLH가 36%). 그래서 판돈 >= S인 HandHQ 줄로만 range_mlp_p를 조금 더 학습해 Pluribus 쪽에 가깝게 만든다.
이렇게 만든 모델을 ft_range_eq.py --calib-only --model range_hs{S}_mlp_p 로 Pluribus 보정해 본 결과와 비교한다.

- 학습: range_train_in_p.npz 중 판돈 >= S 줄, lr 1e-4, 최대 4 에포크. HandHQ val 중 판돈 >= S 줄의 log-loss로 가장 좋은 에포크 저장.
- 확인: Pluribus calib에서 보정 전 감소율(range_mlp_p는 6.1%, 5B.5)을 같이 찍는다. 이 단계는 Pluribus 패를 쓰지 않는다.

사용: py -3.14 scripts/ft_range_stakes.py <DATASET>/processed [--min 600]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_range_eval import score, summarize
from range_baseline import predict as freq_predict
from train_range import eval_inputs, ll, load_mlp, mlp_net


def stakes(src: Path, split: str, n_max: int | None = None) -> np.ndarray:
    """range_{split}_in_p.npz 줄 순서(폴드 뺀 range_{split}.csv, train_range.table_inputs와 같은 표본)대로 판돈."""
    t = pd.read_csv(src / "tables" / f"range_{split}.csv", usecols=["hand_id", "action"])
    t = t[t.action != 0]
    if n_max and len(t) > n_max:
        t = t.sample(n_max, random_state=2026)
    return t.hand_id.str.extract(r"_(\d+)NLH")[0].astype(int).to_numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--min", type=int, default=600)
    ap.add_argument("--epochs", type=int, default=4)
    a = ap.parse_args()
    import torch
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    models = a.src.parent / "models"
    tr, va = np.load(a.src / "tables" / "range_train_in_p.npz"), np.load(a.src / "tables" / "range_val_in_p.npz")
    mt, mv = stakes(a.src, "train") >= a.min, stakes(a.src, "val", 300_000) >= a.min
    assert len(mt) == len(tr["y"]) and len(mv) == len(va["y"]), "판돈 줄 수가 npz와 다름"
    X, y = tr["X"][mt], tr["y"][mt]
    Xv, yv = va["X"][mv], va["y"][mv]
    print(f"판돈 >= {a.min}: 학습 {len(y)}줄, val {len(yv)}줄", flush=True)

    ck = torch.load(models / "range_mlp_p.pt", weights_only=False)
    net = mlp_net(len(ck["mu"]), ck["hidden"])
    net.load_state_dict(ck["state"])
    norm = lambda A: torch.from_numpy((A - ck["mu"]) / ck["sd"]).float()
    xt, yt, xv = norm(X), torch.from_numpy(y), norm(Xv)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    out = models / f"range_hs{a.min}_mlp_p.pt"

    def val():
        net.eval()
        with torch.no_grad():
            return ll(torch.cat([net(xv[s:s + 50000]).softmax(1) for s in range(0, len(xv), 50000)]).numpy(), yv)

    best, log = val(), []
    print("시작 val log-loss", round(best, 4), flush=True)
    torch.save(ck, out)
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(xt))
        for s in range(0, len(xt), 2048):
            i = perm[s:s + 2048]
            loss = torch.nn.functional.cross_entropy(net(xt[i]), yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = val()
        log.append({"epoch": ep, "val_logloss": round(v, 4)})
        print(log[-1], flush=True)
        if v < best - 1e-4:
            best = v
            torch.save({**ck, "state": net.state_dict()}, out)
        else:
            break

    ev, Xe = eval_inputs(a.src, "pluribus_calib", (True, False))
    ft = json.load(open(models / "range_freq_table.json"))
    fd = summarize(score(freq_predict(ev, np.array(ft["basic"]), np.array(ft["detail"]))["freq_detail"], ev))
    rep = {"min_stakes": a.min, "rows": int(len(y)), "log": log}
    for name in ("range_mlp_p", out.stem):
        r = summarize(score(load_mlp(models / f"{name}.pt")(Xe), ev))
        rep[name] = {s: round(100 * (1 - r[s]["mse"] / fd[s]["mse"]), 1) for s in fd}
        print(name, "Pluribus calib 보정 전", rep[name], "logloss", round(r["all"]["logloss"], 4), flush=True)
    json.dump(rep, open(models / f"{out.stem}_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
