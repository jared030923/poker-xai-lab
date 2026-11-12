"""RQ1 범위 모델 3차: 보드에 맞춰 '조합(1,326개)' 단위로 확률을 내는 모델.

지금까지 모델은 169 유형(AKs 등) 확률만 냈고, 채점 때 유형 안의 조합에 똑같이 나눴다.
그런데 플롭부터는 같은 AKs라도 보드와 맞는 조합(플러시 드로우 등)과 아닌 조합의 행동이 다르다.
그래서 조합마다 '이 보드에서의 족보·드로우·강도' 특징 φ(12칸)를 계산해 출력에 더한다.

  조합 점수 = 기존 MLP의 유형 점수[유형] - log(유형의 조합 수) + u(상황) · φ(조합, 보드)
  - u(상황): MLP 마지막 숨은 층에서 나오는 12개 가중치 (새로 붙인 층, 처음엔 0)
  - φ: 족보 9칸(하이카드~스트레이트 플러시, strength.MADE_CLASSES) + 드로우 1칸 + 강도 백분위 p, p² (보드 위 살아있는 조합 중 순위)
  - 보드와 겹치는 조합은 확률 0. 프리플롭은 φ = 0 → 기존 모델과 똑같다.
  처음(u = 0)에는 기존 모델과 같은 점수가 나온다(아래에서 확인).

순서: ① HandHQ train 일부로 기존 range_mlp_p.pt에서 이어 학습 → range_mlp_pc.pt
      ② HandHQ val, Pluribus calib 채점 (보정 없음)
      ③ Pluribus 미세 조정 교차 검증 (calib_range.py / ft_range_bot.py와 같은 5조각, bot_train 20%는 안 씀)
      ④ 가장 좋은 방식을 전체로 다시 학습 → range_mlp_pc_ft.pt
rq1_eval은 보지 않는다.

사용: python scripts/range_combo.py <DATASET>/processed [--n 1500000] [--epochs 2]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from build_range_eval import COMBO169, NCOMBO, cards, load, score, summarize
from calib_range import calib_rows, showdown_seats
from ft_range_bot import bot_holdout
from range_baseline import predict as freq_predict
from train_range import NB, eval_inputs, mlp_net

from engine.cards import combo_index
from engine.fasteval import COMBOS, board_classes
from engine.fasteval import score as hand_score

K = 12
EX = (True, False)  # 성향 6칸 (range_mlp_p와 같은 입력)


# ---------- 보드별 조합 특징 ----------

def phi_board(board: tuple) -> np.ndarray:
    """(1326, 3) uint8: [족보 0~8 (보드 없음 254, 겹침 255), 드로우 0/1, 강도 백분위 0~255]."""
    out = np.zeros((1326, 3), np.uint8)
    if not board:
        out[:, 0] = 254
        return out
    cls = board_classes(list(board))
    live = cls >= 0
    s = hand_score(np.hstack([COMBOS, np.tile(np.array(board, np.int64), (1326, 1))]))
    sl = np.sort(s[live])
    pct = (np.searchsorted(sl, s, "left") + np.searchsorted(sl, s, "right")) / 2 / live.sum()  # 같은 점수는 평균 순위
    out[:, 0] = np.where(live, cls // 2, 255)
    out[:, 1] = np.where(live, cls % 2, 0)
    out[:, 2] = np.where(live, np.round(pct * 255), 0)
    return out


def phi_table(boards: list[str], pool: Pool) -> tuple[np.ndarray, np.ndarray]:
    """보드 문자열 목록 → (서로 다른 보드 표 (U, 1326, 3), 줄마다 표 번호)."""
    keys = [tuple(sorted(cards(b))) for b in boards]
    uniq = list(dict.fromkeys(keys))
    tab = np.stack(pool.map(phi_board, uniq, chunksize=64))
    idx = {k: i for i, k in enumerate(uniq)}
    return tab, np.array([idx[k] for k in keys], np.int32)


def hands_info(path: Path, ids: set) -> dict:
    """hand_id → (holes 목록, 보드 문자열)."""
    out = {}
    for ch in pd.read_csv(path, usecols=["hand_id", "holes", "board"], dtype=str, keep_default_na=False, chunksize=2_000_000):
        ch = ch[ch.hand_id.isin(ids)]
        out.update(zip(ch.hand_id, zip(ch.holes.str.split(), ch.board)))
    return out


def combos_boards(info: dict, hid, pos, nb) -> tuple[np.ndarray, list[str]]:
    """holes는 포지션(POS: SB, BB, UTG, ...) 순서다 → 표의 pos 칸(포지션 번호)으로 찾는다."""
    c = np.array([combo_index(*cards(info[h][0][int(p)])) for h, p in zip(hid, pos)], np.int64)
    return c, [info[h][1][:2 * int(n)] for h, n in zip(hid, nb)]


# ---------- 모델 ----------

def feats(ph):
    import torch
    made = ph[..., 0].long().clamp(max=9)
    oh = torch.nn.functional.one_hot(made, 10)[..., :9].float()
    d, p = ph[..., 1:2].float(), ph[..., 2:3].float() / 255
    return torch.cat([oh, d, p, p * p], -1)


def build(ck: dict):
    import torch
    from torch import nn

    class ComboNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = mlp_net(len(ck["mu"]), ck["hidden"])
            self.u = nn.Linear(ck["hidden"], K)
            self.register_buffer("cls", torch.from_numpy(COMBO169.astype(np.int64)))
            self.register_buffer("logn", torch.from_numpy(np.log(NCOMBO).astype(np.float32)))

        def forward(self, x, ph):
            h = self.body[:-1](x)
            lg = (self.body[-1](h) - self.logn)[:, self.cls] + torch.einsum("bk,bjk->bj", self.u(h), feats(ph))
            return lg.masked_fill(ph[..., 0] == 255, -1e9)

    net = ComboNet()
    if "u" in ck:  # 조합 모델 체크포인트
        net.load_state_dict(ck["state"])
    else:  # 기존 169 유형 MLP에서 시작: u = 0
        net.body.load_state_dict(ck["state"])
        nn.init.zeros_(net.u.weight)
        nn.init.zeros_(net.u.bias)
    return net


def predict(net, ck, X, idx, tab, batch=4096) -> np.ndarray:
    """(N, 1326) 조합 확률."""
    import torch
    net.eval()
    out = np.empty((len(X), 1326), np.float32)
    with torch.no_grad():
        for s in range(0, len(X), batch):
            x = torch.from_numpy((X[s:s + batch] - ck["mu"]) / ck["sd"]).float()
            out[s:s + batch] = net(x, torch.from_numpy(tab[idx[s:s + batch]])).softmax(1).numpy()
    return out


def fit(ck, X, idx, tab, y, out: Path, epochs, lr, batch, on_epoch=None, freeze=False):
    """조합 정답 y(0~1325)로 학습. on_epoch(net)가 점수를 주면 가장 좋은 에포크를 저장.
    freeze=True면 기존 MLP(몸통)는 그대로 두고 새 층 u만 학습한다."""
    import torch
    torch.manual_seed(2026)
    torch.set_num_threads(8)
    net = build(ck)
    groups = [{"params": net.u.parameters(), "lr": lr * 10}]
    if freeze:
        net.body.requires_grad_(False)
    else:
        groups.append({"params": net.body.parameters(), "lr": lr})
    opt = torch.optim.Adam(groups)
    xt = torch.from_numpy((X - ck["mu"]) / ck["sd"]).float()
    yt = torch.from_numpy(y)
    best = 9e9
    save = lambda: torch.save({**{k: v for k, v in ck.items() if k != "state"}, "state": net.state_dict(), "u": True}, out)
    for ep in range(epochs):
        t0 = time.time()
        net.train()
        perm = torch.randperm(len(xt))
        tot = 0.0
        for s in range(0, len(xt), batch):
            i = perm[s:s + batch]
            loss = torch.nn.functional.cross_entropy(net(xt[i], torch.from_numpy(tab[idx[i.numpy()]])), yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(i)
        v = on_epoch(net) if on_epoch else None
        print({"epoch": ep, "train_loss": round(tot / len(xt), 4), "val": v, "sec": round(time.time() - t0)}, flush=True)
        if v is None or v < best:
            best = v if v is not None else best
            save()
    ck2 = torch.load(out, weights_only=False)
    net.load_state_dict(ck2["state"])
    return net, ck2


# ---------- 데이터 ----------

def handhq_train(src: Path, n: int, pool: Pool):
    z = np.load(src / "tables" / "range_train_in_p.npz")
    X, y169 = z["X"], z["y"]
    t = pd.read_csv(src / "tables" / "range_train.csv", usecols=["hand_id", "pos", "action", "n_board"])
    keep = (t.action != 0).to_numpy()
    hid, nb, act = t.hand_id.to_numpy()[keep], t.n_board.to_numpy()[keep], t.pos.to_numpy()[keep]
    assert len(hid) == len(X), "입력 캐시와 range_train 줄 수가 다름"
    r = np.sort(np.random.default_rng(2026).choice(len(X), n, replace=False))
    info = hands_info(src / "handhq_hands.csv", set(hid[r]))
    c, boards = combos_boards(info, hid[r], act[r], nb[r])
    assert (COMBO169[c] == y169[r]).all(), "패 → 유형이 정답과 다름 (자리 순서 확인)"
    tab, idx = phi_table(boards, pool)
    return X[r], c, idx, tab


def eval_set(src: Path, name: str, pool: Pool):
    ev, X = eval_inputs(src, name, EX)
    hb = hands_info(src / ("pluribus_hands.csv" if name.startswith("pluribus") else "handhq_hands.csv"), set(ev["hand_id"]))
    tab, idx = phi_table([hb[h][1][:2 * int(n)] for h, n in zip(ev["hand_id"], ev["X"][:, NB])], pool)
    return ev, X, idx, tab


def pluribus_train(src: Path, splits: tuple, pool: Pool):
    """calib_rows와 같은 줄 순서 + 조합 정답 + 보드 특징."""
    X, y169, hid = calib_rows(src, EX, splits)
    t = pd.read_csv(src / "tables" / "pluribus.csv", usecols=["split", "pos", "action", "n_board"])
    m = (t.split.isin(splits) & (t.action != 0)).to_numpy()
    info = hands_info(src / "pluribus_hands.csv", set(hid))
    c, boards = combos_boards(info, hid, t.pos.to_numpy()[m], t.n_board.to_numpy()[m])
    assert (COMBO169[c] == y169).all(), "Pluribus 패 → 유형이 정답과 다름"
    tab, idx = phi_table(boards, pool)
    return X, c, idx, tab, hid


def red(r, f):
    return {k: round(100 * (1 - r[k]["mse"] / f[k]["mse"]), 1) for k in f}


if __name__ == "__main__":
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--n", type=int, default=1_500_000, help="HandHQ train에서 쓸 줄 수")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--freeze", action="store_true", help="① HandHQ 단계에서 기존 MLP는 고정, u만 학습 (파일 이름 끝 _fz)")
    a = ap.parse_args()
    models = a.src.parent / "models"
    fz = "_fz" if a.freeze else ""
    base = torch.load(models / "range_mlp_p.pt", weights_only=False)
    ft = json.load(open(models / "range_freq_table.json"))
    rep = {}

    with Pool(8) as pool:
        t0 = time.time()
        evh = eval_set(a.src, "handhq_val", pool)
        evp = eval_set(a.src, "pluribus_calib", pool)
        Xtr, ctr, itr, ttr = handhq_train(a.src, a.n, pool)
        Xb, cb, ib, tb, hb = pluribus_train(a.src, ("bot_train",), pool)
        Xc, cc, ic, tc, hc = pluribus_train(a.src, ("range_calib",), pool)
        print(f"준비 {time.time() - t0:.0f}s: HandHQ 학습 {len(ctr)}줄 (보드 {len(ttr)}), "
              f"Pluribus bot {len(cb)} / calib {len(cc)}줄", flush=True)

    fd = {k: summarize(score(freq_predict(e[0], np.array(ft["basic"]), np.array(ft["detail"]))["freq_detail"], e[0]))
          for k, e in (("handhq_val", evh), ("pluribus_calib", evp))}

    def ev_score(net, ck, e):
        return summarize(score(predict(net, ck, e[1], e[2], e[3]), e[0]))

    # 처음(u = 0)은 기존 모델과 같아야 한다
    net0 = build(base)
    s0 = ev_score(net0, base, evp)
    print("시작 상태 Pluribus calib RMSE", round(s0["all"]["rmse"], 4), "(range_mlp_p 0.2026이어야 함)", flush=True)
    assert abs(s0["all"]["rmse"] - 0.2026) < 5e-4

    # ① HandHQ 이어 학습 (에포크마다 HandHQ val 승률 MSE로 고름)
    out = models / f"range_mlp_pc{fz}.pt"
    net, ck = fit(base, Xtr, itr, ttr, ctr, out, a.epochs, 1e-4, 1024,
                  on_epoch=lambda n: round(ev_score(n, base, evh)["all"]["mse"], 6), freeze=a.freeze)
    for name, e in (("handhq_val", evh), ("pluribus_calib", evp)):
        r = ev_score(net, ck, e)
        rep[name] = {"score": r, "reduction": red(r, fd[name])}
        print(name, "RMSE", {k: round(v["rmse"], 4) for k, v in r.items()}, "감소율", rep[name]["reduction"],
              "ECE", round(r["all"]["ece"], 4), flush=True)

    # ③ Pluribus 미세 조정 교차 검증 (calib_range.py와 같은 5조각)
    hold = bot_holdout(a.src)
    kb = ~np.isin(hb, list(hold))
    hands = np.unique(hc)
    fold_of = dict(zip(np.random.default_rng(2026).permutation(hands), np.arange(len(hands)) % 5))
    f_tr = np.array([fold_of[h] for h in hc])
    ev = evp[0]
    f_ev = np.array([fold_of[h] for h in ev["hand_id"]])
    sds = showdown_seats(a.src)
    sd_pair = np.array([(h, int(s)) in sds for h, s in zip(ev["hand_id"], ev["seat"])])[ev["prow"]]
    off = len(tb)  # bot 표 뒤에 calib 표를 붙여 한 표로
    tbc = np.concatenate([tb, tc])
    tmp = models / f"range_mlp_pc{fz}_cv.pt"
    variants = [("calib_e4", False, 4), ("bot_e8", True, 8)]
    for name, use_bot, ep in variants:
        P = np.empty((len(evp[1]), 1326), np.float32)
        for k in range(5):
            m = f_tr != k
            X = np.vstack([Xb[kb], Xc[m]]) if use_bot else Xc[m]
            y = np.r_[cb[kb], cc[m]] if use_bot else cc[m]
            ix = np.r_[ib[kb], ic[m] + off] if use_bot else ic[m] + off
            n2, c2 = fit(ck, X, ix, tbc, y, tmp, ep, 1e-4, 256)
            e = f_ev == k
            P[e] = predict(n2, c2, evp[1][e], evp[2][e], evp[3])
        sc = score(P, ev)
        r = summarize(sc)
        rep[name] = {"score": r, "reduction": red(r, fd["pluribus_calib"]),
                     "showdown": summarize(sc, sd_pair)["all"], "no_showdown": summarize(sc, ~sd_pair)["all"]}
        print(name, "감소율", rep[name]["reduction"], "ECE", round(r["all"]["ece"], 4), flush=True)
    tmp.unlink()

    # ④ 최종: 가장 좋은 방식을 전체로
    best = min(variants, key=lambda v: rep[v[0]]["score"]["all"]["mse"])
    X = np.vstack([Xb[kb], Xc]) if best[1] else Xc
    y = np.r_[cb[kb], cc] if best[1] else cc
    ix = np.r_[ib[kb], ic + off] if best[1] else ic + off
    fit(ck, X, ix, tbc, y, models / f"range_mlp_pc{fz}_ft.pt", best[2], 1e-4, 256)
    rep["chosen"] = best[0]
    rep["freq_detail"] = fd
    json.dump(rep, open(models / f"range_mlp_pc{fz}_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("선택", best[0], f"→ range_mlp_pc{fz}_ft.pt", flush=True)
