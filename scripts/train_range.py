"""RQ1 범위 모델: 상황 + 상대 행동 + 보드 → 상대 패 169 유형 확률 (다중 분류).

학습: HandHQ train 쇼다운에서 패가 보이는 줄 (tables/range_train.csv, 폴드 줄 제외)
조기 종료: range_val.csv 일부 (log-loss)
채점: build_range_eval.score() 로 range_eval/handhq_val, pluribus_calib (rq1_eval은 최종 때 한 번만)

입력 (n_in칸):
  공통 특징 20개 (금액은 log1p, 스택 빈칸은 0 + 빈칸 표시 칸) + 행동 4종 원핫 + size_pot
  + 보드 랭크별 장수 13칸 + 보드에서 가장 많은 무늬의 랭크별 유무 13칸
  (출력 169 유형은 무늬를 구분하지 않으므로 보드도 무늬 대신 '랭크'와 '플러시 무늬의 랭크'로 넣는다)

사용:
  python scripts/train_range.py <DATASET>/processed --model mlp          # 전체 train
  python scripts/train_range.py <DATASET>/processed --model lgbm --n 500000
  python scripts/train_range.py <DATASET>/processed --model mlp --player   # + 행동한 사람 성향 6칸 (58칸)
  python scripts/train_range.py <DATASET>/processed --model mlp --player --hist   # + 이번 핸드 앞선 행동 14칸 (72칸)
처음 실행 때 tables/range_{train,val}_in.npz 를 만들어 둔다 (보드 붙이기, 몇 분).
2~6인 데이터(processed26: 표에 n_seats 칸)면 52칸 바로 뒤에 n_seats 1칸이 붙고(53칸, 성향·이력은 그 뒤),
모델 이름은 range26_... 으로 저장돼 6인 모델(range_...)을 덮어쓰지 않는다.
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
from build_range_eval import load, score, summarize
from build_range_player import HIST, PROFILE
from features import FEATURES, RANKS

LOG_COLS = [FEATURES.index(c) for c in ("pot", "to_call", "stack", "spr")]
STACK = FEATURES.index("stack")
NB = FEATURES.index("n_board")
POT = FEATURES.index("pot")


def board_feats(boards: list[str]) -> np.ndarray:
    """보드 문자열 → (N, 26): 랭크별 장수 13 + 가장 많은 무늬의 랭크 유무 13."""
    out = np.zeros((len(boards), 26), np.float32)
    for i, b in enumerate(boards):
        cs = [b[j:j + 2] for j in range(0, len(b), 2)]
        if not cs:
            continue
        suits = [c[1] for c in cs]
        fs = max(sorted(set(suits)), key=suits.count)  # 정렬: 개수가 같을 때 실행마다 다른 무늬가 뽑히지 않게
        for c in cs:
            r = RANKS.index(c[0])
            out[i, r] += 1
            if c[1] == fs:
                out[i, 13 + r] = 1
    return out


def encode(F: np.ndarray, action: np.ndarray, size_pot: np.ndarray, boards: list[str], seats=None) -> np.ndarray:
    """F: (N, 20) 공통 특징 (FEATURES 순서), action: 1~4 (폴드 제외). seats(N,) = 시작 인원 (2~6인 모델만)."""
    F = F.astype(np.float32).copy()
    miss = np.isnan(F[:, STACK])
    F[:, LOG_COLS] = np.log1p(np.clip(np.nan_to_num(F[:, LOG_COLS]), 0, None))
    F = np.nan_to_num(F)
    act = np.eye(5, dtype=np.float32)[action.astype(int)][:, 1:]
    bf = board_feats(boards)
    assert (bf[:, :13].sum(1) == F[:, NB]).all(), "보드 장수와 n_board가 다름"
    return np.hstack([F, miss[:, None].astype(np.float32), act,
                      np.clip(size_pot, 0, 5)[:, None].astype(np.float32), bf]
                     + ([] if seats is None else [np.asarray(seats, np.float32)[:, None]]))


def seats_of(t) -> np.ndarray | None:
    """표에 n_seats 칸이 있으면 그 값, 없으면 None (6인 모델 입력)."""
    return t["n_seats"].to_numpy() if "n_seats" in t else None


def uses_seats(src: Path) -> bool:
    with open(src / "tables" / "range_train.csv", encoding="utf-8") as f:
        return "n_seats" in f.readline().strip().split(",")


def version(src: Path) -> str:
    """processed → "", processed26 → "26". 모델 이름 range{v}_... 에 붙여 데이터별로 따로 저장."""
    return src.resolve().name.removeprefix("processed")


def hand_boards(path: Path, ids: set) -> dict:
    out = {}
    for ch in pd.read_csv(path, usecols=["hand_id", "board"], dtype=str, keep_default_na=False, chunksize=2_000_000):
        ch = ch[ch.hand_id.isin(ids)]
        out.update(zip(ch.hand_id, ch.board))
    return out


def extra_cols(player: bool, hist: bool) -> tuple[list, str]:
    """range2 표에서 붙일 칸과 파일 이름 꼬리 (_p, _ph)."""
    cols = (PROFILE if player else []) + (HIST if hist else [])
    return cols, ("_" + "p" * player + "h" * hist) if cols else ""


def table_inputs(src: Path, split: str, n_max: int | None, extra: list, tail: str = "") -> tuple[np.ndarray, np.ndarray]:
    cache = src / "tables" / f"range_{split}_in{extra_cols(*extra)[1]}{tail}.npz"
    extra = extra_cols(*extra)[0]
    if cache.exists():
        z = np.load(cache)
        return z["X"], z["y"]
    t = pd.read_csv(src / "tables" / f"range_{split}.csv")
    if extra:  # range2_{split}.csv 는 range_{split}.csv 와 줄 순서가 같다
        t2 = pd.read_csv(src / "tables" / f"range2_{split}.csv", usecols=["hand_id"] + extra)
        assert len(t2) == len(t) and (t2.hand_id.to_numpy() == t.hand_id.to_numpy()).all(), "range2 줄 순서가 다름"
        t[extra] = t2[extra].to_numpy()
    t = t[t.action != 0]  # 폴드한 사람은 범위가 필요 없다
    if n_max and len(t) > n_max:
        t = t.sample(n_max, random_state=2026)
    hb = hand_boards(src / "handhq_hands.csv", set(t.hand_id))
    nb = t.n_board.astype(int).to_numpy()
    boards = [hb[h][:2 * n] for h, n in zip(t.hand_id, nb)]
    X = encode(t[FEATURES].to_numpy(), t.action.to_numpy(), t.size_pot.to_numpy(), boards, seats_of(t))
    if extra:
        X = np.hstack([X, t[extra].to_numpy(np.float32)])
    y = t.hand_class.to_numpy().astype(np.int64)
    np.savez(cache, X=X, y=y)
    return X, y


def subset_rows(ev: dict, m: np.ndarray) -> dict:
    """평가 npz에서 결정 줄 m만 남긴다. 쌍(prow, pvec)은 남는 줄 것만, prow는 새 줄 번호로. eq·cls는 pvec이 가리키므로 그대로."""
    n, new = len(m), np.cumsum(m) - 1
    k = m[ev["prow"]]
    out = {key: (v[m] if len(v) == n and key not in ("eq", "cls") else v) for key, v in ev.items()}
    out["prow"], out["pvec"] = new[ev["prow"][k]], ev["pvec"][k]
    return out


def eval_inputs(src: Path, name: str, extra: tuple) -> tuple[dict, np.ndarray]:
    """extra = (player, hist)"""
    extra = extra_cols(*extra)[0]
    ev = load(src / "range_eval" / f"{name}.npz")
    hands = "pluribus_hands.csv" if name.startswith("pluribus") else "handhq_hands.csv"
    hb = hand_boards(src / hands, set(ev["hand_id"]))
    m = np.array([h in hb for h in ev["hand_id"]])
    if not m.all():
        # processed26은 7석 이상 테이블을 뺐는데 handhq_val npz(6인 데이터에서 복사)에는 그 판이 있다 → 그 줄은 빼고 채점
        assert not name.startswith("pluribus"), f"{name}: 판 {(~m).sum()}개가 {hands}에 없음"
        ev = subset_rows(ev, m)
    boards = [hb[h][:2 * int(n)] for h, n in zip(ev["hand_id"], ev["X"][:, NB])]
    # shortcut: range_eval npz는 6인 데이터에서 만든 것을 복사해 쓰므로 n_seats=6. 2~6인 npz를 새로 만들면 n_seats를 저장할 것
    seats = ev.get("n_seats", np.full(len(boards), 6)) if uses_seats(src) else None
    X = encode(ev["X"], ev["action"], ev["size_pot"], boards, seats)
    if extra:  # npz 줄 ↔ range2 줄: (핸드, 행동한 좌석, 스트리트, 팟)이 같으면 같은 결정
        t2 = pd.read_csv(src / "tables" / ("range2_pluribus.csv" if name.startswith("pluribus") else "range2_val.csv"))
        # 팟은 npz에 float32로 저장돼 있으므로 같은 float32로 맞춰 비교한다 (반올림하면 23.825 같은 값이 어긋남)
        idx = {(h, int(a), int(s), float(np.float32(p))): i for i, (h, a, s, p) in
               enumerate(zip(t2.hand_id, t2.actor, t2.street, t2.pot))}
        r = [idx[(h, int(a), int(f[0]), float(f[POT]))] for h, a, f in zip(ev["hand_id"], ev["seat"], ev["X"])]
        X = np.hstack([X, t2[extra].to_numpy(np.float32)[r]])
    return ev, X


def ll(P: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None)).mean())


# ---------- 모델 ----------

def fit_mlp(Xtr, ytr, Xva, yva, out: Path, hidden=512, epochs=12, batch=2048, lr=1e-3):
    import torch
    from torch import nn
    torch.manual_seed(2026)
    torch.set_num_threads(8)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    net = mlp_net(Xtr.shape[1], hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.3, patience=0)
    xt, yt = torch.from_numpy((Xtr - mu) / sd), torch.from_numpy(ytr)
    xv = torch.from_numpy((Xva - mu) / sd)
    best, bad, log = 9e9, 0, []
    for ep in range(epochs):
        t0 = time.time()
        net.train()
        perm = torch.randperm(len(xt))
        for s in range(0, len(xt), batch):
            i = perm[s:s + batch]
            loss = nn.functional.cross_entropy(net(xt[i]), yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            Pv = torch.cat([net(xv[s:s + 50000]).softmax(1) for s in range(0, len(xv), 50000)]).numpy()
        v = ll(Pv, yva)
        sched.step(v)
        log.append({"epoch": ep, "val_logloss": v, "sec": round(time.time() - t0)})
        print(log[-1], flush=True)
        if v < best - 1e-4:
            best, bad = v, 0
            torch.save({"state": net.state_dict(), "mu": mu, "sd": sd, "hidden": hidden}, out)
        else:
            bad += 1
            if bad >= 2:
                break
    return load_mlp(out), log


def mlp_net(n_in: int, hidden: int):
    from torch import nn
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 169))


def load_mlp(path: Path):
    """저장된 .pt → predict(X) (169 유형 확률)."""
    import torch
    ck = torch.load(path, weights_only=False)
    mu, sd = ck["mu"], ck["sd"]
    net = mlp_net(len(mu), ck["hidden"])
    net.load_state_dict(ck["state"])
    net.eval()

    def predict(X):
        with torch.no_grad():
            x = torch.from_numpy((X - mu) / sd)
            return torch.cat([net(x[s:s + 50000]).softmax(1) for s in range(0, len(x), 50000)]).numpy()
    return predict


def fit_lgbm(Xtr, ytr, Xva, yva, out: Path):
    import lightgbm as lgb
    params = dict(objective="multiclass", num_class=169, learning_rate=0.1, num_leaves=63, min_data_in_leaf=200,
                  feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, num_threads=8, verbose=-1, seed=2026)
    dtr, dva = lgb.Dataset(Xtr, ytr), lgb.Dataset(Xva, yva)
    log = {}
    m = lgb.train(params, dtr, 1000, valid_sets=[dva], callbacks=[lgb.early_stopping(20), lgb.log_evaluation(10),
                                                                    lgb.record_evaluation(log)])
    m.save_model(out)
    return m.predict, [{"round": i, "val_logloss": v} for i, v in enumerate(log["valid_0"]["multi_logloss"])][-1:]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--model", choices=["mlp", "lgbm"], default="mlp")
    ap.add_argument("--n", type=int, default=0, help="train에서 쓸 줄 수 (0 = 전체)")
    ap.add_argument("--n-val", type=int, default=300_000)
    ap.add_argument("--player", action="store_true", help="행동한 사람의 성향 6칸 추가 (build_range_player.py 먼저)")
    ap.add_argument("--hist", action="store_true", help="이번 핸드에서 행동한 사람이 앞서 한 행동 14칸 추가")
    ap.add_argument("--eval-only", action="store_true", help="MLP: 학습 없이 저장된 .pt로 채점만")
    a = ap.parse_args()
    models = a.src.parent / "models"

    ex = (a.player, a.hist)
    Xtr, ytr = table_inputs(a.src, "train", None, ex)
    Xva, yva = table_inputs(a.src, "val", a.n_val, ex)
    if a.n and a.n < len(Xtr):
        i = np.random.default_rng(2026).choice(len(Xtr), a.n, replace=False)
        Xtr, ytr = Xtr[i], ytr[i]
    print(f"train {Xtr.shape}, val {Xva.shape}", flush=True)

    tag = f"range{version(a.src)}_{a.model}" + extra_cols(*ex)[1] + (f"_{a.n // 1000}k" if a.n else "")
    t0 = time.time()
    if a.eval_only:
        predict, log = load_mlp(models / f"{tag}.pt"), "eval-only (학습 기록은 _run.log)"
    elif a.model == "mlp":
        predict, log = fit_mlp(Xtr, ytr, Xva, yva, models / f"{tag}.pt")
    else:
        predict, log = fit_lgbm(Xtr, ytr, Xva, yva, str(models / f"{tag}.txt"))
    report = {"model": a.model, "n_train": len(Xtr), "train_sec": round(time.time() - t0), "log": log,
              "val_table_logloss": ll(predict(Xva), yva)}
    print("val 표 log-loss (169 유형)", round(report["val_table_logloss"], 4), flush=True)

    # rq1_eval(pluribus_eval)은 최종 평가 때 한 번만 본다
    for name in ("handhq_val", "pluribus_calib"):
        ev, Xe = eval_inputs(a.src, name, ex)
        report[name] = summarize(score(predict(Xe), ev))
        print(name, {k: (v["n"], round(v["rmse"], 4), round(v["logloss"], 3), round(v["ece"], 4))
                     for k, v in report[name].items()}, flush=True)
    json.dump(report, open(models / f"{tag}_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
