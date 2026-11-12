"""RQ1 범위 모델 평가 세트 만들기 + 채점 함수 score().

평가 단위 = (결정 지점, 나): 상대(행동한 사람)가 행동한 직후, 아직 폴드하지 않은 다른 플레이어 한 명을 '나'로 두고
  - 추정 승률 = 모델이 준 상대 범위(1,326 조합 가중치, 내 패·보드와 겹치는 조합 제외)에 대한 내 헤즈업 승률
  - 실제 승률 = 상대의 실제 패에 대한 내 승률 (남은 보드를 전부 또는 많이 뽑아 계산 → 이후 카드 운은 빠짐)
  두 값의 차이로 RMSE, 실제 패가 속한 분류의 확률로 log-loss를 낸다 (기획서 RQ1).
나의 승률은 (내 패, 보드)마다 상대 1,326 조합 각각에 대해 한 번만 계산해 저장한다. 모델이 바뀌어도 다시 계산하지 않는다.

사용:
  python scripts/build_range_eval.py <DATASET>/processed [--hands 5000]   # Pluribus 약 25분, HandHQ 약 13분 (8프로세스)
출력 <DATASET>/processed/range_eval/{pluribus_calib,pluribus_eval,handhq_val}.npz (칸은 docs/data_format.md)
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from build_tables import feats, rows
from features import ACTIONS, FEATURES, POS, STREETS, hand_class

from engine.cards import ALL_COMBOS, card_str, combo_index, parse_card
from engine.fasteval import board_classes, equity_vs_combos

COMBO169 = np.array([hand_class(card_str(a) + card_str(b)) for a, b in ALL_COMBOS])
NCOMBO = np.bincount(COMBO169, minlength=169)  # 페어 6, 수딧 4, 오프수트 12
N_CLASS = {0: 169, 1: 18, 2: 18, 3: 9}  # log-loss 정규화용 분류 수: 프리플롭 169 유형, 플롭·턴 족보 9×드로우 2, 리버 족보 9
EPS = 1e-4
PRE_RUNS = 2000   # 프리플롭: 보드 2,000개 무작위 (내 패마다 한 번만 계산해 모든 핸드가 같이 씀)
POST_RUNS = 1100  # 플롭 이후: 남은 경우 전부 (플롭 최대 1,081)


def cards(s: str) -> list[int]:
    return [parse_card(s[i:i + 2]) for i in range(0, len(s), 2)]


def vec_key(hero: list[int], board: list[int]) -> tuple:
    return tuple(sorted(hero)), tuple(board)


def compute_vec(key: tuple) -> tuple[np.ndarray, np.ndarray]:
    hero, board = list(key[0]), list(key[1])
    if board:
        return equity_vs_combos(hero, board, POST_RUNS).astype(np.float32), board_classes(board).astype(np.int16)
    rng = np.random.default_rng(combo_index(*hero))
    return equity_vs_combos(hero, board, PRE_RUNS, rng).astype(np.float32), COMBO169.astype(np.int16)


def hand_rows(holes: list[str], decs: list[dict]) -> list[tuple]:
    """한 핸드의 결정 줄들 → (특징, 행동 번호, size_pot, 좌석, 상대 조합 번호, [나의 승률 키...])."""
    out = []
    for d in decs:
        if d["action"] == "fold" or not d["hole"]:  # 폴드한 사람은 더 이상 범위를 추정할 필요가 없다
            continue
        toks = [t.split(":") for t in d["history"].replace("/", " ").split()]
        folded = {p for p, a in toks if a[0] == "f"}
        board = cards(d["board"])
        keys = [vec_key(cards(holes[i]), board) for i, p in enumerate(POS)
                if p != d["position"] and p not in folded and holes[i] != "-"]
        if keys:
            out.append((feats(d), ACTIONS.index(d["action"]), float(d["size_pot"]), int(d["actor"]),
                        combo_index(*cards(d["hole"])), keys))
    return out


def assemble(hands: list[tuple[str, list[str], list[dict]]], out: Path, pool: Pool):
    """hands: (hand_id, 좌석 순서 패, 그 핸드의 결정 줄) → npz 저장."""
    X, act, size, seat, combo, hid, prow, keys = [], [], [], [], [], [], [], []
    for (h, holes, decs), rs in zip(hands, pool.starmap(hand_rows, [(ho, de) for _, ho, de in hands], chunksize=50)):
        for f, a, s, st, c, ks in rs:
            for k in ks:
                prow.append(len(X))
                keys.append(k)
            X.append(f); act.append(a); size.append(s); seat.append(st); combo.append(c); hid.append(h)
    uniq = list(dict.fromkeys(keys))
    print(f"{out.name}: 줄 {len(X)}, (줄, 나) 쌍 {len(prow)}, 승률 벡터 {len(uniq)}", flush=True)
    vecs = pool.map(compute_vec, uniq, chunksize=8)
    idx = {k: i for i, k in enumerate(uniq)}
    np.savez_compressed(out, X=np.array(X, dtype=np.float32), action=np.array(act, dtype=np.int8),
                        size_pot=np.array(size, dtype=np.float32), seat=np.array(seat, dtype=np.int8),
                        combo=np.array(combo, dtype=np.int16), hand_id=np.array(hid),
                        prow=np.array(prow, dtype=np.int32), pvec=np.array([idx[k] for k in keys], dtype=np.int32),
                        eq=np.stack([v[0] for v in vecs]), cls=np.stack([v[1] for v in vecs]))


def load(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def score(P: np.ndarray, ev: dict, eps: float = EPS, batch: int = 20000) -> dict:
    """P: (줄 수, 169) ev 줄마다 상대 패의 169 유형 확률. 조합 확률 = 유형 확률 / 유형의 조합 수.
    P가 (줄 수, 1326)이면 조합 확률을 그대로 쓴다 (range_combo.py).
    → {"err": 쌍마다 추정-실제 승률, "est", "true", "ll": 쌍마다 log-loss, "street": 쌍마다 스트리트}"""
    prow, pvec = ev["prow"], ev["pvec"]
    n = len(prow)
    est, true, ll = np.empty(n), np.empty(n), np.empty(n)
    street = ev["X"][prow, 0].astype(int)
    kk = np.vectorize(N_CLASS.get)(street)
    for s in range(0, n, batch):
        r, v = prow[s:s + batch], pvec[s:s + batch]
        b = len(r)
        eq, cls = ev["eq"][v], ev["cls"][v].astype(np.int64)
        live = ~np.isnan(eq)
        w = (P[r] if P.shape[1] == 1326 else P[r][:, COMBO169] / NCOMBO[COMBO169]) * live
        tot = w.sum(1)
        est[s:s + b] = (w * np.nan_to_num(eq)).sum(1) / tot
        c = ev["combo"][r].astype(np.int64)
        true[s:s + b] = eq[np.arange(b), c]
        q = np.bincount((np.arange(b)[:, None] * 169 + cls)[live], weights=w[live], minlength=b * 169).reshape(b, 169)
        p = q[np.arange(b), cls[np.arange(b), c]] / tot
        ll[s:s + b] = -np.log((p + eps) / (1 + kk[s:s + b] * eps))
    return {"err": est - true, "est": est, "true": true, "ll": ll, "street": street}


def summarize(sc: dict, mask: np.ndarray | None = None) -> dict:
    """스트리트별·전체 RMSE, MSE, log-loss, 캘리브레이션(추정 승률 10칸별 |평균 추정 - 평균 실제|의 가중 평균 = ECE)."""
    out = {}
    m0 = np.ones(len(sc["err"]), bool) if mask is None else mask
    for name, m in [("all", m0)] + [(STREETS[i], m0 & (sc["street"] == i)) for i in range(4)]:
        if not m.any():
            continue
        e, est, tr = sc["err"][m], sc["est"][m], sc["true"][m]
        bins = np.minimum((est * 10).astype(int), 9)
        ece = sum(abs(est[bins == k].mean() - tr[bins == k].mean()) * (bins == k).sum() for k in range(10) if (bins == k).any()) / len(e)
        out[name] = {"n": int(m.sum()), "mse": float((e ** 2).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
                     "logloss": float(sc["ll"][m].mean()), "ece": float(ece)}
    return out


def pluribus(src: Path, dst: Path, pool: Pool):
    split = {d["hand_id"]: d["split"] for d in rows(src / "pluribus_split.csv")}
    holes = {d["hand_id"]: d["holes"].split() for d in rows(src / "pluribus_hands.csv")}
    decs = defaultdict(list)
    for d in rows(src / "pluribus_decisions.csv"):
        decs[d["hand_id"]].append(d)
    for name, sp in [("pluribus_calib", "range_calib"), ("pluribus_eval", "rq1_eval")]:
        assemble([(h, holes[h], decs[h]) for h in decs if split[h] == sp], dst / name, pool)


def handhq(src: Path, dst: Path, n_hands: int, pool: Pool):
    import pandas as pd
    sp = pd.read_csv(src / "handhq_split.csv", dtype=str)
    ids = sp[(sp.split == "val") & (sp.showdown == "1")].hand_id.sample(n_hands, random_state=2026)
    want = set(ids)
    del sp
    kw = dict(dtype=str, keep_default_na=False, chunksize=2_000_000)
    holes = {}
    for ch in pd.read_csv(src / "handhq_hands.csv", usecols=["hand_id", "holes"], **kw):
        ch = ch[ch.hand_id.isin(want)]
        holes.update(zip(ch.hand_id, ch.holes.str.split()))
    decs = defaultdict(list)
    for i, ch in enumerate(pd.read_csv(src / "handhq_decisions.csv", **kw)):
        ch = ch[(ch.hole != "") & ch.hand_id.isin(want)]
        for d in ch.to_dict("records"):
            decs[d["hand_id"]].append(d)
        print(f"  decisions 조각 {i}", flush=True)
    assemble([(h, holes[h], decs[h]) for h in ids if h in decs], dst / "handhq_val", pool)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--hands", type=int, default=5000, help="HandHQ val 쇼다운 핸드 중 뽑을 수 (시드 2026)")
    ap.add_argument("--only", choices=["pluribus", "handhq"])
    a = ap.parse_args()
    dst = a.src / "range_eval"
    dst.mkdir(exist_ok=True)
    with Pool(8) as pool:
        if a.only != "handhq":
            pluribus(a.src, dst, pool)
        if a.only != "pluribus":
            handhq(a.src, dst, a.hands, pool)
