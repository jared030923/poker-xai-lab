"""numpy 족보 계산기. engine/cards.evaluate와 똑같은 점수를 표 조회로 한꺼번에 낸다 (설치 패키지 없음).

- 플러시가 아니면 점수는 숫자 구성(각 숫자가 몇 장인지)만으로 정해지므로, 5~7장의 모든 숫자 구성(약 7.5만 개)을 미리 계산해 둔다.
- 같은 무늬가 5장 이상이면(7장 안에서는 포카드·풀하우스가 불가능) 그 무늬의 숫자 묶음(13비트)으로 표를 찾는다.
- equity_vs_combos: 내 패가 상대 1,326개 조합 각각에 대해 갖는 헤즈업 승률 (RQ1 승률 오차 계산용).
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations, combinations_with_replacement
from math import comb

import numpy as np

from .cards import ALL_COMBOS, evaluate

_P5 = 5 ** np.arange(13, dtype=np.int64)
COMBOS = np.array(ALL_COMBOS, dtype=np.int64)  # (1326, 2)


@lru_cache(maxsize=1)
def _tables():
    keys, scores = [], []
    for n in (5, 6, 7):
        for ranks in combinations_with_replacement(range(13), n):
            cnt = np.bincount(ranks, minlength=13)
            if cnt.max() > 4:
                continue
            # 같은 숫자는 서로 다른 무늬, 한 무늬는 최대 2장 → 플러시가 생기지 않는 카드 배치
            keys.append(int(cnt @ _P5))
            scores.append(evaluate([r * 4 + i % 4 for i, r in enumerate(ranks)]))
    keys, scores = np.array(keys), np.array(scores, dtype=np.int64)
    o = np.argsort(keys)
    flush = np.full(1 << 13, -1, dtype=np.int64)
    for m in range(1 << 13):
        if bin(m).count("1") >= 5:
            flush[m] = evaluate([r * 4 for r in range(13) if m >> r & 1])
    return keys[o], scores[o], flush


def score(cards: np.ndarray) -> np.ndarray:
    """cards: (N, k) 카드 번호(k=5~7) → (N,) 점수. evaluate()와 같은 값."""
    keys, scores, flush = _tables()
    n, k = cards.shape
    r, s = cards >> 2, cards & 3
    rows = np.repeat(np.arange(n), k)
    cnt = np.bincount(rows * 13 + r.ravel(), minlength=n * 13).reshape(n, 13)
    # 같은 카드가 두 번 든 줄(내 패·보드와 겹치는 조합, 나중에 버림)은 표에 없으므로 끝 칸으로 막는다
    out = scores[np.minimum(np.searchsorted(keys, cnt @ _P5), len(keys) - 1)]
    sc = np.bincount(rows * 4 + s.ravel(), minlength=n * 4).reshape(n, 4)
    fl = sc.max(1) >= 5
    if fl.any():
        fs = sc[fl].argmax(1)
        m = np.bitwise_or.reduce((s[fl] == fs[:, None]) << r[fl], axis=1)
        out[fl] = flush[m]
    return out


def runouts(board: list[int], dead: set[int], n_max: int, rng: np.random.Generator) -> np.ndarray:
    """남은 보드 카드 묶음 (R, 5-len(board)). 경우의 수가 n_max 이하면 전부, 아니면 n_max개를 무작위로 뽑는다."""
    deck = np.array([c for c in range(52) if c not in dead], dtype=np.int64)
    need = 5 - len(board)
    if need == 0:
        return np.zeros((1, 0), dtype=np.int64)
    if comb(len(deck), need) <= n_max:
        return np.array(list(combinations(deck, need)), dtype=np.int64)
    return np.stack([rng.choice(deck, need, replace=False) for _ in range(n_max)])


def equity_vs_combos(hero: list[int], board: list[int], n_max: int = 300,
                     rng: np.random.Generator | None = None) -> np.ndarray:
    """(1326,) 내 패의 헤즈업 승률(무승부 0.5). 내 패·보드와 겹치는 조합은 nan."""
    rng = rng or np.random.default_rng(0)
    dead = set(hero) | set(board)
    run = runouts(board, dead, n_max, rng)
    full = np.hstack([np.tile(np.array(board, dtype=np.int64), (len(run), 1)), run])  # (R, 5)
    hs = score(np.hstack([np.tile(np.array(hero, dtype=np.int64), (len(run), 1)), full]))
    R = len(run)
    opp = np.concatenate([np.broadcast_to(COMBOS[None], (R, 1326, 2)),
                          np.broadcast_to(full[:, None], (R, 1326, 5))], axis=2).reshape(-1, 7)
    os_ = score(opp).reshape(R, 1326)
    share = (hs[:, None] > os_) + 0.5 * (hs[:, None] == os_)
    used = np.zeros((R, 52), dtype=bool)
    np.put_along_axis(used, run, True, axis=1) if run.shape[1] else None
    valid = ~(used[:, COMBOS[:, 0]] | used[:, COMBOS[:, 1]])  # 보드에 나온 카드를 쥔 조합은 그 런아웃에서 제외
    with np.errstate(invalid="ignore", divide="ignore"):
        eq = (share * valid).sum(0) / valid.sum(0)
    deadm = np.isin(COMBOS, list(dead)).any(1)
    eq[deadm] = np.nan
    return eq


def board_classes(board: list[int]) -> np.ndarray:
    """(1326,) 보드 위에서 각 조합의 족보 분류 번호 = 족보(strength.MADE_CLASSES 순서 0~8)×2 + 드로우(0/1).
    strength.classify와 같은 규칙이다. 보드와 겹치는 조합은 -1."""
    b = np.array(board, dtype=np.int64)
    cards = np.hstack([COMBOS, np.tile(b, (1326, 1))])
    s = score(cards)
    cat = s // 371293
    made = np.select([cat == 0, cat == 1, cat <= 6], [0, 0, cat + 1], 8)
    made[cat == 1] = np.where((s[cat == 1] - 371293) // 13 ** 4 >= (b >> 2).max(), 2, 1)
    draw = np.zeros(1326, dtype=bool)
    if len(board) < 5:
        r, su = cards >> 2, cards & 3
        hole_s = su[:, :2]
        sc = np.stack([(su == x).sum(1) for x in range(4)], 1)
        fd = ((sc == 4) & np.stack([(hole_s == x).any(1) for x in range(4)], 1)).any(1)
        rm = np.bitwise_or.reduce(1 << r, axis=1)
        hm = np.bitwise_or.reduce(1 << r[:, :2], axis=1)
        oesd = np.zeros(1326, dtype=bool)
        for lo in range(1, 9):
            run = 0b1111 << lo
            oesd |= ((rm & run) == run) & ((hm & run) != 0) & ((rm >> (lo - 1) & 1) == 0) & ((rm >> (lo + 4) & 1) == 0)
        draw = (cat < 4) & (fd | oesd)
    out = made * 2 + draw
    out[np.isin(COMBOS, b).any(1)] = -1
    return out


if __name__ == "__main__":  # 자체 검사: evaluate와 점수 일치, true_equity와 승률 비교, 속도
    import random
    import time

    from .equity import true_equity

    rng = np.random.default_rng(1)
    t = time.time(); _tables(); print(f"표 만들기 {time.time() - t:.1f}s")
    for k in (5, 6, 7):
        hands = np.stack([rng.choice(52, k, replace=False) for _ in range(20000)])
        assert (score(hands) == [evaluate(list(h)) for h in hands]).all(), k
    print("점수 일치: 5·6·7장 각 2만 개")
    from .strength import MADE_CLASSES, classify
    for k in (3, 4, 5):
        for _ in range(100):
            board = list(rng.choice(52, k, replace=False))
            got = board_classes(board)
            for i in range(0, 1326, 13):
                if got[i] < 0:
                    continue
                m, d = classify(ALL_COMBOS[i], board)
                assert got[i] == MADE_CLASSES.index(m) * 2 + d, (board, i, got[i], m, d)
    print("족보 분류 일치: 보드 3·4·5장 각 100개")
    for board in ([], [0, 17, 30], [0, 17, 30, 45], [0, 17, 30, 45, 9]):
        hero = [51, 47]
        eq = equity_vs_combos(hero, board, n_max=2000 if not board else 1000)
        for ci in (100, 700, 1200):
            opp = list(ALL_COMBOS[ci])
            if set(opp) & (set(hero) | set(board)):
                continue
            ref = true_equity(hero, board, [opp], random.Random(0), sims=4000)
            print(f"보드 {len(board)}장 조합 {ci}: fast {eq[ci]:.3f} / true_equity {ref:.3f}")
    for board, n in (([], 300), ([0, 17, 30], 300), ([0, 17, 30, 45], 300)):
        t = time.time()
        for _ in range(5):
            equity_vs_combos([51, 47], board, n_max=n, rng=rng)
        print(f"보드 {len(board)}장 1회 {(time.time() - t) / 5 * 1000:.0f}ms")
