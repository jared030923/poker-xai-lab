"""② 승률 계산.

- estimate_equity: 각 상대 범위에서 확률에 비례해 패를 뽑고(카드 중복 제외), 남은 보드를 채워 승패 확인
- true_equity: 상대의 실제 패를 알 때의 승률 (RQ1 정답값). 플롭 이후는 남은 보드를 전수 계산
"""
from __future__ import annotations

import random
from itertools import accumulate, combinations

import numpy as np

from .cards import ALL_COMBOS, evaluate


def _showdown_share(hero_score: int, opp_scores: list[int]) -> float:
    best = max(opp_scores)
    if hero_score > best:
        return 1.0
    if hero_score < best:
        return 0.0
    ties = sum(1 for s in opp_scores if s == hero_score)
    return 1.0 / (ties + 1)


def estimate_equity(hero: list[int], board: list[int], ranges: list[np.ndarray], sims: int,
                    rng: random.Random) -> float:
    if not ranges:
        return 1.0
    known = set(hero) | set(board)
    prepared = []
    for w in ranges:
        idx = np.nonzero(w > 0)[0].tolist()
        if not idx:
            idx = [i for i, (a, b) in enumerate(ALL_COMBOS) if a not in known and b not in known]
            ws = [1.0] * len(idx)
        else:
            ws = w[idx].tolist()
        prepared.append(([ALL_COMBOS[i] for i in idx], list(accumulate(ws))))
    need = 5 - len(board)
    total = 0.0
    done = 0
    for _ in range(sims):
        used = set(known)
        opp_holes = []
        ok = True
        for combos, cum in prepared:
            for _try in range(30):
                a, b = rng.choices(combos, cum_weights=cum)[0]
                if a not in used and b not in used:
                    break
            else:
                ok = False
                break
            used.add(a), used.add(b)
            opp_holes.append((a, b))
        if not ok:
            continue
        rest = [c for c in range(52) if c not in used]
        runout = rng.sample(rest, need) if need else []
        full = board + runout
        hs = evaluate(hero + full)
        total += _showdown_share(hs, [evaluate(list(h) + full) for h in opp_holes])
        done += 1
    return total / done if done else 0.5


def true_equity(hero: list[int], board: list[int], opp_holes: list[list[int]], rng: random.Random,
                sims: int = 2000) -> float:
    if not opp_holes:
        return 1.0
    used = set(hero) | set(board) | {c for h in opp_holes for c in h}
    rest = [c for c in range(52) if c not in used]
    need = 5 - len(board)
    if need == 0:
        runs = [()]
    elif need <= 2:
        runs = combinations(rest, need)
    else:
        runs = (tuple(rng.sample(rest, need)) for _ in range(sims))
    tot = n = 0
    for r in runs:
        full = board + list(r)
        tot += _showdown_share(evaluate(hero + full), [evaluate(list(h) + full) for h in opp_holes])
        n += 1
    return tot / n
