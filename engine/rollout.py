"""미리 쳐 보기(롤아웃) EV: 지금 판을 복사해 남은 판을 끝까지 가상으로 여러 번 쳐 보고 평균 칩 변화를 잰다.

- 상대 패: 엔진이 추정한 범위(ranges[s].w)에서 뽑는다 (진짜 패는 안 봄)
- 남은 보드: 나머지 카드에서 무작위
- 상대와 나의 이후 행동: 학습 봇(프로 흉내)이 대신 친다. rollout_tilt면 상대 봇을 좌석 실시간 통계로 기울인다
- 모든 후보 행동이 같은 패·같은 보드·같은 난수를 쓴다(공통 난수) → 행동끼리 비교할 때 운 차이가 줄어든다
"""
from __future__ import annotations

import copy
import random

import numpy as np

from .cards import ALL_COMBOS

_COMBOS = np.array(ALL_COMBOS, dtype=np.int64)


def _deal(hand, hero, ranges, rng: random.Random):
    """상대 패를 범위에서 뽑고, 남은 덱을 섞어 돌려준다. 뽑을 수 없으면 None."""
    used = set(hand.p(hero).hole) | set(hand.board)
    holes = {}
    for s, r in ranges.items():
        dead = np.isin(_COMBOS, list(used)).any(1)
        w = np.where(dead, 0.0, r.w)
        tot = w.sum()
        if tot <= 0:
            return None
        i = int(np.searchsorted(np.cumsum(w), rng.random() * tot))
        c = ALL_COMBOS[min(i, len(ALL_COMBOS) - 1)]
        holes[s] = sorted(c, reverse=True)
        used |= set(c)
    deck = [c for c in range(52) if c not in used]
    rng.shuffle(deck)
    return holes, deck


def _play_out(hand, hero, holes, deck, action, bots, seed) -> tuple[int, bool]:
    """(내 칩 변화, 내 행동에 상대가 모두 바로 접었는지)."""
    h = copy.deepcopy(hand)
    r = random.Random(seed)
    h.rng = r
    for s, c in holes.items():
        h.p(s).hole = list(c)
    h.deck = list(deck)
    start = h.p(hero).stack
    h.act(hero, action.kind, action.to)
    all_fold = True  # 내 차례가 다시 오기 전 상대 응답이 전부 폴드면 참
    while not h.finished:
        s = h.to_act
        kind, to = bots[s].act(h, s, r)
        if s == hero or kind != "fold":
            all_fold = False
        h.act(s, kind, to)
    return h.p(hero).stack - start, all_fold


def rollout_evs(hand, hero, ranges, actions, n: int, rng: random.Random, bots: dict) -> tuple[list[float], list[int], int]:
    """actions 각각의 롤아웃 평균 EV(칩), 상대가 모두 바로 접은 횟수, 실제 쳐 본 횟수. 폴드는 0. bots = 좌석 → 봇(나 포함)."""
    tot = [0.0] * len(actions)
    af = [0] * len(actions)
    done = 0
    for _ in range(n):
        d = _deal(hand, hero, ranges, rng)
        if d is None:
            continue
        seed = rng.getrandbits(32)
        for j, a in enumerate(actions):
            if a.kind != "fold":
                v, f = _play_out(hand, hero, *d, a, bots, seed)
                tot[j] += v
                af[j] += f
        done += 1
    return [t / done if done else a.ev for t, a in zip(tot, actions)], af, done
