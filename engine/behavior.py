"""'공개 정보 → 행동' 우도 함수.

범위 추정 모델(①)과 폴드 확률 모델(③)이 같은 행동 모형을 공유하도록 한 곳에 둔다.
s 는 패 강도 백분위(0~1, 클수록 강함), T 는 완만함(temperature).
실제 연구 단계에서는 이 함수들이 HandHQ로 학습한 신경망 출력으로 대체된다.
"""
from __future__ import annotations

import numpy as np

OPEN_THRESHOLD = {  # 프리플롭 오픈 레이즈 기준 백분위 (상위 몇 %로 오픈하는지)
    "UTG": 0.82, "HJ": 0.78, "CO": 0.72, "BTN": 0.58, "SB": 0.64, "BB": 0.70, "BTN/SB": 0.50,
}


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def size_ratio(amount_faced: float, pot_before: float) -> float:
    return float(amount_faced) / max(float(pot_before), 1.0)


PREFLOP_DEFEND = {"BB": 0.60, "SB": 0.74, "BTN/SB": 0.62}


def continue_threshold(street: str, ratio: float, position: str = "", facing_bb: float | None = None) -> float:
    """베팅을 받았을 때 계속(콜/레이즈)하는 강도 기준.

    프리플롭은 팟이 작아 팟 비율보다 '콜해야 하는 BB'가 결정적이므로 facing_bb 의 로그로 조정한다.
    """
    if street == "preflop":
        base = PREFLOP_DEFEND.get(position, 0.80)
        fb = facing_bb if facing_bb is not None else max(ratio, 0.5) * 3
        return float(np.clip(base + 0.07 * np.log2(max(fb, 0.5) / 2.0), 0.45, 0.95))
    return float(np.clip(0.38 + 0.17 * min(ratio, 2.5), 0.2, 0.92))


def aggressive_threshold(street: str, ratio: float, position: str = "", n_raises: int = 0) -> float:
    """베팅/레이즈를 하는 강도 기준."""
    if street == "preflop":
        if n_raises == 0:
            return OPEN_THRESHOLD.get(position, 0.72)
        return float(np.clip(0.88 + 0.03 * (n_raises - 1), 0.85, 0.985))
    base = 0.62 + 0.10 * min(ratio, 2.0)
    return float(np.clip(base + 0.12 * n_raises, 0.5, 0.97))


def likelihood(kind: str, s: np.ndarray, street: str, ratio: float, position: str,
               n_raises_before: int, T: float, facing_bb: float | None = None,
               amount_bb: float | None = None) -> np.ndarray:
    """해당 행동이 나올 확률(조합별). 블러프·슬로우플레이를 위해 바닥값을 둔다."""
    if street == "preflop":
        T = T * 0.5
    if kind in ("bet", "raise"):
        th = aggressive_threshold(street, ratio, position, n_raises_before)
        if street == "preflop" and amount_bb and amount_bb > 12:  # 큰 프리플롭 레이즈(쇼브)는 더 강한 범위
            th = min(0.985, th + 0.03 * np.log2(amount_bb / 12))
        if street == "preflop":
            bluff = 0.02 if n_raises_before == 0 else 0.006   # 3벳 이상 블러프는 드묾
        else:
            bluff = 0.10 if n_raises_before == 0 else 0.05
        return bluff + (1 - bluff) * sig((s - th) / T)
    if kind == "call":
        if street == "preflop" and n_raises_before == 0:   # 림프
            th = OPEN_THRESHOLD.get(position, 0.72) - 0.15
        else:
            th = continue_threshold(street, ratio, position, facing_bb)
        top = aggressive_threshold(street, ratio, position, max(n_raises_before, 1)) + 0.05
        return 0.03 + sig((s - th) / T) * (1 - 0.55 * sig((s - top) / T))
    if kind == "check":
        return 1.0 - 0.6 * sig((s - 0.78) / T)
    return np.ones_like(s)


RAISE_WEAK_SHARE = 0.3  # 학습 봇이 플롭 이후 다시 레이즈한 패 중 강도 0.6 미만 비율 27~42% (5B.27)


def response_probs(s: np.ndarray, w: np.ndarray, street: str, ratio: float, position: str,
                   n_raises_before: int, T: float, facing_bb: float | None = None,
                   required_equity: float | None = None, th_shift: float = 0.0):
    """상대 범위 w 가 크기 ratio 의 베팅을 받았을 때 폴드/콜/레이즈 확률과 각 응답 범위.

    required_equity(콜에 필요한 승률)가 낮을수록(팟에 많이 묶일수록) 계속하는 기준을 낮춘다.
    """
    th_c = continue_threshold(street, ratio, position, facing_bb) + th_shift  # th_shift: 학습 폴드율에 맞출 때만
    if required_equity is not None:
        th_c -= 0.8 * max(0.0, 0.33 - required_equity)
    th_r = min(0.975, max(th_c + 0.04, aggressive_threshold(street, ratio, position, n_raises_before + 1)))
    Tc = T * (0.3 if street == "preflop" else 0.7)   # 프리플롭 상위권 기준은 더 날카롭게
    p_cont = 0.003 + 0.997 * sig((s - th_c) / Tc)
    p_raise_given = sig((s - th_r) / (Tc * 0.8)) * 0.75 + 0.01
    w_raise = w * p_cont * p_raise_given
    w_call = w * p_cont * (1 - p_raise_given)
    tot = w.sum()
    if tot <= 0:
        return 1.0, 0.0, 0.0, w_call, w_raise
    pr = float(w_raise.sum() / tot)
    pc = float(w_call.sum() / tot)
    if street != "preflop" and w_raise.sum() > 0:
        # 플롭 이후 실제 다시 레이즈의 약 30%는 약한 패(드로우·블러프)라 범위 모양만 섞는다. 확률(pr)은 그대로 (report_notes 5B.27)
        w_weak = w * (1 - p_cont)
        if w_weak.sum() > 0:
            w_raise = (1 - RAISE_WEAK_SHARE) * w_raise + RAISE_WEAK_SHARE * w_weak * (w_raise.sum() / w_weak.sum())
    return max(0.0, 1 - pr - pc), pc, pr, w_call, w_raise
