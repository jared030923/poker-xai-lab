"""학습 모델(① 범위 MLP, ② 폴드 LightGBM)을 엔진 인터페이스로 감싼다.

- LearnedRangeModel: 상대의 '가장 최근 행동' 결정 줄을 학습 데이터와 같은 형식으로 만들어
  range_calib 4개 모델 평균(RQ1 본 결과)으로 169 유형 확률 → 1,326 조합 확률로 바꾼다.
  아직 행동하지 않은 상대(예: 프리플롭 BB)나 6인 포지션이 아닐 때는 규칙 모델로 계산한다.
- LearnedFoldModel: 폴드 확률만 LightGBM으로 바꾸고, 콜/레이즈 비율과 콜·레이즈 범위는 규칙 모델 것을 쓴다
  (학습 모델은 폴드 여부만 예측하므로).
- 상대 성향: SeatStats가 세션(또는 시뮬레이션) 동안 좌석별로 build_fold_player.walk와 같은 규칙으로 센다.
  핸드가 끝난 뒤에만 더하므로 지금 핸드의 행동은 쓰지 않는다. 처음엔 '처음 보는 사람' 값(NEW_PROFILE)과 같다.
- LearnedBot: Pluribus 프로 행동으로 학습한 봇(scripts/train_bot.py). 5종류 행동 확률에서 뽑고, 베팅 크기는 묶음별 대표 크기.
- 모델 파일이나 torch/lightgbm이 없으면 make_* 함수가 규칙 모델을 돌려준다.
"""
from __future__ import annotations

import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from .cards import ALL_COMBOS, card_str
from .config import ROOT
from .game import BB
from .range_model import STREET_BOARD, HeuristicRangeModel, RangeEstimate, dead_mask

sys.path.insert(0, str(ROOT / "scripts"))
from features import FEATURES, POS, STREETS, hand_class, positions, situation  # noqa: E402

RANGE_MODELS = ["range_mlp_p_fteq_cal", "range_mlp_p_fteq_cal_s1", "range_mlp_p_fteq_cal_s2", "range_mlp_ph_fteq_cal"]
FOLD_MODEL = "fold_lgbm_player_final.txt"
# config analysis.model_set → (범위 모델들, 폴드 모델, Pluribus 폴드 보정 파일). 2to6은 입력에 시작 인원(n_seats) 1칸이 더 있다.
MODEL_SETS = {"6max": (RANGE_MODELS, FOLD_MODEL, "fold_pluribus_calib.json"),
              "2to6": ([n.replace("range_", "range26_") for n in RANGE_MODELS], "fold_lgbm_player26_final.txt",
                       "fold_pluribus_calib26.json")}
BOT_MODEL = "bot_lgbm"
# 처음 보는 사람 성향 6칸 (p_hands=log1p(0), vpip, pfr, 프리플롭 폴드투벳, 플롭 이후 폴드투벳, 공격 빈도)
NEW_PROFILE = [0.0, 0.2609, 0.14, 0.717, 0.5445, 0.2724]
SITE, STAKES = 0, 25  # 폴드 표에서 가장 흔한 사이트·판돈 (PS, 25)
# 폴드 모델에 넣는 '본 판 수' 바닥 = 폴드 표 중앙값 log1p(619) (5B.46). 데이터에서 판 수가 적은 사람은 드물게 오는 사람(잘 안 접음)이지만,
# 게임에서는 '방금 앉은 상대'일 뿐이라 평균 상대로 본다. 성향 비율은 판 수가 적으면 이미 평균 쪽으로 당겨져 있다.
FOLD_HANDS_FLOOR = 6.43
ACT_I = {"check": 1, "call": 2, "bet": 3, "raise": 4}  # features.ACTIONS 번호

# 통계 칸 (build_fold_player와 같은 순서): 판 수, VPIP, PFR, 프리플롭 벳 마주침·폴드, 플롭 이후 벳 마주침·폴드, 플롭 이후 행동·공격
H, VPIP, PFR, FB_PRE, FF_PRE, FB_POST, FF_POST, ACT_POST, AGG_POST = range(9)
M = 10  # build_fold_player.M (판 수가 적을 때 평균 쪽으로 당기는 세기)
# 비율 5칸의 (분자, 분모, 평균값). 학습 때 평균은 수억 줄 전체 합이라 세션 몇백 판으로는 거의 안 변하므로 고정값으로 둔다.
RATES = [(VPIP, H, NEW_PROFILE[1]), (PFR, H, NEW_PROFILE[2]), (FF_PRE, FB_PRE, NEW_PROFILE[3]),
         (FF_POST, FB_POST, NEW_PROFILE[4]), (AGG_POST, ACT_POST, NEW_PROFILE[5])]


class SeatStats:
    """좌석별 실시간 성향 셈. add_hand(끝난 핸드) → profile(좌석) = 학습 입력과 같은 6칸."""

    def __init__(self, decay: float = 1.0):
        self.st: dict[int, list[int]] = {}
        self.decay = decay  # <1이면 엔진이 보는 비율을 최근 판 위주로 셈 (판마다 예전 셈에 곱함, 5B.49)
        self.rec: dict[int, list[float]] = {}

    def add_hand(self, hand) -> None:
        touched = {p.seat: [0] * 9 for p in hand.players if not p.sitting_out}
        for t in touched.values():
            t[H] = 1
        for r in hand.history:
            if r.kind == "post" or r.seat not in touched:
                continue
            t, faced, aggr = touched[r.seat], r.facing > 0, r.kind in ("bet", "raise")
            if r.street == "preflop":
                t[VPIP] |= r.kind in ("call", "bet", "raise")
                t[PFR] |= aggr
                t[FB_PRE] += faced
                t[FF_PRE] += faced and r.kind == "fold"
            else:
                t[FB_POST] += faced
                t[FF_POST] += faced and r.kind == "fold"
                t[ACT_POST] += 1
                t[AGG_POST] += aggr
        for s, t in touched.items():
            st = self.st.setdefault(s, [0] * 9)
            rec = self.rec.setdefault(s, [0.0] * 9)
            for i in range(9):
                st[i] += t[i]
                rec[i] = rec[i] * self.decay + t[i]

    def profile(self, seat: int, full: bool = False) -> list[float]:
        """full=True면 감쇠 없이 전체 셈(적응 봇용). 본 판 수 칸은 언제나 전체 판 수."""
        st = self.st.get(seat, [0] * 9)
        rc = st if full or self.decay >= 1 else self.rec.get(seat, [0.0] * 9)
        return [float(np.log1p(st[H]))] + [(rc[k] + pr * M) / (rc[n] + M) for k, n, pr in RATES]


COMBO169 = np.array([hand_class(card_str(a) + card_str(b)) for a, b in ALL_COMBOS])
NCOMBO = np.bincount(COMBO169, minlength=169)


def model_dir(cfg_dir: str) -> Path:
    p = Path(cfg_dir)
    p = p if p.is_absolute() else ROOT / p
    # DATASET이 없는 팀원 PC는 저장소에 든 데모용 모델(2to6 6개 + 6max 8개)을 쓴다
    return p if p.exists() else ROOT / "models"


def history_before(hand, k: int, extra: str = "") -> str:
    """hand.history[:k] → 학습 데이터 history 문자열 (예: 'UTG:f HJ:r2.1 / SB:x'). 블라인드는 넣지 않는다."""
    toks, st = [], 0
    target_st = STREETS.index(hand.history[k].street) if k < len(hand.history) else STREETS.index(hand.street)
    for rec in hand.history[:k]:
        if rec.kind == "post":
            continue
        while st < STREETS.index(rec.street):
            toks.append("/"), (st := st + 1)
        code = {"fold": "f", "check": "x", "call": "c", "bet": "b", "raise": "r"}[rec.kind]
        toks.append(f"{pos_of(hand.p(rec.seat))}:{code}{rec.to / BB:g}" if code in "br" else
                    f"{pos_of(hand.p(rec.seat))}:{code}")
    while st < target_st:
        toks.append("/"), (st := st + 1)
    if extra:
        toks.append(extra)
    return " ".join(toks)


def pos_of(p) -> str:
    """엔진 헤즈업 라벨 BTN/SB → 학습 데이터 이름 BTN ('/'가 history의 스트리트 구분과 겹치지 않게)."""
    return "BTN" if p.position == "BTN/SB" else p.position


def n_seats(hand) -> int:
    """이 핸드를 시작한 인원 (카드를 받은 사람)."""
    return sum(p.position != "-" for p in hand.players)


def seated_ok(hand, two_to_six: bool, *ps) -> bool:
    """학습 데이터에 있는 포지션인가. 6인 모델은 예전 그대로(헤즈업 BTN/SB는 규칙 모델로), 2~6인 모델은 그 인원의 이름이어야 함."""
    if not two_to_six:
        return all(p.position in POS for p in ps)
    return all(pos_of(p) in positions(n_seats(hand)) for p in ps)


def board_str(hand, street: str) -> str:
    return "".join(card_str(c) for c in hand.board[:STREET_BOARD[street]])


@lru_cache(maxsize=4)
def _range_predictors(d: str, model_set: str = "6max"):
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_range import load_mlp
    return [load_mlp(Path(d) / f"{n}.pt") for n in MODEL_SETS[model_set][0]]


@lru_cache(maxsize=4)
def _fold_booster(d: str, model_set: str = "6max"):
    import lightgbm as lgb
    # model_file= 은 Windows 한글 경로를 못 열어서 내용을 직접 넘김
    return lgb.Booster(model_str=(Path(d) / MODEL_SETS[model_set][1]).read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def _bot_model(d: str):
    import json
    import lightgbm as lgb
    rep = json.loads((Path(d) / f"{BOT_MODEL}_report.json").read_text(encoding="utf-8"))
    return lgb.Booster(model_str=(Path(d) / f"{BOT_MODEL}.txt").read_text(encoding="utf-8")), rep["size_median"]


# 성향별 행동 확률 기울이기: (폴드, 공격) 칸에 곱할 exp(계수 × 강도). 확률 곱하기 = logit 더하기라서
# 패 순위는 모델 그대로 두고 '어디까지 접고 어디부터 올리나'의 문턱만 옮긴다.
STYLE_TILT = {"base": (0.0, 0.0), "tight": (3.0, 0.0), "loose": (-3.0, 0.0), "aggressive": (-1.0, 2.5)}


def seat_tilt(stats: SeatStats, seat: int, full: bool = False) -> tuple[float, float]:
    """좌석 실시간 통계 → 롤아웃 상대 봇의 (폴드, 공격) 기울기. 엔진은 진짜 성향을 모르고 본 행동만 쓴다.
    기준은 학습 데이터 평균(NEW_PROFILE). 계수 3.0·1.1은 봇끼리 3,000판에서 성향별 통계 차이와 실제 기울기를 맞춰 정함(5B.41)."""
    lg = lambda x: math.log(x / (1 - x))
    pr = stats.profile(seat, full)
    f = 3.0 * (lg(pr[3]) - lg(NEW_PROFILE[3]) + lg(pr[4]) - lg(NEW_PROFILE[4])) / 2
    a = 1.1 * (lg(pr[5]) - lg(NEW_PROFILE[5]))
    return float(np.clip(f, -3, 3)), float(np.clip(a, -3, 3))


class LearnedBot:
    """프로 흉내 봇 + 좌석 성향. act()는 HeuristicBot과 같은 (행동, 금액) 형식.
    성향(style, 강도 k)은 프로 모델의 행동 확률을 기울여서 낸다: 타이트=폴드↑, 루즈=폴드↓, 공격적=벳·레이즈↑ 폴드 조금↓."""

    def __init__(self, mdir: Path, style: str = "base", k: float = 0.6, tilt: tuple[float, float] | None = None,
                 adapt: float = 0.0, stats: "SeatStats | None" = None):
        self.booster, self.size_median = _bot_model(str(mdir))
        self.adapt, self.stats = adapt, stats  # 엔진(좌석 0)에 적응하는 강도와 그 성향을 센 통계 (5B.48)
        self.style = style
        f, a = (x * k for x in STYLE_TILT[style]) if tilt is None else tilt  # tilt = (폴드, 공격) 기울기, 강도 곱한 값
        self.w = np.array([math.exp(f), 1.0, *[math.exp(a)] * 3])

    def probs(self, hand, seat: int) -> np.ndarray:
        from features import hole_features
        from train_bot import hand_feats
        p, lg = hand.p(seat), hand.legal(seat)
        board = board_str(hand, hand.street)
        hole = "".join(card_str(c) for c in p.hole)
        F = situation(hand.street, board, p.position, str(p.stack / BB), str(hand.pot / BB), str(lg["to_call"] / BB),
                      history_before(hand, len(hand.history)))
        P = self.booster.predict(np.array([F + hole_features(hole) + hand_feats(hole, board)], np.float64))[0] * self.w
        if self.adapt and self.stats is not None and hand.p(0).in_hand:
            P = P * self._adapt_w()
        if not lg["can_fold"]:  # 체크할 수 있으면 폴드 대신 체크
            P[1] += P[0]; P[0] = 0
        if not lg["can_raise"]:
            P[1] += P[2:].sum(); P[2:] = 0
        return P / P.sum()

    def _adapt_w(self) -> np.ndarray:
        """엔진 성향 → 봇 대응. 엔진이 잘 접으면 더 공격, 엔진이 공격적이면 덜 접음 (반대도 마찬가지).
        shortcut: 손으로 정한 규칙 하나, 데이터로 배운 대응이 아님. 엔진이 핸드에 있으면 다른 좌석을 상대할 때도 적용."""
        f, a = seat_tilt(self.stats, 0, full=True)  # 봇의 적응 속도는 엔진 감쇠 설정과 무관하게 고정
        return np.array([math.exp(-self.adapt * a), 1.0, *[math.exp(self.adapt * f)] * 3])

    def act(self, hand, seat: int, rng):
        P = self.probs(hand, seat)
        c = rng.choices(range(5), weights=P.tolist())[0]
        if c == 0:
            return "fold", None
        if c == 1:
            return "call", None  # game.act가 체크로 바꿔 줌
        lg, q = hand.legal(seat), hand.p(seat)
        size = self.size_median[hand.street][c - 2]
        # size_pot = 더 올린 금액 / 콜한 뒤의 팟
        to = q.bet + lg["to_call"] + int(round(size * (hand.pot + lg["to_call"])))
        if to >= lg["max_to"]:
            return "allin", None
        return "raise", max(to, lg["min_to"])


class LearnedRangeModel(HeuristicRangeModel):
    def __init__(self, mdir: Path, *args, model_set: str = "6max"):
        super().__init__(*args)
        self.stats = SeatStats()
        self.names, self.two_to_six = MODEL_SETS[model_set][0], model_set == "2to6"
        self.preds = _range_predictors(str(mdir), model_set)

    def features(self, hand, seat: int) -> tuple[np.ndarray, np.ndarray] | None:
        """상대의 가장 최근 행동 줄 → (기본 입력 58칸, 행동 기록 14칸). 해당 줄이 없으면 None."""
        from build_range_player import hist_feats
        from train_range import encode
        p = hand.p(seat)
        ks = [k for k, r in enumerate(hand.history) if r.seat == seat and r.kind in ACT_I]
        if not ks or not seated_ok(hand, self.two_to_six, p):
            return None
        k = ks[-1]
        rec = hand.history[k]
        hist = history_before(hand, k)
        stack = p.stack + sum(r.amount for r in hand.history[k:] if r.seat == seat)  # 그 행동 직전 스택
        board = board_str(hand, rec.street)
        n = n_seats(hand) if self.two_to_six else 6
        F = situation(rec.street, board, pos_of(p), str(stack / BB), str(rec.pot_before / BB),
                      str(rec.facing / BB), hist, n)
        size = (rec.amount - rec.facing) / (rec.pot_before + rec.facing) if rec.kind in ("bet", "raise") else 0.0
        X = encode(np.array([F], np.float64), np.array([ACT_I[rec.kind]]), np.array([size]), [board],
                   [n] if self.two_to_six else None)
        return np.hstack([X, [self.stats.profile(seat)]]).astype(np.float32), np.array([hist_feats(hist, pos_of(p))], np.float32)

    def estimate(self, hand, target_seat: int, dead: list[int]) -> RangeEstimate:
        base = super().estimate(hand, target_seat, dead)  # 신뢰도 표시와 대체값
        f = self.features(hand, target_seat)
        if f is None:
            return base
        Xp, H = f
        flag = np.zeros((1, 1), np.float32)  # Pluribus 아님
        P = np.mean([pr(np.hstack([Xp, H, flag] if "_ph_" in n else [Xp, flag]))
                     for pr, n in zip(self.preds, self.names)], 0)[0]
        w = P[COMBO169] / NCOMBO[COMBO169] * dead_mask(dead + hand.board)
        if w.sum() <= 0:
            return base
        return RangeEstimate(target_seat, w, hand.board, low_confidence=base.low_confidence)


class LearnedFoldModel:
    def __init__(self, mdir: Path, temperature: float, stats: SeatStats | None = None, model_set: str = "6max"):
        from .ev_engine import FoldModel
        self.stats = stats or SeatStats()
        self.rule = FoldModel(temperature)
        self.T = temperature
        self.two_to_six = model_set == "2to6"
        self.booster = _fold_booster(str(mdir), model_set)
        cal = Path(mdir) / MODEL_SETS[model_set][2]  # scripts/calib_fold_pluribus.py, 없으면 보정 안 함
        c = json.loads(cal.read_text(encoding="utf-8")) if cal.exists() else {"a": 1.0, "c": 0.0}
        self.cal_a, self.cal_c = c["a"], c["c"]

    def p_fold(self, hand, opp_seat: int, facing: int, pot_before: int) -> float | None:
        q, hero = hand.p(opp_seat), hand.p(hand.to_act)
        if not seated_ok(hand, self.two_to_six, q, hero):
            return None
        to = q.bet + facing  # 나의 가상 베팅 금액 (이번 스트리트 누적)
        code = "r" if hand.current_bet > 0 else "b"
        # 나와 이 상대 사이에 행동하는 사람은 먼저 접었다고 본다: 엔진은 '모두 접음' 확률을 곱으로 구하므로
        # 상대마다 '앞사람이 다 접은 뒤'의 폴드 확률이 맞는 값이다. (빼면 남은 인원을 많게 보고 폴드를 과대 예측)
        n, toks = len(hand.players), [f"{pos_of(hero)}:{code}{to / BB:g}"]
        for k in range(1, n):
            s = (hand.to_act + k) % n
            if s == opp_seat:
                break
            if hand.p(s).can_act:
                toks.append(f"{pos_of(hand.p(s))}:f")
        hist = history_before(hand, len(hand.history), " ".join(toks))
        ns = n_seats(hand) if self.two_to_six else 6
        F = situation(hand.street, board_str(hand, hand.street), pos_of(q), str(q.stack / BB),
                      str(pot_before / BB), str(facing / BB), hist, ns) + ([ns] if self.two_to_six else [])
        b = self.stats.profile(hand.to_act)  # 마지막 공격자 = 나
        o = self.stats.profile(opp_seat)
        o[0], b[0] = max(o[0], FOLD_HANDS_FLOOR), max(b[0], FOLD_HANDS_FLOOR)
        x = F + [SITE, STAKES] + o + [b[0], b[2], b[5]]
        p = float(np.clip(self.booster.predict(np.array([x], np.float64))[0], 1e-6, 1 - 1e-6))
        return float(1 / (1 + math.exp(-(self.cal_a * math.log(p / (1 - p)) + self.cal_c))))

    def respond(self, hand, opp_seat, rng_est, facing, pot_before, raises_before):
        lf = self.p_fold(hand, opp_seat, facing, pot_before)
        if lf is None:
            return self.rule.respond(hand, opp_seat, rng_est, facing, pot_before, raises_before)
        # 폴드 확률만 바꾸면 콜·레이즈 범위는 규칙 모델 것이라 서로 안 맞는다(폴드를 많이 본다면 콜 범위는 더 강해야 함).
        # 그래서 규칙 모델의 계속 기준을 옮겨 폴드율이 lf가 되게 한다: '몇 명이 접나'는 학습 모델, '어떤 패가 접나'는 규칙 모델.
        lo, hi = -1.5, 1.5
        for _ in range(20):
            mid = (lo + hi) / 2
            pf, pc, pr, w_call, w_raise = self.rule.respond(hand, opp_seat, rng_est, facing, pot_before, raises_before, mid)
            lo, hi = (mid, hi) if pf < lf else (lo, mid)
        rest = pc + pr
        pc, pr = ((1 - lf) * pc / rest, (1 - lf) * pr / rest) if rest > 0 else (1 - lf, 0.0)
        return lf, pc, pr, w_call, w_raise


def make_range_model(a):
    args = (a.range_temperature, a.low_conf_raises, a.low_conf_stack_bb)
    if a.range_model == "learned":
        try:
            m = LearnedRangeModel(model_dir(a.model_dir), *args, model_set=a.model_set)
            m.stats.decay = a.stats_decay
            return m
        except Exception as e:  # 파일·torch 없음 → 규칙 모델
            print("학습 범위 모델을 못 불러와 규칙 모델 사용:", e, file=sys.stderr)
    m = HeuristicRangeModel(*args)
    m.stats = SeatStats(a.stats_decay)  # 규칙 범위 + 학습 폴드 조합에서도 성향을 세도록
    return m


def make_fold_model(a, stats: SeatStats | None = None):
    from .ev_engine import FoldModel
    if a.fold_model == "learned":
        try:
            return LearnedFoldModel(model_dir(a.model_dir), a.range_temperature, stats, a.model_set)
        except Exception as e:
            print("학습 폴드 모델을 못 불러와 규칙 모델 사용:", e, file=sys.stderr)
    return FoldModel(a.range_temperature)


def make_bots(cfg, stats: SeatStats | None = None) -> dict:
    """좌석 1~5 봇. cfg.bots.policy == "learned"면 학습 봇, 못 불러오면 규칙 봇.
    stats를 주고 cfg.bots.adapt > 0이면 학습 봇이 엔진(좌석 0)의 실시간 성향에 맞춰 대응한다 (규칙 봇은 적응 안 함)."""
    from .bots import HeuristicBot
    seats = cfg.bots.seats[:5]
    if cfg.bots.policy == "learned":
        try:
            return {i + 1: LearnedBot(model_dir(cfg.analysis.model_dir), c.style, c.strength,
                                         adapt=cfg.bots.adapt, stats=stats) for i, c in enumerate(seats)}
        except Exception as e:
            print("학습 봇을 못 불러와 규칙 봇 사용:", e, file=sys.stderr)
    return {i + 1: HeuristicBot(c.style, c.strength) for i, c in enumerate(seats)}
