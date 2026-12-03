"""실험 설정. 모든 조정 가능한 변수는 여기 한 곳에 모은다.

config/default.yaml 이 기본값이고, 웹 UI의 '실험 설정' 패널이나
scripts/simulate.py --set key=value 로 덮어쓸 수 있다.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field

BotStyle = Literal["base", "tight", "loose", "aggressive"]


class GameCfg(BaseModel):
    small_blind_bb: float = 0.5
    start_stack_bb: float = 100
    auto_topup: bool = True            # 핸드 시작 시 기준보다 적으면 자동 충전 (계획서 4.1(6))
    topup_below_bb: float = 100
    reset_stacks_each_hand: bool = False  # RQ2 평가 조건: 매 핸드 100BB
    seed: Optional[int] = None         # 재현용 시드 (None이면 무작위)


class BotSeat(BaseModel):
    style: BotStyle = "base"
    strength: float = Field(0.6, ge=0, le=1)  # 변형 강도 (0=기본 봇과 동일, 1=최대 변형)


class BotsCfg(BaseModel):
    seats: list[BotSeat] = Field(default_factory=lambda: [
        BotSeat(style="base"), BotSeat(style="tight"), BotSeat(style="loose"),
        BotSeat(style="aggressive"), BotSeat(style="base"),
    ])
    policy: Literal["rule", "learned"] = "rule"  # learned = Pluribus 프로 흉내 봇(scripts/train_bot.py), 좌석 성향으로 기울임
    adapt: float = Field(0.0, ge=0, le=2)  # 학습 봇이 엔진 성향에 적응하는 강도 (0=끔). 5B.48
    reveal_styles: bool = False        # 엔진은 성향을 모른 채 대전. 화면 표시 여부만 결정
    think_ms: int = 450                # 화면에서 봇 행동 사이 지연(ms)


class AnalysisCfg(BaseModel):
    equity_sims: int = Field(600, ge=50, le=20000)   # 승률 몬테카를로 횟수
    ev_sims: int = Field(250, ge=50, le=10000)       # 베팅 후보별(콜 범위) 승률 횟수
    bet_sizes: list[float] = Field(default_factory=lambda: [0.33, 0.5, 0.75, 1.0, 1.5])  # 팟 대비
    preflop_open_bb: list[float] = Field(default_factory=lambda: [2.0, 2.5, 3.0, 4.0])  # 프리플롭 첫 레이즈 크기(BB)
    preflop_reraise_mult: list[float] = Field(default_factory=lambda: [2.5, 3.0, 4.0])  # 프리플롭 재레이즈 배수
    include_allin: bool = True
    preflop_allin_max_bb: float = 0.0                 # >0이면 프리플롭에서 유효 스택이 이 BB보다 깊을 때 4벳 전까지 올인 후보를 뺌 (0=끔). 한 번 행동 공식이 깊은 올인을 과대평가함
    range_temperature: float = Field(0.09, gt=0.005, le=1.0)  # 범위 추정 우도 함수의 완만함
    wide_range_entropy: float = Field(0.80, ge=0, le=1)       # 이 이상이면 '추정 범위 넓음'
    low_conf_raises: int = 3            # 한 스트리트 레이즈 수가 이 이상이면 '추정 신뢰도 낮음'
    low_conf_stack_bb: float = 200      # 유효 스택이 이 이상이면 '추정 신뢰도 낮음'
    equity_realization: float = Field(1.0, ge=0.3, le=1.5)    # 체크/콜 EV의 승률 실현 계수
    stats_decay: float = Field(1.0, ge=0.9, le=1.0)  # 엔진이 상대 성향 비율을 셀 때 판마다 예전 셈에 곱함 (1=끔, 0.98≈최근 50판). 5B.49
    preflop_oop_realization: float = Field(1.0, ge=0.3, le=1.5)  # 프리플롭에서 플롭 이후 OOP가 될 때 실현 계수에 곱함 (1=끔)
    range_model: Literal["rule", "learned"] = "rule"  # 상대 범위: 규칙(베이즈) | 학습 MLP (engine/learned_models.py)
    fold_model: Literal["rule", "learned"] = "rule"   # 상대 폴드 확률: 규칙 | 학습 LightGBM
    model_dir: str = "../DATASET/models"              # 학습 모델 폴더 (저장소 기준 상대 경로 가능)
    model_set: Literal["6max", "2to6"] = "6max"       # 학습 범위·폴드 모델 묶음: 6인 핸드로 학습 | 2~6인 핸드로 학습(range26_*, *26_final)
    rollout_n: int = Field(0, ge=0, le=2000)          # 플롭 이후 미리 쳐 보기 횟수 (0=끔, engine/rollout.py)
    rollout_top: int = Field(2, ge=1, le=6)           # 롤아웃할 공격 후보 수 (공식 EV 상위)
    rollout_preflop: bool = False                      # 프리플롭에도 롤아웃 (한 번 행동 공식은 콜 받은 뒤 버는 몫이 빠져 강한 패를 올인 쪽으로 치우치게 함)
    rollout_tilt: bool = False                         # 롤아웃 상대 봇을 좌석 실시간 통계(성향)로 기울이기


class ExplainCfg(BaseModel):
    generator: Literal["template", "llm"] = "template"
    prompt_style: Literal["free", "basic", "numbers_first", "step_by_step", "json"] = "basic"  # RQ3 프롬프트 방식
    info_level: Literal[0, 1, 2, 3] = 3    # RQ3 정보량 (0=상황+결론만, 1=EV, 2=+승률·팟오즈·전행동, 3=+상대범위)
    separate_opinion: bool = True       # RQ4: 엔진 설명과 LLM 의견 분리
    opinion_source: Literal["potodds", "llm", "none"] = "potodds"  # LLM 자체 판단의 출처
    llm_timeout_s: float = 5.0
    max_retries: int = Field(2, ge=0, le=5)
    number_tolerance_pp: float = 0.5    # 검증 시 % 수치 허용 오차(%p)
    number_tolerance_bb: float = 0.1    # 검증 시 BB 수치 허용 오차(BB)


class ModeCfg(BaseModel):
    play_mode: Literal["realtime", "review"] = "realtime"  # 실시간 분석 / 사후 검증
    show_range: bool = True
    show_equity: bool = True
    show_ev: bool = True
    show_explanation: bool = True


class LogCfg(BaseModel):
    enabled: bool = True
    dir: str = "logs"


class ExperimentConfig(BaseModel):
    name: str = "demo"
    game: GameCfg = GameCfg()
    bots: BotsCfg = BotsCfg()
    analysis: AnalysisCfg = AnalysisCfg()
    explain: ExplainCfg = ExplainCfg()
    mode: ModeCfg = ModeCfg()
    log: LogCfg = LogCfg()


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "config" / "default.yaml"


def load_config(path: str | Path | None = None) -> ExperimentConfig:
    p = Path(path) if path else DEFAULT_PATH
    if p.exists():
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return ExperimentConfig.model_validate(data)
    return ExperimentConfig()


def apply_overrides(cfg: ExperimentConfig, overrides: list[str]) -> ExperimentConfig:
    """'analysis.equity_sims=300' 형식의 문자열로 설정을 덮어쓴다."""
    data = cfg.model_dump()
    for item in overrides:
        key, _, raw = item.partition("=")
        val = yaml.safe_load(raw)
        node = data
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[int(p)] if isinstance(node, list) else node[p]
        last = parts[-1]
        if isinstance(node, list):
            node[int(last)] = val
        else:
            node[last] = val
    return ExperimentConfig.model_validate(data)
