# Poker XAI Lab — 데모 실험 환경

> **불완전 정보 상황에서의 AI 의사결정과 설명 가능성 연구** (SW1분반 2조) 의 시연·실험용 데모.
> 6인 노리밋 텍사스 홀덤을 *실험실*로 사용한다. 칩·결제·순위·보상 연출이 없고, 모든 금액은 **BB 단위 수치**로만 표시된다.

계획서의 분석 파이프라인 ①\~⑤와 RQ1\~RQ4 실험 변수를 **모두 화면/설정에서 조정**할 수 있게 만든 최소 구성이다.
범위 추정·폴드 확률·봇은 프로 핸드로 **학습한 모델이 기본값**이고(`engine/learned_models.py`), 설정에서 `rule`로 바꾸면 처음 데모의 규칙 모델로 돌아간다(아래 6·7절).

---

## 1. 실행

**Windows 팀원: `run.bat` 더블클릭이면 끝.** 처음 한 번은 가상환경(`.venv`)을 만들고 라이브러리를 설치하느라 몇 분 걸리고(torch 포함), 그다음부터는 바로 서버가 켜지고 브라우저에 http://localhost:8000 이 열린다. 검은 창을 닫으면 데모가 꺼진다.
- 미리 필요한 것: Python 3.11~3.12 ([python.org](https://www.python.org), 설치 화면에서 "Add python.exe to PATH" 체크)
- 데모에 필요한 모델 14개(2~6인용 6개 + 6인용 8개)는 저장소의 `models/` 폴더에 들어 있다. `../DATASET/models`가 없으면 자동으로 이 폴더를 쓴다.

직접 실행(맥·리눅스 포함):

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip
.venv/bin/python -m uvicorn app.main:app --port 8000   # → http://localhost:8000
```

Docker Compose 실행 (웹 서비스 + PostgreSQL DB + Nginx + Prometheus + Grafana 통합):

```bash
cp .env.example .env                           # 필요 시 DB/Grafana 비밀번호·LLM 키 수정
docker compose up -d --build                   # 서비스: http://localhost · Prometheus: http://127.0.0.1:9090 · Grafana: http://127.0.0.1:3000
```

> **참고 (LLM API 기본 비활성화)**: API 과금 및 키 보안 문제로 저장소에는 상용 API 키를 포함하지 않았으며, 데모 기본값은 외부 호출 없이 동작하는 **템플릿 설명 모드(`generator: template`)**로 설정되어 있습니다. LLM 설명을 직접 사용해 보려면 본인의 OpenAI 호환 API 키(`LLM_API_KEY`) 또는 로컬 Ollama(`qwen3.5:9b`, 무료)를 연결한 뒤 화면 설정에서 `생성기 = llm`으로 변경하세요.

LLM 설명을 쓰려면 OpenAI 호환 API 환경변수(`LLM_PROFILE` 또는 `LLM_BASE_URL`·`LLM_API_KEY`·`LLM_MODEL`)를 지정하고 설정에서 `생성기 = llm` 으로 바꾼다.

```bash
export LLM_BASE_URL=https://api.openai.com/v1     # Ollama: http://localhost:11434/v1, vLLM 등 가능
export LLM_API_KEY=sk-...
export LLM_MODEL=gpt-6-luna                         # 또는 로컬 Ollama qwen3.5:9b ...
```

웹 시연 서비스에서는 API가 실패하거나 제한 시간(기본 5초)을 넘으면 계산값으로 만든 **템플릿 설명으로 자동 대체**되고 실패가 로그에 남는다. (단, 오프라인 RQ3·RQ4 배치 실험 `scripts/eval_rq3.py`, `eval_rq4.py`에서는 템플릿 대체 없이 순수 LLM 출력만 채점한다.)

---

## 2. 화면 구성

| 영역 | 내용 | 관련 |
|---|---|---|
| 테이블 | 사람 1 + 봇 5, 포지션·스택(BB)·베팅, 오토 톱업 | 4.1(6) |
| 행동 버튼 | 폴드/체크/콜 + **베팅 크기 후보**(설정값) + 직접 입력(가장 가까운 후보로 매핑, 원래 금액 기록) | 4.2 예외처리 |
| **분석** 탭 | 추정 승률·필요 승률, 행동별 EV 막대(상대 폴드/콜/레이즈 확률 포함), 상대별 13×13 범위 + 족보 분포, `추정 범위 넓음`·`추정 신뢰도 낮음`·`판단 충돌` 표시 | ①②③, RQ1·RQ2 |
| **설명** 탭 | 결론/근거 수치/설명/LLM 의견(분리), **⑤ 검증 결과**(수치 일치율·근거 없는 수치·결론 일치·논리 오류), 같은 결정 지점에서 **프롬프트 4종 × 정보량 3단계 × 의견 분리** 재생성 비교, **바꿔보기 테스트**, 프롬프트 원문 | ④⑤, RQ3·RQ4 |
| **사후 검증** 탭 | 핸드 종료 후 결정 지점별 내 판단 vs 엔진 판단, EV 손실, 추정 승률 vs **실제 패 기준 승률**(오차), 상대의 실제 패가 추정 범위에서 차지한 확률(13×13에 빨간 테두리) | RQ1 |
| **기록** 탭 | 좌석별 누적 BB·bb/100·톱업(수익과 분리), 내 누적 곡선, 세션 ID·시드·로그 파일 | 4.1(6) |
| 실험 설정 | 아래 표의 모든 변수. “새 세션으로 적용” 또는 “현재 세션에 반영” | — |

플레이 모드: **실시간 분석**(매 턴 힌트) / **사후 검증**(플레이 중 힌트 없음 → 종료 후 비교).

---

## 3. 조정 가능한 실험 변수 (`config/default.yaml`)

| 그룹 | 키 | 설명 |
|---|---|---|
| game | `start_stack_bb`, `small_blind_bb` | 시작 스택·블라인드 |
| | `auto_topup`, `topup_below_bb` | 오토 톱업 (계획서: 100BB 미만이면 100BB로) |
| | `reset_stacks_each_hand` | RQ2 평가 조건(매 핸드 100BB) |
| | `seed` | 카드·봇 행동 재현 |
| bots | `seats[i].style` / `.strength` | 기본·타이트·루즈·공격적 / 변형 강도 0~1 |
| | `reveal_styles` | 화면 표시 여부 (엔진은 **항상** 모름) |
| analysis | `equity_sims`, `ev_sims` | 승률 몬테카를로 횟수 (응답 시간 ↔ 정확도) |
| | `bet_sizes`, `preflop_open_bb`, `preflop_reraise_mult`, `include_allin` | 엔진의 베팅 크기 후보 |
| | `range_temperature` | 범위 추정 우도의 완만함 |
| | `wide_range_entropy` | `추정 범위 넓음` 기준 |
| | `low_conf_raises`, `low_conf_stack_bb` | `추정 신뢰도 낮음` 기준 (드문 상황: 4벳 팟·깊은 스택) |
| | `equity_realization` | 롤아웃 대신 쓰는 승률 실현 계수 |
| explain | `generator` | `template` / `llm` |
| | `prompt_style` | 구현 옵션: `free`(자유 설명), `basic`, `numbers_first`, `step_by_step`, `json` (RQ3 본 실험 4조건: `free`, `structured`=`basic`, `separate`=`basic+의견분리`, `verify_regen`=`basic+의견분리+재생성`) |
| | `info_level` | 구현 4단계: 0(상황+결론만) / 1(+EV) / 2(+승률·팟오즈·폴드확률) / 3(+상대 범위 요약) — RQ3 본 실험은 `info0`(0), `info2`(2), `structured`(3) 3단계 비교 |
| | `separate_opinion` | RQ4 엔진 설명과 LLM 의견 분리 여부 |
| | `opinion_source` | LLM 자체 판단: `potodds`(기준선 대용) / `llm`(별도 질의) / `none` |
| | `llm_timeout_s`, `max_retries`, `number_tolerance_pp`, `number_tolerance_bb` | 지연 시 대체, 검증 실패 시 재생성, %p·BB 분리 허용 오차(기본 0.5%p / 0.1BB) |
| mode | `play_mode`, `show_range/equity/ev/explanation` | 실시간/사후 검증, 표시 항목 |
| log | `enabled`, `dir` | JSONL 로그 |

---

## 4. 연구 질문별 사용법

**RQ1 예측** — 플레이 후 `사후 검증` 탭에서 결정 지점마다 추정 승률과 실제 패 기준 승률의 차이를 본다.
여러 세션을 모은 뒤 `python scripts/analyze_logs.py` 로 스트리트별 RMSE를 확인한다.

**RQ2 의사결정** — 배치 시뮬레이터(엔진 1 + 봇 5, 매 핸드 100BB, 같은 시드로 짝지은 비교):

```bash
python scripts/simulate.py --hands 500 --policies engine,potodds
python scripts/simulate.py --hands 300 --policies engine,potodds \
    --set bots.seats.0.style=tight --set bots.seats.1.style=tight     # 성향별 테이블
```
→ `results/sim-*.json|csv` 에 bb/100, 95% 신뢰구간, 짝지은 차이, 결정 수 저장.

**RQ3 설명 충실도** — `설명` 탭에서 같은 결정 지점의 설명을 프롬프트·정보량만 바꿔 다시 생성하고 검증 결과를 비교한다.
`바꿔보기 테스트`는 승률(±10%p)이나 폴드 확률(×1.5, ×0.5)을 흔들었을 때 **엔진 결론이 바뀌면 설명 결론도 바뀌는지**(일관성)를 기록한다.

**RQ4 판단 충돌** — 분석 탭의 `판단 충돌` 표시는 엔진 결론과 'LLM 자체 판단'이 다를 때 뜬다.
`의견 분리` 켬/끔으로 다시 생성해 결론 일치·수치 일치를 비교하고, 로그의 `opinion.conflict` 로 조건별 통과율을 집계한다.

### 배치 LLM 실험 (RQ1~RQ4, `DATASET/` 없이 팀원 PC에서도 실행 가능)

OpenAI 호환 API(`config/llm_profiles.yaml` 프로필 또는 `--base-url`, `--model`, `--api-key`)로 지정해 실행한다. 모든 호출은 접속 주소와 요청 설정 전체 해시 기준으로 `results/llm_cache/`에 캐시되어 중단 후 재실행 시 이어서 동작한다. 먼저 `--limit 5`–`30` 파일럿으로 오류·응답 형식을 확인한 뒤 본 실험을 실행한다.

```bash
# 모델 프로필 예시: gpt6_luna (OPENAI_API_KEY 필요) / qwen35_ollama (로컬 ollama pull qwen3.5:9b)
# 1) RQ3 설명 충실도 (results/eval_set_rq3.jsonl 1,000건) + 수동 채점표 100개 추출/집계
python scripts/eval_rq3.py --profile gpt6_luna --tag gpt6_luna
python scripts/eval_rq3.py --profile qwen35_ollama --tag qwen35_9b
python scripts/eval_rq3.py --export-human results/rq3_human_eval_qwen35_9b.csv --input results/rq3_qwen35_9b.jsonl --n-samples 50 --blind
python scripts/eval_rq3.py --score-human results/rq3_human_eval_gpt6_luna_filled.csv results/rq3_human_eval_qwen35_9b_filled.csv
python scripts/rescore_verify_v2.py   # API 재호출 없이 v2 검증기 전/후 비교 재채점

# 2) RQ4 판단 충돌 (results/eval_set_rq4_pairs.jsonl 1,200후보 쌍 → McNemar 검정 + 이견 EV 롤아웃)
python scripts/eval_rq4.py --profile qwen35_ollama --tag qwen35_9b

# 3) RQ1 LLM 단독 기준선 (추론은 어느 PC에서나 가능, 최종 --score만 DATASET 보유 PC에서 실행)
python scripts/eval_rq1_llm.py --infer --profile qwen35_ollama --tag qwen35_9b
python scripts/eval_rq1_llm.py --score --data ../DATASET/processed --preds results/rq1_llm_preds_qwen35_9b.jsonl

# 4) RQ2 LLM 단독 기준선 (2,000핸드, simulate.py와 동일 시드 짝지은 비교)
python scripts/eval_rq2_llm.py --hands 2000 --profile qwen35_ollama --tag qwen35_9b
```
(무료 API 분할 실행 시 `--start`, `--limit`, `--rpm` 옵션을 사용하고, `engine.llm_client.merge_caches`로 캐시를 합칠 수 있다.)

---

## 5. 로그 형식 (`logs/session-<id>.jsonl`)

| type | 내용 |
|---|---|
| `session` | 세션 ID, 시드, **전체 설정** (실험 재현용) |
| `decision` | 결정 지점: 보드·내 패, 내 행동/엔진 행동, EV 손실, 추정 승률, **실제 패 기준 승률·오차**, 상대별 실제 패의 추정 확률, 행동별 EV 구성요소, 설명·프롬프트·검증 결과, 계산 시간 |
| `hand` | 핸드 결과, 모든 플레이어의 패(폴드한 패 포함), 행동 기록 |
| `reexplain` / `counterfactual` | 설정을 바꾼 재생성, 바꿔보기 테스트 결과 |

화면 오른쪽 위 `로그 내보내기`로 현재 세션 파일을 내려받을 수 있다.

---

## 6. 프로젝트 구조

```
engine/
  cards.py        카드·7장 판정기          ← PokerKit으로 교체 가능 (evaluate 시그니처 유지)
  game.py         6인 NLHE 규칙·사이드팟·쇼다운
  strength.py     패 강도·족보 분류(계획서 4.1(5))·169 유형
  behavior.py     공개 정보 → 행동 우도 (규칙 범위·폴드 모델이 공유)
  range_model.py  ① 범위 추정 규칙 모델 (range_model: rule)
  learned_models.py ①③ 학습 모델: 범위 MLP·폴드 LightGBM·학습 봇·좌석 성향(SeatStats) — 기본값
  equity.py       ② 승률 / 실제 패 기준 승률
  ev_engine.py    ③ 행동별 EV 계산 analyze()
  rollout.py      ③ 플롭 이후 롤아웃 (학습 봇이 남은 판을 대신 쳐 봄)
  fasteval.py     빠른 7장 판정 (롤아웃·시뮬레이션용)
  bots.py         규칙 봇 (bots.policy: rule). 학습 봇은 learned_models.py
  explain.py      ④ 프롬프트·생성·의견 분리·검증 피드백 재생성 ← C
  verify.py       ⑤ 규칙 기반 검증 (수치/부호·결론·논리)     ← C
  llm_client.py   OpenAI 호환 LLM 클라이언트 · JSONL 캐시 · 배치 실행기
  session.py      시연 세션·톱업·사후 검증·로그
  config.py       실험 설정 스키마
app/main.py       FastAPI REST API                         ← D
app/static/       화면 (빌드 없는 HTML/JS 웹 UI — 단일 패키지 경량 구성 확정)
scripts/          simulate.py (RQ2), eval_rq1.py (RQ1), build_llm_eval_set.py & eval_rq3/rq4/rq1_llm/rq2_llm.py (LLM 실험), train_*.py (모델 학습)
models/           데모용 학습 모델 14개 (../DATASET/models가 없을 때 사용)
results/          실험 결과 (docs/report_notes.md 숫자의 근거)
```

### 주요 API
`GET /api/state` · `POST /api/hand/start` · `POST /api/action {kind, amount_bb}` ·
`POST /api/explain/regenerate` · `POST /api/explain/counterfactual` · `GET /api/review/last` ·
`GET|PUT /api/config` · `GET /api/log/export` — 자동 문서: `http://localhost:8000/docs`

---

## 7. 데모의 단순화 (연구 단계에서 대체할 부분)

- **범위 추정·폴드 확률**: 기본값은 학습 모델(`analysis.range_model`·`fold_model: learned`, `engine/learned_models.py`). `rule`로 바꾸면 처음 데모의 '패 강도 백분위 × 행동 우도' 베이즈 갱신 규칙 모델을 쓴다.
- **EV**: 현재 스트리트의 상대 반응(폴드/콜/레이즈)과 응답 범위 재추정까지 반영한다. 플롭 이후에는 학습 봇이 남은 판을 50번 대신 쳐 보는 **롤아웃**(`analysis.rollout_n`) + 좌석 실시간 성향 맞춤(`rollout_tilt: true`)으로 EV를 잰다. 프리플롭은 공식 EV 기반이며, 깊은 스택(`preflop_allin_max_bb: 40`)에서는 4벳 전 비현실적 올인 후보를 억제한다.
- **봇**: 기본값(`bots.policy: learned`)은 Pluribus 프로 흉내 봇 + 좌석 성향(`base`·`tight`·`loose`·`aggressive`)이며, `rule`로 바꾸면 규칙 봇을 쓴다. RQ2 결과는 학습 봇 4종 테이블과 미지 상대(규칙 봇) 테이블 모두에서 검증했다(`docs/report_notes.md` 5B.40~5B.42).
- **LLM 자체 판단**: 기본값은 '승률 vs 팟오즈' 기준선을 대용으로 쓴다. 실제 RQ4 실험은 `opinion_source=llm` 으로 진행.
- **배포·관측성 인프라**: `run.bat` / `uvicorn` 단일 실행 외에 Docker Compose + PostgreSQL 16(`experiment_logs`) + Nginx + Prometheus + Grafana + GitHub Actions CI가 통합 구축되어 있다(`docker-compose.yml`, `app/db.py`, `monitoring/`).

## 8. 학습 데이터 (저장소 밖)

데모용 모델 14개(약 140MB)는 저장소 `models/`에 들어 있다(1절). 아래 학습 데이터·나머지 모델은 올리지 않았다.

데이터는 크기 때문에 Git에 올리지 않는다. 팀 공유 드라이브에서 받아 저장소 옆 `../DATASET/processed/`에 둔다.
- 칸 뜻과 만드는 방법: `docs/data_format.md`
- 전체 설계(어떤 모델이 어떤 데이터를 쓰는지): `docs/overview.md`
- 변경 기록: `DEVLOG.md`
