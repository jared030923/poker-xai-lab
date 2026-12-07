# 전체 설계 한눈에 (기획서 기준)

헷갈릴 때 이 문서부터 본다. 데이터 칸의 자세한 뜻은 `data_format.md`에 있다.

## 1. 한 결정 지점에서 시스템이 하는 일

```
[지금 상황] ─▶ ① 범위 모델: 상대가 무슨 패를 들고 있을까?
                     │
                     ▼
               ② 승률 계산: 내 패 vs 상대 범위 → 내가 이길 확률
                     │
[베팅 크기별] ─▶ ③ 폴드 모델: 이만큼 베팅하면 상대가 접을 확률은?
                     │
                     ▼
               ④ EV 엔진: 폴드/콜/레이즈(크기별) 중 기대 이익이 가장 큰 행동
                     │
                     ▼
               ⑤ LLM: 엔진 결과를 사람 말로 설명 → 설명이 계산과 맞는지 검증
```

- **봇**은 이 흐름 밖에 있는 **대결 상대**다. RQ2(bb/100) 시뮬레이션과 서비스의 AI 상대로 쓴다.
- 학습하는 것은 ①, ③, 봇 3개뿐이다. ②와 ④는 계산이고, ⑤는 프롬프트다.

| 부품 | 데모 코드 위치 | 지금 상태 |
|---|---|---|
| ① 범위 모델 | `engine/range_model.py` `RangeModel.estimate` | 학습 모델이 기본값 (`engine/learned_models.py`, 규칙 기반도 선택 가능) |
| ② 승률 | `engine/equity.py` | 계산 |
| ③ 폴드 모델 | `engine/ev_engine.py` `FoldModel.respond` | 학습 모델이 기본값 (`engine/learned_models.py`, 규칙 기반도 선택 가능) |
| ④ EV 엔진 | `engine/ev_engine.py` `analyze` | 플롭 이후 50회 롤아웃 + 좌석 실시간 성향 맞춤(`seat_tilt`) 적용 완료 |
| ⑤ LLM 설명·검증 | `engine/explain.py`, `engine/verify.py` | 동작함 (검증기 v2 적용 완료) |
| 봇 | `engine/bots.py` (규칙), `engine/learned_models.py` `LearnedBot` (학습) | 둘 다 동작함. 설정 `bots.policy`로 고름, 기본값 `learned` |

## 2. 연구 질문(RQ)과 부품

| RQ | 무엇을 보나 | 쓰는 부품 | 최종 평가 데이터 |
|---|---|---|---|
| RQ1 | 상대 패를 잘 맞히나 | ① | Pluribus `rq1_eval` (기준선: 균등, 빈도표, LLM 단독) |
| RQ2 | 좋은 결정을 하나 | ①②③④ + 봇 | 봇 상대 시뮬레이션 bb/100 |
| RQ3 | 설명이 계산과 맞나 | ⑤ | 엔진 결과 + LLM 출력 |
| RQ4 | LLM과 엔진 판단이 다를 때도 충실하게 설명하나 | ⑤ | 충돌·비충돌 쌍 |

## 3. 학습하는 모델 3개

| 모델 | 질문 | 정답 | 학습 | 고르기 / 보정 | 최종 평가 |
|---|---|---|---|---|---|
| ① 범위 | 이렇게 행동한 사람은 무슨 패일까? | 실제 패 (169종류) | HandHQ train 쇼다운 줄 | HandHQ val, Pluribus `range_calib`로 보정 | Pluribus `rq1_eval` |
| ③ 폴드 | 이 크기 베팅에 접을까? | 폴드 1 / 아니면 0 | HandHQ train 베팅 마주한 줄 | HandHQ val | HandHQ test |
| 봇 | 프로라면 여기서 뭘 할까? | 프로의 실제 행동 | Pluribus `bot_train` 프로 줄 (holdout 800핸드 제외) | 핸드 단위 5조각 교차 검증 (완료) | `pluribus_bot_holdout` 800핸드, RQ2 시뮬레이션 |

## 4. 데이터 흐름

```
DATASET/pluribus, DATASET/handhq   (PHH 원본)
   │  scripts/build_dataset.py
   ▼
*_decisions.csv (행동 1개 = 1줄), *_hands.csv (판 1개 = 1줄), pluribus_split.csv
   │  scripts/split_handhq.py
   ▼
handhq_split.csv (판 단위 train 70 / val 15 / test 15)
   │  scripts/build_tables.py  (features.py로 상황 → 숫자)
   ▼
모델별 학습 표: fold_*, range_*, pluribus_table
```

## 5. 입력(특징) 원칙

세 모델은 모두 **"그 순간 테이블에 앉은 사람이 볼 수 있는 정보"**를 입력으로 쓴다. 특징은 `scripts/features.py` 한 곳에서만 만든다. 서비스에서 엔진을 돌릴 때도 같은 함수를 써서 학습과 실전이 어긋나지 않게 한다.

| 묶음 | 내용 |
|---|---|
| 1. 얼마를 내야 하나 | 팟, 콜 금액, 팟 오즈 |
| 2. 나는 어디 있나 | 스트리트, 포지션, 남은 인원, 내 뒤에 남은 인원 |
| 3. 앞에서 무슨 일이 있었나 | 레이즈 횟수, 콜 횟수, 이전 스트리트 공격자, 내가 돈을 넣었나 |
| 4. 돈이 얼마나 남았나 | 스택, SPR |
| 5. 보드가 어떤가 | 카드 수, 같은 무늬 수, 페어, 연결, 높은 카드 |

모델별로 더하는 것:
- 봇: 자기 패 특징
- 범위: 그 사람이 실제로 한 행동(행동이 패를 드러내므로)
- 폴드: 마주한 베팅 크기 (묶음 1에 이미 있음)
