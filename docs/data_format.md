# 데이터 형식 정의서

PHH 원본(`DATASET/pluribus`, `DATASET/handhq`)을 `scripts/build_dataset.py`로 변환한 표. 모든 금액은 **BB 단위**.

```bash
pip install pokerkit
python scripts/build_dataset.py pluribus <DATASET>/pluribus <DATASET>/processed   # 약 10초
python scripts/build_dataset.py handhq   <DATASET>/handhq   <DATASET>/processed   # 약 5시간
python scripts/split_handhq.py <DATASET>/processed                                  # 약 20초
```

| 파일 | 한 줄 = | 규모 |
|---|---|---|
| `pluribus_decisions.csv` | 행동 1개 | 91,356줄 |
| `pluribus_hands.csv` | 핸드 1개 | 10,000핸드 (쇼다운 1,673) |
| `pluribus_split.csv` | 핸드 1개의 분할 | bot_train 4,000 / range_calib 2,000 / rq1_eval 4,000 (시드 2026) |
| `handhq_decisions.csv`, `handhq_hands.csv` | 위와 같음 | 6명이 참가한 핸드만 (6,135,738핸드, 쇼다운 1,006,181) |
| `handhq_split.csv` | 핸드 1개의 분할 | train 4,295,508 / val 920,370 / test 919,860 (70/15/15) |

**분할 규칙**
- Pluribus: 시드 2026으로 섞어서 40/20/40으로 자른다 (기획서 4.3).
- HandHQ: 핸드 단위로 `md5("2026" + hand_id)`를 100으로 나눈 나머지가 0~69면 train, 70~84면 val, 85~99면 test다. 같은 핸드의 행동은 모두 같은 쪽에 들어간다.
  - `split_handhq.py`의 `split_of(hand_id)`를 불러 쓰면 CSV를 합치지 않고도 분할을 알 수 있다.
  - `handhq_split.csv`의 `showdown` 칸은 쇼다운 핸드면 1이다. 범위 모델은 이 핸드만 쓴다.
- 고르기(모델·설정 비교)는 val로 하고, test는 최종 점수를 낼 때 한 번만 본다.

**2~6인 판 (`<DATASET>/processed26/`, 2026-11-11)**
- 4~5명이 앉는 링게임용 모델을 위해 HandHQ를 2~6명 핸드로 다시 변환한 폴더다. `processed/`(6인만)는 그대로 둔다.
- 받는 핸드(`build_dataset.keep`): 7석 이상 테이블은 뺀다. 3~6명 핸드는 모두 받는다. 2명 핸드는 6석 이하 테이블에서 인원이 줄어든 경우만 받고, 2석 전용(헤즈업) 테이블은 뺀다(다른 게임).
- 포지션 이름(`features.positions(n)`): SB·BB는 블라인드, 나머지는 BTN부터 거꾸로 BTN, CO, HJ, UTG. 3명 SB BB BTN, 4명 SB BB CO BTN, 5명 SB BB HJ CO BTN. 헤즈업은 딜러를 BTN으로 부르고 좌석 1이 BB, 2가 BTN(=SB, 프리플롭 먼저 행동).
- `decisions.csv` 끝에 `n_seats` 칸이 붙고, 학습 표(`fold_*`, `fold2_*`, `range_*`, `pluribus.csv`)에도 공통 20칸 바로 뒤에 `n_seats`가 붙는다. 20칸 정의는 같지만 `n_active`·`n_behind`는 실제 인원으로 센다.
- 조각 변환: `build_dataset.py handhq <handhq> <out> k/8`로 8개를 함께 돌리면 `*.part{k}.csv`가 생기고, 0~7 순서로 이으면(머리줄 1번) 한 번에 돌린 결과와 같다.
- 분할은 `split_handhq.py`(hand_id 해시)를 그대로 쓰므로 6인 핸드는 `processed/`와 같은 쪽에 들어간다. `range_eval/*.npz`와 `tables/pluribus_bot_holdout.csv`는 `processed/`에서 복사해 쓴다(모두 6인 핸드, n_seats=6).

## decisions.csv

| 칸 | 뜻 | 예 |
|---|---|---|
| `hand_id` | 원본 파일 경로 (`.phhs`는 `#핸드번호`) | `100/0.phh` |
| `street` | preflop / flop / turn / river | `flop` |
| `board` | 그때까지 깔린 보드 | `7d5h9d` |
| `actor` | 좌석 번호 1~6 (1=SB) | `4` |
| `position` | SB, BB, UTG, HJ, CO, BTN | `HJ` |
| `hole` | 행동한 사람의 패. 모르면 빈칸 (HandHQ는 쇼다운한 사람만) | `Ah4h` |
| `stack_bb` | 행동 직전 남은 스택. iPoker(`ipn`) 기록은 스택이 없어서 빈칸 | `97.9` |
| `pot_bb` | 행동 직전 팟 (이번 스트리트 베팅 포함) | `5.2` |
| `to_call_bb` | 콜하려면 더 내야 할 금액 | `2.3` |
| `history` | 이전 행동. `/`는 스트리트 구분, `f` 폴드 `x` 체크 `c` 콜 `b` 벳 `r` 레이즈 (숫자는 이번 스트리트 누적 금액) | `UTG:f HJ:r2.1 … / SB:x HJ:x` |
| `action` | fold / check / call / bet / raise | `bet` |
| `amount_bb` | bet·raise일 때 이번 스트리트 누적 금액 (그 외 0) | `2.3` |
| `size_pot` | 베팅 크기 = (더 올린 금액) / (콜한 뒤의 팟) | `0.442` |
| `is_pluribus` | 행동한 사람이 Pluribus 봇이면 1 | `0` |
| `n_seats` | 이 핸드를 시작한 인원 (카드를 받은 사람). `processed26`에만 있다 | `4` |

## hands.csv

| 칸 | 뜻 |
|---|---|
| `players` | 좌석 순서대로 이름 (HandHQ는 익명 ID) |
| `holes` | 좌석 순서대로 패, 모르면 `-` (Pluribus는 폴드한 패까지 전부 공개) |
| `board` | 최종 보드 |
| `n_showdown` | 쇼다운에서 패를 보인 사람 수 (0이면 쇼다운 없음) |
| `stacks_bb` / `result_bb` | 시작 스택 / 손익 (iPoker는 `-`) |

## 모델별 사용

| 모델 | 데이터 |
|---|---|
| 범위 추정 (A) | handhq_decisions에서 `hole`이 있는 줄 → 학습, pluribus `range_calib` → 보정, `rq1_eval` → 평가 |
| 폴드 확률 (B) | handhq_decisions에서 베팅을 마주한 줄 전부 (`hole` 안 씀) |
| 봇 (B) | pluribus_decisions 중 `is_pluribus=0`, `bot_train` 핸드 (프로 선수 행동만 정답) |

## 학습 표 (`processed/tables/`)

`scripts/build_tables.py`가 만든다(약 1시간, `python scripts/build_tables.py <DATASET>/processed`). 특징은 모두 `scripts/features.py`의 `situation()` 한 함수에서 나온다. 전체 흐름은 `docs/overview.md`에 있다.

| 파일 | 어떤 줄 | 정답 칸 | 쓰는 모델 |
|---|---|---|---|
| `fold_{train,val,test}.csv` | HandHQ에서 콜 금액이 0보다 큰 줄 (베팅을 마주함) | `fold` (폴드 1, 콜·레이즈 0) | ③ 폴드 |
| `range_{train,val,test}.csv` | HandHQ에서 패가 보이는 줄 (쇼다운한 사람) | `hand_class` (0~168) | ① 범위 |
| `pluribus.csv` | Pluribus 전체 줄 + `split`, `is_pluribus` | `action`, `hand_class` | 봇 (`bot_train`, `is_pluribus=0`), ① 보정(`range_calib`)·평가(`rq1_eval`) |

**공통 특징 칸 (20개)**: 그 순간 테이블에 앉은 사람이 볼 수 있는 정보만 쓴다.

| 칸 | 뜻 |
|---|---|
| `street` | 0 프리플롭, 1 플롭, 2 턴, 3 리버 |
| `pos` | 0 SB, 1 BB, 2 UTG, 3 HJ, 4 CO, 5 BTN (인원이 적으면 위 `positions(n)` 이름의 번호) |
| `n_active` | 아직 폴드하지 않은 인원 (나 포함) |
| `n_behind` | 이번 스트리트 행동 순서에서 내 뒤에 있는, 폴드 안 한 인원 |
| `pot`, `to_call` | 팟, 콜 금액 (BB) |
| `pot_odds` | 콜 금액 / (팟 + 콜 금액). 베팅을 마주했을 때 그 베팅의 크기를 나타낸다 |
| `stack`, `spr` | 내 남은 스택(BB), 스택 / 팟. iPoker는 빈칸 |
| `n_raise_street`, `n_call_street` | 이번 스트리트 벳·레이즈 횟수, 콜 횟수 |
| `n_raise_total` | 이번 판 전체 벳·레이즈 횟수 |
| `was_aggressor` | 직전 스트리트 마지막 벳·레이즈를 내가 했으면 1 |
| `invested` | 이번 판에 내가 콜·벳·레이즈로 돈을 넣은 적 있으면 1 (블라인드 제외) |
| `n_board` | 보드 카드 수 |
| `max_suit` | 보드에서 가장 많은 같은 무늬 수 (3 이상이면 플러시 가능) |
| `paired` | 보드에 같은 숫자가 있으면 1 |
| `high_rank` | 보드 가장 높은 카드 (0=2 … 12=A, 보드 없으면 -1) |
| `connected` | 연속 5칸 안에 들어가는 보드 숫자 개수의 최댓값 (3 이상이면 스트레이트 가능) |
| `n_broadway` | 보드의 T 이상 카드 수 |

**모델별 추가 칸**
- `action`: 0 fold, 1 check, 2 call, 3 bet, 4 raise. `size_pot`은 decisions와 같다. 범위 모델에서는 입력이고(행동이 패를 드러냄), 봇에서는 정답이다.
- `hand_class`: 169종류 번호 = 13×13 표의 행×13+열. A가 0행이고, 수딧은 대각선 오른쪽 위, 오프수트는 왼쪽 아래다(`engine/range_model.grid_labels`와 같은 배치).
- `hole_hi`, `hole_lo`, `suited`, `pair`, `gap`: 자기 패 특징이고 `pluribus.csv`에만 있다(봇 입력용).

**상대 성향 폴드 표 (`fold2_{train,val,test}.csv`)**

`python scripts/build_fold_player.py <DATASET>/processed`가 만든다(약 20분). 줄과 순서는 `fold_*.csv`와 같고, 공통 특징 20칸 뒤에 아래 칸이 붙는다.
- 성향은 그 핸드보다 앞에 기록된 핸드만으로 센다(CSV 순서). 자기 줄의 정답은 절대 들어가지 않는다.
- 플레이어는 (사이트, 익명 ID)로 구분한다.
- 비율은 판 수가 적으면 전체 평균 쪽으로 당긴다: (셈 + 평균×10) / (판 수 + 10). 처음 보는 사람은 전체 평균이 된다.

| 칸 | 뜻 |
|---|---|
| `site` | 0 PS, 1 IPN, 2 PTY, 3 ABS, 4 FTP, 5 ONG |
| `stakes` | 판돈 (25, 50, 100, 200, 400, 600, 1000 NLH) |
| `p_hands` | 행동하는 사람(벳을 마주한 사람)을 지금까지 본 판 수, log(1+판 수) |
| `p_vpip`, `p_pfr` | 그 사람의 VPIP(프리플롭에 자발적으로 돈을 넣은 판 비율), PFR(프리플롭 레이즈 판 비율) |
| `p_f2b_pre`, `p_f2b_post` | 그 사람이 프리플롭 / 플롭 이후에 벳을 마주했을 때 폴드한 비율 |
| `p_agg` | 그 사람의 플롭 이후 행동 중 벳·레이즈 비율 |
| `b_hands`, `b_pfr`, `b_agg` | 이번 스트리트 마지막으로 벳·레이즈한 사람의 판 수(log), PFR, 공격 비율. 프리플롭에 블라인드만 마주하면 빈칸 |
| `new_player` | 플레이어의 10%(md5 기준)를 '처음 보는 사람' 평가용으로 표시한 칸. 학습할 때 이 줄은 뺀다 |

**모델 출력 (`DATASET/models/`)**
- `fold_lgbm.txt`, `fold_report.json`: `python scripts/train_fold.py <DATASET>/processed`가 만든다. 기준선 3개(평균 폴드율, 팟 오즈 구간별 폴드율, 로지스틱 회귀)와 LightGBM의 val 점수, 캘리브레이션 표, 중요 특징이 들어 있다.
- `fold_mlp.pt`, `fold_mlp_report.json`: `python scripts/train_fold_mlp.py <DATASET>/processed`가 만든다. PyTorch MLP 가중치와 입력 전처리 값(중앙값·평균·표준편차), val 점수가 들어 있다. 입력은 숫자 칸(금액은 log) 표준화 + 스택 빈칸 표시 + 스트리트·포지션 원-핫이다.
- `fold_lgbm_player.txt`, `fold_player_report.json`: `train_fold_player.py`가 만든다(300만 줄, val 점수).
- `range_freq_table.json`, `range_baseline_report.json`: `range_baseline.py`가 만든다. 빈도표 2종(basic: (스트리트, 행동), detail: (스트리트, 포지션, 행동, 판 전체 벳·레이즈 수 0~3+), 50줄 미만 칸은 basic)의 169 유형 확률과, 균등·빈도표의 RQ1 val 점수다.
- `range_mlp.pt`, `range_lgbm_500k.txt`, `range_*_report.json`: `train_range.py`가 만드는 범위 모델과 val 점수다. 출력은 169 유형 확률이다. `.pt`에는 가중치와 표준화 값(`mu`, `sd`)이 들어 있다. 입력 52칸은 아래 `range_{train,val}_in.npz`와 같다.
- `range_mlp_p.pt`, `range_mlp_p_report.json`: `train_range.py --player`가 만드는 성향 포함 범위 모델이다. 입력은 58칸(52칸 + 성향 6칸)이다.
- `range_mlp_p_ft.pt`: `calib_range.py`가 `range_mlp_p.pt`를 Pluribus range_calib 줄(8,512줄)로 미세 조정한 최종 범위 모델이다. 형식은 `range_mlp_p.pt`와 같다. `range_mlp_p_calib.json`은 출력 고치기 방식의 값(온도 `T`, 169 유형별 `b`)이고, `range_mlp_p_calib_report.json`은 교차 검증 점수다.
- `processed/tables/range2_{pluribus,train,val,test}.csv`: `build_range_player.py`가 만든다. 패가 보이는 줄마다 행동한 사람의 성향이다. 칸은 `hand_id`, `street`(0~3), `actor`(자리), `pot`(BB) + 성향 6칸(p_hands, p_vpip, p_pfr, p_f2b_pre, p_f2b_post, p_agg; 폴드 모델 fold2와 같은 정의)이다. 그 뒤에 이번 핸드 행동 14칸(HIST)이 붙는다: `h_{pre,flop,turn,river}_{check,call,aggr}`(행동한 사람이 지금 행동 전까지 그 스트리트에서 한 체크·콜·벳/레이즈 수), `h_pre_raise_lv`(프리플롭 마지막 레이즈가 몇 번째 레이즈인지, 없으면 0), `h_pre_call_lv`(프리플롭 마지막 콜 때 앞 레이즈 수, 없으면 −1). 모두 24칸. HandHQ 파일은 `range_{split}.csv`와 줄 순서가 같다. 평가 세트 npz 줄은 (hand_id, 자리, 스트리트, 팟)으로 짝짓는다.
- `processed/tables/range_{train,val}_in_p.npz`: `--player`용 입력 캐시다. 아래 52칸 뒤에 성향 6칸을 붙인 58칸이다.
- `processed/tables/pluribus_bot_holdout.csv`: `ft_range_bot.py`가 만든다. 칸은 `hand_id` 하나. bot_train 4,000핸드 중 봇 모델 평가용으로 떼어 둔 800핸드(20%, 시드 2026)다. 범위 모델은 이 핸드를 쓰지 않았으므로 **봇 모델은 이 핸드로 평가한다.**
- `fold_pluribus_calib.json`: `calib_fold_pluribus.py`가 만든다. 학습 폴드 모델을 Pluribus 프로 폴드에 맞추는 두 숫자 `a`, `c`(p' = 시그모이드(a × logit(p) + c))와 holdout 점수가 들어 있다. 파일이 있으면 엔진이 자동으로 쓴다.
- `bot_lgbm.txt`, `bot_lgbm_report.json`: `train_bot.py`가 만드는 봇 모델(LightGBM, 5종류: 폴드 / 체크·콜 / 벳·레이즈 작은·중간·큰)이다. 입력 30칸 = 공통 상황 20칸 + 자기 패 5칸 + 패 강도 5칸(`hand_strength`, `pre_strength`, `flush_draw`, `oesd`, `made_class`; 칸 이름 순서는 report의 `cols`). report에는 holdout 점수, 스트리트별 행동 비율, 엔진이 쓰는 묶음별 대표 크기 `size_median`(스트리트별 [작은, 중간, 큰], 팟 대비)이 들어 있다.
- `range_mlp_p_ftbot.pt`, `range_mlp_p_ftbot_report.json`: `ft_range_bot.py`가 `range_mlp_p.pt`를 bot_train(위 800핸드 제외) + range_calib으로 미세 조정한 범위 모델이다. 입력은 59칸(58칸 + 끝에 `is_pluribus`: 행동한 사람이 Pluribus AI면 1)이다. 형식은 `range_mlp_p.pt`와 같고 `train_range.load_mlp`로 읽힌다.
- `range_mlp_p_fteq.pt`, `range_mlp_p_fteq_report.json`: `ft_range_eq.py`가 `_ftbot`과 같은 데이터에 승률 오차 손실(λ = 10)을 더해 미세 조정한 범위 모델이다(5B.10). 입력·형식은 `range_mlp_p_ftbot.pt`와 같다(59칸, `train_range.load_mlp`로 읽힘).
- `range_mlp_p_fteq_s1.pt`, `range_mlp_p_fteq_s2.pt`: 같은 방식에서 시드만 바꾼 모델이다(`--seed`).
- `range_mlp_ph_fteq.pt`: `range_mlp_ph.pt`에서 시작한 같은 방식의 모델이다. 입력은 73칸(72 + is_pluribus)이다.
- `{모델}_cvP.npy`: `ft_range_eq.py`가 저장한 Pluribus calib 교차 검증 예측이다. 크기는 (pluribus_calib 줄 수, 169), float32, 줄 순서는 `pluribus_calib.npz`와 같다. `ens_range.py`가 평균 낼 때 쓴다.
- `range_ens_report.json`: `ens_range.py`의 묶음별 감소율·log-loss·ECE이다. 위 4개 모델(`_p_fteq`, `_s1`, `_s2`, `_ph_fteq`)의 확률 평균은 **추가 실험(bot_train 사용) 결과**다.
- `*_fteq_cal*.pt` (`range_mlp_p_fteq_cal`, `_cal_s1`, `_cal_s2`, `range_mlp_ph_fteq_cal`): `ft_range_eq.py --calib-only`로 bot_train 없이 range_calib만 써서 학습한 모델이다(기획서 방식, 5B.12). 입력·형식은 `_cal`이 없는 모델과 같다(59칸 / 73칸, 끝 칸 is_pluribus). `range_ens_cal_report.json`은 이 4개의 묶음별 점수다. **본 결과 모델은 이 4개 모델의 확률 평균이다.**
- 2~6인 모델 (`processed26`으로 학습, 이름에 `26`): `range26_mlp_p`, `range26_mlp_ph`, `range26_mlp_p_fteq_cal{,_s1,_s2}`, `range26_mlp_ph_fteq_cal`(입력은 위 6인 모델의 52칸 뒤에 `n_seats` 1칸을 넣어 53칸 → 60칸 / 74칸), `fold_lgbm_player26_final.txt`(폴드: 공통 20칸 + `n_seats` + 성향 11칸 = 32칸), `fold_pluribus_calib26.json`(그 Pluribus 보정), `seats26_eval_report.json`(`eval_seats.py`: 인원 2~6별 6인 모델 대비 test 점수). 엔진은 설정 `analysis.model_set: 2to6`일 때 이 묶음을 쓴다(기본 `6max`).
- `bayes_L_calib.npz`, `bayes_range_report.json`, `bayes_range_run.log`: `bayes_range.py`(5B.29)가 만든다. npz의 `logL`·`logLn`은 (pluribus_calib 줄, 1326) float32로, 그 줄까지 행동한 사람이 플롭 이후 한 행동마다 봇 확률 log L(c)의 합(`logLn`은 같은 유형 평균으로 나눈 값)이다. 보드와 겹치는 조합은 0. report는 (방식, β)별 감소율과 중첩 교차 검증 결과다.
- `range_board{tag}_cvP1326.npy`, `range_board{tag}_report.json`, `range_board{tag}_run.log`: `range_board.py`(5B.30)가 만든다. tag는 없거나 `_eq30`. npy는 (pluribus_calib 줄, 1326) float32 조합 확률(교차 검증 예측, 프리플롭 줄은 본 결과 그대로). report는 감소율, 조각별 λ, 전체로 배운 θ(12×12)다.
- `range_hs600_mlp_p.pt`, `range_hs600_mlp_p_report.json`, `range_hs600_run.log`: `ft_range_stakes.py`(5B.31)가 만든다. `range_mlp_p`를 판돈 600·1000 HandHQ 줄로 더 학습한 모델(입력·출력 형식 같음). 이것을 `ft_range_eq.py --calib-only`로 보정한 `range_hs600_mlp_p_fteq_cal{.pt,_cvP.npy,_report.json}`, 로그 `range_hs600_fteq_run.log`도 있다.
- `range_ceiling_P.npy`, `range_ceiling_report.json`, `range_ceiling_run.log`: `range_ceiling.py`(5B.33 상한 실험)가 만든다. `range_ceiling_P.npy`는 (`bot_selfplay_eval.npz` 줄 수, 1326) float32, 줄마다 베이즈 정답 조합 확률. 평가 세트 `processed/range_eval/bot_selfplay_eval.npz`는 `pluribus_calib.npz`와 칸이 같고, 학습 봇 6명이 엔진에서 친 1,500핸드(hand_id `bot_7001_i`)로 만든다.
- `range_seq_ph.pt`, `range_seq_ph_report.json`, `range_seq_ph_run.log`, `range_seq_ph_calibP.npy`: `train_range_seq.py`(5B.37 순서 모델)가 만든다. `.pt`는 `state`·`mu`·`sd`·`hidden`·`L`(8)·`H`(64). 입력은 `_ph` 72칸 + 같은 (핸드, 좌석)의 앞선 줄 번호(범위 표 순서에서 계산). `_calibP.npy`는 (pluribus_calib 줄 수, 169) 보정 전 확률. 캐시 `processed/tables/range_val_in_ph_full.npz`는 `range_val_in_ph.npz`와 같은 칸이지만 표본 없이 val 전체(폴드 뺀 줄, 원래 순서).
- `range_seq_ph_fteq_cal_cvP.npy`, `range_seq_ph_fteq_cal_report.json`, `range_seq_ph_fteq_cal_run.log`: `ft_range_seq.py`(5B.38)가 만든다. `_cvP.npy`는 (pluribus_calib 줄 수, 169) 5조각 교차 검증 보정 확률(다른 `*_cvP.npy`와 같은 모양).
- `range_player_tilt_report.json`: `range_player_tilt.py`(5B.45)가 만든다. 사람별 기울이기의 a마다 빈도표 대비 감소율(전체·프로·봇·스트리트)과 사람별 줄 수.
- `rq1_eval_report.json`, `rq1_eval_run.log`: `eval_rq1.py`의 RQ1 최종 평가(1회) 결과다. 방식마다 `all`(스트리트별 n·mse·rmse·logloss·ece), `reduction`(빈도표 detail 대비 감소율 %), `reduction_ci95`(핸드 단위 부트스트랩 95% 구간), `showdown`·`no_showdown`이 있다. 맨 위에 `n_pairs`, `n_hands`가 있다.
- `rule_baseline_report.json`, `rule_baseline_run.log`: `rule_baseline.py`가 엔진 규칙 모델과 학습 모델을 비교한 결과다. `range_pluribus_calib`·`range_handhq_val`은 방식마다 `reduction`, `reduction_ci95`, `logloss`, `ece`, `minus_rule_ci95`(학습 − 규칙 감소율 차이의 95% 구간)를 담는다. `fold_handhq_val`은 `log_loss`, `auc`, `mean_pred`, `minus_rule_ci95`를 담는다.
- `rule_range_{pluribus_calib,handhq_val}_P.npy`: 평가 npz 줄 순서대로 규칙 범위(줄 수 × 1,326, float32, 합 1)다. `rule_fold_val.npz`는 `idx`(fold_val/fold2_val 줄 번호, 머리줄 빼고 0부터), `p_rule`(규칙 폴드 확률), `y`(정답), `hand`(핸드 묶음 번호)를 담는다.
- `range_mlp_pc.pt`, `range_mlp_pc_ft.pt` (`_fz`: 몸통 고정 판), `range_mlp_pc_report.json`: `range_combo.py`의 조합 단위 범위 모델(5B.9, 효과 없어 쓰지 않음). `range_mlp_p.pt`의 칸에 `"u": True`가 붙고, state에 `body.*`(기존 MLP)와 `u.*`(숨은 층 → 12칸)가 있다. `train_range.load_mlp`로는 읽히지 않고 `range_combo.build()`·`predict()`로 읽는다. 출력은 (줄 수, 1326) 조합 확률이다.
  - φ(조합, 보드)는 uint8 3칸으로 저장한다: 족보 0~8 (254 = 보드 없음, 255 = 보드와 겹침), 드로우 0/1, 강도 백분위 0~255. 쓸 때 12칸(족보 원-핫 9 + 드로우 + p + p²)으로 편다.
- `build_range_eval.score(P, ev)`: P가 (줄 수, 169)면 유형 확률, (줄 수, 1326)이면 조합 확률로 채점한다.
- `processed/tables/range_{train,val}_in_ph.npz`: `--player --hist`용 입력 캐시다. 58칸 뒤에 HIST 14칸을 붙인 72칸이다.
- `range_mlp_ph.pt`(72칸 입력)와 `range_mlp_ph_ft.pt`, `range_mlp_ph_calib.json`, `range_mlp_ph_calib_report.json`: 위 `_p` 파일들과 같은 형식이다. 비교용이며 최종 모델은 `range_mlp_p_ft.pt`다.
- `processed/tables/range_{train,val}_in.npz`: `train_range.py`가 처음 실행될 때 만드는 입력 캐시다(`X` (줄, 52), `y` 169 유형). train은 폴드 줄을 뺀 전체(4,673,751줄)이고, val은 30만 줄 표본(시드 2026)이다. 52칸 = 공통 20칸(pot·to_call·stack·spr은 log1p, 스택 빈칸은 0) + 스택 빈칸 표시 1 + 행동 원-핫 4(check·call·bet·raise) + size_pot(0~5로 자름) 1 + 보드 랭크별 장수 13(2~A) + 보드에서 가장 많은 무늬의 랭크 유무 13. 보드는 `hands.csv`의 `board` 앞부분(`n_board`장)이다.
- **`fold_lgbm_player_final.txt`**: 최종 폴드 모델이다. `train_fold_player.py --n 0 --test`가 만든다. 입력은 공통 20칸 + `fold2` 성향 11칸(`new_player` 제외)이고, 범주형은 street·pos·site다. test 점수는 `fold_player_report_final.json`에 있다.

## 범위 모델 평가 세트 (`processed/range_eval/`)

`python scripts/build_range_eval.py <DATASET>/processed`가 만든다(Pluribus 약 25분, HandHQ 약 13분). RQ1 승률 오차·log-loss를 모델마다 다시 계산하지 않도록, 오래 걸리는 승률 계산을 미리 해서 저장한다. 채점은 같은 파일의 `score()`, `summarize()`로 한다.

| 파일 | 어떤 핸드 |
|---|---|
| `pluribus_calib.npz` | Pluribus `range_calib` 전체 (모든 패 공개) |
| `pluribus_eval.npz` | Pluribus `rq1_eval` 전체. **최종 평가 때 한 번만 채점한다** |
| `handhq_val.npz` | HandHQ val 쇼다운 핸드 5,000개 (시드 2026 무작위) |

- 줄 = 상대가 폴드가 아닌 행동을 한 결정 지점(행동한 사람의 패를 앎). 평가 단위 = (줄, 나): 그 순간 폴드하지 않았고 패를 아는 다른 플레이어 한 명.

| 키 | 모양 | 뜻 |
|---|---|---|
| `X` | (줄, 20) | 공통 특징 20칸 (`FEATURES` 순서) |
| `action`, `size_pot` | (줄,) | 행동 번호(0~4), 베팅 크기 |
| `seat`, `hand_id` | (줄,) | 행동한 사람 좌석(1=SB), 핸드 ID (성향 특징을 붙일 때 씀) |
| `combo` | (줄,) | 행동한 사람의 실제 패 = `engine.cards.ALL_COMBOS` 번호(0~1325) |
| `prow`, `pvec` | (쌍,) | 쌍마다 줄 번호, 승률 벡터 번호 |
| `eq` | (벡터, 1326) | (내 패, 보드)에서 상대 조합별 내 헤즈업 승률. 내 패·보드와 겹치는 조합은 nan. 프리플롭은 보드 2,000개 무작위, 플롭 이후는 전수 |
| `cls` | (벡터, 1326) | 조합별 분류: 프리플롭 169 유형, 플롭 이후 족보(0~8)×2+드로우 |

**주의**
- 범위 표의 한 줄은 "이 상황에서 이 행동을 한 사람 → 실제 패"다. 같은 사람이 한 판에서 여러 번 행동하면 여러 줄이 된다.
- 보드와 합친 족보(메이드 핸드·드로우) 특징은 아직 없다. 봇에 필요하면 `engine/strength.classify`로 추가한다.

---

## LLM 실험용 고정 평가셋 · 캐시 (`results/`)

`DATASET/`이 없는 팀원 PC에서도 LLM 실험(RQ1~RQ4)을 바로 실행할 수 있도록 저장소 `results/`에 경량 JSONL로 저장한다(`build_llm_eval_set.py`, `eval_rq1_llm.py --extract`).

| 파일 | 규모 | 생성 스크립트 | 주요 필드 |
|---|---|---|---|
| `eval_set_rq1_1000.jsonl` | 1,000줄 (스트리트당 250) | `eval_rq1_llm.py --extract` | `row_idx`(원본 `pluribus_eval.npz` 행 번호), `hand_id`, `street`, `position`, `board`, `stack_bb`, `pot_bb`, `to_call_bb`, `history`, `action`, `amount_bb`, `size_pot` (홀카드 제외) |
| `eval_set_rq3.jsonl` | 1,000건 (스트리트당 250, `cf_changed=291`) | `build_llm_eval_set.py` | `id`, `street`, `hero_cards`, `board`, `public_ctx`, `legal_labels`, `analysis`(13×13 `grid` 제외 경량화), `counterfactual`(`d_equity`, `fold_scale`, `engine_changed`, `analysis`) |
| `eval_set_rq4_pairs.jsonl` | 1,200쌍 (pre 420 / flop 420 / turn 264 / river 96) | `build_llm_eval_set.py` | `id`, `street`, `hero_cards`, `board`, `public_ctx`, `legal_labels`, `orig`, `adj`(단일 교란 후 결론 변경 출력), `perturbation`, `hand_snap`(이견 EV 롤아웃 복원용 `Hand`·`SeatStats`) |
| `llm_cache/<model>.jsonl` | 누적 (`.gitignore` 제외) | `engine/llm_client.py` | `key`(sha256: `base_url`+요청 `body` 전체), `model`, `response_model`, `system_fingerprint`, `provider`, `text`, `latency_s`, `prompt_tokens`, `completion_tokens`, `reasoning_tokens`, `cost_usd`, `thinking`(있을 때만) |
