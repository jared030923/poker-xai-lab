# 개발 진행 기록 (DEVLOG)

팀원이 만든 데모(최초 버전) 이후 바뀐 점과 추가된 점을 **최신 항목이 위로 오게** 적는다.
작업할 때마다 아래 형식으로 한 항목을 추가한다.

```
## YYYY-MM-DD · 작성자 · 한 줄 요약
- 추가: 새로 만든 파일과 그 역할
- 변경: 기존 파일에서 바꾼 부분과 이유
- 확인: 어떻게 검증했는지 (실행 결과, 수치)
- 남은 일 / 주의: 다음 사람이 알아야 할 것
```

## 2026-12-15 · 장승우 · README에 LLM API 기본 비활성화 안내 추가
- 추가: 없음
- 변경:
  - `README.md`: API 과금 및 키 보안 문제로 상용 API 키 미포함·기본 `generator: template` 동작 안내(본인 API 키 또는 무료 로컬 Ollama `qwen3.5:9b` 연결 방법) 추가.
- 확인: `README.md` 내용 확인 후 `main` 반영.
- 남은 일 / 주의: 없음.

## 2026-12-07 · 장승우 · RQ1~RQ4 LLM 본 실험(GPT-6 Luna · Qwen 3.5 9B), 수동 채점 100건, 검증기 v2 개선 및 최종 보고서·차트 반영
- 추가:
  - `scripts/rescore_verify_v2.py`: API 재호출 없이 저장된 RQ3·RQ4 LLM 출력을 검증기 v2로 재채점하고 수동 채점 100건 대비 v1↔v2 비교를 산출(`results/rq3_*_v2_summary.json`, `results/rq4_*_v2_summary.json`, `results/rq3_human_v1_vs_v2.json`).
  - `results/charts/fig6_llm_vs_engine_rq1_rq2.png`, `results/charts/fig7_rq3_rq4_and_human_v2.png`: LLM 단독 비교, RQ3 충실도(v2), 100건 수동 채점 v1→v2 개선 차트 추가.
  - GPT-6 Luna 및 Qwen 3.5 9B 대상 RQ1~RQ4 본 실험 결과(`results/rq1~rq4_*`) 및 블라인드 100건(GPT 50건 + Qwen 50건) 수동 채점 완료 파일(`results/rq3_human_eval_{gpt6_luna,qwen35_9b}{,_filled,_key}.csv`).
- 변경:
  - `engine/explain.py`, `engine/verify.py`: 수동 채점 100건으로 규명된 오탐 원인 4가지(유니코드 마이너스 `−`, 인라인 `결론:` 파싱, 0이 아닌 두 행동 EV 차·동일 상대 족보 합·여집합 % 파생 수치, 절 경계 팟오즈 정규식) 수정(검증기 v2).
  - `scripts/eval_rq3.py`: 블라인드 수동 채점표(`--blind`, `facts_summary`, `*_key.csv` 분리) 및 다중 파일 `--score-human` 집계 지원.
  - `scripts/make_report_charts.py`, `scripts/build_final_report_docx.py`: 차트 7종 및 RQ1~RQ4 LLM·수동 검증 v1→v2 수치 전체 반영, 테스트 개수 `33종` 현행화, 피드백(A1–D + RQ3 McNemar·Bonferroni 해석·수동 100건 층화 추출 표기·temperature/실행 간 변동 한계·그림 7(a) 세로축 85% 시작·근사 합산값 2.87초) 및 3.1절 요약표·5.2/6.2절 맥락 보강 반영.
  - `README.md`, `docs/overview.md`, `docs/report_notes.md`: 과거 설계 문구(`qwen2.5:7b`, `롤아웃으로 교체 예정`, `남은 것: LLM 단독 기준선`, 경량 인프라 불일치) 현행화 및 규칙 봇 절대 All-in EV(`+78.1 ±14.8 bb/100`) 보강.
  - `tests/test_scenarios.py`: v2 회귀 테스트(`test_verify_v2_fixes_and_no_sign_masking`) 추가(총 33개).
- 확인:
  - `python tests/test_scenarios.py` (33/33 통과), `python scripts/rescore_verify_v2.py`, `python scripts/make_report_charts.py`, `python scripts/build_final_report_docx.py`, `python -m compileall -q app engine scripts tests` 및 보고서·문서·JSON 정합성 전수 감사 모두 통과.
  - 주요 수치: RQ1-LLM GPT −16.9% / Qwen −32.1%(동일 표본 MLP +9.4%), RQ2-LLM All-in EV GPT −16.91 / Qwen −321.27 bb/100(엔진 +78.0, vs GPT +94.9 ±67.0 유의 우위), 수동 채점 100건 사람 충실률 86%(GPT 94%·Qwen 78%) 및 v1→v2 일치율 56.0%→87.0%(표본 내, FP 39→2건, v2 재현율 21.4%), RQ4 가설 전반부 미지지·후반부 GPT만 유의(`p=0.000061`, Qwen `p=0.146`)·이견 EV 정답률 GPT 38.1%(−1.47BB) / Qwen 31.5%(−1.98BB).
- 남은 일 / 주의:
  - 최종 보고서 및 문서/차트 반영·검증 모두 완료(지도교수 칸은 해당 없음으로 공란 유지). (v1 요약 JSON과 v2 요약 JSON 모두 보존되어 있음.)

## 2026-12-03 · 장승우 · LLM 평가 클라이언트·프로필·검증기 오차 분리·RQ3 McNemar·보안 보완 (PR #2)
- 추가:
  - `config/llm_profiles.yaml`: `gpt6_luna`(`max_completion_tokens`, `temperature: null`, `reasoning_effort: none`), `qwen35_ollama`(`qwen3.5:9b`, `reasoning_effort: none`, `max_retries: 1`), `qwen35_openrouter` 프로필 추가.
- 변경:
  - `engine/llm_client.py`: `extra_body`·`max_tokens_param`·`temperature=None`·프로필 `max_retries` 지원, `base_url + body` 전체 기준 `request_cache_key`, `<think>` 제거(`strip_think_blocks`) 및 빈 `content` 비캐시 오류 처리, `response_model`/`system_fingerprint`/`provider`/`reasoning_tokens`/`cost_usd` 기록, HTTP 4xx·연속 실패 시 `FailFastError` 조기 중단.
  - `engine/verify.py`, `engine/config.py`, `config/default.yaml`, `app/static/app.js`: `number_tolerance_pp=0.5`(%p)와 `number_tolerance_bb=0.1`(BB) 분리 및 채점 전 `<think>` 제거 이중 방어.
  - `engine/explain.py`: 데모 `call_llm()`을 `LLMClient`로 단일화하고 `generate()`가 `FailFastError`를 전파하며 `tol_bb`를 전달하도록 수정.
  - `scripts/eval_rq3.py`, `eval_rq4.py`, `eval_rq1_llm.py`, `eval_rq2_llm.py`: `FailFastError` 전파, RQ3 조건 쌍 간 짝지은 McNemar + Bonferroni 검정(`paired_tests`) 및 사람 채점 CSV 가이드 열(`grading_guide`) 추가.
  - `app/main.py`, `docker-compose.yml`, `.env.example`: `PUT /api/config`에서 `analysis.model_dir` 고정, Prometheus/Grafana 포트 `127.0.0.1` 제한, 기본 비밀번호 변경 경고 추가.
  - `tests/test_scenarios.py` & `README.md`: 신규 회귀 테스트 6건 추가(총 32개) 및 `--profile` 실행 안내 갱신.
- 확인:
  - `python tests/test_scenarios.py` (32/32), `python -c "import app.main"`, `python -m compileall -q app engine scripts` 통과 후 `fix/llm-eval-prep` PR 생성.
  - 로컬 Ollama `qwen3.5:9b` 1건 실호출 확인 (`reasoning_effort: none` 적용으로 `reasoning_tokens=0`, 6개 조건+반사실 전부 통과, CPU 평균 35.4초/호출).
  - OpenAI `gpt-6-luna` 5건 실호출 확인 (`--profile gpt6_luna`, 총 18.4초, 평균 2.93초, `reasoning_tokens=0`, 6개 조건+반사실 35/35 전부 통과).
- 남은 일 / 주의:
  - PR #2 머지 후 본 실험(RQ3·RQ4·RQ1-LLM·RQ2-LLM) 및 RQ3 100건 수동 채점 실행.

## 2026-12-03 · 장승우 · PR #1 인프라 머지 후 로컬 호환·보안·CI 보완 및 평가 파이프라인 통합 반영
- 추가:
  - `.dockerignore`: `.env`, `.venv/`, `.git/`, `logs/`, `results/` 등을 이미지 복사에서 제외(비밀키 노출·용량 비대화 방지).
- 변경:
  - `requirements.txt` & `Dockerfile` & `app/main.py` & `app/db.py`: `psycopg[binary]`·`prometheus-fastapi-instrumentator`를 `requirements.txt`로 일원화하고 로컬 기존 `.venv` 미설치 환경에서도 서버가 기동되도록 `ImportError` 방어 및 `connect_timeout=3` 적용.
  - `docker-compose.yml` & `.env.example` & `engine/explain.py`: `LLM_BASE_URL=""` 빈 문자열일 때 OpenAI 기본 URL(`https://api.openai.com/v1`)로 폴백하도록 수정, DB 5432 포트를 `127.0.0.1`로 제한.
  - `nginx/nginx.conf`: `/api/` `proxy_read_timeout`을 `30s`로 상향(LLM 재시도 포함 504 방지) 및 `/metrics`·`/docs`·`/openapi.json` 중복 블록 정리.
  - `engine/session.py`: `log.enabled=False`일 때 DB `save_event`도 같이 건너뛰도록 수정.
  - `.github/workflows/ci.yml` & `monitoring/grafana/provisioning/dashboards/poker-xai-overview.json`: CI에서 컨테이너 내 `tests/test_scenarios.py`·`import app.main` 실행 검증 추가, Grafana 지연 패널 범례(`{{method}} {{handler}}`) 개선.
  - `tests/test_scenarios.py`: `test_call_llm_empty_base_url_uses_default`, `test_session_log_disabled_skips_db` 회귀 테스트 2건 추가(총 26개).
- 확인:
  - `python tests/test_scenarios.py`, `python -c "import app.main"`, `python -m compileall -q app engine scripts` 통과 확인 후 `main` 통합 푸시.
- 남은 일 / 주의:
  - 실제 Docker Compose 전체 스택(`api`/`db`/`nginx`/`prometheus`/`grafana`) 기동은 Docker 설치 환경에서 최종 확인 필요.

## 2026-12-01 · 장승우 · 최종 결과보고서용 PNG 차트 5종 및 공식 양식 기반 보고서 초안 생성
- 추가:
  - `scripts/make_report_charts.py`, `results/charts/fig1~fig5.png`: RQ1 범위 추정·폴드 모델 성향 효과·RQ2 bb/100 및 1,000건 EV 손실·봇 F1 및 한 턴 지연시간·PokerBench vs RQ2 대비 차트 5종(300dpi, 맑은 고딕).
  - `scripts/build_final_report_docx.py`: 공식 최종결과보고서 양식(`AI P-실무프로젝트 최종결과보고서 양식(확정본).docx`) 기반 초안(`../AI P-실무프로젝트 최종결과보고서 - SW 1분반 2조 (초안).docx`) 자동 빌드 스크립트.
- 확인:
  - 5종 PNG 생성 및 `fig1`·`fig3` 육안 확인, `.docx` 내 5개 이미지 임베딩·수행 기간(`2026.9.1 ~ 2026.12.21`) 유지·작성 가이드 삭제 확인.
- 남은 일 / 주의:
  - 초안 내 `[기재]`/`[추후 기재]` 항목(지도교수 성함·GitHub 공개 URL·최종 역할분담 확인·RQ1/RQ2 LLM 단독 기준선·RQ3/RQ4 실제 LLM 실험 수치)은 실제 실험 완료 후 채워야 함.

## 2026-12-01 · 장승우 · 로컬 정량 지표 4종 측정 완료 (봇 F1·응답 시간·결정별 EV 손실·PokerBench)
- 추가:
  - `scripts/eval_bot_metrics.py`, `results/bot_metrics_report.json`: 기존 `bot_lgbm.txt` 재평가로 스트리트별 정확도·macro-F1 산출.
  - `scripts/bench_latency.py`, `results/latency_bench.json`: `eval_set_rq4_pairs.jsonl` 396결정 단일 스레드 한 턴 지연시간 실측.
  - `scripts/eval_rq2_ev_loss.py`, `results/rq2_ev_loss_1000.json`: 1,000개 결정 지점 오라클 롤아웃(80회) EV 손실 비교.
  - `scripts/eval_pokerbench.py`, `results/pokerbench_report.json`, `results/pokerbench_rollout50_report.json`: PokerBench 11,000문항 재구성기 및 행동 일치율 평가.
- 변경:
  - `tests/test_scenarios.py`: `test_pokerbench_reconstruct_preflop_and_postflop`, `test_bot_metrics_helper` 추가(총 24개).
  - `docs/report_notes.md`: 5B.52~5B.55 및 부록 재현 명령 추가.
- 확인:
  - `python tests/test_scenarios.py`: 24개 테스트 전부 통과.
  - 봇(6,090줄): `bot_lgbm` 정확도 82.97%·macro-F1 0.6360(3클래스 86.04%·0.8180) vs 스트리트 최빈 67.72%·0.2919.
  - 지연시간(396결정): 평균 338.4ms, p95 828.0ms, 최대 1,060.9ms (5초 이하 100%, LLM 여유 4.17초).
  - EV 손실(1,000결정): 엔진 1.545±0.160 BB vs 팟오즈 2.225±0.241 BB (차이 +0.680±0.222 BB, 행동 종류 일치율 60.7% vs 44.2%).
  - PokerBench: 재구성 11,000/11,000(100.0%). 4클래스 정확도 `rollout_n=0` 46.22%(11k), `rollout_n=50` 46.55%(2,967건, F1 0.4498) vs 팟오즈 57.84%·최빈 29.19%·GPT-4 65.54%(GTO 솔버 정답과 인간 착취 전략 차이 해석 기록).
- 남은 일 / 주의:
  - LLM 연결 후 실제 API/로컬 모델 지연시간과 RQ1~RQ4 LLM 실험 결과 추가 필요.
  - `eval_rq2_ev_loss.py`는 경계선 표본(`eval_set_rq4_pairs.jsonl`) 기준이라 일반 핸드 평균보다 절대 EV 손실이 클 수 있음.

## 2026-12-01 · 장승우 · RQ1~RQ4 LLM 실험 파이프라인 및 고정 평가셋 구축 (API 연결 전 선행 작업)
- 추가:
  - `engine/llm_client.py`: OpenAI 호환 `/chat/completions` 공통 클라이언트(`httpx`), sha256 기반 JSONL 디스크 캐시(`results/llm_cache/`), RPM 제한기, 429/5xx 백오프 재시도, 배치 실행기(`run_batch`), 분할 캐시 병합(`merge_caches`).
  - `scripts/build_llm_eval_set.py`: 고정 평가셋 생성기 (`results/eval_set_rq3.jsonl` 1,000건·스트리트당 250건·5.30MB, `results/eval_set_rq4_pairs.jsonl` 1,200후보 쌍·Hand 스냅샷 포함·10.64MB).
  - `scripts/eval_rq3.py`: RQ3(프롬프트 4종 `free/basic/separate/verify_regen` × 정보량 `0/2/3` × 바꿔보기 일관성) 배치 평가 및 100개 수동 채점표 내보내기(`--export-human`)/일치율·κ 채점(`--score-human`).
  - `scripts/eval_rq4.py`: RQ4(단독 판단 분류 → 유효 쌍 McNemar 정확 검정 + orig/adj 분리 + Bonferroni 보정 + 이견 지점 롤아웃 EV 정답률) 배치 평가.
  - `scripts/eval_rq1_llm.py`: RQ1 LLM 단독 기준선 3단계(`--extract` → `results/eval_set_rq1_1000.jsonl` 1,000줄 추출, `--infer`, `--score`).
  - `scripts/eval_rq2_llm.py`: RQ2 LLM 단독 기준선(`simulate.py` 동일 시드 짝지은 대전).
- 변경:
  - `engine/config.py`, `app/static/app.js`, `app/static/index.html`: `ExplainCfg.info_level=0`(상황+결론만) 및 `prompt_style="free"`(자유 설명형) 추가.
  - `engine/explain.py`: `info_level=0` 처리, `build_opinion_prompt` 공개 맥락(`public_ctx`, `legal_labels`) 지원, `generate` 검증 실패 지적 피드백 재생성(`_feedback_prompt`) 및 `llm_fn` 주입 지원.
  - `engine/verify.py`: BB 단위 부호(±) 포함 검증, 분리된 `의견:` 섹션 제외 검증, `has_fabrication`/`fabricated_count` 지표 추가.
  - `requirements.txt` (`httpx>=0.27`, `scipy>=1.13`), `.gitignore` (`results/llm_cache/`, `.env.local`).
  - `tests/test_scenarios.py`: 단위 테스트 6개 추가(총 22개).
- 확인:
  - `python tests/test_scenarios.py`: 기존 16개 + 신규 6개 = 22개 전부 통과.
  - `eval_rq1_llm.py --extract`: `results/eval_set_rq1_1000.jsonl` 1,000줄(스트리트당 250줄, `pluribus_eval.npz` 1:1 정렬 assert 통과).
  - `build_llm_eval_set.py --workers 4`: 540.1s 만에 `eval_set_rq3.jsonl`(1,000건, `cf_changed=291`), `eval_set_rq4_pairs.jsonl`(1,200쌍: preflop 420, flop 420, turn 264, river 96) 생성.
  - `httpx.MockTransport` 모의 LLM 종단 검증: `eval_rq3`(5건+`--export-human`), `eval_rq4`(10쌍, 유효 8쌍+롤아웃 10회), `eval_rq1_llm --infer`(8줄), `eval_rq2_llm`(5핸드) 모두 정상 종료.
- 남은 일 / 주의:
  - 실제 LLM(상용 소형 API 1종 + 오픈소스 7~8B 1종) 확정 후 30개 파일럿 → 1,000건/1,200후보 쌍 본 실험 및 100개 수동 채점 실행 필요.
  - 로컬 샌드박스 내 TCP 소켓 테스트는 제한되므로 실제 API 호출 테스트는 일반 터미널 또는 팀원 GPU/API 환경에서 실행해야 함.
- 추가(후속): `docs/data_format.md`에 `results/eval_set_{rq1_1000,rq3,rq4_pairs}.jsonl` 및 `llm_cache` 스키마를 기록하고, `README.md`에 `info_level=0`, `prompt_style=free`, 팀원 PC용 LLM 배치 실험 명령을 반영함.

## 2026-11-12 · 장승우 · 2~6인 판으로 범위·폴드 모델 재학습 (`analysis.model_set: 2to6`, 기본값도 2to6으로)
- 추가: 2~6인 데이터 `../DATASET/processed26`(13,703,301판, 결정 106,042,305개). 새 모델(`../DATASET/models`, 6인 파일은 그대로): `range26_mlp_p`, `range26_mlp_ph`, `range26_mlp_p_fteq_cal{,_s1,_s2}`, `range26_mlp_ph_fteq_cal`, `fold_lgbm_player26_final.txt`, `fold_pluribus_calib26.json`, 보고서 `fold_player_report26_final.json`, `seats26_eval_report.json`. `scripts/eval_seats.py`(인원별 6인 모델 vs 2~6인 모델). `engine/config.py` `analysis.model_set`(6max | 2to6, 코드 기본 6max, `default.yaml`은 2to6). `docs/report_notes.md` 5B.51
- 변경:
  - `scripts/build_dataset.py`: 2~6인 판을 남기고(7석 이상 테이블, 2석 전용 테이블 제외), 포지션 이름을 인원에 맞게 붙이고, `n_seats` 칸을 넣고, 파일 목록을 조각으로 나눠 돌릴 수 있게 했다.
  - `scripts/features.py`: 6인을 가정하던 곳에 인원을 받게 했다(`positions`·`order`).
  - `build_tables.py`, `build_fold_player.py`, `build_range_player.py`, `train_range.py`, `calib_range.py`, `train_fold_player.py`, `calib_fold_pluribus.py`: `n_seats` 칸이 있으면 특징에 넣고, 모델 이름에 26을 붙인다.
  - `train_range.py`: 6인 데이터에서 복사한 handhq_val npz에 processed26에 없는 판(7석 이상 테이블)이 있어 그 줄은 빼고 채점한다(`subset_rows`).
  - `train_fold_player.py`: 메모리를 아끼려고 조각으로 읽으며 거르게 했다. 모델 저장은 `save_model` 대신 문자열로 쓴다(한글 경로에서 저장 실패로 6.5시간 학습을 잃은 적 있음).
  - `engine/learned_models.py`: `MODEL_SETS`. 2to6이면 그 인원의 포지션 이름과 `n_seats`를 넣는다. 헤즈업 `BTN/SB` → `BTN`.
  - `docs/data_format.md`: 2~6인 데이터 설명을 추가했다.
- 확인: 인원별 test(6인 모델 → 2~6인 모델). 범위 169 유형 log-loss: 3인 4.786 → 4.555, 4인 4.590 → 4.436, 5인 4.460 → 4.373, 6인 4.356 → 4.304. 폴드 log-loss: 3인 0.660 → 0.610, 4인 0.604 → 0.576, 5인 0.564 → 0.550, 6인 0.5305 → 0.5296(AUC 0.7383 → 0.7391). 6인도 나빠지지 않음. Pluribus 보정 세트 p λ30 MSE 감소 8.2%(6인 8.1%). 엔진에서 `model_set: 2to6`이면 2~6인 모두 학습 모델이 불림(입력 60/74/32칸), `6max`는 예전과 같음. 테스트 16개 통과
- 남은 일 / 주의:
  - (덧붙임) 사용자 확인 후 기본값을 `2to6`으로 바꿈: `config/default.yaml` `analysis.model_set: 2to6`. 엔진용 26 파일 6개(약 74MB)를 저장소 `models/`에도 넣음(동봉 모델 14개, 약 140MB). README·`learned_models.py` 주석의 모델 개수 수정. 확인: 기본 설정으로 2~6인 모두 학습 모델 호출(입력 60/74/32칸), 저장소 `models/`만으로도 2~6인 진행 됨, 테스트 16개 통과. 데모 서버는 다시 켜야 반영됨. 6인 모델로 돌리려면 `model_set: 6max`.
  - 폴드는 메모리 때문에 train 3,000만 줄 표본으로 학습했다.
  - `LearnedBot`(시뮬레이션 봇)은 아직 6인 기준이다.
  - range_eval npz(Pluribus·handhq_val)는 6인 판뿐이다.
  - RQ1·RQ2 본 수치는 6인 모델 기준이다.
  - `train_bot.py`, `train_fold.py`, `train_range.py`의 LightGBM `save_model`도 한글 경로에서 실패할 수 있다.

## 2026-11-12 · 장승우 · 데모 봇 기본값을 학습 봇으로
- 변경: `config/default.yaml` `bots.policy` rule → learned. 이유: 데모에서 더 사람 같은 상대(프로 흉내 봇)를 기본으로. `engine/config.py`의 코드 기본값(rule)은 그대로
- 확인: 설정 불러오면 learned, 데모 서버 재시작
- 남은 일 / 주의: `scripts/simulate.py`도 default.yaml을 읽으므로 `--set bots.policy=...`를 안 주면 이제 학습 봇으로 돌아감. RQ2 실험은 테이블마다 policy를 직접 지정해서 영향 없음

## 2026-11-12 · 장승우 · 깊은 프리플롭 올인 막기 (`preflop_allin_max_bb`=40, 채택)
- 추가: `engine/config.py` `analysis.rollout_preflop`(기본 끔), `analysis.preflop_allin_max_bb`(기본 0=끔). `config/default.yaml`에 40. `tests/test_scenarios.py` `test_no_deep_preflop_shove_when_capped`. `docs/report_notes.md` 5B.50
- 변경: `engine/ev_engine.py` `_apply_rollout` — `rollout_preflop`이면 프리플롭에도 롤아웃. `candidate_sizes` — 프리플롭 유효 스택이 40BB보다 깊고 4벳 전이면 올인 후보를 뺌. 이유: 데모에서 SB AA가 HJ 오픈에 3벳 대신 100BB 올인을 골랐음(한 번 행동 공식이 콜 받은 뒤 버는 몫을 빼서 강한 패를 올인 쪽으로 치우치게 함)
- 확인: 프리플롭 롤아웃은 효과 없음(400번에도 올인 +21~24 > 3벳 +11~13, 봇이 100BB 올인을 29% 콜, 한 번 5~45초). 엔진은 4.6~5.9% 판에서 깊은 프리플롭 올인, 그 판에서만 +47 bb/100. 올인 막기 후 AA·KK 4배 3벳. 테스트 16개 통과. RQ2(rq2k 대비, 5테이블 × 3시드 × 1,000판, 올인 기대값 bb/100): 타이트 +17.7 ±44.6, 루즈 −33.3 ±62.3, 섞인 +11.0 ±55.5, 공격적 −16.3 ±63.0, 규칙 봇 +13.9 ±63.7, 합침 −1.4 ±26.0. 데이터 `results/sim-20261112-*-rq2n-{tight,loose,mix,aggressive,rule}-s*.csv`
- 남은 일 / 주의: 40BB는 손으로 정한 값. 이름표 `rq2n`이 5B.49 실험(`rq2n-a0*`)과 겹침(파일은 안 섞임). 봇이 깊은 올인을 너무 넓게 콜하는 약점은 그대로(RQ2 한계로 기록). 데모 서버를 다시 켜야 반영됨

## 2026-11-12 · 장승우 · GitHub 비공개 저장소로 팀 공유
- 추가: README 8절에 데모용 모델 파일 8개 받는 방법(Releases `models-v1`)
- 변경: `.gitignore`에서 `results/`를 빼서 실험 결과도 올림(보고서 숫자 근거, 35MB). `logs/`(데모 기록)·캐시는 계속 제외. `__pycache__` 폴더 삭제
- 확인: 커밋 파일 목록에 logs·캐시 없음, 가장 큰 파일 약 1MB
- 확인(후속): DATASET 없는 새 폴더에 clone → `model_dir`가 저장소 `models/`로 감, 테스트 15개 통과, 서버 띄워 페이지 200·핸드 시작·분석 응답 확인. 새 `.venv` 설치(pip)도 성공했으나 내 PC는 스마트 앱 컨트롤이 새로 받은 torch DLL을 막아 그 환경으로는 실행 못 함(팀원 PC 문제 아님)
- 추가(후속, 다른 PC에서 바로 실행): `models/`에 데모용 모델 8개(68MB) 동봉, `run.bat`(처음엔 `.venv` 만들고 설치 → 서버 실행·브라우저 열기), `.gitattributes`(모델 파일 줄바꿈 변환 금지, bat는 CRLF)
- 변경(후속): README 6줄 `①~⑤`·`RQ1~RQ4`의 물결표 두 개가 GitHub에서 취소선이 되어 `\~`로 바꿈. 소개 문단('모델 자리는 휴리스틱')·6절 폴더 설명·7절 EV 설명을 현재 상태(학습 모델 기본, 플롭 이후 롤아웃, learned_models·rollout·fasteval·models·results)에 맞게 고침. `engine/learned_models.py` `model_dir` — 설정 폴더(`../DATASET/models`)가 없으면 저장소 `models/`를 씀. 내 PC는 DATASET이 있어 그대로. README 1절 실행 방법, 8절 모델 안내를 `models/` 기준으로
- 남은 일 / 주의: 학습용 원본 데이터(`DATASET/processed` 등, 80GB)는 올리지 않음. 모델을 다시 학습하면 `models/`의 파일도 바꿔서 올려야 함. 팀원 PC에서는 `analysis.model_set=2to6`·학습 스크립트는 안 됨(모델·데이터 없음). Releases `models-v1`은 이제 안 써도 됨

## 2026-11-12 · 장승우 · 상대 성향을 최근 판 위주로 세기 (`analysis.stats_decay`, 기본 1.0=끔) → 효과 없음
- 추가: `engine/config.py` `analysis.stats_decay`(0.9~1.0, 기본 1.0), `config/default.yaml`에 1.0. `engine/learned_models.py` `SeatStats(decay)` — 감쇠한 셈 `rec`를 따로 두고 `profile`이 비율 칸에 사용(본 판 수 칸은 전체). `tests/test_scenarios.py` `test_seat_stats_decay`. `docs/report_notes.md` 5B.49
- 변경: `profile`·`seat_tilt`에 `full` 인자(적응 봇은 `full=True`로 감쇠 없는 셈을 씀). `make_range_model`이 감쇠 값을 통계에 넘김. 5B.48의 추측 문장에 결과 연결
- 확인: 테스트 15개 통과. 타이트 테이블 3시드 × 1,000판, 감쇠 0.98: 적응 봇 상대 +62.1 → +42.8(차이 −19.3 ±50.6), 적응 안 하는 봇 상대 +132.0 → +116.5(차이 −15.4 ±47.9). 둘 다 오차 범위 안이고 좋아지지 않음. 데이터 `results/sim-20261112-*-rq2n-*.csv`
- 남은 일 / 주의: 기본값 1.0 유지라 데모·RQ2 결과 그대로. 감쇠 값은 0.98 하나만 시험함

## 2026-11-11 · 장승우 · 엔진에 적응하는 봇 (`bots.adapt`, 기본 0=끔) → 적응 봇 상대로도 엔진 우위 유지
- 추가: `engine/config.py` `bots.adapt`(0~2, 기본 0), `config/default.yaml`에 0.0. `engine/learned_models.py` `LearnedBot._adapt_w` — 엔진(좌석 0)의 실시간 통계로 `seat_tilt`를 구해, 엔진이 공격적이면 봇 폴드↓, 엔진이 잘 접으면 봇 벳·레이즈↑. `tests/test_scenarios.py` `test_bot_adapts_to_engine`. `docs/report_notes.md` 5B.48. `results/realize-adapt-20261111.jsonl`
- 변경: `make_bots(cfg, stats)` — 통계를 받아 학습 봇에 넘김. 호출하는 곳(`scripts/simulate.py`, `scripts/measure_realization.py`, `engine/session.py`, `app/main.py`)이 범위 모델의 `stats`를 넘김(세션은 범위 모델을 봇보다 먼저 만듦). `measure_realization.py`에 6번째 인자(적응 강도) 추가
- 확인: 테스트 14개 통과. 적응 0.5, 학습 봇 테이블 4개 × 3시드 × 1,000판, rq2k 대비 올인 기대값 bb/100: 타이트 −69.9 ±58.1, 루즈 +36.0 ±54.1, 섞인 +18.3 ±60.8, 공격적 +21.0 ±58.5, 합침 +1.4 ±29.0. 적응 봇 상대 엔진 성적 +62~+97. 엔진 OOP 실현 1.74 → 2.18(구간 겹침). 데이터 `results/sim-20261111-*-rq2m-*.csv`
- 확인(후속): 타이트 테이블 하락 원인 분석(같은 카드로 적응 0/0.5, 시드 2개). 봇 폴드 81.3% → 70.0%, 쇼다운 43 → 120판(−71.3 bb/100), 다 접게 만든 판 1,204 → 960판(−29.8). report_notes 5B.48에 표 추가
- 남은 일 / 주의: 대응 규칙과 강도 0.5는 손으로 정한 값. 규칙 봇은 적응 안 함. 기본값 0이라 데모·기존 RQ2 결과는 그대로(데모 서버 재시작 필요 없음, 단 코드가 바뀌었으니 다음 재시작 때 반영)

## 2026-11-11 · 장승우 · 프리플롭 OOP 승률 실현 계수 (기능만 추가, 기본값 1.0=끔)
- 추가: `engine/config.py` `analysis.preflop_oop_realization`(기본 1.0=끔), `config/default.yaml`에 0.8. `engine/ev_engine.py` `_realization` — 프리플롭에서 콜할 상대보다 플롭 이후 먼저 행동하면 콜·대결 가지 실현 계수에 곱함. `docs/report_notes.md` 5B.47
- 변경: `analyze`의 콜/체크·공격 후보 `R`이 이 함수 값을 씀(플롭 이후는 예전과 같음)
- 확인: 테스트 13개 통과. SB 95o 대 BTN 2.5BB: 4배 3벳 −0.16 → −0.61, 콜 −0.56 → −0.85BB. RQ2(rq2k 대비, 5테이블 × 3시드 × 1,000판, 올인 기대값 bb/100): 타이트 −34.5 ±46.3, 루즈 +2.1 ±48.6, 섞인 +8.6 ±53.1, 공격적 −28.8 ±50.6, 규칙 봇 −39.6 ±57.6, 합침 −18.4 ±23.0. 데이터 `results/sim-20261111-*-rq2l-*.csv`
- 추가(후속): `scripts/measure_realization.py`(헤즈업 플롭의 실현 비율 측정), `results/realize-20261111.jsonl`(테이블 5개 × 시드 2개 × 1,000판, 9,434줄)
- 확인(후속): 실현 비율 엔진 OOP 1.78 [1.32~2.18] / IP 1.40, 봇 OOP 0.73 [0.56~0.87] / IP 1.02. 엔진은 OOP에서도 승률보다 많이 챙김 → `config/default.yaml` `preflop_oop_realization` 0.8 → 1.0. 1.0이면 계산이 rq2k와 같아 RQ2 다시 안 잼. 테스트 13개 통과
- 남은 일 / 주의: 측정은 '상대 실제 카드 대비 승률' 기준이고 플롭 본 판만 셈. 실제 사람 상대에서는 엔진의 OOP 실현이 낮을 수 있음

## 2026-11-11 · 장승우 · 처음 보는 상대의 폴드 확률이 너무 낮던 문제 → 폴드 모델 '본 판 수' 바닥 (채택)
- 변경: `engine/learned_models.py` `FOLD_HANDS_FLOOR = 6.43`(폴드 표 중앙값 log1p(619)), `LearnedFoldModel.p_fold`에서 상대·나의 본 판 수를 이 값 아래로 내리지 않음. 이유: 데이터에서 판 수 0은 '드물게 오는 사람(잘 안 접음)'인데 게임에서는 '방금 앉은 상대'라 뜻이 다름. 데모 첫 판에서 3벳터의 4벳 폴드를 7%로 봐서 4벳 EV가 마이너스로 나왔음
- 추가: `docs/report_notes.md` 5B.46
- 확인: 테스트 13개 통과. 첫 판(시드 876663003) HJ 4벳 폴드 7% → 29%, 27.9BB 4벳 EV −0.74 → +2.38BB (올인 +7.52로 여전히 1등). RQ2: 5테이블 × 3시드 × 1,000판, 예전 결과와 같은 판끼리 새 − 예전 올인 기대값 bb/100: 타이트 +0.5 ±41.7, 루즈 +19.9 ±48.8, 섞인 −33.9 ±51.4, 공격적 −18.2 ±57.6, 규칙 봇 +26.1 ±54.3, 합침 −1.1 ±22.8. 모두 오차 범위 안. 데이터 `results/sim-20261111-*-rq2k-*.csv`
- 남은 일 / 주의: 1,000판이라 작은 차이는 못 봄. 섞인 테이블은 시드 3개 모두 마이너스. 범위 모델도 같은 '본 판 수' 칸을 쓰지만 손대지 않음. RQ2 본 수치(5B.41·5B.42)는 예전 코드 기준임(합친 차이 −1.1 ±22.8이라 다시 재지 않음). 채택 결정 후 데모 서버 재시작

## 2026-11-11 · 장승우 · 보고서 노트 0절 "한눈에 보기"를 RQ1·RQ2 최종 결과로 갱신
- 변경: `docs/report_notes.md` 0절 — 폴드 모델 얘기만 있던 요약에 RQ1(rq1_eval 8.6%, 상한 대비, 해 본 시도들)과 RQ2(최종 엔진 구성, 팟 오즈 대비 5개 테이블 bb/100, 주의점), 아직 없는 LLM 단독 기준선을 추가. 폴드 모델 요약은 그 아래에 그대로 둠. 최종 갱신 날짜 2026-11-11
- 확인: 모든 숫자를 본문 5B.13·5B.14·5B.33·5B.41·5B.42·5B.45에서 그대로 옮김 (새 실험 없음)
- 남은 일 / 주의: LLM 단독 기준선은 아직 없음. 보고서 양식은 미확인

## 2026-11-11 · 장승우 · RQ1 프로별 맞추기 시험 → 효과 없음 (본 결과 안 바꿈)
- 추가: `scripts/range_player_tilt.py` — 본 결과 교차 검증 예측을 사람(프로 13명 + Pluribus)마다 실제로 든 패 유형 쪽으로 기울임. 새 학습 없음. 기울기·이름 대응 자체 확인(assert) 포함. `docs/report_notes.md` 5B.45, `docs/data_format.md` 결과 파일 설명
- 확인: 빈도표 대비 본 결과 8.4% → 사람별 8.2~8.6%(줄여 잡는 값 a에 따라). 사람×스트리트·행동으로 더 나누면 8.47~8.52. 모두 오차 범위(약 ±0.3%p) 안
- 남은 일 / 주의: RQ1은 여기서 끝. rq1_eval은 다시 채점하지 않음

---

## 2026-11-11 · 장승우 · 템플릿 설명이 롤아웃 판단과 어긋나는 문제 측정 → 설명·검증기 고침

- 추가: `docs/report_notes.md` 5B.43 (측정 결과).
- 변경: (처음 측정 때는 없음. 아래 후속 변경 참고)
- 확인: 500판 × 5테이블(학습 봇 3, 규칙 봇 2). 플롭 이후 결정의 약 42%에서 설명 근거(공식 값)가 롤아웃이 고른 행동과 어긋났다. 엔진 행동보다 EV 높은 후보를 "차선"으로 쓰는 문장 오류는 2~3.5%였다. verify는 모두 통과로 판정했다(못 잡음).
- 남은 일: ~~설명이 롤아웃 EV를 근거로 쓰게 고치기. 차선 문장에서 `rollout_extra` 후보 빼기. verify에 "EV 비교 문장이 맞는지", "근거가 고른 행동을 지지하는지" 검사 넣기.~~ → 아래 후속 변경에서 고침.

**후속 변경 (같은 날)**
- 변경 `engine/ev_engine.py`: `analyze()` 결과에 `rollout_n`, `opp_style`(좌석별 플롭 이후 폴드율·기울기)을 추가했다.
- 변경 `engine/explain.py`: facts에 `ev_method`, `rollout_n`, 행동별 `kind`, `engine_candidate`, 상대별 `fold_to_bet_pct`·`style_note`, `avg_fold_to_bet_pct`를 넣었다. 템플릿에는 롤아웃 문장을 넣었고, 승률 문장을 행동과 맞췄다. 차선 비교에서는 기준선 의견 후보를 뺐고, 성향 문장을 넣었다. 의견이 크기만 다를 때는 "크기만 다름"이라고 쓴다.
- 변경 `engine/verify.py`: EV 비교 방향 검사와 "콜 이득/손해 서술 대 행동" 검사를 넣었다.
- 추가 `tests/test_scenarios.py`: `test_verifier_flags_wrong_ev_compare_and_unsupported_reason`(실제 나온 틀린 설명 두 개를 잡는지 확인).
- 확인: 테스트 13개 모두 통과. 다시 측정해 보니 결정 1,380개에서 verify 실패 0, 틀린 차선 0, "콜이 이득인데 폴드" 0이었다. 성향 라벨이 숫자와 반대인 경우도 0이었다(919개 결정).
- 남은 일: ~~"모두 폴드 확률"은 아직 공식 추정치다(롤아웃 결과 아님).~~ → 아래 후속 변경 2에서 고침. LLM 설명은 재지 않았다. 엔진 결정과 성적은 바뀌지 않는다(설명·검증만 바뀜).

**후속 변경 2 (같은 날): 설명의 모두 폴드 확률을 롤아웃에서 센 값으로**
- 추가: 롤아웃 공격 후보에 `comp.af_count`, `comp.rollout_runs`, `comp.af_rollout`. 설명 facts 행에 `all_fold_count`, `rollout_runs`. 테스트 `test_rollout_ev_on_flop`에 횟수 범위·설명 % 확인.
- 변경: `engine/rollout.py` `_play_out`은 (칩 변화, 모두 바로 접었는지), `rollout_evs`는 (EV 목록, 모두 접은 횟수 목록, 쳐 본 횟수)를 돌려줌. `engine/ev_engine.py` `_apply_rollout`이 위 값을 저장(공식 `p_af`는 바꿔보기 계산용으로 그대로). `engine/explain.py` 롤아웃이 있으면 "끝까지 쳐 본 50번 중 N번(%)은 이 베팅에 상대가 모두 바로 접었다." 문장. `app/static/app.js` 후보 표에 "(롤아웃 N/50번)" 표시.
- 확인: 테스트 13개 통과. 학습 봇·규칙 봇 각 4시드×60핸드: 공식 대비 롤아웃 평균 +8.2pp/+7.1pp, |차이| 평균 15pp, 상관 0.65, 20pp 넘게 다른 후보 30%. "잘 접는 편" 상대에서 +10.5pp, "잘 안 접는 편"에서 +0.7~4.8pp로 성향 문장과 방향이 맞음. verify 실패 0. 자세한 표는 report_notes 5B.44.
- 남은 일: 50번 표본이라 비율 잡음이 약 ±7pp. 프리플롭은 롤아웃이 없어 공식 문장 그대로. 바꿔보기(`counterfactual`)는 아직 공식 `p_af` 기준.

---

## 2026-11-10 · 장승우 · 롤아웃 속 상대 봇을 좌석 성향(실시간 통계)에 맞추기 → 효과 있어 기본값으로 켬

**추가**
- `engine/learned_models.py` `seat_tilt()`: 좌석 실시간 통계(벳 받고 폴드 비율 프리플롭·플롭 이후, 플롭 이후 공격 비율)를 학습 데이터 평균과 비교해 (폴드, 공격) 기울기를 낸다. 엔진은 진짜 성향을 모르고 본 행동만 쓴다.
- `engine/config.py`: `analysis.rollout_tilt`(기본 꺼짐).

**변경**
- `engine/learned_models.py` `LearnedBot`: `tilt=(폴드, 공격)`을 직접 받을 수 있게 함(기존 style·k 동작은 그대로).
- `engine/rollout.py`·`engine/ev_engine.py`: 롤아웃 봇을 좌석별로 둠. `rollout_tilt`면 상대 좌석은 `seat_tilt`로 기울인 봇, 나는 기본 봇.
  - 이유: 루즈 테이블에서 롤아웃 효과가 없었음(+0.8 ±15.7). 롤아웃 속 상대가 실제 상대(약한 패로 콜 많이)와 달라서라고 봄.

**확인**
- 테스트 11개 통과.
- 봇끼리 3,000판으로 계수(3.0, 1.1) 맞춤. 짐작한 기울기(폴드, 공격): 타이트 (1.5, −0.1) 실제 (1.8, 0), 루즈 (−2.0, −0.2) 실제 (−1.8, 0), 공격적 (−1.2, 1.2) 실제 (−0.6, 1.5), 기본 (−0.3, −0.3) 실제 (0, 0).
- 20,000판 × 시드 3개, 같은 판끼리, 기울기 켬 − 롤아웃(기울기 없음): 루즈 **+44.3 ±14.5**(시드 +32.3/+40.3/+60.4), 공격적 +10.6 ±14.2(+15.2/+6.2/+10.5, 차이 없음 범위). 새 − 팟 오즈: 루즈 +70.8 ±13.7, 공격적 +34.5 ±14.6.
- 데이터: `results/sim-20261110-17003*-rq2i-*.csv`.

- 타이트·섞인(같은 조건): 타이트 **+42.0 ±10.2**(+34.9/+50.3/+40.8), 섞인 **+19.6 ±12.5**(+28.4/+26.4/+4.0). 새 − 팟 오즈: 타이트 +180.0 ±11.1, 섞인 +83.2 ±13.0. 12개 시드 모두 좋아짐.

**후속 변경 (2026-11-10, 채택)**
- `config/default.yaml`: `rollout_tilt: true` (기본으로 켬). `engine/config.py` 기본값은 꺼짐 그대로(테스트·예전 실험 재현용).
- `tests/test_scenarios.py`: `test_seat_tilt_from_stats` 추가. 테스트 12개 통과.
- `docs/report_notes.md` 5B.41 절, 7절 다음 단계.

**후속 확인 (2026-11-11, 엔진이 모르는 상대 = 규칙 봇, 코드 변경 없음)**
- 규칙 봇 섞인 테이블, 20,000판 × 시드 3개, 같은 판끼리. 롤아웃 − 롤아웃 없음 **−146.0 ±16.5**, 롤아웃+성향 맞춤 − 롤아웃 없음 **+24.2 ±12.8**, 롤아웃+성향 맞춤 − 팟 오즈 **+61.8 ±15.5**. 시드 3개 모두 같은 방향.
- 원인: 규칙 봇은 플롭 이후 벳 받고 20~33%만 접음(학습 데이터 평균 54%). 맞춤 없는 롤아웃은 잘 접는다고 보고 벳·블러프하다 잃음. 성향 맞춤이 이걸 통계로 알아채서 고침.
- 데이터: `results/sim-20261111-*-rq2j-rule-*.csv`. `docs/report_notes.md` 5B.42·7절.

**남은 일**
- 계수 3.0·1.1은 이 봇들에 맞춘 값이라 사람 상대에서 맞는지는 모름. 규칙 봇 확인(5B.42)에서 맞춤 없는 롤아웃은 크게 손해, 맞춤을 켜면 이득이 작아지지만 남음 → 보고서 한계에 적음.
- 성향 맞춤을 끄고 롤아웃만 켜는 설정은 쓰면 안 됨.

## 2026-11-09 · 장승우 · 플롭 이후 '미리 쳐 보기'(롤아웃) EV → 효과 있어 기본값으로 켬

**추가**
- `engine/rollout.py`: 지금 판을 복사해서, 상대 패는 추정 범위에서 뽑고 남은 보드는 무작위로 깐 뒤, 학습 봇(기본 성향)이 상대와 나의 이후 행동을 대신 쳐서 끝까지 진행한다. 후보 행동마다 같은 패·보드·난수를 써서 평균 칩 변화를 잰다.
- `engine/config.py`·`config/default.yaml`: `analysis.rollout_n`(기본 0=끔), `analysis.rollout_top`(기본 2).

**변경**
- `engine/ev_engine.py`: `rollout_n > 0`이고 플롭 이후면 폴드·체크/콜·공식 EV 상위 공격 후보 2개를 롤아웃 EV로 바꿔서 고른다. 나머지 공격 후보는 고르지 않는다(EV를 아주 작은 값으로 둠, 공식 값은 `comp.ev_formula`에 남김).
  - 이유: 공식 EV는 이번 장만 보고 다음 장(턴·리버)을 안 봐서, 계수만 바꾼 두 번의 시도(5B.36, 5B.39)가 모두 실패했다.

**확인**
- 테스트 10개 통과. 100판 속도: 끔 16초 → 50회 롤아웃 약 26초.
- 3,000판 진단(이번 − 예전 엔진, 같은 판끼리): 공격적 2026 시드 50회 +46.3 ±69.7, 150회 +40.0 ±70.8, 공격적 7 시드 150회 −4.6 ±60.4, 섞인 2026 시드 150회 +21.4 ±60.8 bb/100. 흔들림이 커서 2만 판으로 확인 중.

- 20,000판 × 시드 3개(롤아웃 50회, 같은 판끼리) 새 − 예전 엔진: 공격적 +31.3 ±15.7, 섞인 +13.9 ±13.5 bb/100. 새 − 팟 오즈: 공격적 +23.8 ±16.8(예전엔 −7.4 ±15.4로 차이 없었음), 섞인 +63.6 ±14.5. 시드 6개 모두 좋아짐.

**후속 변경 (2026-11-10, 채택)**
- `config/default.yaml`: `rollout_n: 0 → 50` (기본으로 켬). `engine/config.py` 기본값은 0 그대로(테스트·예전 실험 재현용).
- `engine/ev_engine.py`: 롤아웃 안 한 공격 후보는 목록에서 뺌. 팟 오즈 기준선 의견은 롤아웃 전 전체 후보로 정하고, 그 행동이 빠졌으면 롤아웃해서 보여 주기만 함(엔진은 안 고름).
- `engine/session.py`: 바꿔보기 테스트가 롤아웃 EV에 "흔든 만큼의 공식 EV 변화"를 더하도록 고침 → 안 흔들면 원래 결론 그대로.
- `tests/test_scenarios.py`: `test_rollout_ev_on_flop` 추가. 테스트 11개 통과.
- 기본 설정으로 200판을 다시 돌려 2만 판 실험과 판마다 같은 행동인지 확인함(200/200). 확인용 파일은 지움.
- `docs/report_notes.md` 5B.40 절, 7절 다음 단계.

**남은 일**
- 롤아웃 상대 역할이 시뮬레이션 상대와 같은 학습 봇이라 유리한 조건임 → 보고서 한계에 적음. 사람 상대에서는 효과가 작을 수 있음.
- ~~타이트·루즈 테이블은 롤아웃으로 다시 재지 않음.~~ → 아래 후속 확인.
- 루즈 테이블은 효과 없음. 롤아웃 속 상대 봇을 좌석 성향에 맞추면 나아질 수 있음(선택).

**후속 확인 (2026-11-10, 타이트·루즈 재측정)**
- 20,000판 × 시드 3개, 같은 판끼리. 새 − 예전 엔진: 타이트 +33.7 ±8.0(시드 +45.9/+17.5/+37.8), 루즈 +0.8 ±15.7(+16.9/−11.5/−3.1) bb/100.
- 새 − 팟 오즈: 타이트 +138.0 ±8.5, 루즈 +26.4 ±16.7. 이제 네 테이블 모두 팟 오즈를 이김.
- 데이터: `results/sim-20261110-093215-rq2h-{tight,loose}-s*.csv`. `docs/report_notes.md` 5B.40 표·7절 갱신.

## 2026-11-09 · 장승우 · 공격적 상대에게 레이즈 대신 콜·체크를 고르게 하는 수정 시도(폴드 기준 그대로) → 손해라 되돌림

**추가**
- `docs/report_notes.md` 5B.39 절, 7절 다음 단계 갱신

**변경**
- 최종적으로 코드 변경 없음. `engine/ev_engine.py`(플롭·턴 체크 실현 계수를 키우고, 콜은 원래 기대값 0 이상일 때만 키움), `engine/config.py`·`config/default.yaml`(`analysis.realization_aggr_k`), `engine/learned_models.py`(`AGG_MEAN`), 테스트 1개를 넣었다가 모두 되돌렸다.
  - 이유: 5B.36에서 약한 패로 따라가는 콜이 손해였으니, 폴드 기준은 그대로 두고 레이즈 대 콜만 바꿔 보려 했다.

**확인**
- 1,000판 진단: 폴드 0.35 → 0.34(그대로), 다시 레이즈 0.30 → 0.29(거의 안 줄어듦), 먼저 벳 0.52 → 0.47.
- 20,000판 × 시드 3개, 이번 방식 − 예전 엔진: 공격적 −14.0 ±13.0, 섞인 −19.8 ±11.0 bb/100. 둘 다 나빠짐 → 되돌림.
- 지금 코드에서 k=0으로 300판을 돌려 예전 결과와 판마다 같음을 확인했다(차이는 수정 때문). 확인용 파일은 지웠다.
- 되돌린 뒤 `grep`으로 흔적 없음 확인, 테스트 10개 통과.

**남은 일 / 주의**
- 엔진을 덜 공격적으로 만드는 방향은 두 번 모두 손해라 그만한다. 공격적 테이블에서 팟 오즈와 차이 없음은 한계로 보고한다.
- 데이터: `results/sim-*-rq2g-*.csv`.

## 2026-11-09 · 장승우 · RQ1 순서 모델 시험(보정까지): HandHQ는 좋아졌지만 Pluribus는 그대로 (본 결과 안 바꿈)
- 추가: `scripts/train_range_seq.py` — 같은 사람이 이번 핸드에서 앞서 한 결정 줄(최대 8개)을 GRU로 읽어 기존 72칸 입력에 붙이는 범위 모델. 앞선 줄 찾기 자체 확인(assert) 포함
- 변경: `scripts/train_range.py` `table_inputs`에 캐시 이름 꼬리 `tail` 인자 추가(기본값 ""라 기존 호출 그대로). `docs/report_notes.md` 5B.37, `docs/data_format.md` 새 파일 설명
- 확인: 보정 전 빈도표 대비 — HandHQ val 16.4% → 18.0%, Pluribus calib 6.6% → 6.3%. 채점 세트에서 앞선 줄 빠짐 0건
- 추가(후속): `scripts/ft_range_seq.py` — 순서 모델에 본 결과와 같은 Pluribus 보정(5조각 교차 검증). 조각 나누기·시작 모델 일치 자체 확인 포함. `docs/report_notes.md` 5B.38, `docs/data_format.md` 결과 파일 설명
- 확인(후속): 보정 뒤 하나만 — _ph 7.9% vs 순서 7.6%. 본 결과 4개 평균 8.4% → _ph 자리를 순서로 바꾸면 8.6%(+0.17%p, 95% 구간 −0.12~+0.46, 우연과 구별 안 됨)
- 확인(후속): 본 결과를 프로·Pluribus 봇으로 나눔 — 프로 8.6%(결정 줄 83%), 봇 7.2%. report_notes 5B.38 덧붙임
- 남은 일 / 주의: 본 결과 8.4%는 그대로 둠, rq1_eval 다시 채점 안 함. RQ1은 여기서 마무리(2026-11-10). 학습 약 1.4시간(4스레드), 다른 무거운 작업과 같이 돌리면 몇 배 느려짐

## 2026-11-09 · 장승우 · 공격적 상대에게 체크·콜 가치를 더 쳐 주는 수정 시도 → 손해라 되돌림

**추가**
- `docs/report_notes.md` 5B.36 절, 7절 다음 단계 갱신

**변경**
- 최종적으로 코드 변경 없음. `engine/ev_engine.py`(플롭·턴 체크·콜 실현 계수를 상대 공격 빈도만큼 키움), `engine/config.py`·`config/default.yaml`(`analysis.realization_aggr_k`), `engine/learned_models.py`(`AGG_MEAN`), 테스트 1개를 넣었다가 모두 되돌렸다.
  - 이유(5B.35): 공격적 상대는 내가 체크·콜하면 다음 장에 약한 패로도 베팅해 준다고 봤다.

**확인**
- 공격적 테이블 진단(같은 카드 3,000판, k=1.5): 플롭 이후 베팅 받았을 때 폴드/콜/레이즈 0.37/0.32/0.31 → 0.28/0.48/0.24. 행동은 의도대로 바뀜.
- 20,000판 × 시드 3개(올인 기대값, 같은 카드 짝 비교) 새 엔진 − 예전 엔진: 공격적 −23.0 ±13.6, 섞인 −16.7 ±11.4 bb/100. 둘 다 나빠짐 → 되돌림.
- 되돌린 뒤 `grep`으로 흔적 없음 확인, 테스트 10개 통과.

**남은 일 / 주의**
- 원인 후보: 실현 계수를 키우면 원래 접어야 할 약한 패의 콜도 늘어난다. 레이즈만 줄이는 방식은 따로 시험해야 한다.
- 데이터: `results/sim-20261109-180927-rq2f-*.csv`, 진단 스크립트는 임시 폴더에만 있음.

## 2026-11-09 · 장승우 · 공격적 상대에게 엔진이 어떻게 치는지 행동 비율 비교 (코드 안 바꿈)

**추가**
- `docs/report_notes.md` 5B.35 절, 7절 다음 단계 갱신

**변경**
- 없음(엔진 그대로). 진단은 임시 스크립트로만 했다.

**확인**
- 공격적·타이트 테이블(시드 2026) 3,000판씩, 같은 카드로 엔진과 팟 오즈를 비교했다.
- 프리플롭 참여 비율: 엔진 타이트 0.70, 공격적 0.36. 상대가 공격적이면 엔진도 좁게 친다.
- 공격적 테이블 플롭 이후 베팅을 받았을 때 폴드/콜/레이즈: 엔진 0.37/0.32/0.31, 팟 오즈 0.33/0.61/0.06.
- 플롭 이후 엔진은 레이즈·벳, 팟 오즈는 콜·체크로 갈린 판: −20.3 ±24.1 bb/100. 프리플롭 갈린 판은 +18.6 ±57.6.

**남은 일 / 주의**
- 원인 후보: 엔진은 한 번의 행동만 보고, 콜한 뒤 상대가 블러프로 더 베팅해 주는 이득은 계산하지 않는다. 고칠지는 정하지 않았다.

## 2026-11-09 · 장승우 · RQ1 본 결과를 쇼다운 여부로 나눠 점검 (차이 작아 가중치 학습 안 함)
- 추가: 없음 (임시 스크립트로 채점만 함)
- 변경: `docs/report_notes.md`에 5B.34 추가
- 확인: 본 결과(MAIN 4개 평균) 빈도표 대비 감소율 — 쇼다운 O 7.9% (4,035쌍), 쇼다운 X 8.8% (10,015쌍), 전체 8.4%로 기존 값과 같음
- 남은 일 / 주의: 접은 사람 쪽이 더 나쁘지 않아 쇼다운 가중치는 효과 작다고 판단. 더 해 본다면 행동 순서를 통째로 읽는 모델

## 2026-11-09 · 장승우 · RQ1 상한 실험: 상대 전략을 정확히 알아도 빈도표 대비 약 12% (15%는 상한 밖)

**추가**
- `scripts/range_ceiling.py`: 학습 봇 6명이 엔진에서 친 판으로 가상 세계를 만든다. 상대 범위를 베이즈로 정확히 계산해 빈도표·균등과 같은 채점으로 비교한다.
- `../DATASET/processed/range_eval/bot_selfplay_eval.npz`, `../DATASET/models/range_ceiling_P.npy`, `range_ceiling_report.json`, `range_ceiling_run.log`
- `docs/report_notes.md` 5B.33 절, 7절 다음 단계 갱신, `docs/data_format.md` 새 파일 설명

**변경**
- 없음(기존 코드 그대로).

**확인**
- 전 조합 계산이 봇이 실제로 쓴 행동 확률과 같은지 assert로 확인했다.
- 평가 1,500핸드(쌍 10,563). 베이즈 정답의 빈도표 대비 감소율: 이 세계 빈도표 기준 11.6%(95% 구간 9.3~14.0), HandHQ 빈도표 기준 14.3%.
- 스트리트별(이 세계 빈도표 기준): 프리플롭 1.3, 플롭 6.3, 턴 16.7, 리버 18.4. 169 유형으로 묶으면 9.8%.

**남은 일 / 주의**
- 봇 세계는 Pluribus와 다르다(봇은 확률로 섞어 행동). 진짜 상한은 이보다 높을 수 있다. 보고서에는 "상한 대비 비율"을 같이 쓰는 것을 제안한다.
- 후속: 보고서에는 기획서 목표 15%를 그대로 밝히고, 상한 실험으로 닿기 어려움을 알게 되어 "상한 대비 비율"을 같이 보고하도록 바꾸었다고 쓰기로 함 → `docs/report_notes.md` 5B.33 "보고서에 쓰는 방법", 6절 한 줄 추가.

## 2026-11-09 · 장승우 · RQ2 보강: 성향별 테이블을 시드 3개로 다시 잼 (코드 안 바꿈)

**추가**
- `results/sim-20261109-13265*-rq2e-style-{tight,loose,aggressive}-s{7,11}-{engine,potodds}.csv/.json`: 성향별 테이블, 시드 7·11, 20,000핸드씩 12개
- `results/rq2e-style-*.log`
- `docs/report_notes.md` 5B.32 절, 5B.23·5B.28 갱신 메모, 7절 다음 단계 갱신

**변경**
- 없음(엔진 그대로).

**확인**
- 엔진 − 팟 오즈, 세 시드 합침(bb/100, 올인 기대값, 95% 구간): 타이트 +104.2 ±7.7, 루즈 +25.6 ±15.3, 공격적 −7.4 ±15.4.
- 시드별: 타이트 +100.7/+111.6/+100.4, 루즈 −11.7/+52.8/+35.9, 공격적 −25.3/+10.7/−7.6.

**남은 일 / 주의**
- 공격적 테이블은 팟 오즈와 차이가 없다(이기지도 지지도 않음). 5B.28 항목의 "공격적·루즈는 확인 못함"은 이 결과로 바뀐다.

## 2026-11-09 · 장승우 · RQ1 행동마다 걸러내기·보드 층·고액 판돈 학습 시험 (모두 효과 작음, 본 결과 안 바꿈)

**추가**
- `scripts/bayes_range.py`: 범위 모델의 169 유형 확률에, 상대가 플롭 이후 한 행동마다 봇 모델이 준 조합별 행동 확률을 곱한다. β와 방식(within/full)을 핸드 단위 중첩 교차 검증으로 고른다.
- `../DATASET/models/bayes_L_calib.npz`, `bayes_range_report.json`, `bayes_range_run.log`
- `docs/report_notes.md` 5B.29 절, `docs/data_format.md` 새 파일 설명
- `scripts/range_board.py`(5B.30): 본 결과 위에 작은 보드 층 θ(12묶음 × 12특징)를 Pluribus calib만으로 배운다. 결과 `range_board*_cvP1326.npy`, `range_board*_report.json`, 로그.
- `scripts/ft_range_stakes.py`(5B.31): `range_mlp_p`를 판돈 600·1000 HandHQ 줄로 더 학습 → `range_hs600_mlp_p.pt`, 보정판 `range_hs600_mlp_p_fteq_cal*`.

**변경**
- 없음(엔진·본 결과 모델 그대로).

**확인**
- npz 8,512줄과 결정 기록 줄이 맞는지 assert로 확인했다.
- Pluribus calib 중첩 교차 검증: 8.4% → **8.9%** (full, β 0.25, 5조각 모두 같은 선택). 리버 12.9 → 14.7%, 플롭·턴은 그대로. 유형 안에서만 옮기는 within은 나빠졌다.
- 보드 층(5B.30) 중첩 교차 검증: 8.4% → 8.4% (플롭 3.4, 턴 7.4, 리버 12.8). 효과 없음. 승률 손실판(--eq 30): 8.5% (플롭 3.4, 턴 7.6, 리버 13.0), λ는 모두 0.1. 역시 효과 없음.
- 진단: Pluribus AI가 행동한 줄은 모델 이득이 더 작다(전체 7.2%, 플롭 0.8% vs 프로 8.6%, 3.8%).
- 고액 판돈 학습(5B.31): val 줄 표본이 npz와 같은지(정답 100% 일치) 확인. 보정 후 단독 8.3%, 4개 평균에 더해도 8.4%. 효과 없음.
- 본 결과 8.4%의 핸드 단위 부트스트랩 95% 구간: 6.4~10.2%.

**남은 일 / 주의**
- 목표 15%와 멀다. 봇이 조합별 행동을 믿을 만큼 정확하지 않다. 다음 후보: 봇끼리 친 데이터로 보드를 보는 모델 학습(아이디어 2).
- rq1_eval은 보지 않았다.

## 2026-11-09 · 장승우 · 다시 레이즈 범위에 약한 패 30% 섞음 (성적 좋아져서 채택)

**추가**
- `tests/test_scenarios.py`: `test_postflop_raise_range_has_weak_hands`를 추가했다. 확률 합은 그대로이고, 플롭 이후 레이즈 범위에 약한 패가 20~40% 들어 있으며, 프리플롭은 그대로인지 확인한다.
- `results/sim-20261109-0910*-rq2d-s{2026,7,11}.csv/.json`: 섞인 테이블, 20,000핸드씩
- `results/sim-20261109-0910*-rq2d-style-{tight,loose,aggressive}.csv/.json`: 성향별 테이블, 시드 2026
- `results/rq2d-*.log`
- `docs/report_notes.md` 5B.28 절, 7절 다음 단계 갱신

**변경**
- `engine/behavior.py` `response_probs`: 플롭 이후 다시 레이즈 범위(w_raise)를 바꿨다. 센 패 70%에 상대가 접었을 약한 패 30%를 섞는다. 확률(pr)과 프리플롭은 그대로다.
  - 이유: 실제 봇의 다시 레이즈 중 27~42%가 약한 패였는데, 엔진은 1%로 봤다(5B.27). 그래서 다시 레이즈 받았을 때 승률을 0.19로 봤지만 실제는 0.37이었다.
  - 새 상수는 `RAISE_WEAK_SHARE = 0.3`이다.

**확인**
- 테스트 10개가 모두 통과했다.
- 공격적 테이블 진단 3,000판에서, 다시 레이즈 받았을 때 승률이 예측 0.33 vs 실제 0.39가 됐다(전에는 0.19 vs 0.37).
- 같은 카드로 짝지은 성적 차이(새 − 이전, bb/100):
  - 섞인 테이블 세 시드 합침 +22.3 ±10.7 (시드마다 +20.3, +26.2, +20.4)
  - 공격적 테이블 +29.7 ±21.3
  - 루즈 테이블 +14.1 ±21.2
  - 타이트 테이블 +6.0 ±9.5
- 팟 오즈 기준선 대비 섞인 테이블 성적은 +27.4 ±13.6에서 +49.7 ±12.9로 올랐다.

**남은 일**
- 공격적·루즈 테이블에서는 아직 팟 오즈보다 낫다고 확인하지 못했다(−25.3 ±26.7, −11.7 ±26.8).
- 30%를 좌석 성향에 맞춰 바꾸는 것은 선택 사항이다.
- 이전 RQ2 숫자(5B.23)를 인용한 곳은 5B.28 숫자로 바꿔야 한다. 보고서를 쓸 때 확인할 것.

## 2026-11-09 · 장승우 · 공격적 상대의 범위를 너무 세게 보는지 확인 (작음, 코드 안 바꿈)

**추가**
- `docs/report_notes.md` 5B.26 절, 7절 다음 단계 갱신

**변경**
- 코드 변경 없음 (측정 스크립트는 임시 파일)

**확인**
- 학습 봇끼리 4가지 테이블 × 1,500판. 봇이 벳·레이즈할 때 범위 추정 안에서 실제 패의 백분위를 잼(맞으면 0.5)
- 플롭 이후: 공격적 0.462, 루즈 0.495, 타이트 0.519. 공격적 상대를 조금 세게 보지만 크기가 작음
- 성향 집계 효과: 타이트 0.59 → 0.52(잘 맞춤), 공격적 0.45 → 0.46(거의 효과 없음)

**남은 일**
- 공격적 테이블에서 지는 주된 원인은 아직 모름. 다음 후보: 레이즈 받은 뒤 엔진이 쓰는 레이즈 범위
- 후속 확인(같은 날): 다음 후보 조사함. 엔진이 다시 레이즈 범위를 '강도 0.8 이상 패만'(약한 패 1%)으로 봄. 실제로 다시 레이즈한 봇의 패는 강도 0.6 미만이 27~42%. 그래서 플롭 이후 다시 레이즈를 받았을 때 승률을 예측 0.19 vs 실제 0.37(공격적 테이블 99번)로 낮게 봄. 타이트 테이블은 맞음(0.17/0.15). `docs/report_notes.md` 5B.27. 코드는 안 바꿈, 성적 영향은 아직 안 잼
- 성적 시뮬레이션은 안 함(치우침이 작아 효과가 구간 안에 묻힐 것으로 판단)

## 2026-11-09 · 장승우 · 다시 레이즈 확률을 좌석별로 맞춰 봄 (성적 변화 없어 코드 되돌림)

**추가**
- `results/sim-20261108-2309*-rq2c-s{2026,7,11}-engine.csv/.json`: 고친 엔진, 섞인 테이블, 20,000핸드씩
- `results/sim-20261108-2309*-rq2c-style-{tight,loose,aggressive}-engine.csv/.json`: 고친 엔진, 성향별 테이블, 시드 2026
- `results/rq2c-*.log`

**변경**
- `engine/learned_models.py`·`engine/behavior.py`·`engine/ev_engine.py`·`tests/test_scenarios.py`: 좌석별 다시 레이즈 비율을 세서 응답 모델에 넣는 코드를 넣었다가 **되돌렸다**. 지금 코드는 2026-11-08과 같다
- `docs/report_notes.md`: 5B.24 끝 한 줄, 5B.25 추가, 7절

**확인**
- 공격적 테이블에서 다시 레이즈 예측/실제: 프리플롭 0.18/0.40 → 0.30/0.39, 플롭(베팅 받고 레이즈) 0.09/0.24 → 0.16/0.20. 예측은 맞아짐
- 성적(고친 − 이전, 올인 기대값 bb/100): 섞인 테이블 세 시드 −6.6 ±11.1, 타이트 −9.9 ±8.8, 루즈 +0.6 ±21.0, 공격적 −4.3 ±23.6. 좋아진 곳 없음
- 되돌린 뒤 `tests/test_scenarios.py` 9개 통과

**남은 일 / 주의**
- 5B.24의 예측 오차는 공격적 테이블에서 지는 주된 원인이 아니었다. 다음 후보는 공격적 상대의 범위를 너무 세게 보는 문제(다시 레이즈한 상대 승률 예측 0.15, 실제 0.28)
- 성향별 테이블은 시드 하나뿐

## 2026-11-08 · 장승우 · RQ2 마무리: 팟 오즈 기준선 3시드, 상대 성향별 테이블

**추가**
- `results/sim-20261108-*-rq2b-s{2026,7,11}-potodds.csv/.json`: 팟 오즈 기준선, 섞인 테이블, 20,000핸드씩
- `results/sim-20261108-*-rq2b-style-{tight,loose,aggressive}-{engine,potodds}.csv/.json`: 봇 다섯 명 모두 같은 성향, 시드 2026, 20,000핸드씩
- `results/rq2b-*.log`

**변경**
- `docs/report_notes.md`: 5B.23 추가, 7절
- `README.md` 7절: 범위·폴드 기본값이 학습 모델이라는 것, RQ2 결과는 학습 봇으로 낸다는 것으로 옛 설명 고침

**확인** (올인 기대값 bb/100, 같은 카드 짝지은 차이)
- 섞인 테이블 세 시드: 엔진(학습/학습) +30.9 ±13.5, 팟 오즈 +3.5 ±7.4, **엔진 − 팟 오즈 +27.4 ±13.6**. 처음 데모(규칙/규칙) − 팟 오즈는 −4.4 ±13.1
- 성향별: 모두 타이트 엔진 − 팟 오즈 +94.7 ±13.0, 모두 루즈 −25.8 ±26.7, **모두 공격적 −55.0 ±27.4**

**남은 일 / 주의**
- ~~공격적·루즈한 상대만 있을 때 엔진이 지는 원인~~ → 후속 확인(같은 날): 공격적 테이블 진단 6,000+3,000핸드. 엔진이 레이즈했을 때 상대가 다시 레이즈할 확률을 예측 0.18 vs 실제 0.40(프리플롭), 0.09 vs 0.24(플롭)로 절반 이하로 봄. 폴드 예측은 플롭에서 맞음(0.48/0.48). 원인: 콜·레이즈 나누기가 규칙 모델 고정 기준이고 좌석별 레이즈 성향을 안 셈. `docs/report_notes.md` 5B.24, 7절 추가. 코드는 안 바꿈(진단 스크립트는 임시 파일)
- 고칠 일: SeatStats에 베팅 받고 레이즈한 비율을 세서 응답 모델의 레이즈 몫에 반영
- 성향별 테이블은 시드 하나뿐
- LLM 단독 기준선(2,000핸드)은 LLM 연결이 필요해서 안 함

## 2026-11-08 · 장승우 · 학습 폴드 모델: 콜 범위를 학습 폴드율에 맞춤 (손해 원인 수정)

**변경**
- `engine/learned_models.py` `LearnedFoldModel.respond`: 폴드 확률만 바꾸던 것을, 규칙 모델의 계속 기준을 옮겨 콜·레이즈 범위도 학습 폴드율에 맞게 바꿈(이분법 20번)
- `engine/behavior.py` `response_probs`, `engine/ev_engine.py` `FoldModel.respond`: `th_shift` 인자 추가(기본 0이라 규칙 모델은 그대로)
- `tests/test_scenarios.py`: `test_learned_fold_ranges_match_fold_rate`
- `config/default.yaml`: fold_model 주석
- `docs/report_notes.md` 5B.22, 7절

**추가**
- `results/sim-20261108-1607*-rq2fix-*.csv/.json`, `results/rq2fix-*.log`: 범위 규칙·학습 × 시드 2026·7 × 20,000핸드, 고친 학습 폴드

**확인**
- 진단(같은 카드 두 번, 10,000핸드 × 2시드): 학습 폴드일 때 콜 당한 뒤 예상 승률이 실제보다 플롭 0.08, 턴 0.17 높았음 → 고친 뒤 차이 줄어듦
- 테스트 9개 모두 통과
- 폴드 효과(학습 − 규칙, 올인 기대값) −10.2 ±15.1 → **+22.3 ±14.3**. 고친 것 − 고치기 전은 4개 실행 모두 플러스(+28 ~ +44)

**남은 일 / 주의**
- ~~새 시드 확인~~ 완료(아래 후속)
- ~~기본값 fold_model을 learned로 바꿀지 결정~~ 바꿈(아래 후속)

**후속: 새 시드 11 확인 (2026-11-08)**
- 추가: `results/sim-20261108-1735*-rq2fix-s11-*.csv/.json`, `results/rq2fix-s11-*.log` (4개 조합 × 20,000핸드)
- 변경: `docs/report_notes.md` 5B.22 끝에 새 시드 표, 7절
- 확인: 시드 11 폴드 효과 +40.5 ±19.8(혼자서도 유의), 세 시드 합침 **+28.3 ±11.6**. 범위 효과는 세 시드 +3.5 ±8.1로 유의하지 않음

**후속: 기본값을 학습 폴드 모델로 (2026-11-08)**
- 변경: `config/default.yaml` `fold_model: learned`(주석에 세 시드 결과), `docs/overview.md` 부품 표(범위·폴드 모두 학습이 기본값), `docs/report_notes.md` 5B.22 결정·7절
- 확인: 테스트 9개 통과, 기본 설정으로 불러오면 `LearnedFoldModel`이 쓰임
- 남은 일: `engine/config.py`의 코드 기본값은 range_model처럼 rule 그대로 둠(설정 파일 없이 쓸 때의 대체값). 학습 모델 파일이 없으면 규칙 모델로 자동 대체됨
- 기본값은 아직 rule

## 2026-11-08 · 장승우 · RQ2 올인 기대값(all-in EV) 추가, 학습 범위 모델 재현성 수정

**변경**
- `engine/game.py`: 팟 나누는 부분을 `_split`으로 분리(쇼다운이 그대로 씀), `allin_ev_net(seat, rng)` 추가 — 올인 뒤 자동으로 깐 보드를 모든 남은 카드(최대 1,000개 표본) 평균으로 바꾼 손익
- `scripts/simulate.py`: 핸드마다 올인 기대값도 모아 출력·JSON(`allin_ev_bb_per_100`, `allin_ev_ci95`)·CSV(`<정책>_allin_ev` 칸)에 넣음
- `scripts/train_range.py`: 보드 특징의 많은 무늬 고르기를 `max(sorted(set(...)))`로 — 개수가 같을 때 실행마다 다른 무늬를 골라 같은 시드도 결과가 달랐음
- `tests/test_scenarios.py`: `test_allin_ev_removes_runout_luck` (AA 대 KK 올인 기대값 57~71, 폴드한 자리는 실제 손익 그대로)
- `docs/report_notes.md` 5B.21, 7절

**추가**
- `results/sim-20261108-*-rq2ev-*.csv/.json`, `results/rq2ev-*.log`: 4개 조합 × 시드 2026·7 × 20,000핸드

**확인**
- 테스트 8개 모두 통과
- ± 약 30% 감소. 범위 학습 효과 +8.2 ±9.1 bb/100(두 시드 모두 플러스, 아직 0을 조금 포함). 폴드 학습 효과 −10.2 ±15.1(효과 없음)
- 해시를 다르게 두고 학습 범위·폴드·봇 150핸드 두 번 실행 → CSV 같음

**남은 일 / 주의**
- 위 학습 범위 실행 결과는 재현성 수정 전 것(동점 무늬 처리만 무작위). 필요하면 다시 실행
- 다음 후보: duplicate 방식이나 핸드 늘리기, 학습 폴드 모델이 손해 보는 이유 확인

## 2026-11-07 · 장승우 · RQ2 1차 시뮬레이션 (조합별 20,000핸드)

**변경**
- `scripts/simulate.py`: `--tag` 옵션(결과 파일 이름표, 동시 실행용), 진행 표시를 500핸드마다로
- `config/default.yaml`: fold_model 주석을 이번 결과로 고침
- `docs/report_notes.md` 5B.20

**추가**
- `results/sim-20261107-*-rq2-*.csv/.json`, `results/rq2-*.log`: 범위·폴드 4개 조합 + 팟 오즈 기준선, 학습 봇(성향 섞음) 상대 20,000핸드씩

**확인**
- 범위 모델 효과(학습 − 규칙) +24.4 ±16.9 bb/100: 0보다 확실히 위
- 폴드 모델 효과 −17.9 ±29.8: 구간 안, 성적을 올리지 못함
- 조합별 최고는 범위 학습 / 폴드 규칙 +10.2 ±30.4. 팟 오즈 기준선 −0.7 ±11.4와는 차이를 말할 수 없음

**확인 (2026-11-08 덧붙임: 시드 7로 20,000핸드 더, `results/sim-*-rq2s7-*`, `results/rq2s7-*.log`)**
- 범위 효과 시드 7 −9.2 ±16.4, 두 시드 합침 +7.6 ±11.8 → 시드 2026의 '확실'은 재현되지 않음
- 폴드 효과 합침 −13.7 ±20.5: 그대로 효과 없음

**남은 일 / 주의**
- bb/100은 큰 팟 몇 개에 좌우돼 흔들림이 큼 → all-in EV나 duplicate 방식 필요. 학습 폴드 모델이 손해 보는 이유(과대 예측 → 블러프 과다?) 확인

## 2026-11-07 · 장승우 · 학습 봇에 좌석 성향(타이트·루즈·공격적) 넣음

**변경**
- `engine/learned_models.py` LearnedBot: 좌석 성향과 강도를 받아 프로 모델의 폴드·벳/레이즈 확률을 기울인다(`STYLE_TILT`). make_bots가 좌석 설정을 넘긴다
- `engine/config.py` 주석, `engine/session.py`: 학습 봇 성향 표시 "프로(학습)·타이트" 식
- `config/default.yaml`, `app/static/app.js`: 학습 봇도 성향 설정을 쓴다는 설명
- `tests/test_scenarios.py` test_learned_bot_plays_legal_hands: 성향별로 폴드·공격 확률 순서 확인 추가
- `docs/report_notes.md` 5B.19, 5B.17 문구

**확인**
- 테스트 7개 통과
- 3,000핸드 통계: VPIP 타이트 0.18 / 기본 0.26 / 루즈 0.35 / 공격적 0.34, 플롭 이후 공격 빈도 공격적 0.53 (나머지 0.21~0.25)
- 1,200핸드: 규칙 폴드 모델은 상대 성향과 상관없이 0.68~0.72로 예측해서 성향별 오차가 약 0.10이다. 학습 폴드 모델은 상대마다 0.66~0.84로 다르게 보고 오차가 약 0.04다

**남은 일 / 주의**
- 성향 계수는 손으로 골랐다. 범위 모델이 성향을 따라가는지는 아직 재지 않았다

## 2026-11-07 · 장승우 · 학습 폴드 모델 프로 보정, 엔진이 폴드를 묻는 방식 고침

**추가**
- `scripts/calib_fold_pluribus.py`: Pluribus 프로가 베팅을 마주한 줄로 학습 폴드 모델 출력을 보정(a, c 두 숫자). 결과 `models/fold_pluribus_calib.json`

**변경**
- `engine/learned_models.py` LearnedFoldModel: 보정 파일이 있으면 적용. 상대 폴드 확률을 물을 때 나와 그 상대 사이에 행동하는 사람은 먼저 접었다고 history에 넣음 (전에는 그 사람들이 남아 있다고 봐서 폴드를 과대 예측)
- `docs/report_notes.md` 5B.18·7절, `docs/data_format.md`

**확인**
- 보정 전에도 프로 holdout에서 평균 예측 0.696 vs 실제 0.697로 맞았다. 보정 후 log-loss 0.553 → 0.551 (작음)
- 학습 봇 상대, 앞사람이 모두 접은 경우: 엔진 질문과 실제 상태 질문의 차이 0.04 → 0.01
- 폴드 = 학습인 4조합 모두 bb/100이 올랐다(학습 봇 상대 −232 → +16, −153 → −72 등). 95% 구간 안이다
- 테스트 7개 통과

**남은 일 / 주의**
- 학습 봇 상대 프리플롭에서 아직 폴드를 0.05쯤 높게 본다. 기본값은 폴드 = 규칙 그대로

## 2026-11-07 · 장승우 · 봇 모델(Pluribus 프로 흉내) 학습 후 엔진 봇으로 연결

**추가**
- `scripts/train_bot.py`: Pluribus bot_train 프로 줄로 5종류 행동(폴드 / 체크·콜 / 작은·중간·큰 벳·레이즈) LightGBM 학습. 핸드 단위 5조각 교차 검증으로 반복 횟수를 고르고 holdout 800핸드로 평가. 결과 `models/bot_lgbm.txt`, `bot_lgbm_report.json`
- `engine/learned_models.py` LearnedBot, make_bots: 모델 확률에서 행동을 뽑고, 베팅 크기는 묶음별 중앙값. 할 수 없는 행동은 체크·콜로 돌림
- `tests/test_scenarios.py` test_learned_bot_plays_legal_hands

**변경**
- `engine/config.py`, `config/default.yaml`: `bots.policy` (rule / learned, 기본 rule)
- `engine/session.py`, `scripts/simulate.py`, `app/main.py`: 봇을 make_bots로 만든다. 학습 봇이면 성향 표시는 "프로(학습)"
- `app/static/app.js`: 설정에 "봇 종류" 선택 추가
- `engine/bots.py`: 쓰지 않는 TorchBotPolicy 빈 틀 삭제
- `docs/report_notes.md` 5B.17·7절, `docs/overview.md`, `docs/data_format.md`

**확인**
- holdout log-loss 0.423 (정확도 83.0%). 빈도 기준선 0.937, 패 정보 없는 모델 0.733
- 테스트 7개 통과. 학습 봇끼리 1,000핸드의 스트리트별 행동 비율이 실제 프로와 비슷하다
- 학습 봇 상대 400핸드: 학습 폴드 모델은 여전히 폴드를 과대 예측(0.74 vs 0.69), 규칙 폴드 모델은 맞음(0.68 vs 0.69)

**남은 일 / 주의**
- 검증 방식(교차 검증 + holdout)은 내가 정했다. 팀 확인 필요
- 학습 봇은 좌석별 성향 설정을 무시한다 → 같은 날 해결(성향 넣음 항목 참고)

## 2026-11-07 · 장승우 · 상대 성향을 게임 중 실시간으로 세서 학습 모델에 넣음

**추가**
- `engine/learned_models.py` SeatStats: 좌석별 성향 9칸을 `build_fold_player.walk`와 같은 규칙으로 핸드가 끝날 때마다 센다. profile(좌석)은 학습 입력과 같은 6칸이다(평균은 처음 보는 사람 값으로 고정).
- `tests/test_scenarios.py` test_seat_stats_counts_like_training

**변경**
- `engine/learned_models.py`: 범위 모델·폴드 모델이 고정값 대신 SeatStats 성향을 넣는다. 규칙 범위 모델에도 stats를 붙여 규칙 범위+학습 폴드 조합에서도 센다.
- `engine/ev_engine.py`: 폴드 모델에 범위 모델의 stats를 넘긴다.
- `engine/session.py` 핸드 종료, `scripts/simulate.py` 핸드 끝: stats.add_hand 호출.
- `app/main.py`: 설정 변경으로 모델을 다시 만들 때 센 성향을 유지한다.
- `docs/report_notes.md` 5B.16절, 6절·7절 문구

**확인**
- 테스트 6개 통과. 웹 세션 4핸드에서 좌석별 판 수·VPIP·PFR이 핸드마다 늘었다.
- 400핸드 진단(엔진 bb/100, 올인 수, 봇 폴드 예측/실제): 학습/규칙 +105, 30번, 0.714/0.692. 규칙/학습 −210, 74번, 0.764/0.666. 학습/학습 −108, 76번, 0.775/0.687. 고정 성향일 때보다 폴드 과대 예측과 올인이 줄었다.

**남은 일 / 주의**
- 학습 폴드 모델은 여전히 봇 폴드를 높게 본다. 데모 기본값 폴드=규칙 유지.
- 좌석 = 같은 사람으로 본다. 나중에 좌석의 봇이나 사람이 바뀌는 기능이 생기면 그 좌석 통계를 지워야 한다.

## 2026-11-07 · 장승우 · 학습 범위·폴드 모델을 데모 엔진에 연결

**추가**
- `engine/learned_models.py`: LearnedRangeModel(상대의 최근 행동 → 범위 MLP 4개 평균 → 1,326 조합), LearnedFoldModel(LightGBM 폴드 확률, 콜/레이즈 비율은 규칙 모델), 설정에 따라 모델을 고르는 make_range_model·make_fold_model. 파일이나 패키지가 없으면 규칙 모델로 바뀐다.

**변경**
- `engine/config.py`, `config/default.yaml`: `analysis.range_model`, `analysis.fold_model`(rule | learned), `analysis.model_dir`(기본 `../DATASET/models`). 코드 기본값은 rule, default.yaml은 범위=learned·폴드=rule.
- `engine/session.py`, `scripts/simulate.py`: 범위 모델을 make_range_model로 만든다.
- `engine/ev_engine.py` analyze: 폴드 모델을 make_fold_model로 만든다.
- `app/main.py`: 설정을 바꾸면(재시작 없이) 범위 모델도 다시 만든다. `app/static/app.js`: 설정 패널에 두 모델 고르기 칸.
- `docs/report_notes.md` 5B.15절·7절

**확인**
- `tests/test_scenarios.py` 5개 통과. 웹 API로 15핸드(결정 83번)·사후 검증·설정 변경이 오류 없이 돌았다. 분석 1번에 약 0.06초.
- 시뮬레이션 400핸드(엔진 bb/100): 규칙/규칙 +235, 학습/규칙 +152, 규칙/학습 −252, 학습/학습 −192 (구간 ±260~400).
- 학습 폴드 모델은 데모 봇의 폴드를 0.79로 예측하지만 실제는 0.66이라 올인을 3배 더 고른다. 그래서 데모 기본값의 폴드는 규칙으로 두었다.
- LightGBM이 Windows 한글 경로 파일을 못 열어서 파일 내용을 읽어 넘기도록 했다.
- 실행은 `py -3.14`에서 했다(3.12에는 PyYAML이 없음).

**남은 일 / 주의**
- 상대 성향은 '처음 보는 사람' 값으로 고정이다. 세션 중 실시간으로 세지 않는다.
- 데모 봇은 규칙 모델과 같은 행동 함수로 움직여서, 봇 상대 성적으로는 학습 모델의 장점을 보기 어렵다. 사람 같은 상대(봇 모델)나 사람 실험에서 다시 비교해야 한다.
- 범위 교체의 효과는 400핸드로는 구간이 넓어 판단할 수 없다.

## 2026-11-07 · 장승우 · 학습 모델 vs 데모 엔진 규칙 모델 비교

**추가**
- `scripts/rule_baseline.py`: 결정 기록을 다시 돌려, 엔진의 HeuristicRangeModel·FoldModel과 같은 계산으로 규칙 범위와 폴드 확률을 만든다. 이를 학습 모델과 같은 데이터(Pluribus calib, HandHQ val)에서 채점한다.
- `DATASET/models/rule_baseline_report.json`, `rule_baseline_run.log`, `rule_range_*_P.npy`, `rule_fold_val.npz`

**변경**
- `docs/report_notes.md` 5B.14절·7절·부록, `docs/data_format.md`

**확인**
- 평가 줄이 모두 맞춰졌다(8,512 / 18,841). fold2_val 줄의 정답이 다시 돌린 기록과 모두 같았다.
- 범위(빈도표 대비 감소율): Pluribus calib에서 규칙 2.6%, 학습 8.4%(차이 +3.4~+8.4%p)다. HandHQ val에서 규칙 −0.2%, 학습 15.3%(차이 +13.8~+17.2%p)다.
- 폴드(HandHQ val 63,268줄): 규칙 log-loss 0.644 / AUC 0.627, LightGBM 0.533 / 0.734다(차이 −0.116~−0.107).
- 처음 실행에서 폴드 차이 구간을 줄 수가 아니라 핸드 수로 나누는 버그가 있었고, 고쳐서 다시 냈다.

**남은 일 / 주의**
- 규칙 온도(0.09) 등은 엔진 기본값 그대로이고 조정하지 않았다.
- 결과상 엔진의 규칙 모델을 학습 모델로 바꿀 근거가 생겼다(엔진 연결 작업).

## 2026-11-06 · 장승우 · RQ1 최종 평가 (rq1_eval 1회, 본 결과 8.6%)

**추가**
- `scripts/eval_rq1.py`: rq1_eval에서 기준선 3개, 조정 전 모델, 본 결과(`_cal` 4개 평균), 추가 실험(bot_train 4개 평균)을 채점한다. 핸드 단위 부트스트랩 95% 구간을 낸다. 결과 파일이 이미 있으면 다시 채점하지 않는다.
- `DATASET/models/rq1_eval_report.json`, `rq1_eval_run.log`

**변경**
- `docs/report_notes.md` 5B.13절·7절·부록, `docs/data_format.md`

**확인** (3,560핸드, 판단 쌍 28,299개, 빈도표 detail 대비 감소율)
- 본 결과 **8.6% (95% 구간 7.5~9.8%)**, 추가 실험 9.2% (8.0~10.4%), 조정 전 6.8%
- 교차 검증(8.4% / 8.9%)과 거의 같다. 목표 15%에는 못 미친다.
- 평가 핸드가 4,000이 아니라 3,560인 이유: 빠진 440핸드는 모두 폴드 말고 다른 행동이 하나도 없는 핸드(모두 폴드 → 빅블라인드 승)다. 평가할 결정이 없어 원래 빠지는 것이고 오류가 아니다. range_calib도 같다(2,000 → 1,790).

**남은 일 / 주의**
- rq1_eval은 이제 다 썼다. 범위 모델을 더 고치면 이 점수는 최종 점수로 쓸 수 없다.
- LLM 단독 기준선은 아직 없다.

## 2026-11-06 · 장승우 · 범위 모델을 기획서 방식(range_calib만)으로 다시 학습 (본 결과 8.4%)

**추가**
- 모델 파일 (`DATASET/models/`): `range_mlp_p_fteq_cal.pt`(λ 30), `_cal_s1.pt`, `_cal_s2.pt`, `range_mlp_ph_fteq_cal.pt`(λ 10) 와 각각의 `_report.json`·`_run.log`·`_cvP.npy`
- `DATASET/models/range_ens_cal_report.json`: 위 4개의 묶음별 점수

**변경**
- `scripts/ft_range_eq.py`: `--calib-only`를 추가했다. bot_train 줄을 빼고 range_calib만 쓴다. 파일 이름 끝에 `_cal`이 붙는다.
- `scripts/ens_range.py`: 결과 파일 이름을 `--out`으로 바꿀 수 있게 했다(기본은 그대로 `range_ens_report.json`).
- 이유: 기획서에서 bot_train은 봇 모델용이다. 5B.8~5B.11은 범위 모델에 bot_train 80%를 썼으므로, 기획서 방식을 본 결과로, bot_train 추가를 추가 실험으로 나눈다.
- `docs/report_notes.md` 5B.12절, 7절, 부록 / `docs/data_format.md`를 고쳤다.

**확인** (Pluribus calib 교차 검증, 빈도표 detail 대비 감소율)
- range_calib만, λ 0 / 3 / 10 / 30 = 7.7 / 7.8 / 7.9 / 8.1%
- 하나씩 7.9~8.1%, **4개 평균 8.4%** (bot_train 추가판 8.9%보다 0.5%p 낮음)

**남은 일 / 주의**
- 본 결과 후보 = `_cal` 4개 평균, 추가 실험 = `_cal` 없는 4개 평균. rq1_eval은 아직 채점하지 않았다(채점 때 두 묶음을 함께 1회).
- 팀에 "bot_train 80%는 추가 실험에만 썼다"를 알려야 한다.

## 2026-11-06 · 장승우 · 범위 모델 4개 평균 내기 (Pluribus 8.9%)

**추가**
- `scripts/ens_range.py`: 교차 검증 예측(`*_cvP.npy`)을 평균 내고, 가능한 모든 묶음을 Pluribus calib에서 채점한다.
  - 결과 파일: `DATASET/models/range_ens_report.json`, `range_ens_run.log`
- 모델 파일 (`DATASET/models/`, 모두 λ = 10):
  - `range_mlp_p_fteq_s1.pt`, `range_mlp_p_fteq_s2.pt` (시드만 다름)
  - `range_mlp_ph_fteq.pt` (`_ph`에서 시작, 73칸 입력)
  - 각각의 `_report.json`·`_run.log`·`_cvP.npy`

**변경**
- `scripts/ft_range_eq.py`: `--lams`, `--seed`를 추가했다. 시드가 2026이 아니면 파일 이름 끝에 `_s{시드}`가 붙는다. 최선 λ의 교차 검증 예측을 `_cvP.npy`로 저장한다.
- `range_mlp_p_fteq.pt`와 그 보고서는 다시 실행한 값으로 바뀌었다(λ = 10이 8.5% → 8.8%, 실행마다 생기는 흔들림).
- `docs/report_notes.md` 5B.10에 다시 실행한 값을 덧붙이고 5B.11절을 새로 썼다. `docs/data_format.md`도 고쳤다.

**확인** (Pluribus calib 교차 검증, 빈도표 detail 대비 감소율)
- `_p` 하나씩: 8.4~8.8%. 시드 3개를 평균 내도 8.6%라 효과가 없었다.
- `_ph` 하나: 8.0%.
- `_p` + `_ph`: 8.8~8.9%.
- **4개 모두 평균: 8.9%** (플롭 4.1%, 리버 12.8%, log-loss 3.058).

**남은 일 / 주의**
- 최종 범위 모델 후보는 4개 평균이다. rq1_eval 채점 때는 `_p` 3개(59칸)와 `_ph`(73칸)의 확률을 각각 낸 뒤 평균한다. rq1_eval은 아직 채점하지 않았다.

## 2026-11-06 · 장승우 · 범위 모델 미세 조정에 승률 오차 손실 추가 (Pluribus 8.5%)

**추가**
- `scripts/ft_range_eq.py`: 미세 조정 손실 = 교차 엔트로피 + λ·(추정 승률 − 실제 승률)². 승률 부분은 `pluribus_calib.npz`의 학습 조각 쌍으로 계산한다. λ 0·3·10·30을 range_calib 5조각 교차 검증으로 비교한다. rq1_eval은 보지 않았다.
- 모델 파일(`DATASET/models/`): `range_mlp_p_fteq.pt`(λ = 10, 59칸 입력), `range_mlp_p_fteq_report.json`, `range_mlp_p_fteq_run.log`.

**변경**
- `scripts/calib_range.py`: 입력 칸을 늘리는 부분을 `widen()` 함수로 뺐다(`finetune()`과 새 스크립트가 같이 씀, 동작은 같음).
- `docs/report_notes.md` 5B.10절, `docs/data_format.md`.

**확인** (Pluribus calib 교차 검증, 빈도표 detail 대비 감소율)

| λ | 전체 | 플롭 | 리버 | 쇼다운 O | 쇼다운 X |
|---|---|---|---|---|---|
| 0 (5B.8 방식) | 8.1% | 3.5% | 11.1% | 6.9% | 9.0% |
| 3 | 8.4% | 3.6% | 11.8% | 7.6% | 9.0% |
| **10** | **8.5%** | 3.9% | 12.3% | 8.1% | 8.9% |
| 30 | 8.4% | 3.9% | 12.2% | 8.1% | 8.6% |

**남은 일 / 주의**
- 개선은 0.4%p로 작다. 최종 범위 모델 후보는 `range_mlp_p_fteq.pt`로 바꾼다(입력은 `_ftbot`과 같이 끝에 `pluribus_flag()` 1칸). rq1_eval은 아직 채점하지 않았다.

## 2026-11-06 · 장승우 · 보드에 맞춘 조합(1,326개) 단위 범위 모델 시도 (효과 없음, 쓰지 않음)

**추가**
- `scripts/range_combo.py`: 기존 169 유형 MLP 위에 '조합 × 보드' 특징 φ(족보 9칸·드로우·강도 백분위 p, p²)와 새 층 u를 붙여 조합 단위 확률을 낸다. u가 0이면 기존 모델과 같다(시작 RMSE 0.2026 assert).
  - HandHQ train 150만 줄로 이어 학습 → HandHQ val·Pluribus calib 채점 → Pluribus 5조각 교차 검증 미세 조정.
  - `--freeze`: 기존 MLP는 고정하고 u만 학습 (파일 이름 끝 `_fz`).
- 모델 파일(`DATASET/models/`): `range_mlp_pc.pt`, `range_mlp_pc_ft.pt`, `range_mlp_pc_report.json`, `range_mlp_pc_run.log`와 같은 이름의 `_fz` 판.

**변경**
- `scripts/build_range_eval.py`: `score()`가 (줄 수, 1326) 조합 확률도 받는다. 169 유형 확률은 예전과 같게 처리한다.
- `docs/report_notes.md` 5B.9절, `docs/data_format.md`.

**확인** (빈도표 detail 대비 제곱 오차 감소율)

| 모델 | HandHQ val | Pluribus 보정 없음 | Pluribus 미세 조정 |
|---|---|---|---|
| range_mlp_p (기존) | 15.2% | 6.1% | 8.3% (ftbot) |
| 조합 모델 | 13.0% | 4.5% | 7.3% |
| 조합 모델, 몸통 고정 | 12.6% | 4.3% | 7.2% |

- 플롭 이후 모든 스트리트에서 나빠졌다(Pluribus 플롭 0.2% → −3.1%). 몸통을 고정해도 같으므로 보드 특징 층 자체가 원인이다.
- 처음 시험 실행에서 패를 행동한 사람 번호(actor)로 찾다가 오류가 났다. 패 목록은 포지션(SB, BB, UTG…) 순서라 표의 `pos` 칸으로 찾게 고쳤다(정답 조합의 유형 = 표의 유형 assert 통과).

**남은 일 / 주의**
- 이 모델은 쓰지 않는다. 최종 범위 모델 후보는 그대로 `range_mlp_p_ftbot.pt`. rq1_eval은 아직 채점하지 않았다.
- 이유 추정: 쇼다운 패만으로 조합 단위를 학습하면 강한 조합 쪽 치우침을 더 강하게 배운다.

## 2026-11-06 · 장승우 · 범위 모델 미세 조정에 Pluribus bot_train 핸드 추가 (Pluribus 8.3%)

**추가**
- `scripts/ft_range_bot.py`: bot_train 핸드를 더해 범위 모델을 미세 조정하고, range_calib 5조각 교차 검증으로 비교한다.
  - **봇 평가용 떼어 두기:** bot_train 4,000핸드 중 20%(800핸드, 시드 2026)는 봇 모델 평가용이라 여기서 쓰지 않는다. 목록은 `DATASET/processed/tables/pluribus_bot_holdout.csv`. **봇 모델(B)은 이 800핸드로 평가해야 한다.**
  - 나머지 80%(결정 줄 13,899개)를 range_calib과 함께 학습에 쓴다. rq1_eval은 보지 않았다.
  - '행동한 사람이 Pluribus AI인가'(is_pluribus) 1칸을 입력 끝에 붙이는 방식도 비교했다. `pluribus_flag()`로 평가 입력에 같은 칸을 붙인다.
- 모델 파일: `range_mlp_p_ftbot.pt`(59칸 입력 = 58칸 + is_pluribus), `range_mlp_p_ftbot_report.json`, `range_mlp_p_ftbot_run.log`.

**변경**
- `scripts/calib_range.py`: `calib_rows()`에 분할 선택(`splits`)과 is_pluribus 칸(`flag`)을 추가했다. `finetune()`은 입력 칸이 늘면 첫 층에 0 가중치를 붙여 시작한다(시작 출력은 원래 모델과 같음).
- `docs/report_notes.md` 5B.8절, `docs/data_format.md`.

**확인** (Pluribus calib 교차 검증, 빈도표 detail 대비 제곱 오차 감소율)

| 방식 | 전체 | 프리플롭 | 플롭 | 턴 | 리버 | 쇼다운 O | 쇼다운 X |
|---|---|---|---|---|---|---|---|
| range_calib만 (다시 실행) | 7.8% | 9.0% | 2.9% | 7.1% | 11.7% | 7.0% | 8.4% |
| + bot_fit | 8.1% | 9.5% | 3.7% | 7.7% | 11.1% | 6.8% | 9.1% |
| + bot_fit + is_pluribus | 8.0% | 9.5% | 3.7% | 7.7% | 11.0% | 6.8% | 9.1% |
| + bot_fit + is_pluribus, 8 에포크 | **8.3%** | 9.8% | 3.9% | 7.9% | 11.2% | 6.9% | 9.4% |

**남은 일 / 주의**
- 데이터를 2.6배로 늘렸는데 0.5%p만 늘었다. is_pluribus 칸은 효과가 없다. Pluribus 15%는 이 방향으로는 어렵다.
- 최종 범위 모델 후보는 `range_mlp_p_ftbot.pt`. rq1_eval 채점 때 입력 끝에 `pluribus_flag()` 1칸을 붙여야 한다. 아직 채점하지 않았다.
- 팀에 알릴 것: 봇 모델 평가는 `pluribus_bot_holdout.csv` 800핸드로 한다(범위 모델이 나머지 bot_train 패를 봤기 때문).

## 2026-11-06 · 장승우 · 범위 모델에 '이번 핸드에서 한 행동' 14칸 추가

**추가**
- `scripts/build_range_player.py`: `hist_feats()`와 HIST 14칸. 행동한 사람이 이번 핸드에서 지금 행동 전까지 한 행동이다.
  - 스트리트마다 체크·콜·벳/레이즈 횟수(12칸), 프리플롭 마지막 레이즈가 몇 번째 레이즈인지, 프리플롭 마지막 콜 때 앞 레이즈 수(2칸).
  - `history` 문자열에서 센다. 자체 검사(assert) 4개를 넣었다. `range2_*.csv`를 다시 만들었다(줄 수 같음, 24칸).
- `scripts/train_range.py --hist`: HIST 칸을 입력에 붙인다. `--player --hist`면 72칸, 모델 이름은 `range_mlp_ph`.
- 모델 파일(`DATASET/models/`): `range_mlp_ph.pt`, `range_mlp_ph_report.json`, `range_mlp_ph_run.log`, `range_mlp_ph_ft.pt`, `range_mlp_ph_calib.json`, `range_mlp_ph_calib_report.json`, `range_mlp_ph_calib_run.log`.

**변경**
- `scripts/train_range.py`: 성향·HIST 칸을 `extra_cols()` 하나로 고르게 했다. 보고서 json을 utf-8로 저장한다(전에는 윈도우 기본 cp949라 다른 스크립트에서 읽을 때 깨졌다).
- `scripts/calib_range.py`: 모델 이름 끝(`_p`, `_ph`)을 보고 같은 입력 칸을 쓰게 했다.
- `docs/report_notes.md` 5B.7절, `docs/data_format.md` HIST 칸 설명.

**확인** (빈도표 detail 대비 제곱 오차 감소율)

| 모델 | HandHQ val | Pluribus 보정 없음 | Pluribus 온도 | Pluribus 미세 조정 |
|---|---|---|---|---|
| 성향만 (`_p`) | 15.2% | 6.1% | 6.8% | 7.7% |
| 성향 + 이번 핸드 행동 (`_ph`) | **16.5%** | 6.6% | 7.2% | 7.6% |

**남은 일 / 주의**
- HandHQ는 좋아졌지만 Pluribus는 미세 조정 후 거의 같다(7.6% vs 7.7%). 최종 모델은 그대로 `range_mlp_p_ft.pt`로 둔다.
- 다음 후보: Pluribus bot_train으로 미세 조정 + Pluribus 표시 칸 (팀과 상의).

## 2026-11-06 · 장승우 · 범위 모델 Pluribus 보정과 쇼다운 편향 비교

**추가**
- `scripts/calib_range.py`: Pluribus range_calib(모든 패 공개)로 성향 포함 범위 모델을 보정한다.
  - 두 방식을 비교한다. 출력만 고치기(온도 T, 169 유형별 보정값 b)와 미세 조정(모델 전체를 lr 1e-4로 4 에포크 더 학습)이다.
  - range_calib 2,000핸드를 핸드 단위 5조각으로 나눠 교차 검증한다. 그래서 지금까지의 pluribus_calib 점수와 같은 줄로 비교할 수 있다.
  - 쇼다운까지 간 사람과 아닌 사람을 나눠서도 채점한다.
- 모델 파일(`DATASET/models/`): `range_mlp_p_ft.pt`(최종 보정 모델), `range_mlp_p_calib.json`(출력 고치기 값), `range_mlp_p_calib_report.json`, `range_mlp_p_calib_run.log`.

**변경**
- `docs/report_notes.md`: 5B.6절(보정, 쇼다운 편향)을 추가하고 다음 단계와 재현 명령을 고쳤다.
- `docs/data_format.md`: 보정 모델 파일 설명을 추가했다.

**확인** (Pluribus calib 교차 검증, 빈도표 detail 대비 제곱 오차 감소율)

| 방식 | 전체 | 프리플롭 | 플롭 | 턴 | 리버 | 쇼다운 O | 쇼다운 X | ECE |
|---|---|---|---|---|---|---|---|---|
| 보정 없음 | 6.1% | 5.4% | 0.1% | 6.8% | 10.9% | 7.0% | 5.3% | 0.015 |
| 온도만 (T 1.24) | 6.8% | 7.2% | 2.0% | 7.1% | 10.4% | 6.3% | 7.2% | 0.004 |
| **미세 조정** | **7.7%** | 9.0% | 2.8% | 7.1% | 11.4% | 6.7% | 8.4% | 0.008 |

- 미세 조정 설정(lr, 에포크, 전체/마지막 층 16가지)도 같은 교차 검증으로 비교해 골랐다.

**남은 일 / 주의**
- Pluribus는 보정 후에도 7.7%로 목표(15%)와 멀다. 쇼다운 편향은 작았다(아래 report_notes 5B.6 해석).
- rq1_eval 최종 평가는 `range_mlp_p_ft.pt`로 한 번만 한다. 아직 보지 않았다.

## 2026-11-06 · 장승우 · 범위 모델에 상대 성향 6칸 추가 (HandHQ val 15.2% 감소)

**추가**
- `scripts/build_range_player.py`: 패가 보이는 줄마다 행동한 사람의 성향 6칸을 계산해 `tables/range2_{pluribus,train,val,test}.csv`에 쓴다.
  - 6칸: p_hands, p_vpip, p_pfr, p_f2b_pre, p_f2b_post, p_agg.
  - 폴드 모델과 같은 방식이다. 앞 핸드의 행동만 세고, 공개된 패는 쓰지 않는다.
  - 줄 수: pluribus 91,356 / train 4,674,670 / val 1,005,124 / test 1,004,847 (range 표와 같다).
- `scripts/train_range.py`:
  - `--player`: 입력에 성향 6칸을 붙인다(58칸). 캐시는 `range_{split}_in_p.npz`, 모델은 `range_mlp_p.pt`.
  - `--eval-only`: 다시 학습하지 않고 저장된 `.pt`로 채점만 한다. 최종 평가 때도 쓴다.

**변경**
- `scripts/build_fold_player.py`: 성향 세는 부분을 `walk()`, `site_prefix()`로 떼어 범위 모델과 같이 쓰게 했다. 결과는 바뀌지 않는다.
- `scripts/train_range.py`: 평가 세트 줄과 성향 표 줄을 짝지을 때 팟 값을 float32로 맞춰 비교한다. 반올림으로 비교하면 23.825 같은 값이 어긋났다.
- `docs/report_notes.md`: 5B.5절(성향 특징)을 추가하고 다음 단계와 재현 명령을 고쳤다.
- `docs/data_format.md`: range2 표, `_p` 캐시와 모델 설명을 추가했다.

**확인**
- `build_fold_player.py` 리팩터링 전후로 처음 300만 결정의 fold2 val/train/test 줄이 기존 파일과 모두 같았다.
- `range2_{split}.csv`는 `range_{split}.csv`와 줄 수, hand_id 순서가 같다(assert).
- 승률 RMSE와 빈도표 detail 대비 제곱 오차 감소율 (val)

| 세트 | 빈도표 detail | MLP (1차) | MLP + 성향 |
|---|---|---|---|
| HandHQ val | 0.280 | 0.261 (13.3%) | **0.258 (15.2%)** |
| Pluribus calib | 0.209 | 0.203 (5.4%) | **0.203 (6.1%)** |

**남은 일 / 주의**
- HandHQ val은 목표인 15%를 겨우 넘었다. Pluribus는 6.1%로 아직 멀다. 특히 플롭은 0.2%다.
- 다음 단계는 Pluribus range_calib 보정과 쇼다운 편향 비교다.
- rq1_eval(최종 평가)은 아직 보지 않았다.

## 2026-11-05 · 장승우 · 범위 모델(RQ1) 1차 학습 (MLP, 보드 입력)

**추가**
- `scripts/train_range.py`: 상황, 상대 행동, 보드를 넣으면 상대 패 169 유형 확률을 내는 모델을 학습하고 채점한다.
  - MLP와 LightGBM 중에서 고른다.
  - 학습 데이터는 HandHQ train 쇼다운 줄이고 폴드 줄은 뺀다.
  - 보드는 랭크별 장수와 플러시 무늬의 랭크로 넣는다.
  - 처음 실행할 때 `tables/range_{train,val}_in.npz` 입력 캐시를 만든다.
- 모델 파일(`DATASET/models/`): `range_mlp.pt`, `range_lgbm_500k.txt`, 각 `_report.json`, `range_mlp_run.log`, `range_lgbm_run.log`.

**변경**
- `docs/data_format.md`: 범위 모델 파일과 입력 캐시 52칸 설명을 추가했다.
- `docs/report_notes.md`: 5B.4절(1차 범위 모델의 설정, 결과, 해석)을 추가했다. 다음 단계와 재현 명령도 고쳤다.

**확인**
- 보드 인코딩: 예시 3개(빈 보드, AsKs7d, 2h2d2c9h)가 손으로 계산한 값과 같았다. 보드 장수가 `n_board`와 같은지 assert로 확인했다.
- 승률 RMSE와 빈도표 detail 대비 제곱 오차 감소율 (val)

| 세트 | 빈도표 detail | LightGBM 50만 | MLP 전체 |
|---|---|---|---|
| HandHQ val | 0.280 | 0.271 (6.1%) | **0.261 (13.3%)** |
| Pluribus calib | 0.209 | 0.204 (4.8%) | **0.203 (5.4%)** |

**남은 일 / 주의**
- 목표인 15% 감소에는 아직 못 미친다. 다음 단계는 다음과 같다.
  - 상대 성향 특징을 추가한다.
  - Pluribus range_calib으로 보정하고 쇼다운 편향을 비교한다.
- Pluribus 플롭은 빈도표와 비슷하다(−0.5%). AI가 섞인 테이블과 쇼다운 편향 때문인지 확인해야 한다.
- rq1_eval(최종 평가)은 아직 보지 않았다.

## 2026-11-05 · 장승우 · 범위 모델(RQ1) 평가 세트와 빈도표 기준선

**추가**
- `engine/fasteval.py`: numpy 표 조회 족보 계산기다. 설치 패키지는 없다.
  - `score()`: 여러 패의 점수를 한꺼번에 낸다. `evaluate()`와 같은 값이다.
  - `equity_vs_combos()`: 내 패가 상대 1,326 조합 각각에 대해 갖는 헤즈업 승률이다.
  - `board_classes()`: 조합별 족보 분류(4.1(5))다. `classify()`와 같은 규칙이다.
  - `python -m engine.fasteval`로 자체 검사를 돌린다.
- `scripts/build_range_eval.py`: RQ1 평가 세트를 만든다(Pluribus calib·eval, HandHQ val 쇼다운 5,000핸드, 약 40분). 채점 함수 `score()`·`summarize()`도 들어 있다. 평가 정의는 `docs/report_notes.md` 5B.1에 있다.
- `scripts/range_baseline.py`: 균등 분포와 빈도표 2종(basic, detail)을 만들고 val에서 채점한다.

**변경**
- `docs/data_format.md`: 범위 평가 세트(npz) 칸과 빈도표 파일 설명을 추가했다.
- `docs/report_notes.md`: 5B절(범위 모델 평가 방법, 기준선 결과)을 추가했다. 한계와 재현 명령도 덧붙였다.

**확인**
- 빠른 계산기: 점수가 무작위 5·6·7장 각 2만 개에서 `evaluate()`와 모두 같았다. 족보 분류는 보드 300개에서 `classify()`와 같았다. 승률은 플롭 전수 기준 `true_equity()`와 차이가 0이었다.
- 기준선 승률 RMSE(val)

| 세트 | 균등 | 빈도표 basic | 빈도표 detail |
|---|---|---|---|
| HandHQ val | 0.309 | 0.290 | **0.280** |
| Pluribus calib | 0.240 | 0.214 | **0.209** |

- 공식 빈도표 기준선은 detail이다. 목표는 승률 제곱 오차를 15% 이상 줄이는 것이고, HandHQ val 기준 RMSE 0.258 이하다.

**남은 일 / 주의**
- `pluribus_eval.npz`(rq1_eval)는 최종 평가 때 한 번만 채점한다.
- Pluribus calib는 보정 학습에도 쓰므로, 모델을 고를 때는 HandHQ val을 기본으로 쓴다.
- 다음 단계는 169 유형 다중 분류 모델이다. 보드 특징을 넣고 LightGBM과 MLP를 비교한다.

## 2026-11-05 · 장승우 · 폴드 모델 최종 학습·test 평가, 보고서용 기록 문서 추가

**추가**
- `docs/report_notes.md`: 보고서·발표용 기록이다. 데이터, 전처리 결정, 분할, 특징, 지표를 고른 이유, 폴드 모델 실험 전체(기준선 → MLP 비교 → 튜닝 → 성향 특징 → 최종 test), 한계, 재현 명령을 한 곳에 모았다. **앞으로 실험할 때마다 이 문서도 같이 갱신한다.**

**변경**
- `scripts/train_fold_player.py`: 두 옵션을 추가했다.
  - `--n 0`: train 전체로 학습한다.
  - `--test`: val 대신 test 전체로 점수를 낸다. 출력 파일 이름에 `_final`이 붙는다.
  - 리포트에 트리 수와 평가 데이터 이름을 넣었다.
- `docs/data_format.md`: 최종 폴드 모델 파일 설명 추가.
- `CLAUDE.md`: "실험·결정·결과는 `report_notes.md`에도 덧붙인다" 규칙 추가.

**확인** (test 6,355,148줄, 1회만 평가, 학습 26,669,048줄, 약 1시간 50분)

| 그룹 | log-loss 지금 → 성향 | AUC | 정확도 | ECE |
|---|---|---|---|---|
| 전체 | 0.5574 → **0.5304** | 0.692 → **0.739** | 72.7% → **74.3%** | 0.0007 → 0.0009 |
| 처음 보는 사람 | 0.5543 → 0.5275 | 0.693 → 0.739 | 73.0% → 74.5% | 0.0033 → 0.0020 |
| 본 판 0판 | 0.6374 → 0.6138 | 0.691 → 0.705 | 64.3% → 65.8% | 0.0712 → 0.0063 |

- val 결과와 거의 같아서 val에 과하게 맞춘 흔적은 없다. 모든 그룹에서 차이의 95% 구간이 0을 걸치지 않는다.
- 평균 폴드율 기준선(test log-loss 0.6141) 대비 log-loss가 13.6% 줄었다.
- 트리 수는 지금 모델 1,840개, 성향 모델 3,915개다.

**남은 일 / 주의**
- 폴드 모델은 `fold_lgbm_player_final.txt`로 확정한다. test는 이제 다시 보지 않는다.
- 칸별로 빼 보는 실험(ablation)은 아직 하지 않았다. 필요하면 val로만 한다.
- 다음은 범위 모델의 빈도표 기준선이다.

## 2026-11-05 · 장승우 · 폴드 모델에 상대 성향·사이트·판돈 특징 추가

**추가**
- `scripts/build_fold_player.py`: `fold_*.csv`와 같은 줄에 상대 성향 등 12칸을 붙인 `fold2_{train,val,test}.csv`를 만든다(약 20분).
  - 붙는 칸: 사이트, 판돈, 행동하는 사람의 판 수·VPIP·PFR·벳 마주쳤을 때 폴드율(프리플롭/이후)·공격 비율, 베팅한 사람의 판 수·PFR·공격 비율, `new_player`.
  - 성향은 앞선 핸드만으로 세고, 한 핸드의 행동은 그 핸드가 끝난 뒤 통계에 더한다. 그래서 어떤 줄도 자기 정답을 보지 않는다.
  - 판 수가 적으면 전체 평균 쪽으로 당긴다(가상 10판).
- `scripts/train_fold_player.py`: 같은 300만 줄로 LightGBM을 두 개 학습해 비교한다. 하나는 지금 특징만 쓰고, 다른 하나는 성향 특징을 더한다(설정은 `tune_fold.py` 최고 설정). 결과는 `DATASET/models/fold_lgbm_player.txt`, `fold_player_report.json`, `fold_player_run.log`.
  - '처음 보는 사람' 평가: 플레이어의 10%를 md5로 떼어 `new_player=1`로 표시하고, 두 모델 모두 이 사람들의 줄을 빼고 학습했다. val에서 이들만 따로 점수를 낸다.
  - 본 판 수 구간(0, 1~10, 11~100, 101+)별 점수도 낸다.

**변경**
- `docs/data_format.md`: `fold2` 표 칸 설명 추가.

**확인**
- HandHQ 익명 ID는 핸드끼리 이어진다. 핸드 100만 개에 플레이어 4.7만 명이 있고, 좌석의 86%가 100판 이상 친 플레이어다. 전체 플레이어는 20.4만 명이다.
- `fold2` 줄 수는 `fold`와 같다(train 29,665,930 / val 6,356,600 / test 6,355,148).
- 결과 (점수용 val 536만 줄):

| 그룹 | 줄 수 | log-loss 지금 → 성향 | AUC 지금 → 성향 | 정확도 지금 → 성향 | ECE 지금 → 성향 |
|---|---|---|---|---|---|
| 전체 | 536만 | 0.5585 → **0.5326** | 0.690 → **0.736** | 72.7% → **74.1%** | 0.0006 → 0.0009 |
| 처음 보는 사람 (학습에 없음) | 54만 | 0.5559 → 0.5300 | 0.692 → 0.737 | 72.9% → 74.3% | 0.0032 → 0.0017 |
| 본 판 0판 | 3.2만 | 0.6449 → 0.6215 | 0.683 → 0.694 | 63.5% → 64.9% | 0.0771 → 0.0063 |
| 1~10판 | 26만 | 0.6387 → 0.6100 | 0.681 → 0.710 | 64.4% → 66.3% | 0.0691 → 0.0049 |
| 11~100판 | 98만 | 0.6286 → 0.5854 | 0.677 → 0.734 | 65.7% → 68.9% | 0.0578 → 0.0021 |
| 101판+ | 409만 | 0.5360 → 0.5143 | 0.683 → 0.724 | 74.9% → 75.9% | 0.0193 → 0.0010 |

- 모든 그룹에서 좋아졌고, 차이의 95% 구간이 모두 0을 걸치지 않는다.
- 처음 보는 사람도 아는 사람과 같은 폭(log-loss −0.026)으로 좋아졌다. 모델이 사람을 외운 게 아니라 "성향 숫자 → 폴드" 규칙을 배웠다는 뜻이다.
- 기존 모델은 판 수가 적은 사람의 폴드를 과대 예측했다(0판 ECE 0.077). 판 수가 적은 사람은 덜 접는다. 성향 모델은 이것도 바로잡았다.
- 중요 특징 1위가 `p_f2b_pre`(그 사람의 프리플롭 폴드율)로 바뀌었다.

**남은 일 / 주의**
- 0판 그룹이 좋아진 것은 성향보다 사이트·판돈·"판 수가 0"이라는 정보 덕일 수 있다. 칸별로 빼 보는 실험(ablation)은 하지 않았다.
- 성향 계산 순서는 CSV 순서다. 같은 사이트의 다른 판돈 폴더끼리는 실제 시간 순서가 아닐 수 있다.
- 데모·봇에서 쓰려면 게임 중에 플레이어별 통계를 같은 방식으로 세야 한다(`build_fold_player.py`의 `profile()`).
- 다음은 이 특징으로 train 전체를 학습한 뒤 test를 한 번 평가하는 것이다. 범위·봇 모델에도 같은 특징을 붙일 수 있다.

## 2026-11-04 · 장승우 · 폴드 모델 설정 비교 (LightGBM 10개, MLP 8개)

**추가**
- `scripts/tune_fold.py`: 같은 300만 줄로 LightGBM 10개, MLP 8개 설정을 학습한다. MLP 상위 2개 설정은 시드를 바꿔 2번씩 더 돌린다. 결과는 `DATASET/models/fold_tune.json`, `fold_tune_run.log`에 저장한다.
  - val을 둘로 나눴다. 100만 줄은 조기 종료에만 쓰고, 나머지 536만 줄로만 점수를 매긴다(설정을 많이 돌리면 val에 우연히 맞춘 설정이 뽑힐 수 있어서).
  - 최고 LightGBM과 최고 MLP는 같은 줄끼리 log-loss 차이를 비교하고 95% 구간을 낸다.

**변경**
- `scripts/train_fold_mlp.py`: 학습 반복을 `fit()` 함수로 분리하고, 층 크기·드롭아웃·배치 크기를 설정할 수 있게 했다. 기본값은 그대로라 결과가 같다(작은 표본에서 에폭별 val 점수가 바꾸기 전과 같음).

**확인** (점수용 val 536만 줄, 전체 약 1시간)

| 모델 | 설정 수 | log-loss 범위 | AUC | ECE | 1개 학습 시간 |
|---|---|---|---|---|---|
| LightGBM | 10 | 0.55849 ~ 0.55874 | 0.6900 ~ 0.6902 | 0.0005 ~ 0.0011 | 43 ~ 107초 |
| MLP | 8 | 0.55906 ~ 0.55987 | 0.6880 ~ 0.6891 | 0.0009 ~ 0.0030 | 48 ~ 856초 |

- LightGBM은 설정을 바꿔도 거의 같다(최고와 최저 차이 0.00025). 최고 설정은 `num_leaves=127, min_child_samples=200, colsample_bytree=0.8, reg_lambda=10`이다.
- MLP는 학습률 0.003이 시드에 따라 흔들렸다(0.55906 / 0.56061 / 0.55908). 512-512-256은 시드 3개 모두 0.5591로 안정적이었다.
- 최고 LightGBM − 최고 MLP log-loss = −0.00057, 95% 구간 [−0.00061, −0.00052]. 구간이 0을 걸치지 않아 LightGBM이 낫다는 것은 우연이 아니다. 다만 크기는 아주 작다.
- LightGBM 10개 설정 모두가 MLP 8개 설정 모두보다 좋았다.

**남은 일 / 주의**
- 폴드 모델은 LightGBM으로 정한다. 근거는 점수가 조금 더 좋고, 학습이 빠르고, 확률이 더 정확(ECE)하며, 특징 중요도로 설명하기 쉽다는 점이다.
- 두 모델 모두 같은 한계(log-loss 약 0.559)에 닿았다. 더 좋아지려면 모델보다 특징(입력 정보)을 늘려야 한다.
- 다음은 최고 설정으로 train 전체를 학습한 뒤 test를 한 번 평가하는 것이다.

## 2026-11-04 · 장승우 · 폴드 모델 MLP 학습, LightGBM과 비교

**추가**
- `scripts/train_fold_mlp.py`: PyTorch MLP(256-256-128, ReLU). LightGBM과 같은 300만 줄 표본, 같은 val, 같은 점수 함수(`train_fold.py`의 `load`·`score`·`calib`)를 쓴다. 출력은 `DATASET/models/fold_mlp.pt`, `fold_mlp_report.json`, `fold_mlp_run.log`.
  - 입력 29칸: 숫자 칸 표준화(팟·콜 금액·스택·SPR은 log), 스택 빈칸 표시 1칸, 스트리트·포지션 원-핫.
  - Adam(학습률 0.001, 에폭마다 ×0.7), 배치 4096, 최대 8에폭. val 100만 줄 log-loss가 2번 연속 안 좋아지면 멈춘다.

**변경**
- `requirements.txt`: `torch` 추가 (GPU 없이 CPU 버전으로 충분).
- `docs/data_format.md`: `fold_mlp.pt` 설명 추가.

**확인** (CPU, 읽기·전처리 39초 + 에폭당 8~18초, 전체 약 2분 30초)

| 모델 (val 636만 줄) | log-loss | Brier | AUC | 정확도 | ECE |
|---|---|---|---|---|---|
| 로지스틱 | 0.5732 | 0.1939 | 0.666 | 0.714 | 0.0046 |
| MLP (300만 줄) | 0.5595 | 0.1882 | 0.688 | 0.7259 | 0.0019 |
| LightGBM (300만 줄) | 0.5585 | 0.1878 | 0.690 | 0.7265 | 0.0005 |
| LightGBM (train 전체) | 0.5576 | 0.1875 | 0.6915 | 0.7272 | 0.0005 |

- 작은 표본(20만 줄, 3에폭)으로 먼저 돌려 오류 없이 끝나는 것을 확인했다.
- 8에폭 동안 val log-loss가 계속 조금씩 줄었다(0.5626 → 0.5595). 끝에서는 에폭당 0.0001 정도라 더 돌려도 큰 차이는 없다.

**남은 일 / 주의**
- 같은 데이터에서 LightGBM이 모든 점수에서 근소하게 앞선다(log-loss 0.001 차이). 차이가 작아서 최종 모델은 설명 가능성·속도까지 보고 고른다. 현재로서는 LightGBM 전체 학습 모델이 1순위.
- test는 아직 안 봤다. 최종 모델을 정한 뒤 한 번만 평가한다.

## 2026-11-04 · 장승우 · 폴드 모델 1차 학습 (기준선 3개 + LightGBM)

**추가**
- `scripts/train_fold.py`: `fold_train`에서 300만 줄을 뽑아 학습하고 `fold_val` 전체(636만 줄)에서 비교한다. 결과는 `DATASET/models/`에 저장한다(`fold_lgbm.txt`, `fold_report.json`, `fold_run.log`).
  - 기준선: 평균 폴드율 찍기, 팟 오즈 50구간별 폴드율, 로지스틱 회귀(스트리트·포지션 원-핫, 스택 빈칸은 중앙값과 빈칸 표시 칸).
  - LightGBM: 잎 127개, 학습률 0.05. val 중 100만 줄로 조기 종료를 판단한다.

**변경**
- `requirements.txt`: `scikit-learn`, `pandas`, `lightgbm` 추가.
- `docs/data_format.md`: 모델 출력(`DATASET/models/`) 설명 추가.

**확인** (val 636만 줄, 읽기 32초 + 로지스틱 18초 + LightGBM 96초)

| 모델 | log-loss | Brier | AUC | 정확도 | ECE |
|---|---|---|---|---|---|
| 평균 폴드율 | 0.6139 | 0.2114 | 0.500 | 0.696 | 0.0002 |
| 팟 오즈만 | 0.5933 | 0.2025 | 0.616 | 0.703 | 0.0004 |
| 로지스틱 회귀 | 0.5732 | 0.1939 | 0.666 | 0.714 | 0.0046 |
| **LightGBM** | **0.5585** | **0.1878** | **0.690** | **0.727** | **0.0005** |

- LightGBM은 트리 353개에서 멈췄고, 평균 폴드율 대비 log-loss가 9.0% 줄었다.
- 캘리브레이션: 10구간 모두 평균 예측과 실제 폴드 비율의 차이가 0.01 안쪽이다(예: 예측 0.0~0.1 구간에서 평균 예측 0.060, 실제 0.052).
- 중요 특징(gain) 순서: `invested`, `to_call`, `stack`, `pos`, `pot_odds`, `n_active`.
- 작은 샘플(train 20만 줄)로 먼저 돌려 순서가 같은 것을 확인했다.

**train 전체(2,967만 줄) 재학습 (2026-11-04, `--n 0`, 약 11분)**
- 읽기 21초, 로지스틱 125초, LightGBM 521초(트리 1,377개).
- LightGBM log-loss 0.5585 → **0.5576**, AUC 0.690 → 0.692, 정확도 72.65% → 72.72%, ECE 0.0005(그대로). 로지스틱과 기준선 점수는 300만 줄 때와 거의 같다.
- 10배 데이터로 log-loss가 0.16%만 줄었다. 지금 특징으로는 데이터 양보다 특징이 한계다. 더 올리려면 특징을 늘려야 한다(상대 스택, 베팅 순서 등).
- `fold_lgbm.txt`(18.9MB)와 `fold_report.json`은 전체 학습본으로 바뀌었다. 300만 줄 결과는 `*_3m.*`로 남겼다.

**남은 일 / 주의**
- test는 아직 보지 않았다. MLP와 비교해 최종 모델을 고른 뒤 한 번만 평가한다.
- 전체 학습 이득이 작으므로, 설정을 여러 번 바꿔 볼 때는 300만 줄(약 2분)로 돌리고 마지막에만 전체로 학습하면 된다.
- 정확도는 0.70에서 0.73으로 조금만 오른다. 폴드는 원래 예측이 어려운 일이고, EV에는 확률이 들어가므로 log-loss와 ECE를 주지표로 본다.

---

## 2026-11-03 · 장승우 · README 팀명 수정, 데이터 안내 추가

**변경**
- `README.md`: 팀명을 "SW3분반 6조"에서 "SW1분반 2조"로 고쳤다. "8. 학습 데이터" 절을 추가했다. 데이터는 Git 밖(공유 드라이브 → `../DATASET/processed/`)에 둔다는 안내다.

**확인**
- 팀명이 들어간 줄은 README 3번째 줄 하나뿐이었다.

**남은 일 / 주의**
- `processed/` 전체가 약 13GB다(`tables/` 3.1GB, `handhq_decisions.csv` 7.8GB). GitHub 제한(파일 100MB, LFS 무료 1GB) 때문에 데이터는 드라이브로 공유한다.

---

## 2026-11-01 · 장승우 · 전체 설계 문서, 공통 특징, 모델별 학습 표 추가

**추가**
- `docs/overview.md`: 기획서 기준 전체 그림이다. 결정 지점 흐름(①범위 → ②승률 → ③폴드 → ④EV → ⑤LLM), RQ와 부품의 대응, 모델 3개의 데이터, 데이터 흐름, 입력 원칙을 담았다.
- `scripts/features.py`: decisions 한 줄을 숫자 특징 20개로 바꾸는 `situation()`, 패를 169종류 번호로 바꾸는 `hand_class()`, 봇용 자기 패 특징 `hole_features()`가 있다. 세 모델과 나중의 서비스 엔진이 모두 이 함수를 쓴다. `python scripts/features.py`로 자체 검사를 돌린다.
- `scripts/build_tables.py`: 모델별 학습 표를 `DATASET/processed/tables/`에 만든다. HandHQ는 fold·range × train/val/test 6개 파일, Pluribus는 `pluribus.csv` 1개다.

**변경**
- `docs/data_format.md`: "학습 표" 절(파일, 칸 뜻)을 추가했다. 폴드 모델 데이터 설명을 "베팅을 마주한 줄"로 고쳤다.

**확인**
- `features.py` 자체 검사를 통과했다. 169종류 번호가 `engine/range_model.grid_labels`와 같은 배치이고, 예시 상황의 인원·레이즈 횟수·보드 특징이 손으로 센 값과 같다.
- Pluribus 표: 91,356줄로 decisions와 같다. 첫 두 줄(UTG 9c3d → 148, HJ Ah4h → 10)을 검산했다.
- HandHQ 표 (약 53분):
  - fold: train 29,665,930 / val 6,356,600 / test 6,355,148줄. 파일은 1.6GB / 346MB / 346MB다.
  - range: train 4,674,670 / val 1,005,124 / test 1,004,847줄. 파일은 646MB / 139MB / 139MB다.
  - fold_val의 폴드 비율은 69.6%다. 스택이 빈칸인 줄(iPoker)은 1,878,148줄로 약 30%다.
  - fold_val 첫 줄(프리플롭 UTG, 팟 1.5→콜 1BB, 팟 오즈 0.4)이 원본과 맞다. UTG 첫 행동의 팟은 1.5BB가 69%, 1.4BB가 28%다. 1.4BB는 SB가 0.4BB인 사이트로 보인다.

**남은 일 / 주의**
- 특징 칸은 사용자와 정한 "사람이 결정할 때 보는 다섯 가지"(얼마 내야 하나, 위치, 앞 행동, 남은 돈, 보드)를 따랐다. 칸을 바꾸면 `features.py` 한 곳만 고치고 `build_tables.py`를 다시 돌린다.
- 상대 스택(유효 스택)은 decisions에 없어서 빠졌다. 보드와 합친 족보 특징도 아직 없다.
- 봇의 val 데이터는 기획서에 없다. 팀 결정이 필요하다.

---

## 2026-11-01 · 장승우 · HandHQ 학습/검증/테스트 분할 추가

**추가**
- `scripts/split_handhq.py`: `handhq_hands.csv`를 읽어서 핸드 단위로 train 70 / val 15 / test 15로 나누고 `handhq_split.csv`(hand_id, split, showdown)에 저장한다.
  - hand_id 해시로 정해서 항상 같은 결과가 나오고 메모리를 거의 쓰지 않는다. `split_of(hand_id)`를 다른 코드에서 불러 써도 된다.
  - 비율 70/15/15는 팀 결정(장승우)이다. 기획서에는 HandHQ 분할 비율이 없다.

**변경**
- `docs/data_format.md`: 실행 방법, `handhq_split.csv`, 분할 규칙을 추가했다.

**확인**
- 실행 약 20초. train 4,295,508 (70.0%) / val 920,370 (15.0%) / test 919,860 (15.0%)이다.
- 쇼다운 핸드는 703,387 / 151,125 / 151,669로 세 쪽 모두 약 16.4%다.

**남은 일 / 주의**
- 분할은 핸드 단위다. 같은 익명 플레이어가 train과 test에 같이 나올 수 있다. 플레이어 ID를 입력으로 쓰지 않으면 문제없다.
- 기획서상 RQ1 최종 평가는 Pluribus `rq1_eval`이다. HandHQ test는 모델 사이의 상대 비교용이다.
- 다음: 모델별 학습용 표(폴드 모델, 범위 모델, 봇) 만들기.

---

## 2026-10-31 · 장승우 · PHH 데이터 변환 파이프라인 추가 (기획서 4.3, 1단계)

**추가**
- `scripts/build_dataset.py`: PHH 원본(`.phh`, `.phhs`)을 PokerKit으로 읽어서 결정 지점 표(CSV)로 변환한다.
  - 행동 1개 = 1줄(`*_decisions.csv`), 핸드 1개 = 1줄(`*_hands.csv`). 금액은 모두 BB 단위다.
  - 6명이 참가한 핸드만 남긴다.
  - Pluribus는 시드 2026으로 섞어서 봇 학습 40% / 범위 보정 20% / RQ1 평가 40%로 나누고 `pluribus_split.csv`에 저장한다.
  - 깨진 기록은 건너뛰고 개수만 출력한다.
- `docs/data_format.md`: 데이터 형식 정의서. 각 칸의 뜻, 모델별 사용 데이터, 실행 방법을 정리했다.

**변경**
- `requirements.txt`: `pokerkit>=0.5` 추가. Python 3.11 이상이 필요하다.

**확인**
- Pluribus 1만 핸드: 오류 0건이고 행동 91,356줄, 쇼다운 1,673핸드가 나왔다. 분할은 4,000 / 2,000 / 4,000이다.
- 첫 핸드(`100/0.phh`)를 손으로 검산했다. 팟 1.5BB, 콜 금액 1BB, HJ 2.1BB 레이즈의 크기 0.44, SB 손익 +3.1BB가 원본과 일치했다.
- HandHQ 파일 20개로 시험했다. 오류 0건이고, 6명 핸드가 약 28%, 그중 쇼다운이 15.8%였다. 기획서의 쇼다운 비율 약 17%와 비슷하다.

**HandHQ 1차 전체 변환 결과 (2026-11-01, 약 5시간)**
- 6명 핸드 약 613만 개 중 성공 4,283,212개, 오류 1,852,532개. 6명이 아닌 핸드 15,470,343개는 제외됐다.
- 성공분: 쇼다운 825,378핸드, 행동 39,028,806줄(패가 보이는 줄 4,991,830). 파일 크기는 decisions 6.0GB, hands 1.3GB다.
- 오류 대부분은 **iPoker(`IPN`) 기록의 시작 스택이 `Infinity`(미기록)**여서 손익 계산이 실패한 경우였다. 이 때문에 iPoker 6인 핸드가 전부 빠졌다. ABS 일부는 PokerKit이 기록을 복구하지 못한 경우("Unable to repair")다.
- 이 6명 핸드 약 613만 개가 기획서의 "6인 테이블 약 560만 핸드"와 같은 규모다. 따라서 "6명 참가 핸드" 해석이 맞는 것으로 본다.

**수정 (2026-11-01)**
- `build_dataset.py`
  - 스택이 무한대이면 `stack_bb`를 빈칸으로, `stacks_bb`와 `result_bb`를 `-`로 쓴다.
  - 오류는 종류별 개수를 마지막에 출력한다.
  - 분할용 ID 목록은 Pluribus에서만 쌓는다. 1차 실행 때는 HandHQ에서도 쌓아서 메모리를 수 GB 썼다.
- 다시 시험한 결과: iPoker와 ABS 파일 6개에서 오류 0건이 나왔다. Pluribus 결과는 이전과 같다.
- `docs/data_format.md`에 iPoker 스택 빈칸 설명을 추가했다.
- HandHQ 전체 재변환을 2026-11-01에 시작했다(약 5시간). 기존 `handhq_*.csv`를 덮어쓰고, 로그는 `DATASET/processed/handhq_build.log`에 남는다. 결과는 아래에 덧붙인다.

**HandHQ 재변환 결과 (2026-11-01 13:50 완료)**
- 6명 핸드 6,135,738개 성공, 오류 6개("Unable to repair", 버림), 6명이 아닌 핸드 15,470,343개 제외.
- 쇼다운 1,006,181핸드(16.4%, 기획서 약 17%와 비슷), 행동 54,787,180줄(패가 보이는 줄 6,684,641).
- 스택이 빈칸인 줄(iPoker) 15,758,374줄, 전체의 약 29%.
- 파일 크기: decisions 8.3GB, hands 1.8GB. 이제 `handhq_*.csv`는 iPoker를 포함한 최종본이다.
- 주의: iPoker 핸드는 스택 정보가 없다. 스택을 입력으로 쓰는 모델은 이 줄을 빼거나 따로 처리해야 한다.

**남은 일 / 주의**
- "6인 테이블"은 **6명이 실제로 참가한 핸드**로 해석했다. 기획서의 HandHQ 약 560만 핸드와 같은 기준인지 전체 결과로 확인해야 한다.
- 데이터 폴더(`P프로젝트/DATASET/`)는 이 저장소 밖에 있다. 원본과 변환 결과(`DATASET/processed/`) 모두 Git에 올리지 않는다.
- PokerKit의 `HandHistory`를 돌면서 받는 state는 **같은 객체가 계속 바뀐다**. `list(hh)`로 모으면 값이 전부 마지막 상태가 되므로 하나씩 꺼내 써야 한다.
- 데모 엔진(`engine/`)은 아직 손대지 않았다. 다음 단계는 빈도표 기준선(A)과 폴드 확률 모델(B)이다.

---

## (기준점) 최초 데모 · 팀원 작성

- 6인 노리밋 규칙, FastAPI + HTML 화면, 분석 파이프라인 ①~⑤를 휴리스틱으로 구현했다. 자세한 내용은 README에 있다.
- 범위 추정, 폴드 확률, 봇은 학습 모델이 아니라 규칙 기반이다. 교체 지점은 README 6장에 정리되어 있다.
- 알려진 문제: README의 팀명이 "SW3분반 6조"로 적혀 있다. 실제는 SW1분반 2조다.
