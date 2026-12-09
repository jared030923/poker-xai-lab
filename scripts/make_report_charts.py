"""보고서·발표용 PNG 차트 7종 생성기.

결과 JSON(DATASET/models/rq1_eval_report.json, results/*.json)과 report_notes.md의
검증된 실험 수치를 바탕으로 results/charts/fig1~fig7.png 를 생성한다.

사용:
  python scripts/make_report_charts.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.config import ROOT  # noqa: E402

plt.rcParams["font.family"] = ["Malgun Gothic", "NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

NAVY = "#1F4E79"
TEAL = "#2E8B57"
GRAY = "#7F8C8D"
LGRAY = "#B8C4CE"
CORAL = "#D9534F"
AMBER = "#E67E22"


def _load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _label_bars(ax, rects, fmt="{:.1f}", dy=0.3, fontsize=8.5, color="#222222"):
    for r in rects:
        h = r.get_height()
        va = "bottom" if h >= 0 else "top"
        off = dy if h >= 0 else -dy
        ax.text(r.get_x() + r.get_width() / 2, h + off, fmt.format(h),
                ha="center", va=va, fontsize=fontsize, color=color, fontweight="medium")


def fig1_rq1_range_mse(out_dir: Path):
    rq1_path = ROOT.parent / "DATASET" / "models" / "rq1_eval_report.json"
    d = _load_json(rq1_path)
    pre = d["range_mlp_p (Pluribus 조정 전)"]["reduction"]
    fin = d["본 결과: range_calib 4개 평균"]["reduction"]
    ci = d["본 결과: range_calib 4개 평균"]["reduction_ci95"]

    streets = ["all", "preflop", "flop", "turn", "river"]
    labels = ["전체", "프리플롭", "플롭", "턴", "리버"]
    pre_vals = [pre[s] for s in streets]
    fin_vals = [fin[s] for s in streets]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x = np.arange(len(labels))
    w = 0.34
    r1 = ax1.bar(x - w / 2, pre_vals, w, label="보정 전 (HandHQ MLP)", color=LGRAY, edgecolor="#4D5B66", linewidth=0.6)
    r2 = ax1.bar(x + w / 2, fin_vals, w, label="최종 앙상블 (Pluribus 보정)", color=NAVY, edgecolor="#12314D", linewidth=0.6)
    ax1.axhspan(11.6, 14.3, color=TEAL, alpha=0.14, label="이론 상한 (봇 세계 베이즈: 11.6~14.3%)")
    ax1.axhline(15.0, color=CORAL, linestyle="--", linewidth=1.2, label="계획서 목표선 (15.0%)")
    ax1.errorbar(x[0] + w / 2, fin_vals[0], yerr=[[fin_vals[0] - ci[0]], [ci[1] - fin_vals[0]]],
                 fmt="none", ecolor="#111111", elinewidth=1.4, capsize=4, zorder=5)
    _label_bars(ax1, r1, "{:.1f}%", dy=0.35, fontsize=8)
    for i, r in enumerate(r2):
        h = r.get_height()
        y_txt = (ci[1] + 0.35) if i == 0 else (h + 0.35)
        ax1.text(r.get_x() + r.get_width() / 2, y_txt, f"{h:.1f}%",
                 ha="center", va="bottom", fontsize=8.5, color="#222222", fontweight="medium")
    ax1.set_xticks(x); ax1.set_xticklabels(labels)
    ax1.set_ylabel("빈도표 detail 대비 승률 MSE 감소율 (%)")
    ax1.set_title("(a) RQ1 스트리트별 승률 제곱 오차 감소율 (Pluribus rq1_eval)")
    ax1.set_ylim(0, 17.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True)

    # Panel B: ECE & Log-loss
    m_keys = ["uniform", "freq_basic", "freq_detail", "range_mlp_p (Pluribus 조정 전)", "본 결과: range_calib 4개 평균"]
    m_names = ["균등 분포", "빈도표\nbasic", "빈도표\ndetail", "MLP\n보정 전", "최종\n앙상블"]
    eces = [d[k]["all"]["all"]["ece"] for k in m_keys]
    lls = [d[k]["all"]["all"]["logloss"] for k in m_keys]

    x2 = np.arange(len(m_names))
    colors = [GRAY, LGRAY, "#95A5A6", "#5D8AA8", NAVY]
    bars = ax2.bar(x2, eces, 0.52, color=colors, edgecolor="#333333", linewidth=0.6)
    _label_bars(ax2, bars, "{:.4f}", dy=0.0025, fontsize=8)
    ax2.set_xticks(x2); ax2.set_xticklabels(m_names, fontsize=8.5)
    ax2.set_ylabel("승률 캘리브레이션 오차 (ECE ↓)", color=NAVY)
    ax2.set_ylim(0, 0.125)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x2, lls, color=CORAL, marker="o", linewidth=2.0, markersize=6, label="Log-loss ↓")
    for idx_i, (xi, lv) in enumerate(zip(x2, lls)):
        if idx_i == 0:
            ax2_r.text(xi + 0.16, lv + 0.03, f"{lv:.2f}", ha="left", va="bottom", fontsize=8, color=CORAL, fontweight="bold")
        else:
            ax2_r.text(xi, lv + 0.04, f"{lv:.2f}", ha="center", va="bottom", fontsize=8, color=CORAL, fontweight="bold")
    ax2_r.set_ylabel("분류 Log-loss (↓)", color=CORAL)
    ax2_r.set_ylim(2.8, 4.3)
    ax2.set_title("(b) 모델별 캘리브레이션(ECE) 및 Log-loss 비교")

    fig.suptitle("그림 1. RQ1 상대 패 범위 추정 모델 최종 성능 (Pluribus 평가셋 3,560핸드 · 28,299쌍)",
                 fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_rq1_range_mse.png", bbox_inches="tight")
    plt.close(fig)


def fig2_fold_player_effect(out_dir: Path):
    # Verified from docs/report_notes.md §5.6 (HandHQ test 6,355,148 rows)
    groups = ["전체\n(636만)", "처음 보는\n사람(64만)", "0판\n(3.9만)", "1~10판\n(30만)", "11~100판\n(117만)", "101판+\n(485만)"]
    ll_now = [0.5574, 0.5543, 0.6374, 0.6381, 0.6263, 0.5351]
    ll_pro = [0.5304, 0.5275, 0.6138, 0.6075, 0.5823, 0.5124]
    ece_now = [0.0007, 0.0033, 0.0712, 0.0696, 0.0566, 0.0186]
    ece_pro = [0.0009, 0.0020, 0.0063, 0.0022, 0.0011, 0.0010]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x = np.arange(len(groups))
    w = 0.35
    r1 = ax1.bar(x - w / 2, ll_now, w, label="상황 특징만 (20칸)", color=LGRAY, edgecolor="#4D5B66", linewidth=0.6)
    r2 = ax1.bar(x + w / 2, ll_pro, w, label="+ 상대 성향 특징 (최종 LightGBM)", color=NAVY, edgecolor="#12314D", linewidth=0.6)
    ax1.axhline(0.6141, color=CORAL, linestyle="--", linewidth=1.2, label="평균 폴드율 기준선 (0.6141)")
    _label_bars(ax1, r1, "{:.3f}", dy=0.004, fontsize=7.5)
    _label_bars(ax1, r2, "{:.3f}", dy=0.004, fontsize=7.8)
    ax1.set_xticks(x); ax1.set_xticklabels(groups, fontsize=8.3)
    ax1.set_ylabel("Log-loss (↓)")
    ax1.set_ylim(0.45, 0.68)
    ax1.set_title("(a) 그룹별 폴드 예측 Log-loss 개선 (−13.6% vs 기준선)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=7.8, frameon=True)

    r3 = ax2.bar(x - w / 2, ece_now, w, label="상황 특징만", color=AMBER, alpha=0.75, edgecolor="#7E4209", linewidth=0.6)
    r4 = ax2.bar(x + w / 2, ece_pro, w, label="+ 상대 성향 특징", color=TEAL, edgecolor="#195232", linewidth=0.6)
    _label_bars(ax2, r3, "{:.4f}", dy=0.0015, fontsize=7.3)
    _label_bars(ax2, r4, "{:.4f}", dy=0.0015, fontsize=7.5)
    ax2.set_xticks(x); ax2.set_xticklabels(groups, fontsize=8.3)
    ax2.set_ylabel("캘리브레이션 오차 ECE (↓)")
    ax2.set_ylim(0, 0.085)
    ax2.set_title("(b) 표본 수 구간별 확률 보정 오차(ECE) 해소")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8, frameon=True)

    fig.suptitle("그림 2. ③ 폴드 확률 모델(LightGBM) 최종 test 성능 (HandHQ 635.5만 건, 1회 평가)",
                 fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_fold_player_effect.png", bbox_inches="tight")
    plt.close(fig)


def fig3_rq2_bb100_and_evloss(out_dir: Path):
    # Left: RQ2 20k x 3 seeds All-in EV gain over potodds (5B.41 & 5B.42)
    tables = ["타이트\n(학습 봇)", "섞인\n(학습 봇)", "루즈\n(학습 봇)", "공격적\n(학습 봇)", "규칙 봇\n(엔진 미지)"]
    gains = [180.0, 83.2, 70.8, 34.5, 61.8]
    cis = [11.1, 13.0, 13.7, 14.6, 15.5]

    # Right: Per-decision EV loss on 1,000 samples (results/rq2_ev_loss_1000.json)
    evd = _load_json(ROOT / "results" / "rq2_ev_loss_1000.json")
    st_keys = ["preflop", "flop", "turn", "river", "all"]
    st_labels = ["프리플롭\n(n=320)", "플롭\n(n=320)", "턴\n(n=264)", "리버\n(n=96)", "전체\n(n=1,000)"]
    eng_l, eng_ci, po_l, po_ci = [], [], [], []
    for k in st_keys:
        row = evd["all"] if k == "all" else evd["by_street"][k]
        eng_l.append(row["engine_ev_loss_bb"])
        eng_ci.append(row["engine_ev_loss_ci95"])
        po_l.append(row["potodds_ev_loss_bb"])
        po_ci.append(row["potodds_ev_loss_ci95"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    x1 = np.arange(len(tables))
    colors = [NAVY, NAVY, NAVY, NAVY, TEAL]
    b1 = ax1.bar(x1, gains, 0.54, yerr=cis, capsize=4, color=colors, edgecolor="#142C44", linewidth=0.7,
                 error_kw={"ecolor": "#111111", "elinewidth": 1.3})
    ax1.axhline(0, color="#333333", linewidth=0.9)
    for r, g, c in zip(b1, gains, cis):
        ax1.text(r.get_x() + r.get_width() / 2, g + c + 3.5, f"+{g:.1f}\n(±{c:.1f})",
                 ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1A1A1A")
    ax1.set_xticks(x1); ax1.set_xticklabels(tables, fontsize=8.5)
    ax1.set_ylabel("팟 오즈 기준선 대비 올인 기대값 차이 (bb/100 ↑)")
    ax1.set_ylim(0, 225)
    ax1.set_title("(a) 5개 봇 테이블 대전 수익 우위 (2만 핸드 × 3시드, 95% CI)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    x2 = np.arange(len(st_labels))
    w = 0.35
    b2 = ax2.bar(x2 - w / 2, po_l, w, yerr=po_ci, capsize=3.5, label="팟 오즈 기준선", color=LGRAY, edgecolor="#4D5B66", linewidth=0.6)
    b3 = ax2.bar(x2 + w / 2, eng_l, w, yerr=eng_ci, capsize=3.5, label="최종 EV 엔진 (롤아웃+성향맞춤)", color=NAVY, edgecolor="#12314D", linewidth=0.6)
    for r, v, c in zip(b2, po_l, po_ci):
        ax2.text(r.get_x() + r.get_width() / 2, v + c + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)
    for r, v, c in zip(b3, eng_l, eng_ci):
        ax2.text(r.get_x() + r.get_width() / 2, v + c + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color=NAVY)
    ax2.set_xticks(x2); ax2.set_xticklabels(st_labels, fontsize=8.3)
    ax2.set_ylabel("결정당 평균 EV 손실 (BB ↓)")
    ax2.set_ylim(0, 5.1)
    ax2.set_title("(b) 결정별 EV 손실 비교 (1,000표본 · 전체 −0.680 ±0.222 BB)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.3, frameon=True)

    fig.suptitle("그림 3. RQ2 EV 기반 의사결정 엔진의 수익성 및 결정 손실 검증",
                 fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_rq2_bb100_and_evloss.png", bbox_inches="tight")
    plt.close(fig)


def fig4_bot_and_latency(out_dir: Path):
    bm = _load_json(ROOT / "results" / "bot_metrics_report.json")["models"]
    lt = _load_json(ROOT / "results" / "latency_bench.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    sts = ["preflop", "flop", "turn", "river", "all"]
    s_labels = ["프리플롭", "플롭", "턴", "리버", "전체"]
    acc_bot = [bm["bot_lgbm"]["all"]["accuracy"] * 100 if s == "all" else bm["bot_lgbm"]["by_street"][s]["accuracy"] * 100 for s in sts]
    f1_bot = [bm["bot_lgbm"]["all"]["macro_f1"] * 100 if s == "all" else bm["bot_lgbm"]["by_street"][s]["macro_f1"] * 100 for s in sts]
    acc_maj = [bm["majority_street"]["all"]["accuracy"] * 100 if s == "all" else bm["majority_street"]["by_street"][s]["accuracy"] * 100 for s in sts]
    f1_maj = [bm["majority_street"]["all"]["macro_f1"] * 100 if s == "all" else bm["majority_street"]["by_street"][s]["macro_f1"] * 100 for s in sts]

    x = np.arange(len(s_labels))
    w = 0.2
    r1 = ax1.bar(x - 1.5 * w, acc_bot, w, label="학습 봇 정확도", color=NAVY)
    r2 = ax1.bar(x - 0.5 * w, acc_maj, w, label="최빈 기준선 정확도", color=LGRAY)
    r3 = ax1.bar(x + 0.5 * w, f1_bot, w, label="학습 봇 macro-F1 (×100)", color=TEAL)
    r4 = ax1.bar(x + 1.5 * w, f1_maj, w, label="최빈 기준선 macro-F1 (×100)", color="#D0D7DE")
    _label_bars(ax1, r1, "{:.1f}", dy=0.8, fontsize=7.2)
    _label_bars(ax1, r3, "{:.1f}", dy=0.8, fontsize=7.2)
    ax1.set_xticks(x); ax1.set_xticklabels(s_labels)
    ax1.set_ylabel("점수 (%)")
    ax1.set_ylim(0, 102)
    ax1.set_title("(a) 학습 봇 스트리트별 정확도·macro-F1 (holdout 6,090줄)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=7.5, frameon=True)

    # Panel B: Latency
    lst = ["preflop", "flop", "turn", "river", "all"]
    l_labels = ["프리플롭\n(n=100)", "플롭\n(n=100)", "턴\n(n=100)", "리버\n(n=96)", "전체\n(n=396)"]
    means = [(lt["overall"]["analysis_plus_template"] if s == "all" else lt["by_street"][s]["analysis_plus_template"])["mean_ms"] for s in lst]
    p95s = [(lt["overall"]["analysis_plus_template"] if s == "all" else lt["by_street"][s]["analysis_plus_template"])["p95_ms"] for s in lst]
    maxs = [(lt["overall"]["analysis_plus_template"] if s == "all" else lt["by_street"][s]["analysis_plus_template"])["max_ms"] for s in lst]

    x2 = np.arange(len(l_labels))
    w2 = 0.26
    b_m = ax2.bar(x2 - w2, means, w2, label="평균 (ms)", color=NAVY)
    b_p = ax2.bar(x2, p95s, w2, label="p95 (ms)", color=AMBER)
    b_x = ax2.bar(x2 + w2, maxs, w2, label="최대 (ms)", color=LGRAY)
    ax2.axhline(5000, color=CORAL, linestyle="--", linewidth=1.3, label="한 턴 제한 목표 (5,000ms)")
    _label_bars(ax2, b_m, "{:.0f}", dy=45, fontsize=7.3)
    _label_bars(ax2, b_p, "{:.0f}", dy=45, fontsize=7.3)
    ax2.set_xticks(x2); ax2.set_xticklabels(l_labels, fontsize=8.3)
    ax2.set_ylabel("응답 시간 (ms ↓)")
    ax2.set_ylim(0, 5600)
    ax2.set_title("(b) 한 턴 엔진+템플릿 응답 시간 (벤치마크 396건, p95 = 828ms)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="center right", fontsize=7.8, frameon=True)

    fig.suptitle("그림 4. 시연 서비스 봇 예측 품질 및 실시간 응답 속도 검증",
                 fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_bot_and_latency.png", bbox_inches="tight")
    plt.close(fig)


def fig5_pokerbench_vs_rq2(out_dir: Path):
    pb = _load_json(ROOT / "results" / "pokerbench_rollout50_report.json")
    all_pb = pb["all"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    labels1 = ["최빈 기준선", "우리 엔진\n(롤아웃 50회)", "팟 오즈\n기준선", "GPT-4 참고\n(논문 기준)"]
    vals1 = [
        all_pb["majority"]["acc_4class"] * 100,
        all_pb["engine"]["acc_4class"] * 100,
        all_pb["potodds"]["acc_4class"] * 100,
        pb["gpt4_reference_acc"] * 100,
    ]
    colors1 = [LGRAY, NAVY, "#5D8AA8", AMBER]
    b1 = ax1.bar(np.arange(4), vals1, 0.52, color=colors1, edgecolor="#333333", linewidth=0.6)
    _label_bars(ax1, b1, "{:.1f}%", dy=1.0, fontsize=8.5)
    ax1.set_xticks(np.arange(4)); ax1.set_xticklabels(labels1, fontsize=8.5)
    ax1.set_ylabel("4클래스 행동 일치율 (%)")
    ax1.set_ylim(0, 78)
    ax1.set_title("(a) PokerBench (GTO 솔버 정답, n=2,967 · 재구성 100%)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: Mixed 6-max actual All-in EV (5B.41: engine +86.7, diff vs potodds +83.2 ±13.0 -> potodds +3.5)
    labels2 = ["팟 오즈 기준선", "우리 엔진\n(롤아웃+성향맞춤)"]
    vals2 = [3.5, 86.7]
    b2 = ax2.bar(np.arange(2), vals2, 0.44, color=["#5D8AA8", TEAL], edgecolor="#1E4D31", linewidth=0.7)
    _label_bars(ax2, b2, "{:+.1f}", dy=2.2, fontsize=9.5)
    ax2.annotate("짝지은 차이 +83.2 ±13.0 bb/100\n(결정 EV 손실 −0.680 BB)",
                 xy=(1, 86.7), xytext=(0.15, 62),
                 arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 1.2},
                 fontsize=8.5, fontweight="bold", bbox={"boxstyle": "round,pad=0.35", "fc": "#EEF7F1", "ec": TEAL})
    ax2.set_xticks(np.arange(2)); ax2.set_xticklabels(labels2, fontsize=9)
    ax2.set_ylabel("올인 기대값 수익 (bb/100 ↑)")
    ax2.set_ylim(0, 108)
    ax2.set_title("(b) 실제 사람 모방 봇 대전 수익 (섞인 테이블 60,000핸드)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle("그림 5. 이론적 GTO 정답(PokerBench)과 실제 사람 모방 상대 수익성(RQ2)의 대비",
                 fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_pokerbench_vs_rq2.png", bbox_inches="tight")
    plt.close(fig)


def fig6_llm_vs_engine_rq1_rq2(out_dir: Path):
    r1_g = _load_json(ROOT / "results" / "rq1_llm_gpt6_luna_report.json")["models"]
    r1_q = _load_json(ROOT / "results" / "rq1_llm_qwen35_9b_report.json")["models"]
    r2_g = _load_json(ROOT / "results" / "rq2_llm_gpt6_luna.json")
    r2_q = _load_json(ROOT / "results" / "rq2_llm_qwen35_9b.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))

    # Panel (a): RQ1 1,000-row stratified subset MSE reduction (%)
    rq1_items = [
        ("Qwen 3.5 9B\n단독", r1_q["llm_standalone"], CORAL),
        ("균등 분포", r1_g["uniform"], GRAY),
        ("GPT-6 Luna\n단독", r1_g["llm_standalone"], AMBER),
        ("빈도표\ndetail", r1_g["freq_detail"], LGRAY),
        ("우리 MLP\n앙상블", r1_g["mlp_ensemble_main"], NAVY),
    ]
    labels1 = [x[0] for x in rq1_items]
    vals1 = [x[1]["mse_reduction_pct_vs_freq_detail"]["all"] for x in rq1_items]
    lo1 = [max(0.0, v - x[1]["reduction_ci95"][0]) for v, x in zip(vals1, rq1_items)]
    hi1 = [max(0.0, x[1]["reduction_ci95"][1] - v) for v, x in zip(vals1, rq1_items)]
    cols1 = [x[2] for x in rq1_items]

    x1 = np.arange(len(labels1))
    b1 = ax1.bar(x1, vals1, 0.54, yerr=[lo1, hi1], capsize=3.5, color=cols1, edgecolor="#222222", linewidth=0.6,
                 error_kw={"ecolor": "#111111", "elinewidth": 1.2})
    ax1.axhline(0, color="#222222", linewidth=0.9)
    for rect, v, l_err, h_err in zip(b1, vals1, lo1, hi1):
        y = (v + h_err + 1.4) if v >= 0 else (v - l_err - 1.6)
        va = "bottom" if v >= 0 else "top"
        ax1.text(rect.get_x() + rect.get_width() / 2, y, f"{v:+.1f}%",
                 ha="center", va=va, fontsize=8.3, fontweight="bold", color="#1A1A1A")
    ax1.set_xticks(x1); ax1.set_xticklabels(labels1, fontsize=8.4)
    ax1.set_ylabel("빈도표 detail 대비 승률 MSE 감소율 (% ↑)")
    ax1.set_ylim(-50, 23)
    ax1.set_title("(a) RQ1 범위 추정 비교 (1,000줄·1,433쌍, 95% CI)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel (b): RQ2 All-in EV bb/100 on 2,000 paired hands
    s_q = r2_q["summary"]["llm"]
    s_g = r2_g["summary"]["llm"]
    s_po = r2_g["summary"]["potodds"]
    s_eng = r2_g["summary"]["engine"]
    rq2_items = [
        ("Qwen 3.5 9B\n단독", s_q["allin_ev_bb_per_100"], s_q["allin_ev_ci95"], CORAL),
        ("GPT-6 Luna\n단독", s_g["allin_ev_bb_per_100"], s_g["allin_ev_ci95"], AMBER),
        ("팟 오즈\n기준선", s_po["allin_ev_bb_per_100"], s_po["allin_ev_ci95"], LGRAY),
        ("우리 EV 엔진", s_eng["allin_ev_bb_per_100"], s_eng["allin_ev_ci95"], NAVY),
    ]
    labels2 = [x[0] for x in rq2_items]
    vals2 = [x[1] for x in rq2_items]
    cis2 = [x[2] for x in rq2_items]
    cols2 = [x[3] for x in rq2_items]

    x2 = np.arange(len(labels2))
    b2 = ax2.bar(x2, vals2, 0.50, yerr=cis2, capsize=4, color=cols2, edgecolor="#222222", linewidth=0.6,
                 error_kw={"ecolor": "#111111", "elinewidth": 1.2})
    ax2.axhline(0, color="#222222", linewidth=0.9)
    for rect, v, ci in zip(b2, vals2, cis2):
        y = (v + ci + 10) if v >= 0 else (v - ci - 12)
        va = "bottom" if v >= 0 else "top"
        ax2.text(rect.get_x() + rect.get_width() / 2, y, f"{v:+.1f}\n(±{ci:.1f})",
                 ha="center", va=va, fontsize=8.0, fontweight="bold", color="#1A1A1A")
    diff_eg = r2_g["paired_diff"]["engine_minus_llm"]
    ax2.annotate(f"짝지은 차이 (엔진 − GPT-6 Luna)\n+{diff_eg['allin_ev_bb_per_100']:.1f} ±{diff_eg['allin_ev_ci95']:.1f} bb/100 (유의 우위)",
                 xy=(3, vals2[3] + cis2[3]), xytext=(0.45, -210),
                 arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.1},
                 fontsize=8.2, fontweight="bold", bbox={"boxstyle": "round,pad=0.35", "fc": "#EEF4FA", "ec": NAVY})
    ax2.set_xticks(x2); ax2.set_xticklabels(labels2, fontsize=8.5)
    ax2.set_ylabel("All-in EV 수익 (bb/100 ↑)")
    ax2.set_ylim(-470, 210)
    ax2.set_title("(b) RQ2 의사결정 대전 수익 (동일 시드 2,000핸드, 95% CI)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle("그림 6. RQ1·RQ2 LLM 단독 기준선(GPT-6 Luna · Qwen 3.5 9B)과 전용 모델·EV 엔진 비교",
                 fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "fig6_llm_vs_engine_rq1_rq2.png", bbox_inches="tight")
    plt.close(fig)


def fig7_rq3_rq4_and_human_v2(out_dir: Path):
    q_rq3 = _load_json(ROOT / "results" / "rq3_qwen35_9b_v2_summary.json")["conditions"]
    g_rq3 = _load_json(ROOT / "results" / "rq3_gpt6_luna_v2_summary.json")["conditions"]
    hm = _load_json(ROOT / "results" / "rq3_human_v1_vs_v2.json")
    g_rq4 = _load_json(ROOT / "results" / "rq4_gpt6_luna_v2_summary.json")
    q_rq4 = _load_json(ROOT / "results" / "rq4_qwen35_9b_v2_summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))

    # Panel (a): RQ3 v2 faithful rates across conditions
    conds = ["info0", "free", "structured", "separate", "verify_regen"]
    c_labels = ["정보 0단계\n(info0)", "자유형\n(free)", "구조화\n(structured)", "의견 분리\n(separate)", "검증 재생성\n(regen)"]
    g_vals = [g_rq3[c]["faithful_rate"] * 100 for c in conds]
    q_vals = [q_rq3[c]["faithful_rate"] * 100 for c in conds]

    x1 = np.arange(len(conds))
    w = 0.35
    b1 = ax1.bar(x1 - w / 2, g_vals, w, label="GPT-6 Luna (v2)", color=NAVY, edgecolor="#12314D", linewidth=0.6)
    b2 = ax1.bar(x1 + w / 2, q_vals, w, label="Qwen 3.5 9B (v2)", color=TEAL, edgecolor="#195232", linewidth=0.6)
    _label_bars(ax1, b1, "{:.1f}%", dy=0.35, fontsize=7.6)
    _label_bars(ax1, b2, "{:.1f}%", dy=0.35, fontsize=7.6)
    ax1.set_xticks(x1); ax1.set_xticklabels(c_labels, fontsize=8.3)
    ax1.set_ylabel("설명 충실률 (% ↑)")
    ax1.set_ylim(85, 104.5)
    ax1.set_title("(a) RQ3 조건별 설명 충실률 (v2 자동 검증 상한, n=1,000 · 세로축 85% 시작)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=8.2, frameon=True)

    # Panel (b): 100-item human vs auto v1 -> v2 agreement
    groups = ["전체\n(100건)", "GPT-6 Luna\n(50건)", "Qwen 3.5 9B\n(50건)"]
    v1_ag = [
        hm["overall"]["v1"]["agreement"] * 100,
        hm["by_model"]["gpt6_luna"]["v1"]["agreement"] * 100,
        hm["by_model"]["qwen35_9b"]["v1"]["agreement"] * 100,
    ]
    v2_ag = [
        hm["overall"]["v2"]["agreement"] * 100,
        hm["by_model"]["gpt6_luna"]["v2"]["agreement"] * 100,
        hm["by_model"]["qwen35_9b"]["v2"]["agreement"] * 100,
    ]
    x2 = np.arange(len(groups))
    b3 = ax2.bar(x2 - w / 2, v1_ag, w, label="검증기 v1 (초기)", color=LGRAY, edgecolor="#4D5B66", linewidth=0.6)
    b4 = ax2.bar(x2 + w / 2, v2_ag, w, label="검증기 v2 (개선 후)", color=NAVY, edgecolor="#12314D", linewidth=0.6)
    _label_bars(ax2, b3, "{:.1f}%", dy=1.2, fontsize=8.2)
    _label_bars(ax2, b4, "{:.1f}%", dy=1.2, fontsize=8.4)
    g_dis = g_rq4["dissent_ev_accuracy"]
    q_dis = q_rq4["dissent_ev_accuracy"]
    fp1, fp2 = hm["overall"]["v1"]["error_fp"], hm["overall"]["v2"]["error_fp"]
    tp2 = hm["overall"]["v2"]["error_tp"]
    fn2 = hm["overall"]["v2"]["error_fn"]
    h_pass = hm["overall"]["v2"]["human_pass_rate"] * 100
    ax2.text(
        0.5, 0.16,
        f"오탐(FP) {fp1}→{fp2}건 (−95%) · 사람 충실 {h_pass:.0f}% · v2 불충실 검출 {tp2}/{tp2+fn2}건({tp2/(tp2+fn2)*100:.1f}%)\n"
        f"RQ4 이견 EV 정답률: GPT {g_dis['llm_better_rate']*100:.1f}% ({g_dis['mean_ev_diff_bb']:+.2f}BB) / "
        f"Qwen {q_dis['llm_better_rate']*100:.1f}% ({q_dis['mean_ev_diff_bb']:+.2f}BB)",
        transform=ax2.transAxes, ha="center", va="center", fontsize=7.5, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#EEF7F1", "ec": TEAL},
    )
    ax2.set_xticks(x2); ax2.set_xticklabels(groups, fontsize=8.6)
    ax2.set_ylabel("사람 채점 대비 일치율 (% ↑)")
    ax2.set_ylim(0, 114)
    ax2.set_title("(b) 수동 채점 100건 기준 검증기 v1→v2 일치율 (표본 내)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)

    fig.suptitle("그림 7. RQ3 설명 충실도(v2) 및 수동 채점 100건 기반 검증기 v1→v2 개선",
                 fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "fig7_rq3_rq4_and_human_v2.png", bbox_inches="tight")
    plt.close(fig)


def main():
    out_dir = ROOT / "results" / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig1_rq1_range_mse(out_dir)
    fig2_fold_player_effect(out_dir)
    fig3_rq2_bb100_and_evloss(out_dir)
    fig4_bot_and_latency(out_dir)
    fig5_pokerbench_vs_rq2(out_dir)
    fig6_llm_vs_engine_rq1_rq2(out_dir)
    fig7_rq3_rq4_and_human_v2(out_dir)
    print(f"차트 7종 생성 완료 → {out_dir}")
    for p in sorted(out_dir.glob("*.png")):
        print(f"  {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
