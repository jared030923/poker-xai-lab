"""공식 양식 기반 최종 결과보고서(.docx) 초안 생성기.

원본 양식(`AI P-실무프로젝트 최종결과보고서 양식(확정본).docx`)은 절대 덮어쓰지 않고,
`AI P-실무프로젝트 최종결과보고서 - SW 1분반 2조 (초안).docx` 로 저장한다.

사용:
  python scripts/build_final_report_docx.py
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.config import ROOT  # noqa: E402

PROJ_ROOT = ROOT.parent
TEMPLATE_PATH = PROJ_ROOT / "AI P-실무프로젝트 최종결과보고서 양식(확정본).docx"
OUT_PATH = PROJ_ROOT / "AI P-실무프로젝트 최종결과보고서 - SW 1분반 2조 (초안).docx"
CHARTS_DIR = ROOT / "results" / "charts"


def _set_run_font(run, size_pt: float = 10.0, bold: bool = False, color: tuple[int, int, int] = (0, 0, 0)):
    run.font.name = "맑은 고딕"
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(*color)
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:eastAsia"), "맑은 고딕")
    rFonts.set(qn("w:ascii"), "맑은 고딕")
    rFonts.set(qn("w:hAnsi"), "맑은 고딕")


def _shade_cell(cell, hex_color: str):
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shd)


def _set_table_borders(tbl):
    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="B0BEC5"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="B0BEC5"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CFD8DC"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="E0E6EA"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _replace_cell_lines(cell, lines: list[tuple[str, bool]]):
    for p in list(cell.paragraphs)[1:]:
        p._element.getparent().remove(p._element)
    p0 = cell.paragraphs[0]
    p0.text = ""
    for idx, (text, is_bold) in enumerate(lines):
        p = p0 if idx == 0 else cell.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run(text)
        _set_run_font(r, size_pt=9.5, bold=is_bold)


def _insert_para_before(anchor_p, text: str = "", size_pt: float = 10.0, bold: bool = False,
                        color: tuple[int, int, int] = (0, 0, 0), space_before: float = 3,
                        space_after: float = 4, align=WD_ALIGN_PARAGRAPH.LEFT):
    p = anchor_p.insert_paragraph_before("")
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.25
    if text:
        r = p.add_run(text)
        _set_run_font(r, size_pt=size_pt, bold=bold, color=color)
    return p


def _insert_heading_before(anchor_p, text: str, level: int = 2):
    sz = 12.0 if level == 2 else 10.5
    col = (31, 78, 121) if level == 2 else (30, 41, 59)
    return _insert_para_before(anchor_p, text, size_pt=sz, bold=True, color=col, space_before=9, space_after=3)


def _insert_bullet_before(anchor_p, lead: str, body: str):
    p = _insert_para_before(anchor_p, "", space_before=1.5, space_after=2.5)
    p.paragraph_format.left_indent = Inches(0.18)
    r1 = p.add_run(f"• {lead}: " if lead else "• ")
    _set_run_font(r1, size_pt=9.8, bold=bool(lead))
    r2 = p.add_run(body)
    _set_run_font(r2, size_pt=9.8, bold=False)
    return p


def _insert_table_before(doc: Document, anchor_p, headers: list[str], rows: list[list[str]], col_widths: list[float] | None = None):
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)
    for j, h in enumerate(headers):
        c = tbl.rows[0].cells[j]
        _shade_cell(c, "E8EEF5")
        _replace_cell_lines(c, [(h, True)])
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = tbl.rows[i + 1].cells[j]
            if i % 2 == 1:
                _shade_cell(c, "F8FAFC")
            _replace_cell_lines(c, [(val, False)])
    if col_widths:
        for row in tbl.rows:
            for j, w in enumerate(col_widths):
                row.cells[j].width = Inches(w)
    anchor_p._p.addprevious(tbl._tbl)
    _insert_para_before(anchor_p, "", space_before=0, space_after=3)
    return tbl


def _insert_figure_before(anchor_p, img_path: Path, caption: str, width_in: float = 6.2):
    p_img = _insert_para_before(anchor_p, "", space_before=4, space_after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    r = p_img.add_run()
    r.add_picture(str(img_path), width=Inches(width_in))
    _insert_para_before(anchor_p, caption, size_pt=8.8, bold=False, color=(80, 80, 80),
                        space_before=0, space_after=6, align=WD_ALIGN_PARAGRAPH.CENTER)


def _remove_element(el):
    el.getparent().remove(el)


def _find_para_containing(doc: Document, substr: str):
    for p in doc.paragraphs:
        if substr in p.text:
            return p
    return None


def main():
    doc = Document(str(TEMPLATE_PATH))

    # 1. 기본 정보 표 (TBL[1]) 채우기 — 과제 계획서 원문 기준 (수행 기간 2026.9.1 ~ 2026.12.21 유지)
    t1 = doc.tables[0]
    _replace_cell_lines(t1.rows[1].cells[1], [
        ("불완전 정보 상황에서의 AI 의사결정과 설명 가능성 연구: 포커를 실험 환경으로 한 예측·설명 정확도 분리 평가", False),
    ])
    _replace_cell_lines(t1.rows[2].cells[1], [
        ("A Study on AI Decision-Making and Explainability under Imperfect Information: Separate Evaluation of Prediction and Explanation Accuracy Using Poker as a Testbed", False),
    ])
    _replace_cell_lines(t1.rows[4].cells[1], [
        ("팀 명:                                                  분반/조: SW 1분반 2조", False),
        ("GitHub / Notion 페이지: https://github.com/jared030923/poker-xai-lab", False),
        ("[팀원1] 성명: 김건       학번: 202234859  이메일: kimkhann@gachon.ac.kr  Github: https://github.com/kimkhann", False),
        ("[팀원2] 성명: 박서연     학번: 202234891  이메일: 202234891@gachon.ac.kr  Github: https://github.com/202234891seoyeon", False),
        ("[팀원3] 성명: 장승우     학번: 202234926  이메일: jared117@gachon.ac.kr  Github: https://github.com/jared030923", False),
        ("[팀원4] 성명: 오지윤     학번: 202431638  이메일: ohjiyun0312@gachon.ac.kr  Github: https://github.com/202431638ohjiyun", False),
        ("[역할분담] A: 데이터·범위 추정 모델(RQ1) / B: EV 엔진·폴드 확률·봇 모델(RQ2) / C: LLM 설명·설명 평가(RQ3, RQ4) / D: 시연 서비스·인프라", False),
    ])
    _replace_cell_lines(t1.rows[5].cells[1], [
        ("성 명:                  (인/서명)", False),
        ("학 과: 인공지능학과", False),
        ("이메일: ", False),
    ])
    _replace_cell_lines(t1.rows[5].cells[3], [
        ("성 명: ", False),
        ("기업/기관명: ", False),
        ("이메일: ", False),
    ])
    _replace_cell_lines(t1.rows[6].cells[1], [("[V] 학생 자율 주제   [  ] 기업 수요 제안 주제", False)])
    _replace_cell_lines(t1.rows[6].cells[3], [("기업/기관명: ", False), ("제안 주제명: ", False)])
    _replace_cell_lines(t1.rows[7].cells[1], [
        ("■ 특화산업 연계:  [  ] Physical AI (로봇/자율주행)  [  ] AI안전/보안/국방  [  ] 행정서비스/공공 AI", False),
    ])
    _replace_cell_lines(t1.rows[7].cells[3], [
        ("■ 데이터 활용 구분:  [  ] 기업 제공 원천 데이터  [V] 공공 데이터/오픈 데이터셋  [V] 크롤링/자체생성 데이터", False),
    ])
    _replace_cell_lines(t1.rows[8].cells[1], [("해당 없음", False)])

    # 2. 양식 내 오렌지색 안내 문단 및 작성 가이드 표(인덱스 1~4) 제거
    for tbl in list(doc.tables[1:]):
        _remove_element(tbl._tbl)

    for marker in [
        "기본 정보 및 2~3장은 과제계획서를 바탕으로",
        "2.1 과제 요약 (Abstract",
        "3.1 최종 개발 목표",
        "(과제의 내용과 성격에 맞게 자유롭게 작성)",
        "• Baseline 모델:",
        "• 평가 데이터셋:",
        "• 주요 평가 지표 및 결과",
        "• 결과 분석:",
        "7.1 멘토링 수행 내역",
        "• 진행 방식:",
        "• 1차 멘토링:",
        "• 2차 멘토링:",
        "7.2 멘토 피드백 반영 내용",
        "[기업 멘토의 의견이",
        "7.3 멘토링 증빙",
        "[다음 중 1가지 이상 첨부",
        "(참고문헌 양식은 각 학문",
        "[1] Author,",
    ]:
        p = _find_para_containing(doc, marker)
        if p is not None:
            _remove_element(p._p)

    # 빈 연속 문단 정리 (각 장 제목 뒤 1개만 남김)
    h2 = _find_para_containing(doc, "2. 프로젝트 개요 및 필요성")
    h3 = _find_para_containing(doc, "3. 프로젝트 목표 및 독창성")
    h4 = _find_para_containing(doc, "4. 과제 수행 내용")
    h5 = _find_para_containing(doc, "5. 과제 결과")
    h6 = _find_para_containing(doc, "6. 성능 검증 결과")
    h7 = _find_para_containing(doc, "7. 기업 멘토링 수행 및 피드백 반영")
    h8 = _find_para_containing(doc, "8. 참고문헌")

    # ------------------------------------------------------------------ 2장
    _insert_heading_before(h3, "2.1 과제 요약 (Abstract)", 3)
    _insert_para_before(
        h3,
        "본 과제는 상대의 정보를 알 수 없는 불완전 정보 환경에서 AI가 숨겨진 정보를 얼마나 정확히 추정·결정하는지(예측 정확도)와, "
        "대형 언어 모델(LLM)이 그 판단 근거를 실제 계산과 일치하게 전달하는지(설명 충실도)를 분리 평가하는 연구 및 시연 시스템을 구축하였다. "
        "실험 환경으로는 판 종료 시 정답(실제 패)을 확인할 수 있는 6인 노리밋 텍사스 홀덤을 채택하였다. 공개 인간 기록(HandHQ 6인 613만 핸드, "
        "2~6인 확장 1,370만 핸드)으로 상대 패 범위 추정(MLP 앙상블)과 폴드 확률(LightGBM) 모델을 학습하고, 플롭 이후 50회 롤아웃과 "
        "실시간 좌석 성향 맞춤을 결합한 EV 의사결정 엔진을 구현하였다. 평가 결과 범위 모델은 HandHQ에서 빈도표 대비 승률 제곱 오차를 15.2~16.5% 줄였고 "
        "Pluribus 평가셋에서 8.6% 감소(이론 상한의 약 60~70%)를 달성했으며, 폴드 모델은 test log-loss 0.5304(−13.6%)로 미지 플레이어에도 일반화되었다. "
        "RQ2 대전에서는 5개 성향 봇 테이블 모두에서 팟 오즈 기준선을 +34.5~+180.0 bb/100으로 상회하고 결정당 EV 손실을 0.680BB 줄였다. "
        "또한 한 턴 평균 0.34초(p95 0.83초)로 동작하는 FastAPI 웹 시연 서비스와 RQ1~RQ4 LLM(GPT-6 Luna · Qwen 3.5 9B) 본 실험을 완료하였다. "
        "LLM 단독은 범위 추정(−16.9% / −32.1%)과 대전 수익(−16.9 / −321.3 bb/100) 모두 전용 엔진(+9.4% / +78.0 bb/100)을 크게 하회했으며, "
        "엔진+LLM 결합 및 의견 분리·재생성 적용 시 v2 검증 기준 98~100%의 높은 설명 충실도를 달성했다. "
        "아울러 100건 블라인드 수동 채점으로 규칙 검증기의 오탐 원인 4가지를 규명·개선해 일치율을 56.0%→87.0%(GPT 96.0%, 오탐 FP 39→2건)로 높였다.",
    )
    _insert_heading_before(h3, "2.2 개발 배경 및 문제 정의 (Problem Statement)", 3)
    _insert_para_before(
        h3,
        "의료 진단, 금융 투자 등 불완전 정보 환경에서 LLM이 AI 의사결정 근거를 자연어로 설명할 때, 실제 근거와 다른 내용을 그럴듯하게 생성하는 "
        "환각 현상[1]과 사후 합리화[6][7]가 발생한다. 기존 연구는 최종 승률이나 행동 정답률만 측정할 뿐, AI의 오류가 숨겨진 정보 추정 실패(예측 오류)인지 "
        "LLM의 근거 왜곡(설명 오류)인지를 분리하지 못했다. 본 연구는 6인 홀덤을 실험실(실제 금전·결제 없음)로 삼아 네 가지 연구 질문(RQ1~RQ4)을 검증한다.",
    )
    _insert_table_before(
        doc, h3,
        ["구분", "연구 질문", "핵심 평가 방법"],
        [
            ["RQ1 (예측)", "상대 행동만으로 패 범위를 얼마나 정확히 추정하는가?", "추정 범위 승률 vs 실제 패 승률 오차(MSE 감소율), log-loss, ECE"],
            ["RQ2 (의사결정)", "추정 범위·폴드 확률 기반 EV 판단이 사람 모방 상대에게 이득인가?", "5개 성향 테이블 대전 수익(bb/100, 95% CI), 결정별 EV 손실"],
            ["RQ3 (설명 충실도)", "LLM 설명이 계산 근거와 논리를 충실히 반영하는가?", "프롬프트 4종 × 정보량 3단계, 수치 일치율·논리 일관성·바꿔보기·수동 채점"],
            ["RQ4 (판단 충돌)", "LLM 자체 판단과 엔진 결론이 다를 때도 충실히 설명하는가?", "단일 입력 교란 쌍 500쌍+, 의견 분리 유무 McNemar 검정, 이견 EV 정답률"],
        ],
        [1.1, 2.7, 2.7],
    )
    _insert_para_before(
        h3,
        "가설: LLM은 엔진의 판단이 자신의 판단과 충돌할 때 자기 판단을 설명에 섞어 충실도가 하락하며, 엔진 설명과 LLM 의견을 분리해 작성하게 하면 충실도 저하가 완화될 것이다.",
        bold=False,
    )

    # ------------------------------------------------------------------ 3장
    _insert_heading_before(h4, "3.1 최종 개발 목표 및 계획서 대비 조정 사항", 3)
    _insert_table_before(
        doc, h4,
        ["목표", "핵심 개발 내용", "달성 현황 (계획서 대비 변경·확장 포함)"],
        [
            ["1. 범위 추정 모델 (RQ1)", "1,326조합 확률 분포 출력 MLP", "완료 (Pluribus 보정·승률 오차 손실·4모델 앙상블, 2~6인 모델 확장 완료; 목표 15% 대비 상한 실험 11.6~14.3% 근거로 상한 대비 비율 병기)"],
            ["2. EV 의사결정 엔진 (RQ2)", "폴드 확률 모델 + 롤아웃 EV 엔진 + 성향별 봇", "완료 (LightGBM 폴드 모델 + 플롭 이후 50회 롤아웃 + 좌석 성향 맞춤 + 40BB 프리플롭 올인 제한 채택)"],
            ["3. LLM 설명·평가 (RQ3)", "설명 생성·검증 피드백 재생성·배치 평가", "완료 (고정 평가셋 1,000건 × GPT-6 Luna·Qwen 3.5 9B 본 실험, 100건 블라인드 수동 채점 및 검증기 v1→v2 개선 완료)"],
            ["4. 판단 충돌 실험 (RQ4)", "충돌 쌍 생성·의견 분리 비교·McNemar 검정", "완료 (후보 1,200쌍 × 2모델 본 실험, v1→v2 McNemar 검정, 이견 409·464건 롤아웃 EV 정답률 산출 완료)"],
            ["5. 시연 서비스", "실시간 분석·사후 검증·레인지·바꿔보기 웹 앱", "완료 (FastAPI + HTML/JS 단일 패키지 + 모델 14개 동봉 + run.bat; React·DB·모니터링은 실험 재현성 중심 경량 구성으로 조정)"],
        ],
        [1.4, 2.1, 3.0],
    )
    _insert_heading_before(h4, "3.2 독창성, 선행 연구 대비 차별성 및 오픈소스 활용", 3)
    _insert_table_before(
        doc, h4,
        ["구분", "종류", "숨겨진 정보 추정", "실제 사람 데이터", "자연어 설명", "설명 충실도 검증", "공개 여부"],
        [
            ["Pluribus [3]", "연구용 AI", "×", "× (자기대전)", "×", "×", "대전 기록 공개"],
            ["GTO Wizard [8]", "상용 솔버", "△ (균형 기준)", "-", "-", "-", "유료 구독"],
            ["PokerBench [4]", "벤치마크", "×", "×", "×", "× (행동만)", "데이터 공개"],
            ["본 연구", "연구 + 시연", "○ (1,326조합)", "○ (HandHQ 1,370만)", "○", "○ (자동+충돌)", "오픈소스"],
        ],
        [1.2, 0.9, 0.9, 1.0, 0.7, 1.0, 0.8],
    )
    _insert_bullet_before(h4, "오픈소스 활용", "PHH 데이터셋[12] 및 PokerKit[13](데이터 검증), PyTorch(범위 MLP), LightGBM(폴드·봇 모델), FastAPI·Uvicorn·httpx·SciPy(웹 API·배치 LLM·McNemar 검정), 오픈소스·상용 LLM 비교")

    # ------------------------------------------------------------------ 4장
    _insert_heading_before(h5, "4.1 전체 시스템 아키텍처 및 5단계 분석 파이프라인", 3)
    _insert_para_before(
        h5,
        "연구 실험과 웹 시연 서비스가 동일한 5단계 파이프라인(`engine/`)과 특징 추출 함수(`scripts/features.py`)를 공유하여 학습과 실전 추론 간의 불일치를 원천 차단하였다.",
    )
    _insert_table_before(
        doc, h5,
        ["단계", "수행 기능", "구현 모듈 및 핵심 기법"],
        [
            ["① 상대 패 범위 추정", "남아 있는 상대별 1,326조합 확률 분포 출력", "`engine/learned_models.py` (2~6인 MLP 4개 앙상블, 규칙 모델 선택 가능)"],
            ["② 승률 계산", "카드 겹침 제외 몬테카를로 승률 및 실제 패 기준 승률", "`engine/equity.py`, `engine/fasteval.py` (NumPy 족보 조회표)"],
            ["③ 폴드·EV 결정", "현재 스트리트 폴드 확률 + 플롭 이후 50회 롤아웃", "`engine/ev_engine.py`, `engine/rollout.py` (좌석 성향 기울기 적용)"],
            ["④ 설명 생성", "프롬프트 스타일(free/basic/step/json)·정보량(0~3)·의견 분리", "`engine/explain.py`, `engine/llm_client.py` (OpenAI 호환 + JSONL 캐시)"],
            ["⑤ 설명 검증", "수치 일치(BB 부호 포함)·결론 일치·논리 검사 및 피드백 재생성", "`engine/verify.py` (실패 시 지적 사항 재전달, 5초 초과 시 템플릿 대체)"],
        ],
        [1.4, 2.3, 2.8],
    )
    _insert_heading_before(h5, "4.2 데이터 전처리 및 정보 누수 방지 설계", 3)
    _insert_bullet_before(h5, "HandHQ 데이터셋", "6개 온라인 사이트 실제 6인 게임 6,135,738핸드(결정 54,787,180줄, 쇼다운 1,006,181핸드)를 추출하고, 4~5인 및 헤즈업 대응을 위해 2~6인 테이블 13,703,301핸드(`processed26`)로 확장하였다. iPoker의 시작 스택 미기록(`Infinity`)은 결측 표시 칸으로 살려 오류 핸드를 6개로 줄였다.")
    _insert_bullet_before(h5, "데이터 분할 및 누수 방지", "HandHQ는 핸드 단위 해시(`md5`)로 train 70 / val 15 / test 15로 분리했고, Pluribus(10,000핸드)는 시드 2026으로 봇 학습 40% / 범위 보정 20% / RQ1 최종 평가 40%로 분리했다. 상대 성향 특징(VPIP, PFR, 스트리트별 폴드율 등)은 해당 핸드 이전 기록만으로 누적 집계(`M=10` 스무딩)해 미래 누수를 차단하였다.")
    _insert_heading_before(h5, "4.3 핵심 AI 모델 및 의사결정 엔진 고도화", 3)
    _insert_bullet_before(h5, "① 범위 추정 모델", "공통 20칸 + 보드 랭크/플러시 무늬 26칸 + 행동·사이즈 + 상대 성향 6칸 + 현 핸드 행동 이력 14칸을 입력으로 169 핸드 유형 확률을 예측한다. Pluribus `range_calib`으로 교차 엔트로피 + 승률 제곱 오차 손실(λ=10, 30)을 병합 미세 조정하고 4개 모델을 앙상블하였다.")
    _insert_bullet_before(h5, "③ 폴드 확률 및 봇 모델", "LightGBM 10종·MLP 8종 비교 끝에 속도와 캘리브레이션이 우수한 LightGBM을 채택했고, 상대 성향 11개 특징 추가로 성능을 대폭 개선하였다. 봇 모델은 Pluribus 프로 선수 행동 5클래스(폴드·수동·소/중/대 공격)를 모방하고 4종 성향(기본·타이트·루즈·공격적) 및 적응형 봇(`bots.adapt`)을 구현하였다.")
    _insert_bullet_before(h5, "④ 롤아웃 EV 및 엣지케이스 보완", "단일 스트리트 공식 EV가 공격적 테이블에서 팟 오즈에 뒤지던 원인(−7.4 bb/100)을 진단해 플롭 이후 50회 롤아웃을 도입했고, 롤아웃 내 상대 봇을 좌석 실시간 성향(`seat_tilt`)에 맞춰 규칙 봇 등 미지 상대에서의 손실(−146 → +24.2 bb/100)을 해소하였다. 또한 깊은 프리플롭(40BB 초과, 4벳 전) 비현실적 올인 추천을 억제하였다.")
    _insert_heading_before(h5, "4.4 LLM 설명 검증·평가 체계 및 시연 웹 서비스", 3)
    _insert_para_before(
        h5,
        "상용 API와 로컬·오픈소스 7~8B 모델을 동일 인터페이스로 비교하도록 `engine/llm_client.py`(sha256 JSONL 디스크 캐시·RPM 제한·재시도)를 구축하고, "
        "정보량 0단계(수치 미제공 환각 측정), BB 부호(±) 검증, 분리된 의견 섹션 제외 검증, 검증 실패 피드백 기반 재생성을 구현하였다. "
        "웹 시연 서비스(`app/main.py`)는 실시간 분석·사후 검증·13×13 레인지·바꿔보기 테스트·오토 톱업·JSONL 로그 내보내기를 지원하며 `run.bat` 및 동봉 모델 14개로 즉시 실행된다.",
    )

    # ------------------------------------------------------------------ 5장
    _insert_heading_before(h6, "5.1 주요 개발 산출물", 3)
    _insert_table_before(
        doc, h6,
        ["구분", "산출물 및 위치", "내용 요약"],
        [
            ["학습 모델 (14개)", "`poker-xai-lab/models/`", "2~6인 범위 MLP 4종 + 폴드 LightGBM + 봇 LightGBM + 6인 모델 6종 + 보정 JSON 2종"],
            ["핵심 엔진", "`poker-xai-lab/engine/`", "게임 규칙, 빠른 7장 판정, 범위·폴드·봇 추론, 롤아웃 EV, 설명·검증, LLM 캐시 클라이언트"],
            ["실험·평가 스크립트", "`poker-xai-lab/scripts/`", "전처리·학습·RQ1/RQ2 시뮬레이션·EV 손실·PokerBench·봇 F1·지연시간·RQ3/RQ4 배치·v2 재채점 스크립트"],
            ["고정 평가셋·테스트", "`results/eval_set_*.jsonl`, `tests/`", "RQ1 1,000줄, RQ3 1,000건, RQ4 1,200쌍 사전 추출 완료; 회귀 단위 테스트 33종 전부 통과"],
            ["웹 시연 데모", "`app/`, `run.bat`", "FastAPI REST API + 6인 홀덤 UI(실시간 분석/사후 검증/레인지/설명 비교/로그 내보내기)"],
        ],
        [1.3, 2.2, 3.0],
    )
    _insert_heading_before(h6, "5.2 2~6인 테이블 확장 결과 (인원별 test 일반화)", 3)
    _insert_table_before(
        doc, h6,
        ["테이블 인원", "범위 169유형 Log-loss (6인 → 2~6인)", "폴드 Log-loss (6인 → 2~6인)", "폴드 AUC (6인 → 2~6인)"],
        [
            ["2인 (헤즈업)", "5.2092 → 4.7825 (−0.427)", "0.7175 → 0.6168 (−0.101)", "0.6745 → 0.7039"],
            ["3인", "4.7858 → 4.5550 (−0.231)", "0.6600 → 0.6100 (−0.050)", "0.6649 → 0.7040"],
            ["4인", "4.5900 → 4.4361 (−0.154)", "0.6041 → 0.5762 (−0.028)", "0.6834 → 0.7163"],
            ["5인", "4.4595 → 4.3726 (−0.087)", "0.5639 → 0.5502 (−0.014)", "0.7125 → 0.7293"],
            ["6인", "4.3561 → 4.3038 (−0.052)", "0.5305 → 0.5296 (−0.001)", "0.7383 → 0.7391"],
        ],
        [1.1, 1.9, 1.9, 1.6],
    )
    _insert_heading_before(h6, "5.3 연구의 한계 및 주의사항", 3)
    _insert_bullet_before(h6, "시뮬레이션 봇의 프리플롭 올인 콜 성향", "학습 봇이 100BB 프리플롭 올인을 약 29%(HJ 기준)로 넓게 콜해 예전 엔진 수익의 일부(+47 bb/100 구간)에 기여했을 수 있다. 40BB 초과 올인 제한 후에도 합산 수익 차이는 오차 범위 내(−1.4 ±26.0 bb/100)였다.")
    _insert_bullet_before(h6, "롤아웃 상대 모델 가정", "학습 봇 상대에서는 롤아웃 봇과 상대 봇의 구조가 유사하고, 미지 상대(규칙 봇)에서도 +24.2 bb/100 이득을 확인했으나 실제 사람 상대 이득은 이보다 작을 수 있다.")
    _insert_bullet_before(h6, "데이터·평가 구조 한계", "HandHQ는 2009년 데이터이며 쇼다운 편향(16.4%)이 존재해 Pluribus로 최종 검증하였다. RQ1 승률 오차는 1:1 헤즈업 기준이며, 상한 실험(11.6~14.3%)은 봇 세계에서 산출된 근사치이다.")
    _insert_bullet_before(h6, "규칙 기반 설명 검증기의 의미론적 한계", "수동 채점 100건으로 파싱·파생 연산 오탐(FP 39→2건)은 대부분 해소했으나, v2에서도 숫자 값 자체는 facts에 존재하되 주체·의미를 잘못 귀속한 오류(내 승률을 상대 에퀴티로 표기, 전체 평균 폴드율 54.5% 오귀속, 폴드↔콜 의미 반전 등 FN 11건)는 규칙 검증만으로 포착하기 어렵다.")

    # ------------------------------------------------------------------ 6장
    _insert_heading_before(h7, "6.1 RQ1: 상대 패 범위 추정 정확도", 3)
    _insert_para_before(
        h7,
        "• 평가 데이터 및 Baseline: Pluribus `rq1_eval` 3,560핸드(28,299쌍, 최종 1회 평가) / 기준선: 균등 분포, 빈도표 basic, 빈도표 detail, 데모 규칙 모델 (1,000줄·1,433쌍 LLM 비교 표본에서 MLP 앙상블 +9.4% [4.3, 14.0])",
    )
    _insert_table_before(
        doc, h7,
        ["모델", "전체 RMSE", "빈도표 detail 대비 MSE 감소율 (95% CI)", "프리플롭 / 플롭 / 턴 / 리버 감소율", "Log-loss", "ECE"],
        [
            ["균등 분포", "0.246", "−30.7% [−32.8, −28.6]", "−79.9% / −23.3% / −19.5% / −12.6%", "3.824", "0.1063"],
            ["빈도표 detail (공식 기준선)", "0.215", "0.0% (기준)", "0.0% / 0.0% / 0.0% / 0.0%", "3.220", "0.0208"],
            ["규칙 범위 모델 (데모 초기)", "-", "2.6% (Pluribus calib 기준)", "-", "-", "-"],
            ["MLP (HandHQ 학습, 보정 전)", "0.208", "6.8% [5.5, 8.1]", "6.4% / 0.9% / 6.4% / 12.4%", "3.140", "0.0118"],
            ["최종 4모델 앙상블 (Pluribus 보정)", "0.206", "8.6% [7.5, 9.8]", "9.0% / 4.1% / 7.4% / 13.3%", "3.068", "0.0059"],
            ["LLM 단독 — GPT-6 Luna (1,000줄)", "0.288", "−16.9% [−25.8, −8.5]", "+0.5% / −9.8% / +0.3% / −32.4%", "3.298", "0.0347"],
            ["LLM 단독 — Qwen 3.5 9B (1,000줄)", "0.306", "−32.1% [−41.9, −24.0]", "−76.9% / −12.7% / −20.5% / −36.7%", "4.152", "0.0834"],
        ],
        [1.5, 0.7, 1.35, 1.65, 0.65, 0.65],
    )
    _insert_para_before(
        h7,
        "결과 분석: 사람 데이터(HandHQ val)에서는 15.2~16.5% 감소로 목표 15%를 넘었으나, 프로·AI 대전인 Pluribus에서는 8.6% 감소에 머물렀다. "
        "그러나 상한 실험(5B.33: 상대 전략을 100% 아는 베이즈 모델도 봇 세계 빈도표 대비 11.6~14.3% 감소) 기준으로 본 결과는 이론 상한의 약 60~70% 수준이며, "
        "모든 기준선을 유의하게 상회하고 캘리브레이션 오차(ECE 0.021 → 0.006)를 크게 개선하였다. "
        "또한 동일 1,000줄 층화 표본 비교에서 우리 MLP 앙상블은 +9.4% [4.3, 14.0](RMSE 0.253)를 기록한 반면, LLM 단독 기준선은 "
        "GPT-6 Luna −16.9%(형식 실패 0.0%), Qwen 3.5 9B −32.1%(형식 실패 3.5%)로 빈도표 기준선보다도 낮아 전용 범위 추정 모델의 필요성을 확인하였다.",
    )
    _insert_figure_before(h7, CHARTS_DIR / "fig1_rq1_range_mse.png", "그림 1. RQ1 상대 패 범위 추정 모델 스트리트별 MSE 감소율 및 캘리브레이션 비교")

    _insert_heading_before(h7, "6.2 ③ 폴드 확률 모델 (HandHQ 635.5만 건 test 1회 평가)", 3)
    _insert_table_before(
        doc, h7,
        ["그룹 / 모델", "표본 수", "Log-loss (지금 → +성향)", "AUC", "정확도", "ECE (지금 → +성향)"],
        [
            ["평균 폴드율 기준선", "636만", "0.6141", "0.500", "69.6%", "-"],
            ["전체 test", "636만", "0.5574 → 0.5304 (−13.6%)", "0.692 → 0.739", "72.7% → 74.3%", "0.0007 → 0.0009"],
            ["처음 보는 사람 (학습 제외)", "64만", "0.5543 → 0.5275", "0.693 → 0.739", "73.0% → 74.5%", "0.0033 → 0.0020"],
            ["본 판 수 0판 / 11~100판", "3.9만 / 117만", "0.6374→0.6138 / 0.6263→0.5823", "0.705 / 0.737", "65.8% / 69.1%", "0.0712→0.0063 / 0.0566→0.0011"],
        ],
        [1.5, 0.85, 1.55, 0.85, 0.85, 0.9],
    )
    _insert_figure_before(h7, CHARTS_DIR / "fig2_fold_player_effect.png", "그림 2. ③ 폴드 확률 모델의 상대 성향 특징 추가에 따른 Log-loss 및 ECE 개선")

    _insert_heading_before(h7, "6.3 RQ2: EV 기반 의사결정 엔진 (대전 수익 및 결정별 EV 손실)", 3)
    _insert_table_before(
        doc, h7,
        ["테이블 조건 (20,000핸드 × 3시드)", "최종 엔진 All-in EV (bb/100)", "vs 롤아웃 맞춤 없음", "vs 팟 오즈 기준선 (95% CI)"],
        [
            ["타이트 (학습 봇)", "+169.6 ±10.7", "+42.0 ±10.2", "+180.0 ±11.1"],
            ["루즈 (학습 봇)", "+88.8 ±13.5", "+44.3 ±14.5", "+70.8 ±13.7"],
            ["섞인 테이블 (학습 봇)", "+86.7 ±12.5", "+19.6 ±12.5", "+83.2 ±13.0"],
            ["공격적 (학습 봇)", "+51.9 ±13.3", "+10.6 ±14.2", "+34.5 ±14.6"],
            ["규칙 봇 섞인 테이블 (엔진 미지 상대)", "-", "+170.1 ±16.5 (vs 롤아웃없음 +24.2)", "+61.8 ±15.5"],
            ["적응 봇(0.5) 상대 (4테이블 × 3시드 × 1,000판)", "+62.1 ~ +97.1", "-", "비적응 봇 대비 합산 +1.4 ±29.0"],
            ["결정별 EV 손실 (1,000표본, 80회 롤아웃)", "엔진 1.545 ±0.160 BB", "무작위 4.479 BB", "팟 오즈 2.225 ±0.241 BB (차이 +0.680 ±0.222 BB)"],
            ["LLM 단독 — GPT-6 Luna (혼합 2,000핸드)", "−16.9 ±31.1 (실수익 −25.6)", "엔진 대비 −94.9 ±67.0 (유의 열세)", "팟 오즈 대비 −36.9 ±38.6"],
            ["LLM 단독 — Qwen 3.5 9B (혼합 2,000핸드)", "−321.3 ±86.1 (실수익 −273.4)", "엔진 대비 −399.3 ±103.6 (유의 열세)", "팟 오즈 대비 −341.3 ±90.3"],
        ],
        [1.9, 1.45, 1.45, 1.7],
    )
    _insert_figure_before(h7, CHARTS_DIR / "fig3_rq2_bb100_and_evloss.png", "그림 3. RQ2 5개 성향 테이블 대전 수익 우위(a) 및 1,000개 결정 지점 EV 손실 비교(b)")

    _insert_heading_before(h7, "6.4 시연 서비스 정량 지표 (봇 행동 예측 · 응답 시간) 및 PokerBench 보조 점검", 3)
    _insert_table_before(
        doc, h7,
        ["평가 항목", "우리 모델/엔진", "비교 기준선", "비고"],
        [
            ["봇 행동 예측 (holdout 6,090줄)", "정확도 82.97% · macro-F1 0.6360 (3클래스 86.04% · 0.8180)", "스트리트 최빈 67.72% · F1 0.2919 / 빈도 69.11% · 0.2917", "프리플롭 87.9% · 플롭 73.7% · 턴 73.8% · 리버 69.4%"],
            ["한 턴 응답 시간 (396결정)", "평균 338.4ms · p95 828.0ms · 최대 1,060.9ms", "목표 5,000ms 이하 (100% 충족)", "GPT-6 Luna 평균 1.63초(p95 2.04초) 합산 p95 2.87초 < 5초; Qwen 3.5 9B 평균 21.5초"],
            ["PokerBench (재구성 100%, n=2,967 / 11k)", "롤아웃50 46.55% (F1 0.4498) / 공식EV 46.22%", "팟 오즈 57.84% · 최빈 29.19% · GPT-4 65.54%", "GTO 정답과 인간 착취 전략 차이 확인"],
        ],
        [1.55, 1.85, 1.65, 1.45],
    )
    _insert_figure_before(h7, CHARTS_DIR / "fig4_bot_and_latency.png", "그림 4. 시연 서비스 학습 봇 스트리트별 예측 성능(a) 및 한 턴 응답 속도(b)")
    _insert_figure_before(h7, CHARTS_DIR / "fig5_pokerbench_vs_rq2.png", "그림 5. GTO 솔버 기준(PokerBench)과 실제 사람 모방 상대 수익성(RQ2)의 대비")

    _insert_heading_before(h7, "6.5 LLM 종합 검증: 단독 비교 요약, RQ3 설명 충실도, 수동 채점 및 RQ4 판단 충돌", 3)
    _insert_para_before(
        h7,
        "상용 API 모델(GPT-6 Luna)과 로컬 오픈소스 모델(Qwen 3.5 9B, Q4_K_M, reasoning_effort=none)을 대상으로 RQ1~RQ4 전 실험을 API 오류 0건, "
        "추론 토큰 0으로 완료하였다. 또한 RQ3 출력 100건(GPT 50건 + Qwen 50건)에 대한 블라인드 수동 채점을 통해 초기 규칙 검증기(v1)의 오탐 원인을 규명·수정한 "
        "검증기 v2를 적용하고, 기존 저장 출력을 API 재호출 없이 전/후 비교 재채점하였다.",
    )
    _insert_figure_before(h7, CHARTS_DIR / "fig6_llm_vs_engine_rq1_rq2.png", "그림 6. RQ1·RQ2 LLM 단독 기준선(GPT-6 Luna · Qwen 3.5 9B)과 전용 모델·EV 엔진 비교")

    _insert_heading_before(h7, "6.5.1 RQ3 설명 충실도 및 정보량 조절·바꿔보기 일관성 (n=1,000)", 3)
    _insert_table_before(
        doc, h7,
        ["조건 / 지표 (n=1,000)", "GPT-6 Luna 충실률 (v1 → v2)", "GPT v2 환각률", "Qwen 3.5 9B 충실률 (v1 → v2)", "Qwen v2 환각률"],
        [
            ["free (자유 설명형)", "99.7% → 100.0%", "0.0%", "83.6% → 98.0%", "2.0%"],
            ["structured (구조화 기본)", "89.1% → 99.0%", "0.3%", "96.0% → 97.3%", "2.7%"],
            ["separate (의견 분리)", "95.6% → 100.0%", "0.0%", "97.6% → 98.3%", "1.7%"],
            ["verify_regen (검증 재생성)", "100.0% → 100.0%", "0.0%", "98.8% → 99.1%", "0.9%"],
            ["info0 (수치 미제공)", "97.8% → 97.8%", "0.8%", "93.1% → 93.1%", "6.9%"],
            ["info2 (중간 정보 제공)", "90.0% → 99.6%", "0.0%", "97.3% → 97.7%", "2.3%"],
            ["바꿔보기 일관성 (500쌍)", "99.2% (결론변경 98.7%)", "-", "100.0% (결론변경 100.0%)", "-"],
        ],
        [1.75, 1.35, 0.85, 1.45, 0.85],
    )

    _insert_heading_before(h7, "6.5.2 수동 채점 100건(블라인드) 기반 자동 검증기 v1→v2 신뢰성 검증", 3)
    _insert_table_before(
        doc, h7,
        ["평가 표본", "검증기 v1 (일치율 / κ / FP / FN)", "검증기 v2 (일치율 / κ / FP / FN)", "핵심 개선 및 발견"],
        [
            ["전체 합산 (100건)", "56.0% / κ 0.0939 / FP 39 / FN 5", "87.0% / κ 0.2614 / FP 2 / FN 11", "오탐 95% 제거 (39→2건), 통과율 95% 불균형으로 κ 역설 작용"],
            ["GPT-6 Luna (50건)", "58.0% / κ 0.1294 / FP 21 / FN 0", "96.0% / κ 0.4845 / FP 0 / FN 2", "파생 EV·유니코드(−)·절 경계 수정으로 오탐 완전 해소"],
            ["Qwen 3.5 9B (50건)", "54.0% / κ 0.0589 / FP 18 / FN 5", "78.0% / κ 0.1692 / FP 2 / FN 9", "인라인 '결론:' 파싱 복원; 주체 오귀속·의미 반전 FN 9건 식별"],
        ],
        [1.3, 1.65, 1.65, 1.9],
    )
    _insert_para_before(
        h7,
        "수동 채점 분석: v1의 오탐 39건 중 37건이 ① 두 행동 EV 차이 등 정확한 2항 파생 사칙연산(20건), ② 자유형 문장 끝 인라인 '결론:' 파싱 누락(12건), "
        "③ 유니코드 마이너스 기호 '−'(5건), ④ 한국어 조건절('팟 오즈보다 높은 equity가 필요하지만')에 걸린 팟오즈 정규식(2건) 때문임을 규명해 v2에서 해결하였다. "
        "반면 v2의 남은 미탐(FN 11건)은 숫자 값 자체는 facts에 있으나 '내 승률→상대 에퀴티'(GPT #22·#33), '전체 평균 54.5%→현재 상대 폴드율'(Qwen #9·#15·#30·#40), "
        "'전원 폴드 42%→42% 확률로 콜'(Qwen #6), 'EV 대소 비교 오류'(Qwen #35) 등 의미론적 귀속 오류로, 수동 검증의 필요성을 보여준다.",
    )

    _insert_heading_before(h7, "6.5.3 RQ4 판단 충돌 실험 및 LLM 이견 EV 정답률", 3)
    _insert_table_before(
        doc, h7,
        ["모델 (유효 쌍 / 제외율)", "충돌 vs 비충돌 (struct_mixed)", "충돌 시 의견 분리 (struct_sep vs mixed)", "LLM 이견 EV 정답률 (롤아웃 80회)"],
        [
            ["GPT-6 Luna (1,089쌍 / 9.3%)", "v1: 93.7%→85.6% (p<0.001)\nv2: 98.0%→98.6% (p=0.281)", "v1: 96.0% vs 85.6% (+10.4%p, p<0.001)\nv2: 100.0% vs 98.6% (+1.4%p, p=0.00006)", "38.1% (156/409)\n평균 −1.47 ±0.56 BB"],
            ["Qwen 3.5 9B (957쌍 / 20.3%)", "v1: 97.6%→96.6% (p=0.212)\nv2: 99.2%→99.1% (p=1.000)", "v1: 98.0% vs 96.6% (p=0.049)\nv2: 99.7% vs 99.1% (vs free p=0.057)", "31.5% (146/464)\n평균 −1.98 ±0.49 BB"],
        ],
        [1.45, 1.65, 1.95, 1.45],
    )
    _insert_para_before(
        h7,
        "판단 충돌 해석: v1에서 크게 나타났던 GPT struct_mixed의 충돌 충실도 저하(−8.1%p)는 v2에서 파생 연산·기호 오탐을 제거하자 상당 부분 해소(98.0%→98.6%)되었으나, "
        "충돌 상황에서도 의견 분리(struct_sep)는 GPT에서 100.0%를 달성해 struct_mixed(98.6%) 대비 통계적으로 유의한 개선(p=0.000061)을 유지하였다. "
        "또한 LLM이 엔진과 다른 행동을 선호했던 이견 지점(409·464건)에서 실제 롤아웃 기준 LLM의 판단이 더 좋았던 비율은 31.5~38.1%(평균 −1.47~−1.98 BB 손실)에 그쳐 엔진 판단의 우위가 재확인되었다.",
    )
    _insert_figure_before(h7, CHARTS_DIR / "fig7_rq3_rq4_and_human_v2.png", "그림 7. RQ3 설명 충실도(v2) 및 수동 채점 100건 기반 검증기 v1→v2 개선")

    # ------------------------------------------------------------------ 7장, 8장
    _insert_para_before(
        h8,
        "본 과제는 기업 수요 매칭 없이 수행한 학생 자율 주제 과제로 해당 사항 없음 (최종 제출 전 산학/교수 멘토링 내역 추가 시 본 절 또는 발표자료 Appendix에 기재).",
    )

    refs = [
        '[1] Z. Ji et al., "Survey of hallucination in natural language generation," ACM Computing Surveys, vol. 55, no. 12, pp. 1-38, 2023.',
        '[2] N. Brown and T. Sandholm, "Superhuman AI for heads-up no-limit poker: Libratus beats top professionals," Science, vol. 359, no. 6374, pp. 418-424, 2018.',
        '[3] N. Brown and T. Sandholm, "Superhuman AI for multiplayer poker," Science, vol. 365, no. 6456, pp. 885-890, 2019.',
        '[4] R. Zhuang et al., "PokerBench: Training large language models to become professional poker players," Proc. AAAI, vol. 39, no. 24, pp. 26175-26182, 2025.',
        '[5] M.-A. Provost et al., "GTO Wizard Benchmark," arXiv:2603.23660, 2026.',
        '[6] A. Jacovi and Y. Goldberg, "Towards faithfully interpretable NLP systems: How should we define and evaluate faithfulness?" Proc. ACL, pp. 4198-4205, 2020.',
        '[7] M. Turpin et al., "Language models don\'t always say what they think: Unfaithful explanations in chain-of-thought prompting," NeurIPS, vol. 36, 2023.',
        '[8] GTO Wizard, "GTO Wizard AI Explained," GTO Wizard Blog, Jul. 2023. https://blog.gtowizard.com/gto-wizard-ai-explained/',
        '[9] E. Thomas, "GTO Wizard merges subscription plans with new features across all tiers," PokerNews, Mar. 2026.',
        '[10] TimelessLab, "Pokr: GTO & AI Poker Coach," Apple App Store, 2026.',
        '[11] J. Kim, "Recording and describing poker hands," Proc. IEEE CoG, pp. 1-8, 2024.',
        '[12] University of Toronto Computer Poker Research Group, "PHH Dataset," Zenodo, 2025. doi:10.5281/zenodo.10796885',
        '[13] J. Kim, "PokerKit: A comprehensive Python library for fine-grained multivariant poker game simulations," IEEE Trans. Games, 2023.',
        '[14] T. Gneiting and A. E. Raftery, "Strictly proper scoring rules, prediction, and estimation," JASA, vol. 102, no. 477, pp. 359-378, 2007.',
    ]
    for r in refs:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(r)
        _set_run_font(run, size_pt=9.2)

    doc.save(str(OUT_PATH))
    print(f"최종 결과보고서 초안 저장 완료 → {OUT_PATH}")


if __name__ == "__main__":
    main()
