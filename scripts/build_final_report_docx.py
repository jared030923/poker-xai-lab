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
        ("팀 명: Team 2                                              분반/조: SW 1분반 2조", False),
        ("GitHub / Notion 페이지: https://github.com/jared030923/poker-xai-lab", False),
        ("[팀원1] 성명: 김건       학번: 202234859  이메일: kimkhann@gachon.ac.kr  Github: https://github.com/kimkhann", False),
        ("[팀원2] 성명: 박서연     학번: 202234891  이메일: 202234891@gachon.ac.kr  Github: https://github.com/202234891seoyeon", False),
        ("[팀원3] 성명: 장승우     학번: 202234926  이메일: jared117@gachon.ac.kr  Github: https://github.com/jared030923", False),
        ("[팀원4] 성명: 오지윤     학번: 202431638  이메일: ohjiyun0312@gachon.ac.kr  Github: https://github.com/202431638ohjiyun", False),
        ("[역할분담] A: 데이터·범위 추정 모델(RQ1) / B: EV 엔진·폴드 확률·봇 모델(RQ2) / C: LLM 설명·설명 평가(RQ3, RQ4) / D: 시연 서비스·인프라", False),
    ])
    _replace_cell_lines(t1.rows[5].cells[1], [
        ("성 명: ", False),
        ("학 과: ", False),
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

    markers = [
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
    ]
    for p in list(doc.paragraphs):
        if any(marker in p.text for marker in markers):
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
        "판 종료 시 실제 패를 확인할 수 있는 6인 노리밋 텍사스 홀덤을 실험 환경으로 삼아, 공개 인간 기록(HandHQ 6인 613만 핸드, 2~6인 확장 1,370만 핸드)과 "
        "프로·AI 대전 기록(Pluribus 1만 핸드)으로 상대 패 범위 추정(MLP 앙상블)·폴드 확률(LightGBM)·플롭 이후 50회 롤아웃 EV 엔진과 LLM 검증·시연 체계를 구현하였다.",
    )
    _insert_bullet_before(
        h3,
        "RQ1 (상대 패 범위 추정)",
        "공식 평가셋 Pluribus rq1_eval(3,560핸드·28,299쌍)에서 빈도표 대비 승률 제곱 오차를 8.6% 줄여 계획서 목표(15%)에는 미달했으나, "
        "봇 세계 베이즈 이론 상한(11.6~14.3%) 대비 근사 약 60~70% 수준이며 모든 기준선을 유의하게 상회하고 ECE를 0.021→0.006으로 개선하였다. "
        "(쇼다운 편향이 있는 인간 데이터 HandHQ val 보조 비교에서는 15.2~16.5% 감소.) 1,000줄 층화 비교 표본에서는 전용 MLP 앙상블(+9.4%)이 "
        "LLM 단독(GPT-6 Luna −16.9%, Qwen 3.5 9B −32.1%)을 크게 앞섰다.",
    )
    _insert_bullet_before(
        h3,
        "RQ2 (EV 의사결정)",
        "폴드 LightGBM(test log-loss 0.5304, −13.6%, 미지 플레이어 64만 건 일반화)에 50회 롤아웃과 실시간 좌석 성향 맞춤을 결합해 "
        "5개 성향 봇 테이블 모두에서 팟 오즈 기준선을 +34.5~+180.0 bb/100으로 상회하고 결정당 EV 손실을 0.680BB 줄였다. "
        "동일 시드 2,000핸드 비교에서도 전용 엔진(+78.0 bb/100)이 LLM 단독(GPT-6 Luna −16.91, Qwen 3.5 9B −321.3 bb/100)을 크게 상회하였다.",
    )
    _insert_bullet_before(
        h3,
        "RQ3 (설명 충실도 및 수동 검증)",
        "수치 정보 제공 시 Bonferroni 보정 후에도 유의하게 개선되었으며(GPT 97.8%→99.6%, Qwen 93.1%→97.7%), "
        "전용 엔진 수치 제공과 의견 분리·재생성 적용 시 v2 자동 검증 기준 98~100% 충실률을 보였으나 이는 규칙 검증기 기준 상한 추정치로 해석해야 한다. "
        "블라인드 수동 채점 100건(v1 통과·실패 약 1:1 층화 표본)에서 사람 기준 충실률은 86%(GPT 94%, Qwen 78%)였으며, 오탐 4원인 수정으로 v2 오탐(FP)을 39→2건(−95%), "
        "표본 내 일치율을 56.0%→87.0%(GPT 96.0%)로 높였으나 사람 불충실 14건 중 v2 검출은 3건(재현율 21.4%)으로 의미적 오류 검출 한계를 확인하였다.",
    )
    _insert_bullet_before(
        h3,
        "RQ4 (판단 충돌)",
        "검증기 v2 기준 충돌 시 충실도 하락 가설(전반부)은 지지되지 않았고(GPT p=0.281, Qwen p=1.000; v1의 −8.1%p 하락은 검증기 오탐), "
        "충돌 시 의견 분리 개선(후반부)은 GPT에서만 유의하였다(+1.4%p, p=0.000061; Qwen p=0.146 비유의). "
        "이견 지점의 롤아웃 EV 정답률은 31.5~38.1%로 엔진이 우위이나 약 1/3에서 LLM 이견이 유효해 의견 분리 설계의 근거가 되었다.",
    )
    _insert_bullet_before(
        h3,
        "시연 서비스·인프라",
        "오프라인 벤치마크 396결정 기준 한 턴 엔진 응답 시간 평균 338.4ms(p95 828.0ms; GPT-6 Luna p95 2.04초 근사 합산값 2.87초 < 5초)와 "
        "Docker Compose·PostgreSQL·Nginx·Prometheus·Grafana·GitHub Actions CI 통합 배포 환경을 완성하였다.",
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
            ["1. 범위 추정 모델 (RQ1)", "1,326조합 확률 분포 출력 MLP", "완료 (Pluribus 보정·승률 오차 손실·4모델 앙상블, 2~6인 모델 확장; 공식 Pluribus 8.6%로 목표 15% 미달, 봇 세계 상한 11.6~14.3% 대비 근사 약 60~70% 병기)"],
            ["2. EV 의사결정 엔진 (RQ2)", "폴드 확률 모델 + 롤아웃 EV 엔진 + 성향별 봇", "완료 (LightGBM 폴드 모델 + 플롭 이후 50회 롤아웃 + 좌석 성향 맞춤 + 40BB 프리플롭 올인 제한 채택)"],
            ["3. LLM 설명·평가 (RQ3)", "설명 생성·검증 피드백 재생성·배치 평가", "완료 (고정 평가셋 1,000건 × GPT-6 Luna·Qwen 3.5 9B 본 실험, 100건 블라인드 수동 채점 및 검증기 v1→v2 개선 완료)"],
            ["4. 판단 충돌 실험 (RQ4)", "충돌 쌍 생성·의견 분리 비교·McNemar 검정", "완료 (후보 1,200쌍 × 2모델 본 실험, v1→v2 McNemar 검정, 이견 409·464건 롤아웃 EV 정답률 산출 완료)"],
            ["5. 시연 서비스·인프라", "실시간 분석·사후 검증·레인지·바꿔보기·관측 인프라", "완료 (FastAPI + 경량 HTML/JS UI + 모델 14개 + run.bat; 프론트엔드만 React 대신 경량화하고 Docker Compose·PostgreSQL 16·Nginx·Prometheus·Grafana·GitHub Actions CI는 통합 구축)"],
        ],
        [1.4, 2.1, 3.0],
    )
    _insert_para_before(h4, "계획서 대비 주요 변경·개선 및 성능 변화 요약:", size_pt=9.8, bold=True, space_before=3, space_after=2)
    _insert_table_before(
        doc, h4,
        ["구분", "기존 기획", "진행 중 문제·제약", "변경 내용 및 성능·검증 결과"],
        [
            [
                "데이터·인원 확장",
                "6인 테이블 전용, HandHQ 날짜 기준 분할",
                "시연·실전에서 2~5인 인원 변동 시 6인 모델 오차 증가, 날짜 분할 재현성·중복 우려",
                "2~6인 1,370만 핸드 확장 + 핸드 단위 해시(md5, 70/15/15) 분할 적용. 2인 범위 Log-loss 5.2092→4.7825·폴드 0.7175→0.6168 개선(6인도 유지/개선), 미지 플레이어 64만 건 별도 일반화 검증 완료(5.2·6.2절).",
            ],
            [
                "쇼다운 편향 보정",
                "표본 수 통제 3모델 비교, Pluribus 15% 목표",
                "보정 데이터 규모(8,512줄) 제약 및 프로/AI 도메인 상한 한계 발견",
                "Pluribus range_calib 4방식(보정 없음 6.1% / 온도 T=1.24 6.8% / 온도+유형별 b 6.8% / 미세 조정 7.7%)을 쇼다운 O vs X로 분해 비교해 비쇼다운 5.3%→8.4% 개선 확인 후 4모델 앙상블 채택(공식 8.6%, 봇 세계 베이즈 상한 11.6~14.3% 대비 근사 약 60~70% 병기).",
            ],
            [
                "EV 의사결정 엔진",
                "단일 스트리트 공식 EV (성향 맞춤 없음)",
                "공격적 테이블 열세(−7.4 bb/100), 미지 규칙 봇 롤아웃 손실(−146), 봇 100BB 올인 넓은 콜(29%)",
                "플롭 이후 50회 롤아웃 + 좌석 실시간 성향 맞춤(seat_tilt) + 40BB 프리플롭 올인 제한 도입. 5개 테이블 +34.5~+180.0 bb/100(규칙 봇 +78.1 ±14.8, vs 팟 오즈 +61.8), 40BB 제한 후 수익 유지(−1.4 ±26.0) 검증.",
            ],
            [
                "LLM 설정·검증기",
                "오픈소스 7–8B · 3회 반복 · 초기 검증기 v1",
                "추론형 모델 지연/빈 출력, API 비용·캐시 재현 제약, v1 파생·기호 오탐 39건 발생",
                "Qwen 3.5 9B(Q4_K_M)·reasoning_effort=none·%p(0.5%p)/BB(0.1BB) 분리·1회 실행(GPT API 기본값[별도 미지정], Qwen temperature 0.2, N=1,000/1,200; 실행 간 변동 미측정으로 CI는 문항 표본의 변동만 반영) + 수동 100건 기반 v2 개선. 오탐 39→2건(−95%), 표본 내 일치율 56.0%→87.0%(재현율 21.4%), RQ4 v1 오탐 측정 오류 규명.",
            ],
            [
                "사용자 실험·시연 UI",
                "참가자 10~20명 플레이 설문 + React 프론트엔드",
                "일정·모집 제약 및 단일 패키지 실행 재현성 요구",
                "사용자 참여 실험 미수행 대신 HandHQ 미지 플레이어 64만 건(6.2절)·블라인드 수동 채점 100건(6.5.2절)으로 보완. 프론트엔드만 HTML/JS 경량화하고 Docker Compose·PostgreSQL·Nginx·Prometheus·Grafana·GitHub Actions CI는 통합 구축.",
            ],
        ],
        [1.05, 1.35, 1.7, 2.4],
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
    _insert_bullet_before(h4, "오픈소스 활용", "PHH 데이터셋(CC BY 4.0)[11][12] 및 PokerKit[13](데이터 검증), PyTorch(범위 MLP), LightGBM(폴드·봇 모델), FastAPI·Uvicorn·httpx·SciPy(웹 API·배치 LLM·McNemar 검정), Docker·PostgreSQL·Prometheus·Grafana, 오픈소스·상용 LLM 비교")

    # ------------------------------------------------------------------ 4장
    _insert_heading_before(h5, "4.1 전체 시스템 아키텍처 및 5단계 분석 파이프라인", 3)
    _insert_para_before(
        h5,
        "연구 실험과 웹 시연 서비스가 동일한 5단계 파이프라인(engine/)과 특징 추출 함수(scripts/features.py)를 공유하여 학습과 실전 추론 간의 불일치를 원천 차단하였다.",
    )
    _insert_table_before(
        doc, h5,
        ["단계", "수행 기능", "구현 모듈 및 핵심 기법"],
        [
            ["① 상대 패 범위 추정", "남아 있는 상대별 1,326조합 확률 분포 출력", "engine/learned_models.py (2~6인 MLP 4개 앙상블, 규칙 모델 선택 가능)"],
            ["② 승률 계산", "카드 겹침 제외 몬테카를로 승률 및 실제 패 기준 승률", "engine/equity.py, engine/fasteval.py (NumPy 족보 조회표)"],
            ["③ 폴드·EV 결정", "현재 스트리트 폴드 확률 + 플롭 이후 50회 롤아웃", "engine/ev_engine.py, engine/rollout.py (좌석 성향 기울기 적용)"],
            ["④ 설명 생성", "프롬프트 5종·정보량 4단계(0~3) 구현 및 의견 분리", "engine/explain.py, engine/llm_client.py (OpenAI 호환 + JSONL 캐시)"],
            ["⑤ 설명 검증", "수치 일치(BB 부호 포함)·결론 일치·논리 검사 및 피드백 재생성", "engine/verify.py (실패 시 지적 사항 재전달; 5초 초과 템플릿 대체는 웹 시연 전용, 오프라인 실험 미적용)"],
        ],
        [1.4, 2.3, 2.8],
    )
    _insert_para_before(
        h5,
        "조건 명칭 대응: 구현 옵션은 프롬프트 5종(free/basic/numbers_first/step_by_step/json)과 정보량 4단계(0~3)를 지원하며, "
        "RQ3 본 실험(6.5.1절)은 계획서의 4조건(free=free, structured=basic, separate=basic+의견분리, verify_regen=basic+의견분리+재생성)과 "
        "3단계 정보량(info0=레벨0, info2=레벨2, structured=레벨3; 레벨1 미사용)을 평가하였다.",
        size_pt=9.2,
        color=(55, 65, 81),
    )
    _insert_heading_before(h5, "4.2 데이터 전처리 및 정보 누수 방지 설계", 3)
    _insert_bullet_before(h5, "HandHQ 데이터셋", "PHH 데이터셋(CC BY 4.0)[11][12]에서 6개 온라인 사이트 실제 6인 게임 6,135,738핸드(결정 54,787,180줄, 쇼다운 1,006,181핸드)를 추출하고, 4~5인 및 헤즈업 대응을 위해 2~6인 테이블 13,703,301핸드(processed26)로 확장하였다. iPoker의 시작 스택 미기록(Infinity)은 결측 표시 칸으로 살려 오류 핸드를 6개로 줄였다.")
    _insert_bullet_before(h5, "데이터 분할 및 누수 방지", "HandHQ는 핸드 단위 해시(md5)로 train 70 / val 15 / test 15로 분리했고, Pluribus(10,000핸드)는 시드 2026으로 봇 학습 40% / 범위 보정 20% / RQ1 최종 평가 40%로 분리했다. 상대 성향 특징(VPIP, PFR, 스트리트별 폴드율 등)은 해당 핸드 이전 기록만으로 누적 집계(M=10 스무딩)해 미래 누수를 차단하였다.")
    _insert_heading_before(h5, "4.3 핵심 AI 모델 및 의사결정 엔진 고도화", 3)
    _insert_bullet_before(h5, "① 범위 추정 모델", "공통 20칸 + 보드 랭크/플러시 무늬 26칸 + 행동·사이즈 + 상대 성향 6칸 + 현 핸드 행동 이력 14칸을 입력으로 169 핸드 유형 확률을 예측한다. Pluribus range_calib 교차 검증에서 보정 없음(6.1%, 쇼다운 O 7.0% vs X 5.3%)·온도 보정(6.8%)·온도+유형별 b(6.8%)·미세 조정(7.7%, 비쇼다운 8.4% 개선)을 비교해 미세 조정을 채택한 뒤, 교차 엔트로피 + 승률 제곱 오차 손실(λ=10, 30)을 병합 미세 조정하고 4개 모델을 앙상블하였다.")
    _insert_bullet_before(h5, "③-1 폴드 확률 및 봇 모델", "LightGBM 10종·MLP 8종 비교 끝에 속도와 캘리브레이션이 우수한 LightGBM을 채택했고, 상대 성향 11개 특징 추가로 성능을 대폭 개선하였다. 봇 모델은 Pluribus 프로 선수 행동 5클래스(폴드·수동·소/중/대 공격)를 모방하고 4종 성향(기본·타이트·루즈·공격적) 및 적응형 봇(bots.adapt)을 구현하였다.")
    _insert_bullet_before(h5, "③-2 롤아웃 EV 및 엣지케이스 보완", "단일 스트리트 공식 EV가 공격적 테이블에서 팟 오즈에 뒤지던 원인(−7.4 bb/100)을 진단해 플롭 이후 50회 롤아웃을 도입했고, 롤아웃 내 상대 봇을 좌석 실시간 성향(seat_tilt)에 맞춰 규칙 봇 등 미지 상대에서의 손실(−146 → +24.2 bb/100)을 해소하였다. 또한 학습 봇이 100BB 프리플롭 올인을 약 29%(HJ 기준)로 넓게 콜해 수익이 과대평가될 위험을 진단하고 깊은 프리플롭(40BB 초과, 4벳 전) 올인 추천을 억제했으며, 제한 후에도 합산 수익 차이는 오차 범위 내(−1.4 ±26.0 bb/100)로 본질적 우위가 유지됨을 검증하였다.")
    _insert_heading_before(h5, "4.4 LLM 설명 검증·평가 체계 및 시연·배포 인프라", 3)
    _insert_para_before(
        h5,
        "상용 API(GPT-6 Luna)와 로컬·오픈소스 9B 모델(Qwen 3.5 9B, Q4_K_M 4비트 양자화)을 동일 인터페이스로 비교하도록 engine/llm_client.py(sha256 JSONL 디스크 캐시·RPM 제한·재시도)를 구축하였다. "
        "(계획서 작성 당시의 7–8B급 대비 최신 소형 오픈소스 계열인 9B 모델을 채택했으며, 로컬 CPU 환경 구동을 위해 Q4_K_M 4비트 양자화를 적용해 양자화에 따른 표현력·추론 속도 제약이 결과에 반영된다.) "
        "최신 추론 계열 모델이 기본 설정에서 장문의 추론 토큰(<think>)을 생성해 지연·빈 출력을 유발하는 문제를 해결하기 위해 reasoning_effort=none 및 <think> 제거 필터를 적용했고, 수치 검증 허용 오차도 단위 특성에 맞춰 %p(±0.5%p)와 BB(±0.1BB)로 분리하였다. "
        "또한 정보량 0단계(수치 미제공 환각 측정), BB 부호(±) 검증, 분리된 의견 섹션 제외 검증, 검증 실패 피드백 기반 재생성을 구현하였다. "
        "웹 시연 서비스(app/main.py)는 실시간 분석·사후 검증·13×13 레인지·바꿔보기 테스트·오토 톱업·JSONL 로그 내보내기를 지원하며 run.bat 및 동봉 모델 14개로 즉시 실행된다.",
    )
    _insert_para_before(
        h5,
        "아울러 개발·실험 환경 간의 불일치를 방지하고 서비스 재현성과 운영 관측성을 확보하기 위해 Docker Compose 및 Nginx 기반의 다중 컨테이너 배포 아키텍처"
        "(FastAPI 백엔드, PostgreSQL 16, Prometheus, Grafana)를 함께 구축하였다. 이를 통해 인게임 플레이 및 LLM 추론 기록이 JSONL 파일과 PostgreSQL(experiment_logs)에 "
        "이중 적재되도록 영속화하였으며, /metrics 엔드포인트와 Grafana 대시보드를 연동해 시연 중 API 지연시간(SLA)을 상시 추적할 수 있게 하였다. "
        "또한 GitHub Actions 기반 CI 파이프라인으로 코드 반영 시 단위 회귀 테스트(33종)·정적 문법 검사·Docker 이미지 빌드를 자동 검증한다.",
    )

    # ------------------------------------------------------------------ 5장
    _insert_heading_before(h6, "5.1 주요 개발 산출물", 3)
    _insert_table_before(
        doc, h6,
        ["구분", "산출물 및 위치", "내용 요약"],
        [
            ["학습 모델 (14개)", "poker-xai-lab/models/", "2~6인 범위 MLP 4종 + 폴드 LightGBM + 봇 LightGBM + 6인 모델 6종 + 보정 JSON 2종"],
            ["핵심 엔진", "poker-xai-lab/engine/", "게임 규칙, 빠른 7장 판정, 범위·폴드·봇 추론, 롤아웃 EV, 설명·검증, LLM 캐시 클라이언트"],
            ["실험·평가 스크립트", "poker-xai-lab/scripts/", "전처리·학습·RQ1/RQ2 시뮬레이션·EV 손실·PokerBench·봇 F1·지연시간·RQ3/RQ4 배치·v2 재채점 스크립트"],
            ["고정 평가셋·테스트", "results/eval_set_*.jsonl, tests/", "RQ1 1,000줄, RQ3 1,000건, RQ4 1,200쌍 사전 추출 완료; 회귀 단위 테스트 33종 전부 통과"],
            ["웹 시연 데모", "app/, run.bat", "FastAPI REST API + 6인 홀덤 경량 HTML/JS UI(실시간 분석/사후 검증/레인지/설명 비교/로그 내보내기)"],
            ["배포·관측성 인프라", "docker-compose.yml, nginx/, monitoring/, .github/workflows/", "5종 컨테이너 통합 배포(FastAPI·PostgreSQL·Nginx·Prometheus·Grafana), SLA 대시보드 및 GitHub Actions CI 자동 검증"],
        ],
        [1.3, 2.2, 3.0],
    )
    _insert_heading_before(h6, "5.2 2~6인 테이블 확장 결과 (인원별 test 일반화)", 3)
    _insert_para_before(
        h6,
        "기존 기획은 6인 테이블 전용 모델이었으나, 시연 및 실전 중 인원 변동(2~5인) 시 6인 모델의 분포 오차가 급증하는 문제를 해결하기 위해 "
        "HandHQ 데이터를 2~6인 테이블 1,370만 핸드(processed26)로 확장 재학습하였다. 그 결과 2~5인 구간의 범위·폴드 예측 오차가 대폭 감소했고, 주 대상인 6인에서도 동등 이상의 성능을 유지하였다.",
    )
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
    _insert_bullet_before(h6, "데이터·평가 구조 한계", "HandHQ는 2009년 데이터이며 쇼다운 편향(16.4%)이 존재해 Pluribus로 최종 검증하였다. RQ1 승률 오차는 멀티웨이에서 타 상대의 범위 오차가 섞이지 않고 대상 1인의 범위 추정 정확도만 분리 측정하기 위해 1:1 헤즈업 기준으로 산출했으며, 상한 실험(11.6~14.3%)은 봇 세계에서 산출된 값이므로 Pluribus 8.6% 대비 비율(약 60~70%)도 근사치이다.")
    _insert_bullet_before(h6, "규칙 기반 설명 검증기의 의미론적 한계", "수동 채점 100건에서 사람 기준 충실률은 86%(GPT 94%, Qwen 78%)였으며, v1 오탐(FP 39→2건)은 대부분 해소했으나 사람이 불충실로 판정한 14건 중 v2가 검출한 것은 3건(재현율 21.4%, FN 11건)에 그쳤다. 숫자 값 자체는 facts에 존재하되 주체·의미를 잘못 귀속한 오류(내 승률을 상대 에퀴티로 표기, 전체 평균 폴드율 54.5% 오귀속, 폴드↔콜 의미 반전 등)는 규칙 검증만으로 포착하기 어렵고, v2 역시 동일 100건 분석을 바탕으로 수정되어 일치율 87.0%는 표본 내 추정치이다.")

    # ------------------------------------------------------------------ 6장
    _insert_heading_before(h7, "6.1 RQ1: 상대 패 범위 추정 정확도", 3)
    _insert_para_before(
        h7,
        "• 공식 평가셋 및 Baseline: Pluribus rq1_eval 3,560핸드(28,299쌍, 최종 1회 평가) / 보조 상대 비교: HandHQ val(15.2~16.5%) / 기준선: 균등 분포, 빈도표 basic, 빈도표 detail, 데모 규칙 모델 (LLM 비교용 1,000줄·1,433쌍 층화 표본에서 MLP 앙상블 +9.4% [4.3, 14.0])",
    )
    _insert_table_before(
        doc, h7,
        ["모델", "전체 RMSE", "빈도표 detail 대비 MSE 감소율 (95% CI)", "프리플롭 / 플롭 / 턴 / 리버 감소율", "Log-loss", "ECE"],
        [
            ["균등 분포", "0.246", "−30.7% [−32.8, −28.6]", "−79.9% / −23.3% / −19.5% / −12.6%", "3.824", "0.1063"],
            ["빈도표 detail (공식 기준선)", "0.215", "0.0% (기준)", "0.0% / 0.0% / 0.0% / 0.0%", "3.220", "0.0208"],
            ["규칙 범위 모델 (데모 초기)", "-", "2.6% (Pluribus calib 기준)", "-", "-", "-"],
            ["MLP (HandHQ 학습, 보정 전)", "0.208", "6.8% [5.5, 8.1]", "6.4% / 0.9% / 6.4% / 12.4%", "3.140", "0.0118"],
            ["최종 4모델 앙상블 (전체 3,560핸드)", "0.206", "8.6% [7.5, 9.8]", "9.0% / 4.1% / 7.4% / 13.3%", "3.068", "0.0059"],
            ["최종 4모델 앙상블 (LLM 비교 1,000줄)", "0.253", "+9.4% [4.3, 14.0]", "+13.2% / +2.1% / +11.8% / +9.9%", "2.563", "0.0200"],
            ["LLM 단독 — GPT-6 Luna (1,000줄)", "0.288", "−16.9% [−25.8, −8.5]", "+0.5% / −9.8% / +0.3% / −32.4%", "3.298", "0.0347"],
            ["LLM 단독 — Qwen 3.5 9B (1,000줄)", "0.306", "−32.1% [−41.9, −24.0]", "−76.9% / −12.7% / −20.5% / −36.7%", "4.152", "0.0834"],
        ],
        [1.5, 0.7, 1.35, 1.65, 0.65, 0.65],
    )
    _insert_para_before(
        h7,
        "결과 분석: 계획서 기준 공식 목표 판정은 쇼다운 편향이 없는 Pluribus rq1_eval 전체(3,560핸드·28,299쌍)로 수행하며, 최종 4모델 앙상블은 8.6% 감소로 계획서 목표(15%)에는 미달하였다. "
        "다만 봇 세계 베이즈 상한(상대 전략을 100% 아는 모델도 빈도표 대비 11.6~14.3% 감소) 기준으로 본 결과는 이론 상한의 약 60~70% 수준(봇 세계와 Pluribus 도메인 차이로 근사치)이며, "
        "모든 기준선을 유의하게 상회하고 캘리브레이션 오차(ECE 0.021 → 0.006)를 크게 개선하였다. (쇼다운 편향이 있는 인간 데이터 HandHQ val 상대 비교에서는 15.2~16.5%를 기록하였다.) "
        "또한 별도 LLM 비교용 1,000줄·1,433쌍 층화 표본에서 우리 MLP 앙상블은 +9.4% [4.3, 14.0](RMSE 0.253)를 기록한 반면, LLM 단독 기준선은 "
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
    _insert_para_before(
        h7,
        "결과 분석: 현재 판의 상황 특징(20칸)만으로는 log-loss 0.5574(AUC 0.692)에서 정체되었으나, 과거 누적 행동 기반 상대 성향 11개 특징을 추가하자 "
        "log-loss 0.5304(기준선 대비 −13.6%, AUC 0.739)까지 개선되었다. 특히 학습에 한 번도 등장하지 않은 '처음 보는 사람(64만 건)'에서도 동일한 개선(0.5543→0.5275, AUC 0.693→0.739)이 "
        "나타나 모델이 특정 개인 암기가 아니라 성향·맥락 규칙을 학습했음을 확인하였다.",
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
            ["규칙 봇 섞인 테이블 (엔진 미지 상대)", "+78.1 ±14.8", "+170.1 ±16.5 (vs 롤아웃없음 +24.2)", "+61.8 ±15.5"],
            ["적응 봇(0.5) 상대 (4테이블 × 3시드 × 1,000판)", "+62.1 ~ +97.1", "미수행 (비적응 대비만 비교)", "비적응 봇 대비 합산 +1.4 ±29.0"],
            ["결정별 EV 손실 (1,000표본, 80회 롤아웃)", "엔진 1.545 ±0.160 BB", "무작위 4.479 BB", "팟 오즈 2.225 ±0.241 BB (차이 +0.680 ±0.222 BB)"],
            ["LLM 단독 — GPT-6 Luna (혼합 2,000핸드)", "−16.91 ±31.1 (실수익 −25.57)", "엔진 대비 −94.9 ±67.0 (유의 열세)", "팟 오즈 대비 −36.9 ±38.6"],
            ["LLM 단독 — Qwen 3.5 9B (혼합 2,000핸드)", "−321.27 ±86.1 (실수익 −273.4)", "엔진 대비 −399.3 ±103.6 (유의 열세)", "팟 오즈 대비 −341.3 ±90.3"],
        ],
        [1.9, 1.45, 1.45, 1.7],
    )
    _insert_para_before(
        h7,
        "결과 분석: 시뮬레이션 대전의 절대 수익(예: +169.6 bb/100)은 착취 가능한 봇 상대에서 측정된 값이므로 실제 사람 상대에서 그대로 기대할 수 없으며, "
        "동일 난수 시드 내 기준선(팟 오즈·맞춤 없는 롤아웃) 대비 짝지은 차이가 핵심 지표다. "
        "또한 좌석 성향 맞춤(seat_tilt)은 엔진에 봇 성향 라벨을 전달하지 않고 해당 핸드 전까지 관찰된 공개 행동(폴드율 등)만으로 실시간 추정한 것으로, "
        "계획서의 '엔진은 봇 성향을 모른다' 원칙을 준수하였다. 규칙 봇 테이블(+78.1 ±14.8 bb/100)과 달리 적응 봇 행은 비적응 봇 대비 차이 검증을 목적으로 수행해 맞춤 없음 비교를 생략했다.",
    )
    _insert_figure_before(h7, CHARTS_DIR / "fig3_rq2_bb100_and_evloss.png", "그림 3. RQ2 5개 성향 테이블 대전 수익 우위(a) 및 1,000개 결정 지점 EV 손실 비교(b)")

    _insert_heading_before(h7, "6.4 시연 서비스 정량 지표 (봇 행동 예측 · 응답 시간) 및 PokerBench 보조 점검", 3)
    _insert_table_before(
        doc, h7,
        ["평가 항목", "우리 모델/엔진", "비교 기준선", "비고"],
        [
            ["봇 행동 예측 (holdout 6,090줄)", "정확도 82.97% · macro-F1 0.6360 (3클래스 86.04% · 0.8180)", "스트리트 최빈 67.72% · F1 0.2919 / 빈도 69.11% · 0.2917", "프리플롭 87.9% · 플롭 73.7% · 턴 73.8% · 리버 69.4%"],
            ["한 턴 응답 시간 (벤치마크 396결정)", "평균 338.4ms · p95 828.0ms · 최대 1,060.9ms", "목표 5,000ms 이하 (100% 충족)", "GPT-6 Luna 평균 1.63초(p95 2.04초) 근사 합산값 2.87초 < 5초; Qwen 3.5 9B 평균 21.5초"],
            ["PokerBench 보조 점검 (4클래스 행동 정확도 AA, 재구성 100%, n=2,967 / 11k)", "롤아웃50 46.55% (F1 0.4498) / 공식EV 46.22%", "팟 오즈 57.84% · 최빈 29.19% · GPT-4 65.54% [Table 2]", "GTO 솔버 균형 vs 인간 착취 전략 차이 확인"],
        ],
        [1.55, 1.85, 1.65, 1.45],
    )
    _insert_para_before(
        h7,
        "응답 속도(SLA) 계측 및 인프라 관측: 396건의 한 턴 응답 시간(평균 338.4ms·p95 828.0ms·최대 1,060.9ms)은 재현 가능한 오프라인 벤치마크 스크립트(scripts/bench_latency.py)로 계측하였다. "
        "여기에 상용 API(GPT-6 Luna, 평균 1.63초·p95 2.04초)를 더한 근사 합산값은 2.87초로 목표 5,000ms 이하와 여유가 크며, 실시간 웹 시연 환경에서는 Prometheus·Grafana 대시보드로 API 지연시간(SLA)을 상시 관측한다. "
        "로컬 Qwen 3.5 9B는 평균 21.5초로 오프라인 배치 평가에만 활용하고, 실시간 웹 시연의 기본 설명 모델은 GPT-6 Luna로 분리 운영하였다.",
    )
    _insert_para_before(
        h7,
        "PokerBench 보조 점검 해석: PokerBench는 계획서상 보조 점검 지표로, 이론적 균형 전략(GTO 솔버)과의 4클래스 행동 정확도(Action Accuracy, AA; GPT-4 65.54%는 원 논문 Table 2 기준)를 측정한다. "
        "본 엔진은 GTO 모방이 아니라 실제 사람 데이터(HandHQ)의 폴드 경향을 착취(exploit)해 기대값을 극대화하도록 설계되어 팟 오즈(57.84%)보다 GTO 일치율(46.55%)이 낮으나, "
        "실제 사람 모방 상대 대전(RQ2)에서는 동일 팟 오즈 기준선을 +34.5~+180.0 bb/100으로 크게 상회하였다.",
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
    _insert_para_before(
        h7,
        "결과 분석: v2 기준으로는 두 모델 모두 프롬프트 방식 간 차이가 작았다(GPT 99.0~100.0%, Qwen 97.3~99.1%). "
        "v1에서 관찰된 Qwen free의 낮은 충실률(83.6%)은 주로 자유형 문장의 인라인 '결론:' 파싱 오탐에 기인했으며, v2에서는 free(98.0%)와 structured(97.3%) 간 유의한 차이가 없었다(McNemar p=0.248, p_bonf=1.0). "
        "Qwen은 의견 분리(98.3%)와 검증 재생성(99.1%)에서 소폭 높았으나(verify_regen vs separate p=0.008·vs free p=0.019), 14개 쌍 검정(7조건 쌍 × 2지표)의 Bonferroni 보정 후에는 유의하지 않았다(p_bonf=0.109, 0.269). "
        "반면 수치 정보 제공 효과(info2 vs info0)는 두 모델 모두 보정 후에도 유의하게 개선되었다(GPT 99.6% vs 97.8%, p_bonf=0.0075; Qwen 97.7% vs 93.1%, p_bonf=0.000014). "
        "또한 두 모델 모두 free의 언급 수치 수(numbers_found)가 적어 수치 일치 검사 통과에 구조적으로 유리했다"
        "(GPT free 6.37개 vs structured 10.16개 · separate 8.58개 · info2 10.64개; Qwen free 4.24개[수치 미언급 6건] vs structured 5.34개 · separate 5.66개 · info2 5.41개). "
        "한편 웹 시연의 '5초 초과 시 템플릿 대체'는 오프라인 RQ3·RQ4 본 실험에 적용하지 않았으며(템플릿 대체 0건), 순수 LLM 출력만 채점하였다.",
    )

    _insert_heading_before(h7, "6.5.2 수동 채점 100건(블라인드) 기반 자동 검증기 v1→v2 신뢰성 검증", 3)
    _insert_table_before(
        doc, h7,
        ["평가 표본", "검증기 v1 (일치율 / κ / FP / FN)", "검증기 v2 (일치율 / κ / FP / FN)", "핵심 개선 및 발견"],
        [
            ["전체 합산 (100건)", "56.0% / κ 0.0939 / FP 39 / FN 5", "87.0% / κ 0.2614 / FP 2 / FN 11", "오탐 95% 제거(39→2건); 사람 기준 충실 86%(불충실 14건 중 v2 검출 3건, 재현율 21.4%); 표본 내 추정치"],
            ["GPT-6 Luna (50건)", "58.0% / κ 0.1294 / FP 21 / FN 0", "96.0% / κ 0.4845 / FP 0 / FN 2", "사람 충실 94%(47/50); v2 불충실 1/3건 검출, 오탐(FP 21→0) 완전 해소"],
            ["Qwen 3.5 9B (50건)", "54.0% / κ 0.0589 / FP 18 / FN 5", "78.0% / κ 0.1692 / FP 2 / FN 9", "사람 충실 78%(39/50); 인라인 결론 복원(FP 18→2), 주체 오귀속 등 v2 검출 2/11건"],
        ],
        [1.3, 1.65, 1.65, 1.9],
    )
    _insert_para_before(
        h7,
        "수동 채점 분석: 수동 채점 100건(모델당 50건)은 free·structured·separate 3조건에서 스트리트별 균등(12·13·12·13건) × v1 자동 검증 통과/실패 약 1:1(통과 26건·실패 24건, 시드 2026)로 층화 추출한 표본이다. "
        "v1 실패 사례를 약 48%로 과표집한 표본이므로, 이 표본의 사람 기준 충실률 86%(GPT 94%[47/50], Qwen 78%[39/50])는 전체 1,000건의 단순 무작위 추정치가 아니라 실패 과표집 표본 기준 값이며(전체 모집단의 실제 사람 충실률은 이보다 높을 수 있음), "
        "반대로 v2 기준 충실률(98~100%)은 규칙 검증기가 의미적 귀속 오류를 포착하지 못하는 특성상 상한 추정치로 해석해야 한다. v2는 사람이 불충실로 판정한 14건 중 3건(재현율 21.4%)만 검출하였다. "
        "따라서 낮은 κ(0.2614)의 주원인은 통과율 불균형뿐 아니라 의미적 오류에 대한 v2의 낮은 재현율이다. "
        "v1의 오탐 39건 중 37건을 해소했으며(남은 2건은 레이즈 금액 표기 반올림 차이), 주요 오탐 원인은 ① 두 행동 EV 차이 등 정확한 2항 파생 사칙연산, ② 자유형 문장 끝 인라인 '결론:' 파싱 누락, ③ 유니코드 마이너스 기호 '−', ④ 한국어 조건절('팟 오즈보다 높은 equity가 필요하지만')에 걸린 팟오즈 정규식이었다. "
        "반면 남은 미탐(FN 11건)은 '내 승률→상대 에퀴티'(GPT #22·#33), '전체 평균 54.5%→현재 상대 폴드율'(Qwen #9·#15·#30·#40), '전원 폴드 42%→42% 확률로 콜'(Qwen #6), 'EV 대소 비교 오류'(Qwen #35) 등 의미론적 귀속 오류였다. "
        "또한 v2는 동일 100건의 오탐 분석을 바탕으로 수정되었으므로 87.0% 일치율은 표본 내 추정치이며 새 표본에서는 더 낮을 수 있다.",
    )

    _insert_heading_before(h7, "6.5.3 RQ4 판단 충돌 실험 및 LLM 이견 EV 정답률", 3)
    _insert_table_before(
        doc, h7,
        ["모델 (유효 쌍 / 제외율)", "비충돌 → 충돌 (struct_mixed)", "충돌 시 의견 분리 (struct_sep vs mixed)", "LLM 이견 EV 정답률 (롤아웃 80회)"],
        [
            ["GPT-6 Luna (1,089쌍 / 9.3%)", "v1: 93.7%→85.6% (p<0.001)\nv2: 98.0%→98.6% (p=0.281)", "v1: 96.0% vs 85.6% (+10.4%p, p<0.001)\nv2: 100.0% vs 98.6% (+1.4%p, p=0.000061)", "38.1% (156/409)\n평균 −1.47 ±0.56 BB"],
            ["Qwen 3.5 9B (957쌍 / 20.3%)", "v1: 97.6%→96.6% (p=0.212)\nv2: 99.2%→99.1% (p=1.000)", "v1: 98.0% vs 96.6% (+1.5%p, p=0.049)\nv2: 99.7% vs 99.1% (+0.6%p, p=0.146, 비유의; vs free p=0.057)", "31.5% (146/464)\n평균 −1.98 ±0.49 BB"],
        ],
        [1.45, 1.65, 1.95, 1.45],
    )
    _insert_para_before(
        h7,
        "판단 충돌 해석: RQ4 가설의 전반부(충돌 시 충실도 하락)는 v2 기준 지지되지 않음(비충돌→충돌: GPT 98.0%→98.6% p=0.281, Qwen 99.2%→99.1% p=1.000)으로 나타났다. "
        "v1에서 나타났던 GPT struct_mixed의 −8.1%p 저하(93.7%→85.6%)는 파생 연산·기호 오탐에 따른 측정 오류였으며, 이는 자동 검증기의 부정확성이 가설 검증 결론까지 뒤집을 수 있음을 실증한다. "
        "가설의 후반부(의견 분리가 충돌 시 개선)는 GPT에서만 통계적으로 유의했고(struct_sep 100.0% vs struct_mixed 98.6%, +1.4%p, p=0.000061), Qwen에서는 비유의했다(99.7% vs 99.1%, p=0.146). "
        "v2 충실률이 98~100% 구간에 밀집되어 차이를 검출하기 어려운 천장 효과가 작용했으며(6.5.2절 상한 한계와 연결), 분석에서는 2개 보조 지표(환각 여부·결론 일치) × 3개 프롬프트 모드(free_mixed·struct_mixed·struct_sep)의 6개 검정에 Bonferroni 보정을 적용하고, 주 지표는 원 p_exact를 보고하였다(주 지표에 다중보정을 적용하면 v1 Qwen p=0.049 역시 유의하지 않다). "
        "한편 LLM 이견 지점(409·464건)에서 실제 롤아웃 기준 LLM 판단이 더 나았던 비율은 31.5~38.1%(평균 −1.47~−1.98 BB 손실)로 엔진 판단이 우위였으나, "
        "약 1/3 상황에서는 LLM 이견이 더 나은 EV를 선택했으므로 LLM 의견을 지우지 않고 별도 섹션으로 분리 제시하는 설계의 근거가 된다. 다만 Qwen은 유효 쌍 제외율(제3의 행동 선택)이 20.3%로 선택 편향 가능성을 함께 고려해야 하며, "
        "temperature 0.2로 항목당 1회만 실행해 실행 간 변동은 측정하지 않았고 보고된 신뢰구간·검정은 문항 표본의 변동만 반영한다.",
    )
    _insert_figure_before(h7, CHARTS_DIR / "fig7_rq3_rq4_and_human_v2.png", "그림 7. RQ3 설명 충실도(v2, 패널 (a) 세로축 85% 시작) 및 수동 채점 100건 기반 검증기 v1→v2 개선")

    # ------------------------------------------------------------------ 7장, 8장
    _insert_para_before(
        h8,
        "본 과제는 기업 수요 매칭 없이 수행한 학생 자율 주제 과제로 해당 사항 없음.",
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
