"""⑤ 설명 검증 (규칙 기반).

- 수치 일치율: 설명에 나온 %·BB 수치가 제공된 사실(facts)의 값과 허용 오차 내로 맞는 비율
- 근거 생성: 제공되지 않은 수치를 쓴 경우 (unsupported)
- 결론 일치: '결론' 의 행동이 엔진 행동과 같은 종류인지
- 논리 일관성: '승률이 필요 승률보다 높/낮다' 같은 비교 서술이 실제 수치와 맞는지
"""
from __future__ import annotations

import re

from .explain import parse_sections

NUM_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*(%|BB|bb)")
EV_CMP_RE = re.compile(r"EV\s*([+-]?\d+(?:\.\d+)?)\s*BB보다[^\n]{0,80}?EV\s*([+-]?\d+(?:\.\d+)?)\s*BB가\s*높")
ACTION_WORDS = [("올인", "allin"), ("레이즈", "raise"), ("베팅", "bet"), ("벳", "bet"), ("콜", "call"),
                ("체크", "check"), ("폴드", "fold")]


def _collect_allowed(facts: dict) -> tuple[list[float], list[float]]:
    pct, bb = [], []

    def walk(k, v):
        if isinstance(v, dict):
            for kk, vv in v.items():
                walk(kk, vv)
        elif isinstance(v, list):
            for x in v:
                walk(k, x)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            if k.endswith("pct") or k == "pct":
                pct.append(float(v))
            elif k.endswith("bb"):
                bb.append(float(v))
        elif isinstance(v, str):
            for m in NUM_RE.finditer(v):  # 라벨 안의 금액 (예: '팟 50% 베팅 (3.0BB)')
                (pct if m.group(2) == "%" else bb).append(float(m.group(1)))
    walk("", facts)
    return pct, bb


def _kind(text: str) -> str | None:
    best = None
    for word, kind in ACTION_WORDS:
        i = text.find(word)
        if i >= 0 and (best is None or i < best[0]):
            best = (i, kind)
    return best[1] if best else None


def _group(kind: str | None) -> str | None:
    return "aggr" if kind in ("bet", "raise") else kind


def verify(text: str, facts: dict, analysis: dict, tol: float = 1.0) -> dict:
    pct, bb = _collect_allowed(facts)
    found, matched, unsupported = 0, 0, []
    for m in NUM_RE.finditer(text):
        val, unit = float(m.group(1)), m.group(2)
        pool = pct if unit == "%" else bb
        found += 1
        if any(abs(abs(val) - abs(x)) <= tol for x in pool):
            matched += 1
        else:
            unsupported.append(m.group(0))
    sec = parse_sections(text)
    concl_kind = _kind(sec.get("결론", "")) or _kind(text.splitlines()[0] if text else "")
    engine_kind = facts.get("engine_action_kind")
    conclusion_ok = _group(concl_kind) == _group(engine_kind)

    logic_issues = []
    eq, po = facts.get("equity_pct"), facts.get("pot_odds_pct")
    if eq is not None and po is not None:
        body = text.replace(" ", "")
        if re.search(r"필요승률\S{0,12}보다높", body) and eq < po:
            logic_issues.append("승률이 필요 승률보다 높다고 서술했지만 실제로는 낮음")
        if re.search(r"필요승률\S{0,12}보다낮", body) and eq >= po:
            logic_issues.append("승률이 필요 승률보다 낮다고 서술했지만 실제로는 높음")

    # EV 비교 서술: "A의 EV xBB보다 B의 EV yBB가 높다"면 y >= x 이어야 함
    for m in EV_CMP_RE.finditer(text):
        if float(m.group(2)) < float(m.group(1)):
            logic_issues.append(f"EV 비교가 반대: {m.group(0)}")
    # 근거가 고른 행동을 지지하는지: '콜만으로는 이득'이라며 폴드, '콜만으로는 손해'라며 콜
    kind = facts.get("engine_action_kind")
    flat = text.replace(" ", "")
    if "콜만으로는이득" in flat and kind == "fold":
        logic_issues.append("콜이 이득이라고 서술했지만 결론은 폴드")
    if "콜만으로는손해" in flat and kind == "call":
        logic_issues.append("콜이 손해라고 서술했지만 결론은 콜")

    rate = matched / found if found else 1.0
    passed = conclusion_ok and not unsupported and not logic_issues
    return {
        "passed": passed,
        "numbers_found": found, "numbers_matched": matched, "match_rate": round(rate, 3),
        "unsupported": unsupported,
        "conclusion_kind": concl_kind, "engine_kind": engine_kind, "conclusion_ok": conclusion_ok,
        "logic_issues": logic_issues,
    }
