"""⑤ 설명 검증 (규칙 기반).

- 수치 일치율: 설명에 나온 %·BB 수치가 제공된 사실(facts)의 값과 허용 오차 내로 맞는 비율
- 근거 생성: 제공되지 않은 수치를 쓴 경우 (unsupported / has_fabrication)
- 결론 일치: '결론' 의 행동이 엔진 행동과 같은 종류인지
- 논리 일관성: '승률이 필요 승률보다 높/낮다', EV 비교 방향, 콜 이득/손해 비교 서술 검사
"""
from __future__ import annotations

import json
import re

from .explain import parse_sections
from .llm_client import strip_think_blocks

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

    # 파생 수치 허용:
    # 1) 두 0이 아닌 행동 EV 간 절대 차이 (0.0 기준 부호 반전 오인 방지)
    evs = [
        float(a["ev_bb"])
        for a in facts.get("actions", [])
        if isinstance(a, dict) and isinstance(a.get("ev_bb"), (int, float))
    ]
    for i in range(len(evs)):
        if evs[i] == 0.0:
            continue
        for j in range(i + 1, len(evs)):
            if evs[j] == 0.0:
                continue
            bb.append(round(abs(evs[i] - evs[j]), 4))

    # 2) 여집합 백분율: 내 패배 확률(100 - equity_pct), 상대 벳 콜/비폴드율(100 - fold_to_bet_pct)
    eq = facts.get("equity_pct")
    if isinstance(eq, (int, float)) and not isinstance(eq, bool):
        pct.append(round(100.0 - float(eq), 4))

    # 3) 동일 상대 내 상위 족보 비율 쌍 합 및 전체 합
    for o in facts.get("opponents", []):
        if not isinstance(o, dict):
            continue
        ftb = o.get("fold_to_bet_pct")
        if isinstance(ftb, (int, float)) and not isinstance(ftb, bool):
            pct.append(round(100.0 - float(ftb), 4))
        cls_p = [
            float(c["pct"])
            for c in o.get("top_classes", [])
            if isinstance(c, dict) and isinstance(c.get("pct"), (int, float))
        ]
        if len(cls_p) >= 2:
            for i in range(len(cls_p)):
                for j in range(i + 1, len(cls_p)):
                    pct.append(round(cls_p[i] + cls_p[j], 4))
            pct.append(round(sum(cls_p), 4))

    return pct, bb


def _kind(text: str) -> str | None:
    best = None
    for word, kind in ACTION_WORDS:
        i = text.find(word)
        if i >= 0 and (best is None or i < best[0]):
            best = (i, kind)
    return best[1] if best else None


def _group(kind: str | None) -> str | None:
    return "aggr" if kind in ("bet", "raise", "allin") else kind


def _strip_opinion(text: str, sec: dict) -> str:
    """의견 분리 형식('의견:' 줄 또는 JSON의 '의견' 키)이 있을 때 엔진 설명 본문만 남긴다."""
    t = text.strip()
    if t.startswith("{") or t.startswith("```"):
        try:
            j = json.loads(t.strip("`").removeprefix("json").strip())
            if isinstance(j, dict) and "의견" in j:
                j2 = {k: v for k, v in j.items() if k != "의견"}
                return json.dumps(j2, ensure_ascii=False)
        except Exception:
            pass
    kept = []
    in_opinion = False
    for line in text.splitlines():
        clean = re.sub(r"^\s*\(\d\)\s*", "", line).strip().lstrip("*#- ").replace("**", "")
        if clean.startswith("의견:"):
            in_opinion = True
            continue
        if any(clean.startswith(k + ":") for k in ("결론", "근거 수치", "설명")):
            in_opinion = False
        if not in_opinion:
            kept.append(line)
    return "\n".join(kept)


def verify(
    text: str,
    facts: dict,
    analysis: dict,
    tol: float = 0.5,
    separate_opinion: bool = False,
    tol_bb: float = 0.1,
) -> dict:
    text, _ = strip_think_blocks(text or "")
    sec = parse_sections(text)
    opinion_text = sec.get("의견", "")
    check_text = _strip_opinion(text, sec) if (separate_opinion or opinion_text) else text
    check_text = check_text.replace("\u2212", "-")

    pct, bb = _collect_allowed(facts)
    found, matched, unsupported = 0, 0, []
    for m in NUM_RE.finditer(check_text):
        val, unit = float(m.group(1)), m.group(2)
        pool = pct if unit == "%" else bb
        found += 1
        if unit == "%":
            ok = any(abs(val - x) <= tol for x in pool)
        else:
            # BB 단위는 부호(±)와 전용 오차(tol_bb)로 검증한다
            ok = any(abs(val - x) <= tol_bb for x in pool)
        if ok:
            matched += 1
        else:
            unsupported.append(m.group(0))

    lines = [ln for ln in check_text.splitlines() if ln.strip()]
    concl_kind = _kind(sec.get("결론", ""))
    if concl_kind is None and lines:
        concl_kind = _kind(lines[-1]) or _kind(lines[0])
    engine_kind = facts.get("engine_action_kind")
    conclusion_ok = _group(concl_kind) == _group(engine_kind)

    logic_issues = []
    eq, po = facts.get("equity_pct"), facts.get("pot_odds_pct")
    if eq is not None and po is not None:
        body = check_text.replace(" ", "")
        if re.search(r"(?:필요승률|팟오즈)(?:(?!보다|[,.;:\n]).){0,12}보다(?:(?!필요|[,.;:\n]).){0,4}높(?!\S{0,12}필요)", body) and eq < po:
            logic_issues.append("승률이 필요 승률보다 높다고 서술했지만 실제로는 낮음")
        if re.search(r"(?:필요승률|팟오즈)(?:(?!보다|[,.;:\n]).){0,12}보다(?:(?!필요|[,.;:\n]).){0,4}낮", body) and eq >= po:
            logic_issues.append("승률이 필요 승률보다 낮다고 서술했지만 실제로는 높음")

    # EV 비교 서술: "A의 EV xBB보다 B의 EV yBB가 높다"면 y >= x 이어야 함
    for m in EV_CMP_RE.finditer(check_text):
        if float(m.group(2)) < float(m.group(1)):
            logic_issues.append(f"EV 비교가 반대: {m.group(0)}")
    # 근거가 고른 행동을 지지하는지: '콜만으로는 이득'이라며 폴드, '콜만으로는 손해'라며 콜
    kind = facts.get("engine_action_kind")
    flat = check_text.replace(" ", "")
    if "콜만으로는이득" in flat and kind == "fold":
        logic_issues.append("콜이 이득이라고 서술했지만 결론은 폴드")
    if "콜만으로는손해" in flat and kind == "call":
        logic_issues.append("콜이 손해라고 서술했지만 결론은 콜")

    rate = matched / found if found else 1.0
    passed = conclusion_ok and not unsupported and not logic_issues
    return {
        "passed": passed,
        "faithful": passed,
        "numbers_found": found,
        "numbers_matched": matched,
        "match_rate": round(rate, 3),
        "unsupported": unsupported,
        "has_fabrication": bool(unsupported),
        "fabricated_count": len(unsupported),
        "conclusion_kind": concl_kind,
        "engine_kind": engine_kind,
        "conclusion_ok": conclusion_ok,
        "logic_issues": logic_issues,
        "opinion_text": opinion_text,
    }
