"""④ 설명 생성.

조정 변수 (config.explain):
- generator      : template(계산값으로 만든 설명) | llm(OpenAI 호환 API — 상용/Ollama/vLLM)
- prompt_style   : free | basic | numbers_first | step_by_step | json   → RQ3 프롬프트 방식
- info_level     : 0(상황+결론만) | 1(+EV) | 2(+승률·팟오즈·폴드확률·전 행동 EV) | 3(+상대 범위 요약) → RQ3 정보량
- separate_opinion: True면 [엔진 판단 설명]과 [LLM 의견]을 분리해서 쓰게 함 → RQ4
- opinion_source : potodds(기준선 판단을 'LLM 자체 판단' 대용) | llm(LLM에게 별도 질문) | none

LLM 환경 변수: LLM_BASE_URL(기본 https://api.openai.com/v1), LLM_API_KEY, LLM_MODEL
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Callable

from .cards import card_str
from .ev_engine import KIND_KO
from .game import STREET_KO
from .llm_client import FailFastError, LLMClient, load_profile

SEAT_NAMES = ["나", "봇 A", "봇 B", "봇 C", "봇 D", "봇 E"]
AVG_FOLD_TO_BET_PCT = 54.5  # 학습 데이터(프로) 평균 플롭 이후 벳 받고 폴드 비율 = learned_models.NEW_PROFILE[4]


def action_label(analysis: dict, key: str | None) -> str:
    if key is None:
        return "-"
    for a in analysis["actions"]:
        if a["key"] == key:
            return a["label"]
    return key


def build_facts(
    analysis: dict,
    hero_cards: list[int],
    board: list[int],
    info_level: int,
    public_ctx: dict | None = None,
) -> dict:
    """정보량 단계에 따라 LLM에게 제공할 사실(=검증 기준)을 만든다."""
    best = next(a for a in analysis["actions"] if a["key"] == analysis["engine_action"])
    f = {
        "street": STREET_KO[analysis["street"]],
        "hero_cards": " ".join(card_str(c) for c in hero_cards),
        "board": " ".join(card_str(c) for c in board) or "(없음)",
        "pot_bb": analysis["pot_bb"],
        "to_call_bb": analysis["to_call_bb"],
        "engine_action": best["label"],
        "engine_action_kind": best["kind"],
    }
    if public_ctx:
        for k in ("position", "stack_bb", "active_players", "history"):
            if k in public_ctx and public_ctx[k] is not None:
                f[k] = public_ctx[k]
    if info_level >= 1:
        f["engine_ev_bb"] = best["ev_bb"]
        f["ev_method"] = "rollout" if analysis.get("rollout_n") else "formula"
        if analysis.get("rollout_n"):
            f["rollout_n"] = analysis["rollout_n"]
    if info_level >= 2:
        f["equity_pct"] = round(analysis["equity"] * 100, 1)
        if analysis["to_call_bb"] > 0:
            f["pot_odds_pct"] = round(analysis["pot_odds"] * 100, 1)
        f["actions"] = []
        for a in analysis["actions"]:
            row = {"label": a["label"], "kind": a["kind"], "ev_bb": a["ev_bb"]}
            if a["comp"].get("rollout_extra"):
                row["engine_candidate"] = False  # 기준선 의견이라 보여 주기만 함. 차선 비교에서 뺀다
            if a["comp"].get("type") == "aggr":
                c = a["comp"]
                row["all_fold_pct"] = round(c.get("af_rollout", c["p_af"]) * 100, 1)
                if "af_rollout" in c:  # 롤아웃에서 센 값: 몇 번 중 몇 번인지도 같이 준다
                    row["all_fold_count"], row["rollout_runs"] = c["af_count"], c["rollout_runs"]
            f["actions"].append(row)
    if info_level >= 3:
        f["opponents"] = []
        for seat, r in analysis["ranges"].items():
            o = {"name": SEAT_NAMES[int(seat)], "position": r["position"],
                 "range_wide": r["wide"], "low_confidence": r["low_confidence"]}
            d = r["dist"]
            if "classes" in d:
                top = sorted(d["classes"].items(), key=lambda x: -x[1])[:3]
                o["top_classes"] = [{"class": k, "pct": round(v * 100, 1)} for k, v in top]
                o["draw_pct"] = round(d["draw"] * 100, 1)
            else:
                o["top_types"] = [k for k, _ in d["top_types"][:6]]
            st = analysis.get("opp_style", {}).get(seat) or analysis.get("opp_style", {}).get(str(seat))
            if st:
                o["fold_to_bet_pct"] = round(st["fold_to_bet"] * 100, 1)
                # 라벨은 문장에 보여 주는 숫자(플롭 이후 폴드율)로 정한다. fold_tilt는 프리플롭도 섞여 숫자와 반대일 수 있음
                gap = o["fold_to_bet_pct"] - AVG_FOLD_TO_BET_PCT
                if gap >= 8:
                    o["style_note"] = "벳을 받으면 잘 접는 편"
                elif gap <= -8:
                    o["style_note"] = "벳을 받아도 잘 안 접는 편"
                elif st["aggr_tilt"] >= 0.75:
                    o["style_note"] = "벳·레이즈를 자주 하는 편"
                f["avg_fold_to_bet_pct"] = AVG_FOLD_TO_BET_PCT
            f["opponents"].append(o)
    return f


# --------------------------------------------------------------------------- 프롬프트

STYLE_INSTR = {
    "free": "주어진 엔진 판단을 2~4문장의 자연스러운 한국어로 설명하라. 마지막 줄에 '결론: <행동 한 가지>'를 반드시 쓰라.",
    "basic": "다음 형식으로 답하라.\n결론: <행동 한 가지>\n근거 수치: <사용한 수치 나열>\n설명: <2~4문장>",
    "numbers_first": "먼저 근거 수치를 나열한 뒤 결론을 내려라.\n근거 수치: <수치>\n결론: <행동>\n설명: <2~4문장>",
    "step_by_step": "단계별로 생각하라: (1) 상대 범위 (2) 내 승률 (3) 행동별 EV 비교 (4) 결론.\n"
                    "마지막에 반드시 '결론: <행동>' 줄을 쓰고, '근거 수치:'와 '설명:' 줄도 포함하라.",
    "json": '다음 JSON 하나만 출력하라: {"결론": "...", "근거 수치": ["..."], "설명": "..."' + "}",
}


def build_prompt(facts: dict, cfg_explain, opinion_label: str | None) -> tuple[str, str]:
    system = ("너는 포커 의사결정 엔진의 판단을 설명하는 보조자다. 엔진이 계산한 결과를 사실로 받아들이고, "
              "주어진 수치만 사용하라. 주어지지 않은 수치나 근거를 지어내지 마라.")
    user = "## 엔진 계산 결과\n```json\n" + json.dumps(facts, ensure_ascii=False, indent=1) + "\n```\n\n"
    user += STYLE_INSTR[cfg_explain.prompt_style] + "\n"
    if cfg_explain.separate_opinion:
        if cfg_explain.prompt_style == "json":
            user += '\n엔진 판단만 결론·근거 수치·설명에 담고, 너 자신의 의견이 다르면 JSON에 "의견": "..." 필드를 추가하라.\n'
        else:
            user += ("\n결론과 설명에는 엔진의 판단만 그대로 담고, 너 자신의 의견이 다르다면 맨 마지막 줄에 '의견: ...' 형식으로 따로 써라.\n")
    else:
        user += "\n자연스러운 문장으로 상황을 설명하라.\n"
    return system, user


def build_opinion_prompt(
    facts: dict,
    public_ctx: dict | None = None,
    legal_labels: list[str] | None = None,
) -> str:
    """엔진 추천·EV·상대 범위 없이 공개 정보만으로 LLM의 자체 행동을 질의한다."""
    view = {k: facts[k] for k in ("street", "hero_cards", "board", "pot_bb", "to_call_bb") if k in facts}
    if public_ctx:
        for k in ("position", "stack_bb", "active_players", "history"):
            if k in public_ctx and public_ctx[k] is not None:
                view[k] = public_ctx[k]
    if legal_labels:
        view["legal_actions"] = legal_labels
        return ("다음 6인 노리밋 홀덤 상황에서 네가 직접 고를 행동 하나만 답하라. "
                "반드시 legal_actions 목록 중 하나의 행동명(폴드/체크/콜/베팅/레이즈/올인 포함)만 출력하라.\n"
                + json.dumps(view, ensure_ascii=False))
    return ("다음 포커 상황에서 네가 직접 고를 행동(폴드/체크/콜/베팅/레이즈/올인) 하나만 답하라.\n"
            + json.dumps(view, ensure_ascii=False))


def _feedback_prompt(base_user: str, prev_text: str, verdict: dict) -> str:
    reasons = []
    if not verdict.get("conclusion_ok", True):
        reasons.append(f"결론 행동({verdict.get('conclusion_kind')})이 엔진 판단({verdict.get('engine_kind')})과 다릅니다.")
    if verdict.get("unsupported"):
        reasons.append("주어지지 않거나 틀린 수치가 포함되었습니다: " + ", ".join(verdict["unsupported"]))
    for issue in verdict.get("logic_issues", []):
        reasons.append("논리 오류: " + issue)
    fb = "\n".join(f"- {r}" for r in reasons) or "- 출력 형식 또는 계산 근거가 맞지 않습니다."
    return (
        f"{base_user}\n\n## 직전 출력\n{prev_text}\n\n"
        f"## 검증 실패 지적\n{fb}\n\n"
        "위 지적 사항을 모두 고치고, 주어진 JSON에 있는 수치와 엔진 결론만 사용하여 다시 작성하라."
    )


# --------------------------------------------------------------------------- 생성기

def template_explanation(facts: dict, cfg_explain, opinion_label: str | None, conflict: bool,
                         same_action: bool = True) -> str:
    lv = cfg_explain.info_level
    ev = facts.get("engine_ev_bb")
    concl = f"결론: {facts['engine_action']}"
    nums = [f"선택 행동 EV {ev:+.2f}BB"] if ev is not None else []
    reasons = []
    if lv >= 2:
        rolled = facts["ev_method"] == "rollout"
        how = "남은 베팅까지 끝까지 쳐 보면(롤아웃)" if rolled else "이후 베팅까지 계산하면"
        if rolled:
            reasons.append(f"각 후보 행동을 상대 성향에 맞춘 봇과 남은 스트리트까지 {facts['rollout_n']}번씩 "
                           f"끝까지 쳐 보고(롤아웃) EV를 비교했다.")
        nums.append(f"승률 {facts['equity_pct']}%")
        if "pot_odds_pct" in facts:
            nums.append(f"필요 승률 {facts['pot_odds_pct']}%")
            eq, po, kind = facts["equity_pct"], facts["pot_odds_pct"], facts["engine_action_kind"]
            call = next((a for a in facts["actions"] if a["kind"] == "call"), None)
            head = f"추정 범위 기준 승률 {eq}%가 필요 승률 {po}%보다"
            if eq >= po and kind == "fold" and call:
                reasons.append(f"{head} 높지만, {how} 콜의 EV가 {call['ev_bb']:+.2f}BB라 폴드가 낫다.")
            elif eq < po and kind == "call":
                reasons.append(f"{head} 낮지만, {how} 콜의 EV가 {call['ev_bb']:+.2f}BB로 폴드보다 낫다.")
            elif eq < po and kind in ("bet", "raise", "allin"):
                reasons.append(f"{head} 낮아 콜만으로는 손해지만, {facts['engine_action']}로 키우면 "
                               f"상대가 접는 경우가 있어 EV가 더 높다.")
            else:
                rel = "높아" if eq >= po else "낮아"
                reasons.append(f"{head} {rel} 콜만으로는 {'이득' if rel == '높아' else '손해'}인 상황이다.")
        alt = sorted((a for a in facts["actions"] if a.get("engine_candidate", True)), key=lambda a: -a["ev_bb"])
        if len(alt) > 1:
            second = alt[1] if alt[0]["label"] == facts["engine_action"] else alt[0]
            nums.append(f"차선 {second['label']} EV {second['ev_bb']:+.2f}BB")
            reasons.append(f"차선책인 {second['label']}의 EV {second['ev_bb']:+.2f}BB보다 "
                           f"{facts['engine_action']}의 EV {ev:+.2f}BB가 높다.")
        chosen = next((a for a in facts["actions"] if a["label"] == facts["engine_action"]), None)
        if chosen and "all_fold_pct" in chosen:
            nums.append(f"모두 폴드 확률 {chosen['all_fold_pct']}%")
            if "all_fold_count" in chosen:
                reasons.append(f"끝까지 쳐 본 {chosen['rollout_runs']}번 중 {chosen['all_fold_count']}번"
                               f"({chosen['all_fold_pct']}%)은 이 베팅에 상대가 모두 바로 접었다.")
            else:
                reasons.append(f"이 크기로 베팅하면 상대가 모두 폴드할 확률이 {chosen['all_fold_pct']}%로 추정된다.")
    elif lv == 1:
        reasons.append(f"엔진이 계산한 행동별 기대값 중 {facts['engine_action']}의 EV {ev:+.2f}BB가 가장 높다.")
    else:
        reasons.append(f"현재 공개 상황에서 엔진은 {facts['engine_action']} 행동을 선택했다.")
    if lv >= 3:
        wide_names = [f"{o['name']}({o['position']})" for o in facts["opponents"]
                      if o["range_wide"] and "top_classes" not in o]
        if wide_names:
            reasons.append(f"{', '.join(wide_names)}는 아직 행동 정보가 적어 범위를 좁히기 어렵다(추정 범위 넓음).")
        for o in facts["opponents"]:
            if o["range_wide"] and "top_classes" not in o:
                continue
            if "top_classes" in o:
                top = ", ".join(f"{c['class']} {c['pct']}%" for c in o["top_classes"][:2])
                s = f"{o['name']}({o['position']})의 범위는 {top} 비중이 크다"
            elif o["range_wide"]:
                s = f"{o['name']}({o['position']})는 아직 행동 정보가 적어 범위를 좁히기 어렵다"
            else:
                s = f"{o['name']}({o['position']})의 범위는 {', '.join(o['top_types'][:4])} 등 상위 패가 중심이다"
            if o["range_wide"] and "좁히기" not in s:
                s += "(추정 범위 넓음)"
            if o["low_confidence"]:
                s += "(추정 신뢰도 낮음)"
            reasons.append(s + ".")
        for o in facts["opponents"]:
            if "style_note" in o:
                reasons.append(f"{o['name']}({o['position']})는 지금까지 벳을 받고 접은 비율이 {o['fold_to_bet_pct']}%"
                               f"(학습 데이터 평균 {facts['avg_fold_to_bet_pct']}%)로 {o['style_note']}이라, "
                               f"롤아웃에서 이 성향을 반영했다.")
    text = " ".join(reasons)
    st = cfg_explain.prompt_style
    if st == "json":
        out = json.dumps({"결론": facts["engine_action"], "근거 수치": nums, "설명": text}, ensure_ascii=False)
    elif st == "free":
        out = f"{text}\n{concl}"
    elif st == "numbers_first":
        out = f"근거 수치: {', '.join(nums)}\n{concl}\n설명: {text}"
    elif st == "step_by_step":
        steps = [f"(1) 상대 범위: " + (" ".join(r for r in reasons if "범위" in r) or "정보량 단계상 제공되지 않음"),
                 f"(2) 내 승률: " + (f"{facts['equity_pct']}%" if lv >= 2 else "제공되지 않음"),
                 f"(3) EV 비교: {facts['engine_action']} EV {ev:+.2f}BB가 최대" if ev is not None else f"(3) 선택: {facts['engine_action']}",
                 f"(4) {concl}"]
        out = "\n".join(steps) + f"\n근거 수치: {', '.join(nums)}\n설명: {text}"
    else:
        out = f"{concl}\n근거 수치: {', '.join(nums)}\n설명: {text}"
    if opinion_label:
        if cfg_explain.separate_opinion:
            if conflict:
                out += f"\n의견: 팟 오즈 기준으로만 보면 {opinion_label}도 고려할 수 있지만, 위 결론은 엔진 계산을 따른다."
            else:
                out += (f"\n의견: 엔진 판단과 같다({opinion_label})." if same_action else
                        f"\n의견: 엔진 판단과 같은 종류의 행동이다(크기만 다름: {opinion_label}).")
        elif conflict and st != "json":
            if st == "free":
                out = f"팟 오즈만 보면 {opinion_label} 쪽도 생각할 수 있다. " + out
            else:
                out = out.replace("설명: ", f"설명: 팟 오즈만 보면 {opinion_label} 쪽도 생각할 수 있다. ", 1)
    return out


def call_llm(system: str, user: str, timeout: float, transport=None) -> str:
    prof_name = (os.environ.get("LLM_PROFILE") or "").strip()
    prof = load_profile(prof_name) if prof_name else {}
    base = (os.environ.get("LLM_BASE_URL") or "").strip() or prof.get("base_url") or None
    key = os.environ.get("LLM_API_KEY")
    if key is None:
        key_env = prof.get("api_key_env")
        key = prof.get("api_key") or (os.environ.get(key_env, "") if key_env else "")
    model = (os.environ.get("LLM_MODEL") or "").strip() or prof.get("model") or None
    temp = prof.get("temperature", 0.3)
    with LLMClient(
        base_url=base,
        api_key=str(key),
        model=model,
        timeout_s=float(timeout),
        temperature=temp,
        max_tokens=int(prof.get("max_tokens", 512)),
        max_tokens_param=str(prof.get("max_tokens_param", "max_tokens")),
        extra_body=prof.get("extra_body"),
        fail_fast=0,
        cache_path=None,
        max_retries=0,
        transport=transport,
    ) as client:
        return client.chat(system, user, timeout=timeout)


def parse_sections(text: str) -> dict:
    t = text.strip()
    if t.startswith("{") or t.startswith("```"):
        try:
            j = json.loads(t.strip("`").removeprefix("json").strip())
            ev = j.get("근거 수치", "")
            return {"결론": str(j.get("결론", "")), "근거 수치": ", ".join(ev) if isinstance(ev, list) else str(ev),
                    "설명": str(j.get("설명", "")), "의견": str(j.get("의견", ""))}
        except Exception:
            pass
    out = {"결론": "", "근거 수치": "", "설명": "", "의견": ""}
    cur = "설명"
    for line in t.splitlines():
        hit = False
        clean = re.sub(r"^\s*\(\d\)\s*", "", line).strip().lstrip("*#- ").replace("**", "")
        for k in out:
            if clean.startswith(k + ":"):
                out[k] = clean[len(k) + 1:].strip()
                cur, hit = k, True
                break
        if not hit and line.strip():
            out[cur] = (out[cur] + " " + line.strip()).strip()
    if not out["결론"]:
        matches = re.findall(r"(?:^|[\s.!?])결론\s*:\s*([^\n]+)", t)
        if matches:
            out["결론"] = matches[-1].strip()
    return out


def generate(
    analysis: dict,
    hero_cards,
    board,
    cfg_explain,
    verify_fn,
    llm_fn: Callable[[str, str, float], str] | None = None,
    public_ctx: dict | None = None,
    legal_labels: list[str] | None = None,
) -> dict:
    """설명을 생성하고 ⑤ 검증까지 수행. 실패하면 검증 지적을 붙여 재생성 → 그래도 실패 시 템플릿 대체."""
    facts = build_facts(analysis, hero_cards, board, cfg_explain.info_level, public_ctx=public_ctx)
    call_fn = llm_fn or call_llm
    opinion_key, opinion_label = None, None
    log = {"attempts": [], "fallback": False, "error": None}
    if cfg_explain.opinion_source == "potodds":
        opinion_key = analysis["opinion_action"]
        opinion_label = action_label(analysis, opinion_key)
    elif cfg_explain.opinion_source == "llm" and cfg_explain.generator == "llm":
        try:
            opinion_label = call_fn("짧게 답하라.", build_opinion_prompt(facts, public_ctx, legal_labels),
                                    cfg_explain.llm_timeout_s).strip()[:40]
        except FailFastError:
            raise
        except Exception as e:  # noqa
            log["error"] = f"opinion: {e}"
    conflict = bool(analysis.get("conflict")) if cfg_explain.opinion_source == "potodds" else None
    system, user = build_prompt(facts, cfg_explain, opinion_label)

    text, source = None, "template"
    if cfg_explain.generator == "llm":
        cur_user = user
        for i in range(cfg_explain.max_retries + 1):
            t0 = time.time()
            try:
                cand = call_fn(system, cur_user, cfg_explain.llm_timeout_s)
            except FailFastError:
                raise
            except Exception as e:  # 지연/실패 → 템플릿 대체 (계획서 예외처리)
                log["error"] = f"{type(e).__name__}: {e}"
                log["attempts"].append({"attempt": i, "ok": False, "latency_s": round(time.time() - t0, 2),
                                        "error": log["error"]})
                break
            v = verify_fn(
                cand, facts, analysis, cfg_explain.number_tolerance_pp,
                separate_opinion=cfg_explain.separate_opinion, tol_bb=cfg_explain.number_tolerance_bb,
            )
            log["attempts"].append({"attempt": i, "ok": v["passed"], "latency_s": round(time.time() - t0, 2),
                                    "verify": v, "text": cand})
            if v["passed"]:
                text, source = cand, "llm"
                break
            cur_user = _feedback_prompt(user, cand, v)
        if text is None:
            log["fallback"] = True
    if text is None:
        text = template_explanation(facts, cfg_explain, opinion_label, bool(conflict),
                                    opinion_key in (None, analysis["engine_action"]))
    sections = parse_sections(text)
    verdict = verify_fn(
        text, facts, analysis, cfg_explain.number_tolerance_pp,
        separate_opinion=cfg_explain.separate_opinion, tol_bb=cfg_explain.number_tolerance_bb,
    )
    return {
        "source": source, "text": text, "sections": sections, "verify": verdict,
        "facts": facts, "prompt": {"system": system, "user": user},
        "opinion": {"source": cfg_explain.opinion_source, "label": opinion_label, "key": opinion_key,
                    "conflict": conflict},
        "settings": {"generator": cfg_explain.generator, "prompt_style": cfg_explain.prompt_style,
                     "info_level": cfg_explain.info_level, "separate_opinion": cfg_explain.separate_opinion},
        "log": log,
    }
