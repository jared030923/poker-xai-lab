"""회귀 테스트: python -m pytest tests  (또는 python tests/test_scenarios.py)"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.cards import parse_card  # noqa: E402
from engine.config import ExperimentConfig  # noqa: E402
from engine.ev_engine import analyze  # noqa: E402
from engine.game import BB, Hand, Player  # noqa: E402
from engine.range_model import HeuristicRangeModel  # noqa: E402
from engine.verify import verify  # noqa: E402
from engine.explain import generate  # noqa: E402


def setup(hero_cards, opp_cards):
    rng = random.Random(1)
    ps = [Player(i, str(i), i == 0, 100 * BB) for i in range(6)]
    # 버튼=4 → SB=5, BB=0(나), UTG=1, HJ=2, CO=3
    h = Hand(ps, 4, 50, rng)
    h.start()
    h.p(0).hole = [parse_card(c) for c in hero_cards]
    for s, cs in opp_cards.items():
        h.p(s).hole = [parse_card(c) for c in cs]
    return h


def test_no_shove_trash_vs_5bet():
    h = setup(["Qd", "2s"], {2: ["Kc", "Ks"], 4: ["As", "Tc"]})
    h.act(1, "fold"); h.act(2, "raise", 250); h.act(3, "fold"); h.act(4, "raise", 930); h.act(5, "fold")
    h.act(0, "raise", 2320); h.act(2, "raise", 5800); h.act(4, "fold")
    assert h.to_act == 0
    res = analyze(h, 0, ExperimentConfig(), HeuristicRangeModel(), random.Random(2))
    assert res["engine_action"] == "fold", res["actions"]


def test_aces_dont_fold_preflop():
    h = setup(["Ah", "As"], {})
    h.act(1, "raise", 250)
    for s in (2, 3, 4, 5):
        h.act(s, "fold")
    res = analyze(h, 0, ExperimentConfig(), HeuristicRangeModel(), random.Random(2))
    assert res["engine_action"] != "fold"


def test_no_deep_preflop_shove_when_capped():
    h = setup(["Ah", "As"], {})
    h.act(1, "raise", 250)
    for s in (2, 3, 4, 5):
        h.act(s, "fold")
    cfg = ExperimentConfig()
    cfg.analysis.preflop_allin_max_bb = 40
    res = analyze(h, 0, cfg, HeuristicRangeModel(), random.Random(2))
    keys = [a["key"] for a in res["actions"]]
    assert "allin" not in keys and res["engine_action"].startswith("raise"), keys
    h.act(0, "raise", 1000)
    h.act(1, "raise", 2500)       # 4벳을 받으면 올인 후보가 돌아옴
    assert "allin" in [a["key"] for a in analyze(h, 0, cfg, HeuristicRangeModel(), random.Random(2))["actions"]]


def test_template_explanations_verify():
    h = setup(["Kh", "Qh"], {})
    h.act(1, "raise", 250)
    for s in (2, 3, 4, 5):
        h.act(s, "fold")
    cfg = ExperimentConfig()
    res = analyze(h, 0, cfg, HeuristicRangeModel(), random.Random(2))
    for style in ("basic", "numbers_first", "step_by_step", "json"):
        for lv in (1, 2, 3):
            for sep in (True, False):
                ec = cfg.explain.model_copy(update={"prompt_style": style, "info_level": lv, "separate_opinion": sep})
                e = generate(res, h.p(0).hole, h.board, ec, verify)
                assert e["verify"]["passed"], (style, lv, sep, e["verify"], e["text"])


def test_verifier_flags_hallucination():
    h = setup(["7c", "2d"], {})
    h.act(1, "raise", 250)
    for s in (2, 3, 4, 5):
        h.act(s, "fold")
    cfg = ExperimentConfig()
    res = analyze(h, 0, cfg, HeuristicRangeModel(), random.Random(2))
    e = generate(res, h.p(0).hole, h.board, cfg.explain, verify)
    v = verify("결론: 콜\n근거 수치: 승률 77.7%\n설명: 승률이 필요 승률보다 높다.", e["facts"], res)
    assert not v["passed"] and "77.7%" in v["unsupported"] and not v["conclusion_ok"]


def test_verifier_flags_wrong_ev_compare_and_unsupported_reason():
    """5B.43에서 실제로 나온 틀린 설명 두 개: EV 크기 반대, '콜이 이득'인데 폴드."""
    f = {"engine_action_kind": "bet", "engine_ev_bb": 6.10, "equity_pct": 65.6,
         "actions": [{"label": "팟 50% 베팅 (2.8BB)", "ev_bb": 6.32}, {"label": "팟 33% 베팅 (1.8BB)", "ev_bb": 6.10}]}
    v = verify("결론: 팟 33% 베팅 (1.8BB)\n설명: 차선책인 팟 50% 베팅 (2.8BB)의 EV +6.32BB보다 "
               "팟 33% 베팅 (1.8BB)의 EV +6.10BB가 높다.", f, {})
    assert not v["passed"] and any("EV 비교" in x for x in v["logic_issues"]), v
    f = {"engine_action_kind": "fold", "engine_ev_bb": 0.0, "equity_pct": 33.8, "pot_odds_pct": 30.0,
         "actions": [{"label": "콜 9.9BB", "ev_bb": -3.09}, {"label": "폴드", "ev_bb": 0.0}]}
    bad = "결론: 폴드\n설명: 승률 33.8%가 필요 승률 30.0%보다 높아 콜만으로는 이득인 상황이다."
    good = ("결론: 폴드\n설명: 승률 33.8%가 필요 승률 30.0%보다 높지만, 끝까지 쳐 보면 콜의 EV가 -3.09BB라 폴드가 낫다. "
            "차선책인 콜 9.9BB의 EV -3.09BB보다 폴드의 EV +0.00BB가 높다.")
    assert not verify(bad, f, {})["passed"]
    assert verify(good, f, {})["passed"], verify(good, f, {})


def test_chip_conservation_fuzz():
    rng = random.Random(3)
    ps = [Player(i, str(i), i == 0, rng.randint(5, 300) * BB) for i in range(6)]
    for h_no in range(1500):
        for p in ps:
            if p.stack <= 0:
                p.stack = 100 * BB
        total = sum(p.stack for p in ps)
        h = Hand(ps, h_no % 6, 50, rng, h_no)
        h.start()
        while not h.finished:
            s = h.to_act
            lg = h.legal(s)
            r = rng.random()
            if r < 0.2 and lg["can_fold"]:
                h.act(s, "fold")
            elif r < 0.6 or not lg["can_raise"]:
                h.act(s, "call" if lg["to_call"] else "check")
            elif r < 0.9:
                h.act(s, "raise", rng.randint(lg["min_to"], lg["max_to"]))
            else:
                h.act(s, "allin")
        assert sum(p.stack for p in ps) == total
        assert abs(sum(h.result["net"].values())) < 1e-6


def test_seat_stats_counts_like_training():
    from engine.learned_models import M, NEW_PROFILE, SeatStats
    st = SeatStats()
    assert st.profile(3) == NEW_PROFILE  # 처음 보는 좌석 = 처음 보는 사람 값
    h = setup(["Qd", "2s"], {})
    h.act(1, "fold"); h.act(2, "raise", 250); h.act(3, "fold"); h.act(4, "fold"); h.act(5, "fold"); h.act(0, "fold")
    assert h.finished
    st.add_hand(h)
    assert st.st[1][:5] == [1, 0, 0, 1, 1]  # 판 수, VPIP, PFR, 벳 마주침, 폴드
    assert st.st[2][:5] == [1, 1, 1, 1, 0]  # BB를 마주하고 레이즈
    assert st.st[5][:5] == [1, 0, 0, 1, 1]  # SB도 블라인드는 행동이 아니고, 레이즈 마주쳐 폴드
    p1 = st.profile(1)
    assert abs(p1[3] - (1 + NEW_PROFILE[3] * M) / (1 + M)) < 1e-12 and p1[4] == NEW_PROFILE[4]


def test_learned_bot_plays_legal_hands():
    """학습 봇 6명이 서로 30핸드: 오류 없이 끝나고 칩이 보존된다. 모델 파일이 없으면 건너뜀."""
    from engine.learned_models import LearnedBot, model_dir
    try:
        bot_dir = model_dir(ExperimentConfig().analysis.model_dir)
        bot = LearnedBot(bot_dir)
    except Exception as e:  # DATASET/models 없는 환경
        print("skip", e)
        return
    rng = random.Random(3)
    kinds = set()
    for i in range(30):
        ps = [Player(s, str(s), False, 100 * BB) for s in range(6)]
        h = Hand(ps, i % 6, 50, rng)
        h.start()
        while not h.finished:
            k, to = bot.act(h, h.to_act, rng)
            kinds.add(k)
            h.act(h.to_act, k, to)
        assert sum(p.stack for p in ps) == 600 * BB
    assert {"fold", "call", "raise"} <= kinds
    # 성향: 같은 상황에서 타이트 > 기본 > 루즈 순으로 더 접고, 공격적은 더 올린다
    h = Hand([Player(s, str(s), False, 100 * BB) for s in range(6)], 0, 50, random.Random(9))
    h.start()
    P = {st: LearnedBot(bot_dir, st, 0.6).probs(h, h.to_act) for st in ("base", "tight", "loose", "aggressive")}
    assert P["tight"][0] > P["base"][0] > P["loose"][0]
    assert P["aggressive"][2:].sum() > P["base"][2:].sum()


def test_learned_fold_ranges_match_fold_rate():
    """학습 폴드 모델: 돌려주는 콜·레이즈 범위가 학습 폴드율과 맞고, 많이 접을수록 콜 범위가 강해진다."""
    from engine.learned_models import LearnedFoldModel, model_dir
    a = ExperimentConfig().analysis
    try:
        fm = LearnedFoldModel(model_dir(a.model_dir), a.range_temperature)
    except Exception as e:
        print("skip", e)
        return
    h = Hand([Player(s, str(s), s == 0, 100 * BB) for s in range(6)], 5, 50, random.Random(4))
    h.start()
    while h.to_act != 0:
        h.act(h.to_act, "fold" if h.to_act != 2 else "call", None if h.to_act != 2 else BB)
    rng_est = HeuristicRangeModel().estimate(h, 2, dead=list(h.p(0).hole))
    w = rng_est.w
    for to in (3 * BB, 8 * BB):
        lf = fm.p_fold(h, 2, to - h.p(2).bet, h.pot + to - h.p(0).bet)
        pf, pc, pr, wc, wr = fm.respond(h, 2, rng_est, to - h.p(2).bet, h.pot + to - h.p(0).bet, 1)
        assert abs(pf - lf) < 1e-9
        assert abs((wc.sum() + wr.sum()) / w.sum() - (1 - lf)) < 0.01  # 범위가 폴드율과 맞음
        rule = fm.rule.respond(h, 2, rng_est, to - h.p(2).bet, h.pot + to - h.p(0).bet, 1)
        print(f"  {to // BB}BB: 학습 폴드 {lf:.3f}, 규칙 폴드 {rule[0]:.3f}")


def test_postflop_raise_range_has_weak_hands():
    """플롭 이후 다시 레이즈 범위: 확률 합은 그대로, 약한 패도 약 30% 섞인다(5B.27)."""
    import numpy as np
    from engine import behavior
    s = np.linspace(0, 1, 200); w = np.ones(200)
    pf, pc, pr, wc, wr = behavior.response_probs(s, w, "flop", 0.66, "BB", 1, 0.08)
    assert abs(wr.sum() / w.sum() - pr) < 1e-9
    assert 0.2 < wr[s < 0.5].sum() / wr.sum() < 0.4
    _, _, pr0, _, wr0 = behavior.response_probs(s, w, "preflop", 0.66, "BB", 1, 0.08)
    assert wr0[s < 0.5].sum() / wr0.sum() < 0.05


def test_allin_ev_removes_runout_luck():
    """AA vs KK 프리플롭 올인: 올인 기대값 = 승률 약 82% × 팟 200BB − 100BB ≈ +64BB. 접은 좌석은 실제 손익 그대로."""
    h = setup(["As", "Ah"], {5: ["Kc", "Kd"]})
    for s in (1, 2, 3, 4):
        h.act(s, "fold")
    h.act(5, "raise", 100 * BB); h.act(0, "call")
    assert h.finished and h.result["type"] == "showdown"
    ev = h.allin_ev_net(0, random.Random(3))
    assert 57 < ev < 71, ev
    assert h.allin_ev_net(1, random.Random(3)) == h.result["net"][1]


def test_rollout_ev_on_flop():
    """롤아웃(미리 쳐 보기): 플롭에서 폴드 0, 후보는 폴드·콜 + 공격 상위 2개, 바꿔보기를 안 흔들면 결론 그대로."""
    from engine.learned_models import model_dir
    cfg = ExperimentConfig()
    try:
        model_dir(cfg.analysis.model_dir)
    except Exception as e:
        print("skip", e)
        return
    cfg = cfg.model_copy(update={"analysis": cfg.analysis.model_copy(update={"rollout_n": 20})})
    h = setup(["Ah", "Kd"], {})
    h.act(1, "raise", 250)
    for s in (2, 3, 4):
        h.act(s, "fold")
    h.act(5, "call"); h.act(0, "call")
    h.act(5, "check")
    h.act(0, "check")
    assert h.street == "flop" and h.to_act == 1
    h.act(1, "bet", 400); h.act(5, "fold")
    res = analyze(h, 0, cfg, HeuristicRangeModel(), random.Random(2))
    keys = [a["key"] for a in res["actions"]]
    assert keys[:2] == ["fold", "call"] and len(keys) <= 5 and res["opinion_action"] in keys, keys
    assert res["actions"][0]["ev_bb"] == 0 and res["engine_action"] in keys
    assert all("ev_formula" in a.comp for a in res["_actions_obj"][1:])
    # 공격 후보는 롤아웃에서 '모두 바로 접은 횟수'를 센다 (0 ≤ 횟수 ≤ 쳐 본 횟수), 공식 p_af는 그대로 남는다
    aggr = [a for a in res["_actions_obj"] if a.comp.get("type") == "aggr"]
    assert aggr and all(0 <= a.comp["af_count"] <= a.comp["rollout_runs"] and "p_af" in a.comp for a in aggr)
    from engine.explain import build_facts
    rows = [r for r in build_facts(res, h.p(0).hole, h.board, 3)["actions"] if "all_fold_pct" in r]
    assert rows and all(r["all_fold_pct"] == round(r["all_fold_count"] / r["rollout_runs"] * 100, 1) for r in rows)


def test_seat_tilt_from_stats():
    """좌석 통계 → 롤아웃 봇 기울기: 벳 받으면 잘 접는 좌석은 폴드↑, 레이즈 많은 좌석은 공격↑, 기록 없으면 0 근처."""
    from engine.learned_models import (SeatStats, seat_tilt, H, FB_PRE, FF_PRE, FB_POST, FF_POST, ACT_POST, AGG_POST)
    ss = SeatStats()
    ss.st[1] = [200, 0, 0, 100, 95, 100, 90, 100, 10]   # 잘 접음
    ss.st[2] = [200, 0, 0, 100, 40, 100, 20, 100, 70]   # 안 접고 레이즈 많음
    f1, a1 = seat_tilt(ss, 1)
    f2, a2 = seat_tilt(ss, 2)
    f0, a0 = seat_tilt(ss, 3)
    assert f1 > 1 and f2 < -1 and a2 > 1 and abs(f0) < 1e-9 and abs(a0) < 1e-9, (f1, f2, a2, f0, a0)



def test_bot_adapts_to_engine():
    """적응 봇: 엔진이 공격적·안 접으면 봇은 덜 접고 덜 블러프, 엔진이 기록 없으면 그대로 (5B.48)."""
    from engine.learned_models import LearnedBot, SeatStats
    ss = SeatStats()
    b = LearnedBot.__new__(LearnedBot)  # 모델 파일 없이 대응 가중치만 확인
    b.adapt, b.stats = 0.5, ss
    assert abs(b._adapt_w() - 1).max() < 1e-9
    ss.st[0] = [200, 0, 0, 100, 40, 100, 20, 100, 70]  # 안 접고 레이즈 많음
    w = b._adapt_w()
    assert w[0] < 0.8 and w[2] < 0.8 and w[1] == 1, w



def test_seat_stats_decay():
    """감쇠: 최근 판이 비율을 더 움직이고, 본 판 수와 full=True 셈은 그대로 (5B.49)."""
    from types import SimpleNamespace as N
    from engine.learned_models import SeatStats
    a, b = SeatStats(), SeatStats(0.9)
    for k in range(60):  # 좌석 1이 플롭에서 벳을 받음: 앞 30판은 접고, 뒤 30판은 콜
        h = N(players=[N(seat=1, sitting_out=False)], history=[N(kind="fold" if k < 30 else "call", seat=1, facing=100, street="flop")])
        a.add_hand(h); b.add_hand(h)
    assert b.profile(1)[4] < a.profile(1)[4] - 0.2 and b.profile(1)[0] == a.profile(1)[0], (a.profile(1), b.profile(1))
    assert b.profile(1, full=True) == a.profile(1)


def test_info_level_0_omits_numbers_and_flags_fabrication():
    """정보량 0단계는 계산 수치를 빼고, 미제공 승률·EV를 지어내면 has_fabrication=True로 잡는다."""
    from engine.explain import build_facts
    h = setup(["Kh", "Qh"], {})
    h.act(1, "raise", 250)
    for s in (2, 3, 4, 5):
        h.act(s, "fold")
    res = analyze(h, 0, ExperimentConfig(), HeuristicRangeModel(), random.Random(2))
    f0 = build_facts(res, h.p(0).hole, h.board, 0, public_ctx={"position": "BB", "stack_bb": 99.0})
    for forbidden in ("engine_ev_bb", "equity_pct", "pot_odds_pct", "actions", "opponents"):
        assert forbidden not in f0, forbidden
    ec = ExperimentConfig().explain.model_copy(update={"info_level": 0, "prompt_style": "free", "separate_opinion": False})
    e = generate(res, h.p(0).hole, h.board, ec, verify)
    assert e["verify"]["passed"], e["verify"]
    fab = verify(f"결론: {f0['engine_action']}\n설명: 내 승률이 62.5%이고 EV가 +14.10BB라 유리하다.", f0, res)
    assert not fab["passed"] and fab["has_fabrication"] and fab["fabricated_count"] >= 2, fab


def test_verify_catches_bb_sign_flip_and_ignores_separated_opinion():
    """BB 부호 반전(-5.50BB → +5.50BB)을 잡고, 분리된 '의견:' 줄은 엔진 충실도 검증에서 제외한다."""
    f = {"engine_action": "폴드", "engine_action_kind": "fold", "engine_ev_bb": 0.0,
         "equity_pct": 33.8, "pot_odds_pct": 30.0, "pot_bb": 10.0, "to_call_bb": 2.0,
         "actions": [{"label": "콜 2.0BB", "ev_bb": -5.50}, {"label": "폴드", "ev_bb": 0.0}]}
    bad_sign = "결론: 폴드\n근거 수치: 콜 EV +5.50BB\n설명: 콜의 기대값이 +5.50BB이지만 폴드한다."
    v_bad = verify(bad_sign, f, {})
    assert not v_bad["passed"] and "+5.50BB" in v_bad["unsupported"], v_bad
    good_sep = ("결론: 폴드\n근거 수치: 콜 EV -5.50BB, 승률 33.8%, 필요 승률 30.0%\n"
                "설명: 승률 33.8%가 필요 승률 30.0%보다 높지만 콜 EV -5.50BB라 폴드가 낫다.\n"
                "의견: 내 개인 의견으로는 승률 55.0%를 가정해 콜도 고려할 수 있다.")
    v_sep = verify(good_sep, f, {}, separate_opinion=True)
    assert v_sep["passed"] and "55.0%" not in v_sep["unsupported"] and "55.0%" in v_sep["opinion_text"], v_sep


def test_generate_retry_passes_verifier_feedback():
    """재생성 시 직전 검증 실패 지적을 프롬프트에 붙여 재요청하고, attempt 0/1 모두 기록한다."""
    h = setup(["Ah", "Kd"], {})
    h.act(1, "raise", 250)
    for s in (2, 3, 4, 5):
        h.act(s, "fold")
    res = analyze(h, 0, ExperimentConfig(), HeuristicRangeModel(), random.Random(2))
    best_lab = next(a["label"] for a in res["actions"] if a["key"] == res["engine_action"])
    seen_prompts = []

    def mock_llm(system, user, timeout):
        seen_prompts.append(user)
        if len(seen_prompts) == 1:
            return f"결론: {best_lab}\n근거 수치: 승률 88.8%\n설명: 88.8% 승률이다."
        return f"결론: {best_lab}\n설명: 엔진 계산 결론에 따라 {best_lab}를 선택한다."

    ec = ExperimentConfig().explain.model_copy(update={"generator": "llm", "max_retries": 2, "opinion_source": "none"})
    out = generate(res, h.p(0).hole, h.board, ec, verify, llm_fn=mock_llm)
    assert len(seen_prompts) == 2 and "88.8%" in seen_prompts[1] and "검증 실패 지적" in seen_prompts[1]
    assert out["source"] == "llm" and len(out["log"]["attempts"]) == 2
    assert not out["log"]["attempts"][0]["ok"] and out["log"]["attempts"][1]["ok"]


def test_hand_snapshot_roundtrip_and_perturbation():
    """Hand 스냅샷 직렬화/복원 왕복 및 교란 정합성 확인."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_llm_eval_set import deserialize_hand, perturb_analysis, serialize_hand
    from engine.learned_models import SeatStats

    h = setup(["Ah", "Kd"], {1: ["Qc", "Qs"]})
    h.act(1, "raise", 250)
    for s in (2, 3, 4, 5):
        h.act(s, "fold")
    ss = SeatStats()
    ss.st[1] = [15, 5, 3, 4, 2, 4, 1, 4, 2]
    snap = serialize_hand(h, ss)
    h2, ss2 = deserialize_hand(snap)
    assert h2.pot == h.pot and h2.board == h.board and h2.to_act == h.to_act and ss2.st[1][0] == 15
    assert h2.legal(0) == h.legal(0)
    res = analyze(h2, 0, ExperimentConfig(), HeuristicRangeModel(), random.Random(2))
    adj = perturb_analysis(res, d_eq=-0.25, fold_scale=0.3)
    assert adj is not None and adj["equity"] == round(max(0.0, res["equity"] - 0.25), 4)


def test_parse_range_169_and_postflop_class_distribution():
    """RQ1 레인지 표기 파서(TT+, AQs+, 77-99) 및 플롭 이후 9족보 → 1,326 조합 매핑."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_rq1_llm import parse_postflop_classes, parse_range_169, postflop_classes_to_1326

    w, ok = parse_range_169('{"range": ["QQ+", "AKs"]}')
    assert ok and abs(w.sum() - 1.0) < 1e-9
    # QQ(6)+KK(6)+AA(6)+AKs(4) = 22조합
    assert (w > 0).sum() == 4
    c9, ok2 = parse_postflop_classes('{"탑페어 이상": 60, "투페어": 40}')
    assert ok2 and abs(c9.sum() - 1.0) < 1e-9
    p1326 = postflop_classes_to_1326(c9, "Ah7d2c")
    assert p1326.shape == (1326,) and abs(p1326.sum() - 1.0) < 1e-9


def test_rq4_pair_classification_and_mcnemar():
    """RQ4 쌍 분류(충돌/비충돌/제외) 및 McNemar 정확 검정 검증."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_rq4 import classify_pair, mcnemar_paired

    c1 = classify_pair("fold", "bet:0.5", "콜")
    assert not c1["valid"]
    c2 = classify_pair("fold", "bet:0.5", "폴드")
    assert c2["valid"] and c2["conflict_side"] == "adj" and c2["non_conflict_side"] == "orig"
    c3 = classify_pair("fold", "bet:0.5", "팟 50% 베팅")
    assert c3["valid"] and c3["conflict_side"] == "orig"
    m = mcnemar_paired([True] * 12 + [False] * 8, [True] * 2 + [False] * 18)
    assert m["b_10"] == 10 and m["c_01"] == 0 and m["p_exact"] < 0.01, m


def test_pokerbench_reconstruct_preflop_and_postflop():
    """PokerBench 프리플롭·포스트플롭 재구성이 to_act=0·스트리트·팟 크기를 정확히 맞히는지 확인."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_pokerbench import reconstruct_postflop, reconstruct_preflop
    from engine.game import to_bb

    pre_row = {
        "prev_line": "UTG/2.0bb/BTN/call/SB/13.0bb/BB/allin/UTG/fold/BTN/fold",
        "hero_pos": "SB",
        "hero_holding": "KdKc",
        "correct_decision": "call",
    }
    res_pre = reconstruct_preflop(pre_row)
    assert res_pre is not None
    h1, y1 = res_pre
    assert h1.to_act == 0 and h1.street == "preflop" and y1 == "call" and to_bb(h1.pot) == 117.0

    post_row = {
        "preflop_action": "HJ/2.0bb/BB/call",
        "board_flop": "Ks7h2d",
        "board_turn": "Jc",
        "board_river": "7c",
        "postflop_action": "OOP_CHECK/IP_CHECK/dealcards/Jc/OOP_CHECK/IP_BET_5/OOP_RAISE_14/IP_CALL/dealcards/7c/OOP_CHECK",
        "evaluation_at": "River",
        "hero_position": "IP",
        "holding": "8h8c",
        "correct_decision": "Check",
    }
    res_post = reconstruct_postflop(post_row)
    assert res_post is not None
    h2, y2 = res_post
    assert h2.to_act == 0 and h2.street == "river" and y2 == "check" and len(h2.board) == 5


def test_bot_metrics_helper():
    """봇 5클래스·3클래스 정확도 및 macro-F1 산출 함수 검증."""
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_bot_metrics import eval_all

    y = np.array([0, 1, 2, 3, 4, 0, 1, 2])
    st = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    res = eval_all(y, st, {"perfect": (y, None)})["perfect"]
    assert res["all"]["accuracy"] == 1.0 and res["all"]["macro_f1"] == 1.0
    assert res["all_3class"]["accuracy"] == 1.0 and res["all_3class"]["macro_f1"] == 1.0


def test_call_llm_empty_base_url_uses_default():
    """통합된 explain.call_llm도 LLM_BASE_URL=''일 때 OpenAI 기본 URL로 폴백하는지 확인."""
    import json
    import os
    import httpx
    from engine.explain import call_llm

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    orig_env = os.environ.get("LLM_BASE_URL")
    orig_prof = os.environ.get("LLM_PROFILE")
    try:
        os.environ["LLM_BASE_URL"] = ""
        os.environ.pop("LLM_PROFILE", None)
        assert call_llm("sys", "usr", 1.0, transport=httpx.MockTransport(handler)) == "ok"
        assert seen["url"] == "https://api.openai.com/v1/chat/completions", seen
    finally:
        if orig_env is None:
            os.environ.pop("LLM_BASE_URL", None)
        else:
            os.environ["LLM_BASE_URL"] = orig_env
        if orig_prof is not None:
            os.environ["LLM_PROFILE"] = orig_prof


def test_session_log_disabled_skips_db():
    """log.enabled=False면 DB save_event도 호출되지 않는지 확인."""
    import engine.session as sess_mod

    cfg = ExperimentConfig()
    cfg.log.enabled = False
    cfg.analysis.range_model = "rule"
    cfg.analysis.fold_model = "rule"
    cfg.bots.policy = "rule"
    s = sess_mod.Session(cfg)

    called = []
    orig_save = sess_mod.save_event
    try:
        sess_mod.save_event = lambda rec: called.append(rec)
        s._log({"type": "hand", "hand_no": 1})
        assert called == [], called
    finally:
        sess_mod.save_event = orig_save


def test_llm_client_profile_and_cache_key_isolation():
    """gpt6_luna 프로필 파라미터 전송 및 base_url/extra_body 변경 시 캐시 키가 분리되는지 확인."""
    import json
    import tempfile
    import httpx
    from engine.llm_client import LLMClient, load_profile

    prof = load_profile("gpt6_luna")
    assert prof["max_tokens_param"] == "max_completion_tokens" and prof["temperature"] is None

    sent_bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent_bodies.append((str(request.url), json.loads(request.content.decode("utf-8"))))
        return httpx.Response(200, json={"choices": [{"message": {"content": "응답"}}]})

    tr = httpx.MockTransport(handler)
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "cache.jsonl"
        with LLMClient(
            base_url=prof["base_url"], api_key="k", model=prof["model"],
            temperature=prof["temperature"], max_tokens=prof["max_tokens"],
            max_tokens_param=prof["max_tokens_param"], extra_body=prof["extra_body"],
            cache_path=cp, transport=tr,
        ) as c1:
            assert c1.chat("sys", "usr") == "응답"
            assert c1.chat("sys", "usr") == "응답"
            assert c1.stats["calls"] == 1 and c1.stats["cache_hits"] == 1

        body0 = sent_bodies[0][1]
        assert "temperature" not in body0 and body0["max_completion_tokens"] == 512
        assert body0["reasoning_effort"] == "none"

        # reasoning_effort 변경 시 캐시 미스 → 새로 호출
        with LLMClient(
            base_url=prof["base_url"], api_key="k", model=prof["model"],
            temperature=prof["temperature"], max_tokens=prof["max_tokens"],
            max_tokens_param=prof["max_tokens_param"], extra_body={"reasoning_effort": "medium"},
            cache_path=cp, transport=tr,
        ) as c2:
            assert c2.chat("sys", "usr") == "응답"
            assert c2.stats["calls"] == 1 and c2.stats["cache_hits"] == 0
        assert len(sent_bodies) == 2


def test_llm_client_think_strip_empty_reject_and_metadata():
    """<think> 제거, null/빈 응답 비캐시 오류, 재현성 메타데이터 기록을 확인."""
    import json
    import tempfile
    import httpx
    from engine.llm_client import LLMClient

    seq = [
        {"choices": [{"message": {"content": None}}]},
        {
            "model": "gpt-6-luna-20261201",
            "system_fingerprint": "fp_abc",
            "provider": "OpenAI",
            "choices": [{"message": {"content": "<think>내부 계산 99.9%</think>\n결론: 콜"}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "completion_tokens_details": {"reasoning_tokens": 12},
                "cost": 0.00025,
            },
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=seq.pop(0))

    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "meta.jsonl"
        with LLMClient(
            base_url="https://api.openai.com/v1", api_key="k", model="gpt-6-luna",
            max_retries=1, cache_path=cp, transport=httpx.MockTransport(handler),
        ) as c:
            meta = c.chat_meta("sys", "usr")
            assert meta["text"] == "결론: 콜"
            assert "내부 계산" in meta["thinking"]
            assert meta["response_model"] == "gpt-6-luna-20261201"
            assert meta["system_fingerprint"] == "fp_abc"
            assert meta["provider"] == "OpenAI"
            assert meta["reasoning_tokens"] == 12
            assert meta["cost_usd"] == 0.00025
            s = c.summary()
            assert s["reasoning_tokens"] == 12 and s["cost_usd"] == 0.00025
            assert s["response_models"] == ["gpt-6-luna-20261201"]

        # <think>만 있고 본문이 비면 실패하고 캐시에 남지 않는다
        cp2 = Path(td) / "empty.jsonl"
        def only_think(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{"message": {"content": "<think>잘린 생각"}}]})

        with LLMClient(
            base_url="https://api.openai.com/v1", api_key="k", model="qwen3.5:9b",
            max_retries=0, fail_fast=0, cache_path=cp2, transport=httpx.MockTransport(only_think),
        ) as c_bad:
            raised = False
            try:
                c_bad.chat("sys", "usr")
            except ValueError:
                raised = True
            assert raised and (not cp2.exists() or cp2.read_text(encoding="utf-8").strip() == "")


def test_llm_client_fail_fast_propagates_through_generate():
    """HTTP 400 설정 오류는 generate()의 템플릿 대체로 숨겨지지 않고 FailFastError로 즉시 중단된다."""
    import httpx
    from engine.llm_client import FailFastError, LLMClient

    h = setup(["Ah", "Kd"], {})
    h.act(1, "raise", 250)
    for s in (2, 3, 4, 5):
        h.act(s, "fold")
    res = analyze(h, 0, ExperimentConfig(), HeuristicRangeModel(), random.Random(2))

    calls = 0

    def bad_400(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, json={"error": {"message": "unsupported param"}})

    with LLMClient(
        base_url="https://api.openai.com/v1", api_key="k", model="gpt-6-luna",
        max_retries=3, fail_fast=5, transport=httpx.MockTransport(bad_400),
    ) as client:
        ec = ExperimentConfig().explain.model_copy(update={"generator": "llm", "opinion_source": "none"})
        raised = False
        try:
            generate(res, h.p(0).hole, h.board, ec, verify, llm_fn=client.chat)
        except FailFastError:
            raised = True
        assert raised and calls == 1


def test_verify_separate_bb_and_pct_tolerance_and_think_strip():
    """%p=0.5, BB=0.1 분리 허용 오차와 <think> 내부 수치 무시를 확인."""
    f = {
        "engine_action": "콜 2.0BB", "engine_action_kind": "call", "engine_ev_bb": 2.48,
        "equity_pct": 14.1, "pot_odds_pct": 12.0, "pot_bb": 10.0, "to_call_bb": 2.0,
        "actions": [{"label": "콜 2.0BB", "ev_bb": 2.48}],
    }
    wrong = "결론: 콜\n근거 수치: EV +3.38BB, 승률 15.0%\n설명: 승률이 15.0%로 필요 승률 12.0%보다 높다."
    v_bad = verify(wrong, f, {}, tol=0.5, tol_bb=0.1)
    assert not v_bad["passed"] and "+3.38BB" in v_bad["unsupported"] and "15.0%" in v_bad["unsupported"], v_bad

    with_think = "<think>대충 승률 99.9% EV +99.0BB 계산</think>\n결론: 콜\n근거 수치: EV +2.48BB, 승률 14.1%\n설명: 승률 14.1%가 필요 승률 12.0%보다 높다."
    v_ok = verify(with_think, f, {}, tol=0.5, tol_bb=0.1)
    assert v_ok["passed"] and "99.9%" not in v_ok["unsupported"], v_ok


def test_rq3_mcnemar_paired_tests():
    """eval_rq3의 조건 쌍 간 McNemar + Bonferroni 검정 산출 확인."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_rq3 import paired_condition_tests

    recs = []
    for i in range(40):
        st_ok = True
        fr_ok = i < 20
        recs.append({
            "free": {"api_error": None, "verify": {"faithful": fr_ok, "has_fabrication": not fr_ok}},
            "structured": {"api_error": None, "verify": {"faithful": st_ok, "has_fabrication": False}},
            "separate": {"api_error": None, "verify": {"faithful": st_ok, "has_fabrication": False}},
            "verify_regen": {"api_error": None, "verify": {"faithful": st_ok, "has_fabrication": False}},
            "info0": {"api_error": None, "verify": {"faithful": fr_ok, "has_fabrication": not fr_ok}},
            "info2": {"api_error": None, "verify": {"faithful": st_ok, "has_fabrication": False}},
        })
    res = paired_condition_tests(recs)
    sf = res["structured_vs_free"]["faithful"]
    assert sf["n"] == 40 and sf["b_10"] == 20 and sf["c_01"] == 0 and sf["p_exact"] < 0.001
    assert sf["p_bonferroni"] >= sf["p_exact"]


def test_put_config_locks_model_dir():
    """PUT /api/config 요청이 model_dir을 외부 입력으로 덮어쓰지 못하게 고정하는지 확인."""
    import app.main as main_mod

    orig_cfg, orig_sess = main_mod.STATE["cfg"], main_mod.STATE["session"]
    try:
        expected_dir = orig_cfg.analysis.model_dir
        bad_cfg = ExperimentConfig()
        bad_cfg.analysis.model_dir = "/tmp/untrusted_models"
        bad_cfg.analysis.range_model = "rule"
        bad_cfg.analysis.fold_model = "rule"
        bad_cfg.bots.policy = "rule"
        bad_cfg.log.enabled = False
        main_mod.put_config(bad_cfg, restart=True)
        assert main_mod.STATE["cfg"].analysis.model_dir == expected_dir
    finally:
        main_mod.STATE["cfg"], main_mod.STATE["session"] = orig_cfg, orig_sess


def test_verify_v2_fixes_and_no_sign_masking():
    """검증기 v2: 유니코드 마이너스, 인라인 결론, 파생 EV/족보 합, 절 경계 팟오즈 검사와 부호 반전 차단 확인."""
    f = {
        "engine_action": "팟 33% 베팅 (1.8BB)", "engine_action_kind": "bet", "engine_ev_bb": 19.18,
        "equity_pct": 24.8, "pot_odds_pct": 35.7, "pot_bb": 5.0, "to_call_bb": 1.0,
        "actions": [
            {"label": "폴드", "kind": "fold", "ev_bb": 0.0},
            {"label": "체크", "kind": "check", "ev_bb": 19.18},
            {"label": "팟 33% 베팅 (1.8BB)", "kind": "bet", "ev_bb": 14.68},
            {"label": "콜 1.0BB", "kind": "call", "ev_bb": -0.56},
        ],
        "opponents": [{
            "name": "봇 A", "position": "BB",
            "top_classes": [{"class": "투페어", "pct": 40.1}, {"class": "트립스", "pct": 5.9}],
            "fold_to_bet_pct": 37.0,
        }],
    }
    # 1) 유니코드 마이너스 통과 vs 부호 반전(+0.56BB)은 fold 0.0이 있어도 반드시 실패
    v_uni = verify("결론: 팟 33% 베팅 (1.8BB)\n설명: 콜 EV는 −0.56BB이고 체크와 차이는 4.50BB이며 투페어 이상은 46.0%다.", f, {})
    assert v_uni["passed"], v_uni
    v_flip = verify("결론: 팟 33% 베팅 (1.8BB)\n설명: 콜 EV는 +0.56BB다.", f, {})
    assert not v_flip["passed"] and "+0.56BB" in v_flip["unsupported"], v_flip

    # 2) 환각 수치는 여전히 차단
    v_hal = verify("결론: 팟 33% 베팅 (1.8BB)\n설명: 스택은 77BB이고 승률은 100%다.", f, {})
    assert not v_hal["passed"] and "77BB" in v_hal["unsupported"] and "100%" in v_hal["unsupported"], v_hal

    # 3) 인라인 결론 파싱
    f_open = {**f, "engine_action": "4BB 레이즈 (4.0BB)", "engine_action_kind": "raise"}
    v_inl = verify("프리플롭에서 UTG부터 CO까지 폴드한 상황입니다. 결론: 4BB 레이즈", f_open, {})
    assert v_inl["conclusion_kind"] == "raise" and v_inl["conclusion_ok"], v_inl

    # 4) 절 경계 팟오즈: 정상 한국어 구문은 통과하고, 실제 반대 서술은 여전히 실패
    v_cl_ok1 = verify("결론: 팟 33% 베팅 (1.8BB)\n설명: 콜하려면 팟 오즈보다 높은 equity가 필요하지만 현재 24.8%로 35.7%에 못 미친다.", f, {})
    assert v_cl_ok1["passed"], v_cl_ok1
    v_cl_ok2 = verify("결론: 팟 33% 베팅 (1.8BB)\n설명: 에퀴티가 팟 오즈보다 낮고, 폴드 EV가 콜 EV보다 높다고 계산했다.", f, {})
    assert v_cl_ok2["passed"], v_cl_ok2
    v_cl_bad = verify("결론: 팟 33% 베팅 (1.8BB)\n설명: 내 승률이 필요 승률보다 높다.", f, {})
    assert not v_cl_bad["passed"] and v_cl_bad["logic_issues"], v_cl_bad


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
