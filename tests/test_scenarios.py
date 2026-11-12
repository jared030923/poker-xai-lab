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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
