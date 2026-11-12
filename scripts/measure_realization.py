"""실현 비율 측정: 헤즈업 플롭마다 (프리플롭 실제 승률 × 플롭 팟) 대비 실제로 가져간 칩을 기록.
사용: py -3.14 scripts/measure_realization.py . <table> <seed> <hands> <out.jsonl> [봇 적응 강도, 기본 0]
가져간 칩 = 최종 손익 + 프리플롭까지 넣은 칩 (= 받은 칩 − 플롭 이후 넣은 칩). 올인 뒤 남은 보드 운은 allin_ev_net으로 뺌."""
import json, random, sys
repo = sys.argv[1]; sys.path.insert(0, repo); sys.path.insert(0, repo + "/scripts")
from engine.config import apply_overrides, load_config
from engine.learned_models import make_range_model, make_bots
from engine.game import BB, Hand, Player
from engine.equity import true_equity
from simulate import make_policy
t, seed, n, out = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
over = ["analysis.preflop_oop_realization=1.0", f"bots.adapt={sys.argv[6] if len(sys.argv) > 6 else 0}"]
if t != "rule":
    over.append("bots.policy=learned")
if t not in ("rule", "mix"):
    over += [f"bots.seats.{i}.style={t}" for i in range(5)]
cfg = apply_overrides(load_config(None), over)
model = make_range_model(cfg.analysis)
f = open(out, "w")
for i in range(n):
    rng = random.Random(seed * 100003 + i); calc = random.Random(seed * 7 + i)
    h = Hand([Player(s, str(s), s == 0, int(100 * BB)) for s in range(6)], i % 6, BB // 2, rng, i)
    h.start(); bots = make_bots(cfg, model.stats); pol = make_policy("engine", cfg, model, calc)
    snap = None
    while not h.finished:
        if snap is None and h.street == "flop":
            alive = h.in_hand_seats()
            if len(alive) == 2:
                snap = {"seats": alive, "pot": h.pot, "c0": {s: h.p(s).contributed for s in alive},
                        "allin": any(h.p(s).allin for s in alive)}
            else:
                snap = {}
        s = h.to_act
        if s == 0:
            (kind, to), _ = pol(h, s, rng)
        else:
            kind, to = bots[s].act(h, s, rng)
        h.act(s, kind, to)
    model.stats.add_hand(h)
    if not snap or snap.get("allin"):  # 헤즈업 플롭이 아니거나 플롭 전에 올인이면 뺌
        continue
    a, b = snap["seats"]
    order = lambda s: (s - h.button - 1) % h.n
    er = random.Random(i)
    for me, op in ((a, b), (b, a)):
        eq = true_equity(list(h.p(me).hole), [], [list(h.p(op).hole)], er, 600)
        net = h.allin_ev_net(me, random.Random(seed * 13 + i))
        f.write(json.dumps({"t": t, "seed": seed, "i": i, "hero": me == 0, "ip": order(me) > order(op),
                            "eq": round(eq, 4), "pot": snap["pot"] / BB, "got": net + snap["c0"][me] / BB}) + "\n")
f.close()
