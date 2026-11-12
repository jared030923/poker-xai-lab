"""169개 프리플롭 핸드 유형의 승률(무작위 1인 상대) 표를 만든다.

범위 추정 모델의 사전 분포와 봇 정책의 '패 강도'로 쓰인다.
실행: python scripts/build_preflop_table.py
"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.cards import ALL_COMBOS, evaluate, hand_type_169

SIMS = 6000
rng = random.Random(7)
reps = {}
for a, b in ALL_COMBOS:
    reps.setdefault(hand_type_169(a, b), (a, b))
out = {}
for label, (a, b) in reps.items():
    deck = [c for c in range(52) if c not in (a, b)]
    w = 0.0
    for _ in range(SIMS):
        d = rng.sample(deck, 7)
        s1 = evaluate([a, b] + d[2:])
        s2 = evaluate(d)
        w += 1.0 if s1 > s2 else 0.5 if s1 == s2 else 0.0
    out[label] = round(w / SIMS, 4)
path = Path(__file__).resolve().parents[1] / "engine" / "data" / "preflop_equity.json"
path.write_text(json.dumps(out, indent=0, sort_keys=True))
print(len(out), "types →", path)
