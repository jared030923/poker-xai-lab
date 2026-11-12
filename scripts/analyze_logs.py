"""시연 로그(JSONL) 요약: RQ1 승률 오차, 엔진 일치율, 설명 검증 결과, 판단 충돌 비율.

사용: python scripts/analyze_logs.py logs/session-*.jsonl
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from glob import glob


def main(paths):
    files = [f for p in paths for f in glob(p)] or glob("logs/*.jsonl")
    by_street = defaultdict(list)
    same = total = 0
    v_pass = v_n = 0
    conflict = defaultdict(lambda: [0, 0])  # 충돌 여부 → [검증 통과, 전체]
    cf_ok = cf_n = 0
    for f in files:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r["type"] == "decision":
                by_street[r["street"]].append(r["equity_error"])
                total += 1
                same += r["same_as_engine"]
                e = r.get("explanation")
                if e:
                    v_n += 1
                    v_pass += e["verify"]["passed"]
                    c = e["opinion"].get("conflict")
                    if c is not None:
                        conflict[c][0] += e["verify"]["passed"]
                        conflict[c][1] += 1
            elif r["type"] == "counterfactual":
                cf_n += 1
                cf_ok += r["consistent"]
    print(f"로그 파일 {len(files)}개 · 결정 지점 {total}개")
    print("\n[RQ1] 스트리트별 승률 RMSE (추정 범위 승률 vs 실제 패 기준 승률)")
    for st in ("preflop", "flop", "turn", "river"):
        xs = by_street.get(st, [])
        if xs:
            print(f"  {st:8s} n={len(xs):4d}  RMSE={math.sqrt(sum(x * x for x in xs) / len(xs)):.4f}")
    if total:
        print(f"\n[RQ2 보조] 사람 판단과 엔진 판단 일치율: {same / total:.1%}")
    if v_n:
        print(f"\n[RQ3] 설명 검증 통과율: {v_pass}/{v_n} = {v_pass / v_n:.1%}")
    if cf_n:
        print(f"[RQ3] 바꿔보기 일관성: {cf_ok}/{cf_n} = {cf_ok / cf_n:.1%}")
    for c, (ok, n) in conflict.items():
        print(f"[RQ4] {'충돌' if c else '비충돌'} 조건 검증 통과율: {ok}/{n} = {ok / n:.1%}")


if __name__ == "__main__":
    main(sys.argv[1:])
