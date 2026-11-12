"""PHH 핸드 기록 → 결정 지점 표(CSV). 행동 1개 = 1줄.
사용:
  python scripts/build_dataset.py pluribus <DATASET>/pluribus <out_dir>
  python scripts/build_dataset.py handhq   <DATASET>/handhq   <out_dir>   # 2~6인 핸드 (아래 keep)
  python scripts/build_dataset.py handhq   <DATASET>/handhq   <out_dir> 3/8  # 파일 목록 8조각 중 3번만 → *.part3.csv
출력: <out_dir>/<name>_decisions.csv, <name>_hands.csv  (pluribus는 split.csv도)
"""
from __future__ import annotations
import csv
import math
import random
import sys
import warnings
from decimal import Decimal
from collections import Counter
from pathlib import Path

from pokerkit import HandHistory

sys.path.insert(0, str(Path(__file__).parent))
from features import positions  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning, module="pokerkit")  # HandHQ 부가 필드·비정상 폴드 경고

STREETS = ["preflop", "flop", "turn", "river"]
DEC_COLS = ["hand_id", "street", "board", "actor", "position", "hole", "stack_bb", "pot_bb",
            "to_call_bb", "history", "action", "amount_bb", "size_pot", "is_pluribus", "n_seats"]
HAND_COLS = ["hand_id", "players", "holes", "board", "n_showdown", "stacks_bb", "result_bb"]


def cards(cs) -> str:
    return "".join(repr(c) for c in cs)


def fmt(x, bb) -> str:
    """BB 단위 문자열. iPoker는 스택이 Infinity(미기록)라 빈칸."""
    return "" if math.isinf(x) else f"{x / bb:g}"


def parse_hand(hh: HandHistory, hand_id: str):
    acts = list(hh.actions)
    states = iter(hh)  # 같은 state 객체를 바꿔 가며 내주므로 list()로 모으면 안 됨
    n = len(hh.players or acts)
    bb = max(hh.blinds_or_straddles)
    holes = [""] * n
    for a in acts:  # 딜(d dh)이나 쇼다운 공개(sm)에서 보이는 패
        tok = a.split()
        if (tok[:2] == ["d", "dh"] or tok[1:2] == ["sm"]) and len(tok) > 2 and "?" not in tok[-1]:
            holes[int(tok[-2 if tok[0] == "d" else 0][1:]) - 1] = tok[-1]
    names = hh.players or [f"p{i + 1}" for i in range(n)]
    pos = positions(n)

    rows, history, street = [], [], 0
    for a in acts:
        st = next(states)  # a 적용 직전 상태
        tok = a.split()
        if tok[0] == "d":
            if tok[1] == "db":
                street += 1
                history.append("/")
            continue
        if tok[1] not in ("f", "cc", "cbr"):
            continue  # sm(쇼다운 공개) 등
        i = int(tok[0][1:]) - 1
        to_call = st.checking_or_calling_amount or 0
        pot = st.total_pot_amount
        amt = Decimal(tok[2]) if tok[1] == "cbr" else 0  # HandHQ는 달러 소수
        kind = {"f": "fold", "cc": "call" if to_call else "check", "cbr": "raise" if max(st.bets) else "bet"}[tok[1]]
        # 레이즈 크기(올린 금액 - 이 스트리트에 이미 낸 금액) / 콜 후 팟
        size = (amt - st.bets[i] - to_call) / (pot + to_call) if amt else 0
        rows.append([hand_id, STREETS[street], cards(c for cs in st.board_cards for c in cs),
                     i + 1, pos[i], holes[i], fmt(st.stacks[i], bb), pot / bb,
                     to_call / bb, " ".join(history), kind, amt / bb, round(size, 3),
                     int(names[i] == "Pluribus"), n])
        code = "x" if kind == "check" else kind[0]  # f/x/c/b/r
        history.append(f"{rows[-1][4]}:{code}{amt / bb:g}" if amt else f"{rows[-1][4]}:{code}")

    end = next(states)
    hand = [hand_id, " ".join(names), " ".join(h or "-" for h in holes),
            cards(c for cs in end.board_cards for c in cs), sum(" sm " in f" {a} " for a in acts),
            " ".join(fmt(s, bb) or "-" for s in hh.starting_stacks),
            " ".join("-" if math.isinf(s) else fmt(e - s, bb) for s, e in zip(hh.starting_stacks, end.stacks))]
    return rows, hand


def keep(hh: HandHistory) -> bool:
    """2~6인 링게임. 7석 이상 테이블은 범위 밖. 헤즈업은 6석 이하 테이블에서 인원이 줄어든 경우만
    (2석 전용 테이블은 헤즈업 전문 플레이어끼리의 다른 게임이라 뺀다)."""
    n, seats = len(hh.starting_stacks), hh.seat_count
    if seats is not None and seats > 6:
        return False
    return 3 <= n <= 6 or (n == 2 and seats is not None and seats > 2)


def iter_histories(root: Path, shard: str | None = None):
    files = sorted(root.rglob("*.phh")) + sorted(root.rglob("*.phhs"))
    if shard:  # 정렬된 파일 목록의 연속 구간 → 조각을 번호순으로 이으면 전체 실행과 같은 순서
        k, m = map(int, shard.split("/"))
        files = files[len(files) * k // m: len(files) * (k + 1) // m]
    for p in files:
        if p.suffix == ".phh":
            with open(p, "rb") as f:
                yield f"{p.relative_to(root).as_posix()}", HandHistory.load(f)
            continue
        with open(p, "rb") as f:
            for k, hh in enumerate(HandHistory.load_all(f)):
                yield f"{p.relative_to(root).as_posix()}#{k}", hh


def main(name: str, root: str, out: str, shard: str | None = None):
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_ok = n_skip = n_err = 0
    sfx = f".part{shard.split('/')[0]}" if shard else ""
    errs = Counter()
    ids = []
    with open(out_dir / f"{name}_decisions{sfx}.csv", "w", newline="", encoding="utf-8") as fd, \
         open(out_dir / f"{name}_hands{sfx}.csv", "w", newline="", encoding="utf-8") as fh:
        wd, wh = csv.writer(fd), csv.writer(fh)
        wd.writerow(DEC_COLS)
        wh.writerow(HAND_COLS)
        for hid, hh in iter_histories(Path(root), shard):
            if not keep(hh):
                n_skip += 1
                continue
            try:
                rows, hand = parse_hand(hh, hid)
            except Exception as e:  # 깨진 기록은 건너뛰고 개수만 보고
                n_err += 1
                errs[f"{type(e).__name__}: {str(e)[:60]}"] += 1
                if n_err <= 5:
                    print("skip", hid, repr(e)[:120])
                continue
            wd.writerows(rows)
            wh.writerow(hand)
            if name == "pluribus":  # 분할용 ID는 Pluribus만 (HandHQ까지 쌓으면 메모리 수 GB)
                ids.append(hid)
            n_ok += 1
            if n_ok % 100000 == 0:
                print(n_ok, "hands", flush=True)
    print(f"{name}: ok={n_ok} skipped={n_skip} error={n_err}")
    for k, v in errs.most_common(10):
        print(f"  {v:>9}  {k}")

    if name == "pluribus":  # 계획서 4.3: 봇 학습 40 / 범위 보정 20 / RQ1 평가 40
        random.Random(2026).shuffle(ids)
        a, b = int(len(ids) * 0.4), int(len(ids) * 0.6)
        with open(out_dir / "pluribus_split.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["hand_id", "split"])
            w.writerows([h, "bot_train" if j < a else "range_calib" if j < b else "rq1_eval"]
                        for j, h in enumerate(ids))


if __name__ == "__main__":
    main(*sys.argv[1:5])
