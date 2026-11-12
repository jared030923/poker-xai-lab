"""RQ1 범위 모델 미세 조정에 Pluribus bot_train 핸드를 더 쓴다 (+ '행동한 사람이 Pluribus AI인가' 칸).

calib_range.py는 range_calib 2,000핸드(8,512줄)만 썼다. bot_train 4,000핸드도 모든 패가 공개되어 있다.
단, bot_train은 봇 모델(B)용이므로 20%(800핸드)를 봇 평가용으로 떼어 두고 여기서는 절대 쓰지 않는다.
  → processed/tables/pluribus_bot_holdout.csv (hand_id)  봇 모델은 이 핸드로 평가한다.
나머지 80%(bot_fit)는 범위 모델 미세 조정에 쓴다. rq1_eval은 여기서도 보지 않는다.

평가: calib_range.py와 같은 range_calib 핸드 5조각 교차 검증. 조각 k를 채점할 때 학습은
bot_fit 전체 + range_calib 나머지 4조각. 그래서 calib_range.py의 미세 조정(7.7%)과 같은 줄로 비교된다.
마지막에 가장 좋은 방식을 bot_fit + range_calib 전체로 다시 학습해 models/{모델}_ftbot.pt로 저장한다.
flag 방식이면 입력 끝에 is_pluribus 1칸이 붙는다(pluribus_flag()로 만든다).

사용: python scripts/ft_range_bot.py <DATASET>/processed [--model range_mlp_p]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_range_eval import score, summarize
from calib_range import calib_rows, finetune, showdown_seats
from range_baseline import predict as freq_predict
from train_range import eval_inputs

HOLDOUT = 0.2


def bot_holdout(src: Path) -> set:
    """bot_train 핸드의 20%를 봇 평가용으로 고정 (시드 2026). 파일이 있으면 그대로 읽는다."""
    f = src / "tables" / "pluribus_bot_holdout.csv"
    if not f.exists():
        sp = pd.read_csv(src / "pluribus_split.csv")
        hands = np.sort(sp.hand_id[sp.split == "bot_train"].to_numpy())
        hold = np.random.default_rng(2026).permutation(hands)[:round(len(hands) * HOLDOUT)]
        pd.DataFrame({"hand_id": np.sort(hold)}).to_csv(f, index=False)
    return set(pd.read_csv(f).hand_id)


def pluribus_flag(src: Path, hand_id, seat) -> np.ndarray:
    """(핸드, 자리) → 그 자리가 Pluribus AI면 1. 평가 세트 입력 끝에 붙일 1칸."""
    t = pd.read_csv(src / "tables" / "range2_pluribus.csv", usecols=["hand_id", "actor"])
    t["p"] = pd.read_csv(src / "tables" / "pluribus.csv", usecols=["is_pluribus"]).is_pluribus.to_numpy()
    m = dict(zip(zip(t.hand_id, t.actor), t.p))
    return np.array([[m[(h, int(s))]] for h, s in zip(hand_id, seat)], np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--model", default="range_mlp_p")
    a = ap.parse_args()
    models = a.src.parent / "models"
    pt = models / f"{a.model}.pt"
    sfx = a.model.split("_")[-1]
    ex = ("p" in sfx and sfx != "mlp", "h" in sfx and sfx != "mlp")

    hold = bot_holdout(a.src)
    Xc, yc, hc = calib_rows(a.src, ex, flag=True)
    Xb, yb, hb = calib_rows(a.src, ex, ("bot_train",), flag=True)
    keep = ~np.isin(hb, list(hold))
    Xb, yb = Xb[keep], yb[keep]
    assert not set(hb[keep]) & hold
    ev, Xe = eval_inputs(a.src, "pluribus_calib", ex)
    Xe = np.hstack([Xe, pluribus_flag(a.src, ev["hand_id"], ev["seat"])])
    print(f"bot_fit 줄 {len(yb)} (핸드 {len(set(hb[keep]))}, 봇 평가용 {len(hold)}핸드 제외), range_calib 줄 {len(yc)}", flush=True)

    # calib_range.py와 같은 핸드 단위 5조각
    hands = np.unique(hc)
    fold_of = dict(zip(np.random.default_rng(2026).permutation(hands), np.arange(len(hands)) % 5))
    f_tr = np.array([fold_of[h] for h in hc])
    f_ev = np.array([fold_of[h] for h in ev["hand_id"]])
    sds = showdown_seats(a.src)
    sd_pair = np.array([(h, int(s)) in sds for h, s in zip(ev["hand_id"], ev["seat"])])[ev["prow"]]

    def report(P):
        sc = score(P, ev)
        return {"all": summarize(sc), "showdown": summarize(sc, sd_pair)["all"], "no_showdown": summarize(sc, ~sd_pair)["all"]}

    ft = json.load(open(models / "range_freq_table.json"))
    out = {"n_bot_fit": len(yb), "n_calib": len(yc), "n_bot_holdout_hands": len(hold),
           "freq_detail": report(freq_predict(ev, np.array(ft["basic"]), np.array(ft["detail"]))["freq_detail"])}
    # (이름, bot_fit 사용, is_pluribus 칸, 에포크)
    variants = [("calib", False, False, 4), ("bot", True, False, 4), ("bot_flag", True, True, 4),
                ("bot_flag_e2", True, True, 2), ("bot_flag_e8", True, True, 8)]
    nf = Xc.shape[1] - 1  # flag 칸 빼고
    tmp = models / f"{a.model}_ftbot_cv.pt"
    for name, use_bot, flag, ep in variants:
        c = slice(None) if flag else slice(0, nf)
        P = np.empty((len(Xe), 169))
        for k in range(5):
            X = np.vstack([Xb, Xc[f_tr != k]]) if use_bot else Xc[f_tr != k]
            y = np.r_[yb, yc[f_tr != k]] if use_bot else yc[f_tr != k]
            P[f_ev == k] = finetune(pt, X[:, c], y, tmp, epochs=ep)(Xe[f_ev == k][:, c])
        out[name] = report(P)
        r = out[name]
        print(name, {k: round(r["all"][k]["rmse"], 4) for k in r["all"]}, "logloss", round(r["all"]["all"]["logloss"], 3),
              "SD", round(r["showdown"]["rmse"], 4), "noSD", round(r["no_showdown"]["rmse"], 4), flush=True)
    tmp.unlink()

    mse = lambda n: out[n]["all"]["all"]["mse"]
    best = min(variants, key=lambda v: mse(v[0]))
    out["chosen"] = best[0]
    c = slice(None) if best[2] else slice(0, nf)
    X = np.vstack([Xb, Xc]) if best[1] else Xc
    finetune(pt, X[:, c], np.r_[yb, yc] if best[1] else yc, models / f"{a.model}_ftbot.pt", epochs=best[3])
    json.dump(out, open(models / f"{a.model}_ftbot_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("선택", best[0], "→", f"{a.model}_ftbot.pt", flush=True)
