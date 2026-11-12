"""RQ1 범위 모델 보정: Pluribus range_calib(모든 패 공개)으로 HandHQ 모델 출력을 고친다.

HandHQ 학습 데이터는 쇼다운까지 간 패뿐이라 강한 패 쪽으로 치우쳤을 수 있다(쇼다운 편향).
Pluribus는 모든 패가 보이므로 이 치우침을 고칠 수 있다. 두 가지를 비교한다.
  1) 출력만 고치기:  P' = softmax(log P / T + b)   (T: 온도 1개, b: 169 유형별 보정값, b에는 L2 벌점)
  2) 미세 조정: 저장된 MLP 전체를 range_calib 줄로 조금 더 학습 (lr 1e-4, 4 에포크, 배치 256)
     (설정은 lr 1e-4·3e-4, 전체·마지막 층, 1·2·4·8 에포크를 같은 교차 검증으로 비교해 골랐다. report_notes 5B.6)

평가: range_calib 2,000핸드를 핸드 단위 5조각으로 나눠, 4조각으로 보정값을 맞추고 남은 1조각을 채점한다(교차 검증).
      그래서 지금까지의 pluribus_calib 점수와 같은 줄로 비교할 수 있다. 쇼다운까지 간 사람 / 아닌 사람도 나눠 본다.
마지막에 교차 검증이 가장 좋은 방식을 range_calib 전체로 다시 맞춰 저장한다 (rq1_eval 최종 평가용):
  출력 고치기 → models/{모델}_calib.json,  미세 조정 → models/{모델}_ft.pt (train_range.load_mlp로 읽힘)

사용: python scripts/calib_range.py <DATASET>/processed [--model range_mlp_p]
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
from features import FEATURES
from range_baseline import predict as freq_predict
from train_range import encode, eval_inputs, extra_cols, hand_boards, load_mlp, mlp_net, seats_of

LAMS = [0.0, 1e-3, 1e-2, 1e-1]  # b 의 L2 벌점 후보


def calib_rows(src: Path, ex: tuple, splits=("range_calib",), flag=False):
    """Pluribus 결정 줄 (폴드 제외, splits 분할만) → X, y, hand_id.  ex = (player, hist)
    flag=True면 X 끝에 '행동한 사람이 Pluribus AI인가'(is_pluribus) 1칸을 붙인다."""
    cols = extra_cols(*ex)[0]
    t = pd.read_csv(src / "tables" / "pluribus.csv")
    t2 = pd.read_csv(src / "tables" / "range2_pluribus.csv", usecols=["hand_id"] + cols)
    assert (t2.hand_id.to_numpy() == t.hand_id.to_numpy()).all(), "range2_pluribus 줄 순서가 다름"
    t[cols] = t2[cols].to_numpy()
    t = t[t.split.isin(splits) & (t.action != 0)]
    hb = hand_boards(src / "pluribus_hands.csv", set(t.hand_id))
    boards = [hb[h][:2 * int(n)] for h, n in zip(t.hand_id, t.n_board)]
    X = encode(t[FEATURES].to_numpy(), t.action.to_numpy(), t.size_pot.to_numpy(), boards, seats_of(t))
    if cols:
        X = np.hstack([X, t[cols].to_numpy(np.float32)])
    if flag:
        X = np.hstack([X, t[["is_pluribus"]].to_numpy(np.float32)])
    return X, t.hand_class.to_numpy().astype(np.int64), t.hand_id.to_numpy()


def showdown_seats(src: Path) -> set:
    """쇼다운까지 간 (hand_id, 자리): 쇼다운이 있는 핸드에서 한 번도 폴드하지 않은 사람."""
    t = pd.read_csv(src / "tables" / "range2_pluribus.csv", usecols=["hand_id", "actor"])
    t["action"] = pd.read_csv(src / "tables" / "pluribus.csv", usecols=["action"]).action.to_numpy()
    h = pd.read_csv(src / "pluribus_hands.csv", usecols=["hand_id", "n_showdown"])
    sd_hands = set(h.hand_id[h.n_showdown >= 2])
    folded = set(zip(t.hand_id[t.action == 0], t.actor[t.action == 0]))
    return {(a, int(s)) for a, s in zip(t.hand_id, t.actor) if a in sd_hands and (a, int(s)) not in folded}


def fit_calib(Z: np.ndarray, y: np.ndarray, lam: float, bias: bool) -> tuple[float, np.ndarray]:
    """log P(Z) → (T, b). 평균 교차 엔트로피 + lam·|b|² 를 LBFGS로 최소화."""
    import torch
    z, yt = torch.from_numpy(Z.astype(np.float64)), torch.from_numpy(y)
    logt = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(169, dtype=torch.float64, requires_grad=bias)
    ps = [logt, b] if bias else [logt]
    opt = torch.optim.LBFGS(ps, max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / logt.exp() + b, yt) + lam * (b ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return float(logt.detach().exp()), b.detach().numpy()


def widen(ck: dict, n_in: int) -> dict:
    """새 입력 칸(예: is_pluribus): 첫 층 가중치 0으로 붙여 시작은 원래 모델과 같게."""
    import torch
    k = n_in - len(ck["mu"])
    if k <= 0:
        return ck
    w = ck["state"]["0.weight"]
    return {**ck, "mu": np.r_[ck["mu"], np.zeros(k, ck["mu"].dtype)], "sd": np.r_[ck["sd"], np.ones(k, ck["sd"].dtype)],
            "state": {**ck["state"], "0.weight": torch.cat([w, torch.zeros(w.shape[0], k, dtype=w.dtype)], 1)}}


def finetune(pt: Path, X: np.ndarray, y: np.ndarray, out: Path, lr=1e-4, epochs=4, batch=256):
    """저장된 MLP를 (X, y)로 조금 더 학습 → out 에 같은 형식으로 저장하고 predict 반환."""
    import torch
    torch.manual_seed(2026)
    torch.set_num_threads(8)
    ck = widen(torch.load(pt, weights_only=False), X.shape[1])
    net = mlp_net(len(ck["mu"]), ck["hidden"])
    net.load_state_dict(ck["state"])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    xt, yt = torch.from_numpy((X - ck["mu"]) / ck["sd"]), torch.from_numpy(y)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(xt))
        for s in range(0, len(xt), batch):
            i = perm[s:s + batch]
            loss = torch.nn.functional.cross_entropy(net(xt[i]), yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.save({**ck, "state": net.state_dict()}, out)
    return load_mlp(out)


def apply(Z: np.ndarray, T: float, b: np.ndarray) -> np.ndarray:
    L = Z / T + b
    L -= L.max(1, keepdims=True)
    P = np.exp(L)
    return P / P.sum(1, keepdims=True)


def logp(P: np.ndarray) -> np.ndarray:
    return np.log(np.clip(P, 1e-12, None))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--model", default="range_mlp_p")
    a = ap.parse_args()
    models = a.src.parent / "models"
    sfx = a.model.split("_")[-1]  # range_mlp_p → p, range_mlp_ph → ph
    ex = ("p" in sfx and sfx != "mlp", "h" in sfx and sfx != "mlp")
    predict = load_mlp(models / f"{a.model}.pt")

    X, y, hid = calib_rows(a.src, ex)
    ev, Xe = eval_inputs(a.src, "pluribus_calib", ex)
    Z, Ze = logp(predict(X)), logp(predict(Xe))
    print(f"보정 줄 {len(y)}, 채점 줄 {len(Xe)} (쌍 {len(ev['prow'])})", flush=True)

    # 핸드 단위 5조각
    hands = np.unique(hid)
    fold_of = dict(zip(np.random.default_rng(2026).permutation(hands), np.arange(len(hands)) % 5))
    f_tr = np.array([fold_of[h] for h in hid])
    f_ev = np.array([fold_of[h] for h in ev["hand_id"]])
    assert set(ev["hand_id"]) <= set(hands), "채점 핸드가 보정 표에 없음"

    sds = showdown_seats(a.src)
    sd_row = np.array([(h, int(s)) in sds for h, s in zip(ev["hand_id"], ev["seat"])])
    sd_pair = sd_row[ev["prow"]]

    def report(P):
        sc = score(P, ev)
        return {"all": summarize(sc), "showdown": summarize(sc, sd_pair)["all"], "no_showdown": summarize(sc, ~sd_pair)["all"]}

    ft = json.load(open(models / "range_freq_table.json"))
    out = {"n_rows": len(y), "n_pairs": len(ev["prow"]), "showdown_pairs": int(sd_pair.sum()),
           "freq_detail": report(freq_predict(ev, np.array(ft["basic"]), np.array(ft["detail"]))["freq_detail"]),
           "none": report(np.exp(Ze))}
    variants = [("temp", 0.0, False)] + [(f"temp_bias_{lam:g}", lam, True) for lam in LAMS]
    for name, lam, bias in variants:
        P = np.empty_like(Ze)
        for k in range(5):
            T, b = fit_calib(Z[f_tr != k], y[f_tr != k], lam, bias)
            P[f_ev == k] = apply(Ze[f_ev == k], T, b)
        out[name] = report(P)
    tmp = models / f"{a.model}_ft_cv.pt"
    P = np.empty_like(Ze)
    for k in range(5):
        P[f_ev == k] = finetune(models / f"{a.model}.pt", X[f_tr != k], y[f_tr != k], tmp)(Xe[f_ev == k])
    tmp.unlink()
    out["finetune"] = report(P)
    for name in ["freq_detail", "none"] + [v[0] for v in variants] + ["finetune"]:
        r = out[name]
        print(name, {k: (round(r["all"][k]["rmse"], 4), round(r["all"][k]["logloss"], 3)) for k in r["all"]},
              "SD", round(r["showdown"]["rmse"], 4), "noSD", round(r["no_showdown"]["rmse"], 4), flush=True)

    # 최종: 교차 검증 MSE가 가장 낮은 방식을 range_calib 전체로 다시 맞춘다
    mse = lambda n: out[n]["all"]["all"]["mse"]
    best = min(variants, key=lambda v: mse(v[0]))
    T, b = fit_calib(Z, y, best[1], best[2])
    json.dump({"model": a.model, "T": T, "b": b.tolist(), "variant": best[0]}, open(models / f"{a.model}_calib.json", "w"))
    finetune(models / f"{a.model}.pt", X, y, models / f"{a.model}_ft.pt")
    out["chosen"] = "finetune" if mse("finetune") < mse(best[0]) else best[0]
    json.dump(out, open(models / f"{a.model}_calib_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("출력 고치기 최선", best[0], "T", round(T, 3), "| 선택", out["chosen"], flush=True)
