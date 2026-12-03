"""시연 서비스 REST API (FastAPI).

실행: uvicorn app.main:app --reload  → http://localhost:8000
단일 사용자 데모이므로 세션은 메모리에 하나만 둔다.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from engine.config import ROOT, ExperimentConfig, load_config
from engine.learned_models import make_bots, make_range_model
from engine.range_model import grid_labels
from engine.session import Session

app = FastAPI(title="Poker XAI Lab", version="0.1.0")

try:
    from app.db import init_db
    init_db()
except ImportError:
    pass

try:
    from prometheus_fastapi_instrumentator import Instrumentator
    Instrumentator().instrument(app).expose(app)
except ImportError:
    pass

STATIC = Path(__file__).parent / "static"

STATE: dict = {"cfg": load_config(), "session": None}


def sess() -> Session:
    if STATE["session"] is None:
        STATE["session"] = Session(STATE["cfg"])
    return STATE["session"]


def payload(events=None):
    s = sess()
    return {
        "events": events or [],
        "state": s.public_state(reveal=bool(s.hand and s.hand.finished)) if s.hand else None,
        "decision": s.decision_view(),
        "ledger": s.ledger_view(),
    }


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/api/meta")
def meta():
    return {"grid_labels": grid_labels()}


@app.get("/api/config")
def get_config():
    return STATE["cfg"].model_dump()


@app.put("/api/config")
def put_config(cfg: ExperimentConfig, restart: bool = True):
    """설정 변경. restart=true면 새 세션(스택·기록 초기화), false면 다음 결정부터 반영."""
    # 보안: 외부 API 요청으로 모델 로딩 디렉터리(torch.load 경로)를 바꿀 수 없게 고정한다.
    cfg.analysis.model_dir = STATE["cfg"].analysis.model_dir
    STATE["cfg"] = cfg
    if restart or STATE["session"] is None:
        STATE["session"] = Session(cfg)
    else:
        s = STATE["session"]
        same_bots = s.cfg.bots == cfg.bots
        s.cfg = cfg
        stats, s.model = s.model.stats, make_range_model(cfg.analysis)  # 범위 모델 종류·T 변경 반영 (모델 파일은 캐시됨)
        if not same_bots:  # 봇이 바뀌면 다음 핸드부터 새 봇, 센 성향도 처음부터
            s.bots = make_bots(cfg, s.model.stats)
        else:
            s.model.stats = stats  # 지금까지 센 성향은 유지
    return {"ok": True, "restarted": restart, **payload()}


@app.post("/api/config/reset")
def reset_config():
    STATE["cfg"] = load_config()
    STATE["session"] = Session(STATE["cfg"])
    return {"config": STATE["cfg"].model_dump(), **payload()}


@app.get("/api/state")
def state():
    return payload()


@app.post("/api/hand/start")
def start_hand():
    s = sess()
    if s.hand and not s.hand.finished:
        raise HTTPException(400, "진행 중인 핸드가 있습니다")
    return payload(s.start_hand())


class ActionIn(BaseModel):
    kind: str                       # fold | check | call | allin | key:<action key> | custom
    amount_bb: Optional[float] = None


@app.post("/api/action")
def action(a: ActionIn):
    try:
        return payload(sess().hero_action(a.kind, a.amount_bb))
    except ValueError as e:
        raise HTTPException(400, str(e))


class ReexplainIn(BaseModel):
    prompt_style: Optional[str] = None
    info_level: Optional[int] = None
    separate_opinion: Optional[bool] = None
    opinion_source: Optional[str] = None
    generator: Optional[str] = None


@app.post("/api/explain/regenerate")
def regenerate(r: ReexplainIn):
    try:
        exp = sess().reexplain({k: v for k, v in r.model_dump().items() if v is not None})
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {k: exp[k] for k in ("source", "text", "sections", "verify", "prompt", "opinion", "settings", "log")}


class CounterIn(BaseModel):
    d_equity: float = 0.0
    fold_scale: float = 1.0


@app.post("/api/explain/counterfactual")
def counterfactual(c: CounterIn):
    try:
        return sess().counterfactual(c.d_equity, c.fold_scale)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/review/last")
def review_last():
    return {"decisions": sess().last_review}


@app.get("/api/log/export", response_class=PlainTextResponse)
def export_log():
    s = sess()
    if not s.log_path or not s.log_path.exists():
        return PlainTextResponse("", media_type="application/x-ndjson")
    return PlainTextResponse(s.log_path.read_text(encoding="utf-8"), media_type="application/x-ndjson",
                             headers={"Content-Disposition": f'attachment; filename="{s.log_path.name}"'})
