"""판정 서빙 API (DESIGN, 선택 의존성 `pip install -e ".[api]"`).

얇은 HTTP 경계다. 검증·판정·멱등성은 모두 `ops.adapter.Adapter`가 한다.
SKALA 상용 아키텍처의 "업무 기능은 백엔드, 모델 추론 서빙만 FastAPI"에 맞춘 추론 서빙 계층이다.

- POST /v1/lots/{lot_id}/disposition  — 계약 0002의 요청 → 응답 (형식 오류는 422, 본문에 필드별 오류)
- GET  /health/live                    — 프로세스가 살아 있나
- GET  /health/ready                   — 챔피언 모델을 불러와 판정할 수 있나 (아니면 503)

실행: STACKLENS_REGISTRY=artifacts/ops/registry.json uvicorn --factory stacklens.ops.api:create_app
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import lightgbm as lgb
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from stacklens import paths
from stacklens.ops.adapter import Adapter
from stacklens.ops.registry import Registry
from stacklens.ops.score import ModelBundle


def load_champion(registry_path: Path, model_dir: Path) -> ModelBundle:
    reg = Registry(registry_path)
    v = reg.champion
    if v is None:
        raise RuntimeError("레지스트리에 champion이 없다")
    meta = json.loads((model_dir / f"{v}.json").read_text())
    booster = lgb.Booster(model_file=str(model_dir / f"{v}.txt"))
    return ModelBundle(v, booster.predict, float(meta["risk_threshold"]), meta["feature_version"])


def create_app(bundle: ModelBundle | None = None) -> FastAPI:
    app = FastAPI(title="StackLens disposition (DESIGN)", version="0.1")
    state: dict = {"adapter": Adapter(bundle) if bundle else None, "error": None}

    if bundle is None:
        try:
            reg = Path(os.environ.get("STACKLENS_REGISTRY", paths.ARTIFACTS / "ops" / "registry.json"))
            state["adapter"] = Adapter(load_champion(reg, paths.ARTIFACTS / "ops" / "models"))
        except Exception as e:  # 준비 실패는 ready 엔드포인트가 알린다 — 프로세스는 살아 있다
            state["error"] = f"{type(e).__name__}: {e}"

    @app.get("/health/live")
    def live():
        return {"status": "live"}

    @app.get("/health/ready")
    def ready():
        a = state["adapter"]
        if a is None:
            return JSONResponse({"status": "not_ready", "error": state["error"]}, status_code=503)
        return {"status": "ready", "model_version": a.bundle.version}

    @app.post("/v1/lots/{lot_id}/disposition")
    def disposition(lot_id: str, body: dict):
        a = state["adapter"]
        if a is None:
            raise HTTPException(503, detail=state["error"])
        if body.get("lot_id", lot_id) != lot_id:
            raise HTTPException(
                422, detail=[{"code": "LOT_ID_MISMATCH", "field": "lot_id", "message": "경로와 본문 불일치"}]
            )
        resp = a.handle({**body, "lot_id": lot_id})
        return JSONResponse(resp, status_code=422 if resp["status"] == "REJECTED" else 200)

    return app
