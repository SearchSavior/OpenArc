"""The System One API for Liquid AI's d1 decision models.

- `POST /v1/systemone`: named questions over one state, as the Liquid API's `/decisions/v1/systemone` and the
  llama.cpp server's `/v1/systemone` take them; returns `{"model", "answers", "usage"}`.
- `POST /v1/systemone/batch`: many requests in one call, read in shared passes; returns `{"model", "responses"}`.

Call options (`score_readout`, `abstain_below`, `set_size`) layer over the model's config.yaml `system_one_config`.
"""

from __future__ import annotations

import logging
from typing import List

from fastapi import APIRouter, Depends, HTTPException

from src.server.deps import _registry, _workers, verify_api_key
from src.server.schemas.modeling.contract_d1 import (
    OV_SystemOneConfig,
    SystemOneBatchRequest,
    SystemOneBatchResponse,
    SystemOneInput,
    SystemOneRequest,
    SystemOneResponse,
)
from src.server.schemas.registration import ModelType
from src.server.utils.merge import build_config, defaults_for_record

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["System One"])

OPTIONS = set(OV_SystemOneConfig.model_fields)


def _d1_record(model: str):
    record = next((r for r in list(_registry._models.values()) if r.model_name == model), None)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Model '{model}' is not loaded")
    if ModelType(record.model_type) != ModelType.D1:
        raise HTTPException(status_code=400, detail=f"Model '{model}' is not a d1 decision model")
    return record


async def _answer(model: str, requests: List[SystemOneInput], options: OV_SystemOneConfig) -> dict:
    """The call's options over the model's defaults, answered by its worker; a bad request is a 400."""
    record = _d1_record(model)
    merged = build_config(OV_SystemOneConfig, request=options.model_dump(include=OPTIONS, exclude_unset=True),
                          defaults=defaults_for_record(record))
    call = SystemOneBatchRequest(model=model, requests=requests, **merged.model_dump())
    try:
        result = await _workers.system_one(model, call)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    logger.info(f"[systemone] model={model} metrics={result['metrics']}")
    return result


@router.post("/systemone", dependencies=[Depends(verify_api_key)], response_model=SystemOneResponse,
             response_model_exclude_unset=True)
async def systemone(request: SystemOneRequest):
    """Named questions over one state (and its media), answered in one pass."""
    result = await _answer(request.model, [request], request)
    return {"model": request.model, **result["responses"][0]}


@router.post("/systemone/batch", dependencies=[Depends(verify_api_key)], response_model=SystemOneBatchResponse,
             response_model_exclude_unset=True)
async def systemone_batch(request: SystemOneBatchRequest):
    """Many requests in one call; each gets its own answers and usage, in order."""
    result = await _answer(request.model, request.requests, request)
    return {"model": request.model, "responses": result["responses"]}
