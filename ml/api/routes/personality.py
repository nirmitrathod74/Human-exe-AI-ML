"""Deterministic IPIP-50 personality scoring route (never exposes scoring keys or answers)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from api.schemas import PersonalityProfileRequest
from src.observability import log_event, redact_text
from src.profiling.personality_scoring_v2 import score_questionnaire_v2


def build_personality_router(state: dict[str, Any]) -> APIRouter:
    router = APIRouter(tags=["personality"])

    @router.post("/v1/profile/personality")
    def profile_personality(req: PersonalityProfileRequest) -> dict[str, Any]:
        spec = state["ipip_spec"]
        if spec is None:
            log_event(
                "capability_unavailable",
                level="WARNING",
                component="personality",
                error_code="SERVICE_UNAVAILABLE",
                reason="invalid_ipip_config",
            )
            raise HTTPException(
                status_code=503,
                detail="Personality scoring is unavailable due to invalid configuration.",
            )
        try:
            return score_questionnaire_v2(
                responses=req.responses,
                spec=spec,
                corrections=req.corrections,
                strict_item_ids=True,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail=redact_text(str(exc), max_len=160)
            ) from exc

    return router
