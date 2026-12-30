"""Authenticated, user-isolated, DB-backed personalization, consent, and decision routes."""

from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.exc import (
    DisconnectionError,
    InterfaceError,
    OperationalError,
)
from sqlalchemy.exc import TimeoutError as SATimeoutError

from api.dependencies import get_authenticated_user_id
from api.schemas import (
    ConsentUpdateRequest,
    DecisionCorrectRequest,
    DecisionSubmitRequest,
    PersonalizedChoiceRequest,
    PersonalizedChoiceResponse,
    PreferencesUpdateRequest,
    RollbackRequest,
)
from src.db.persistent_engine import PersistentPersonalizationService
from src.db.repository import ConcurrencyConflictError
from src.models.personalized_choice import MODEL_STATUS_NO_DATA
from src.observability import METRICS, log_audit_event, redact_text


def _db_unavailable(
    detail: str = "Persistent database is unavailable.",
) -> HTTPException:
    return HTTPException(status_code=503, detail=detail)


def build_personal_router(
    get_personalization_service: Callable[..., PersistentPersonalizationService],
) -> APIRouter:
    router = APIRouter(tags=["personalization"])
    AuthUserId = Annotated[str, Depends(get_authenticated_user_id)]
    PersonalSvc = Annotated[
        PersistentPersonalizationService, Depends(get_personalization_service)
    ]

    @router.post(
        "/v1/predict/personalized-choice", response_model=PersonalizedChoiceResponse
    )
    def predict_personalized_choice(
        req: PersonalizedChoiceRequest,
        uid: AuthUserId,
        service: PersonalSvc,
    ) -> PersonalizedChoiceResponse:
        if req.pseudonymous_user_id != uid:
            log_audit_event(
                "authorization_denied",
                outcome="denied",
                component="personalization",
                level="WARNING",
                reason="cross_user_prediction_blocked",
            )
            raise HTTPException(
                status_code=403, detail="Forbidden: cannot predict for another user."
            )
        try:
            result = service.predict(
                uid=uid,
                option_a_features=req.option_a_features,
                option_b_features=req.option_b_features,
                log_prediction_event=False,
            )
            return PersonalizedChoiceResponse(
                pseudonymous_user_id=result["pseudonymous_user_id"],
                score_choose_b=result["score_choose_b"],
                score_choose_a=result["score_choose_a"],
                output_type=result["output_type"],
                status=MODEL_STATUS_NO_DATA
                if result["evidence_count"] == 0
                else result["cold_start_state"],
                evidence_count=result["evidence_count"],
                model_version=result["active_version"],
                missing_dimensions=result["missing_dimensions"],
                disclaimer=(
                    "Individual personalized model is AWAITING_CONSENTED_USER_DATA. "
                    "Cold-start outputs are heuristic preference scores, not calibrated probabilities."
                ),
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail=redact_text(str(exc), max_len=160)
            ) from exc
        except (
            OperationalError,
            InterfaceError,
            SATimeoutError,
            DisconnectionError,
        ) as exc:
            METRICS.record_db_event("connectivity_failure")
            raise _db_unavailable() from exc

    @router.put("/v1/profile/preferences")
    def update_preferences(
        req: PreferencesUpdateRequest,
        uid: AuthUserId,
        service: PersonalSvc,
    ) -> dict[str, Any]:
        try:
            return service.update_preferences(uid, req.stated_weights)
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail=redact_text(str(exc), max_len=160)
            ) from exc
        except (
            OperationalError,
            InterfaceError,
            SATimeoutError,
            DisconnectionError,
        ) as exc:
            METRICS.record_db_event("connectivity_failure")
            raise _db_unavailable() from exc

    @router.get("/v1/consent")
    def get_consent(
        uid: AuthUserId,
        service: PersonalSvc,
    ) -> dict[str, Any]:
        try:
            return service.get_consent(uid)
        except (
            OperationalError,
            InterfaceError,
            SATimeoutError,
            DisconnectionError,
        ) as exc:
            METRICS.record_db_event("connectivity_failure")
            raise _db_unavailable() from exc

    @router.put("/v1/consent")
    def put_consent(
        req: ConsentUpdateRequest,
        uid: AuthUserId,
        service: PersonalSvc,
    ) -> dict[str, Any]:
        try:
            res = service.set_consent(
                uid=uid,
                profile_storage=req.profile_storage,
                personal_training=req.personal_training,
                shared_training=req.shared_training,
                behavioural_analysis=req.behavioural_analysis,
                consent_version=req.consent_version,
            )
            any_granted = any(
                (
                    req.profile_storage,
                    req.personal_training,
                    req.shared_training,
                    req.behavioural_analysis,
                )
            )
            log_audit_event(
                "consent_granted" if any_granted else "consent_withdrawn",
                outcome="success",
                component="consent",
            )
            return res
        except (
            OperationalError,
            InterfaceError,
            SATimeoutError,
            DisconnectionError,
        ) as exc:
            METRICS.record_db_event("connectivity_failure")
            raise _db_unavailable() from exc

    @router.post("/v1/decisions")
    def submit_decision(
        req: DecisionSubmitRequest,
        uid: AuthUserId,
        service: PersonalSvc,
    ) -> dict[str, Any]:
        try:
            res = service.submit_decision(
                uid=uid,
                decision_id=req.decision_id,
                scenario_id=req.scenario_id,
                option_a_features=req.option_a_features,
                option_b_features=req.option_b_features,
                actual_choice=req.actual_choice,
                personal_training_consent=req.personal_training_consent,
                shared_training_consent=req.shared_training_consent,
                assistance_shown=req.assistance_shown,
            )
            if res.get("duplicate"):
                METRICS.record_db_event("concurrency_conflict")
                raise HTTPException(
                    status_code=409, detail="Duplicate decision_id ignored."
                )
            return res
        except ConcurrencyConflictError as exc:
            METRICS.record_db_event("concurrency_conflict")
            raise HTTPException(
                status_code=409, detail="Concurrent update conflict; please retry."
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail=redact_text(str(exc), max_len=160)
            ) from exc
        except (
            OperationalError,
            InterfaceError,
            SATimeoutError,
            DisconnectionError,
        ) as exc:
            METRICS.record_db_event("connectivity_failure")
            raise _db_unavailable() from exc

    @router.patch("/v1/decisions/{decision_id}")
    def correct_decision(
        decision_id: str,
        req: DecisionCorrectRequest,
        uid: AuthUserId,
        service: PersonalSvc,
    ) -> dict[str, Any]:
        try:
            res = service.correct_decision(
                uid=uid,
                decision_id=decision_id,
                new_choice=req.actual_choice,
                personal_training_consent=req.personal_training_consent,
            )
            if res.get("reason") == "decision_not_found":
                raise HTTPException(status_code=404, detail="Decision not found.")
            return res
        except ConcurrencyConflictError as exc:
            METRICS.record_db_event("concurrency_conflict")
            raise HTTPException(
                status_code=409, detail="Concurrent update conflict; please retry."
            ) from exc
        except (
            OperationalError,
            InterfaceError,
            SATimeoutError,
            DisconnectionError,
        ) as exc:
            METRICS.record_db_event("connectivity_failure")
            raise _db_unavailable() from exc

    @router.get("/v1/decisions/history")
    def decisions_history(
        uid: AuthUserId,
        service: PersonalSvc,
        limit: int = Query(default=50, ge=1, le=100),
        offset: int = Query(default=0, ge=0, le=100_000),
    ) -> dict[str, Any]:
        try:
            active = service.get_active_decisions(uid)
            page = active[offset : offset + limit]
            return {
                "pseudonymous_user_id": uid,
                "count": len(page),
                "total": len(active),
                "limit": limit,
                "offset": offset,
                "decisions": [
                    {
                        "decision_id": d.decision_id,
                        "scenario_id": d.scenario_id,
                        "actual_choice": d.actual_choice,
                        "revision_number": d.revision_number,
                        "assistance_shown": d.assistance_shown,
                    }
                    for d in page
                ],
            }
        except (
            OperationalError,
            InterfaceError,
            SATimeoutError,
            DisconnectionError,
        ) as exc:
            METRICS.record_db_event("connectivity_failure")
            raise _db_unavailable() from exc

    @router.get("/v1/models/personal/status")
    def personal_model_status(
        uid: AuthUserId,
        service: PersonalSvc,
    ) -> dict[str, Any]:
        try:
            return service.get_status(uid)
        except (
            OperationalError,
            InterfaceError,
            SATimeoutError,
            DisconnectionError,
        ) as exc:
            METRICS.record_db_event("connectivity_failure")
            raise _db_unavailable() from exc

    @router.get("/v1/models/personal/versions")
    def personal_model_versions(
        uid: AuthUserId,
        service: PersonalSvc,
    ) -> dict[str, Any]:
        try:
            return {"pseudonymous_user_id": uid, "versions": service.get_versions(uid)}
        except (
            OperationalError,
            InterfaceError,
            SATimeoutError,
            DisconnectionError,
        ) as exc:
            METRICS.record_db_event("connectivity_failure")
            raise _db_unavailable() from exc

    @router.post("/v1/models/personal/rollback")
    def personal_model_rollback(
        req: RollbackRequest,
        uid: AuthUserId,
        service: PersonalSvc,
    ) -> dict[str, Any]:
        try:
            ok = service.rollback_user(uid, req.target_version)
            if not ok:
                raise HTTPException(
                    status_code=404, detail="Target model version not found."
                )
            return {
                "rolled_back": True,
                "active_version": service.get_status(uid)["active_version"],
            }
        except (
            OperationalError,
            InterfaceError,
            SATimeoutError,
            DisconnectionError,
        ) as exc:
            METRICS.record_db_event("connectivity_failure")
            raise _db_unavailable() from exc

    @router.delete("/v1/models/personal/data")
    def delete_personal_data(
        uid: AuthUserId,
        service: PersonalSvc,
    ) -> dict[str, Any]:
        try:
            res = service.delete_user_data(uid)
            log_audit_event(
                "user_data_deleted", outcome="success", component="personalization"
            )
            return res
        except (
            OperationalError,
            InterfaceError,
            SATimeoutError,
            DisconnectionError,
        ) as exc:
            METRICS.record_db_event("connectivity_failure")
            raise _db_unavailable() from exc

    return router
