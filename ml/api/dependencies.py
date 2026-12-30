"""Authentication provider interface and fail-closed identity dependency (Issues 03 & 05).

Production deployments MUST inject a verified `AuthProvider` (e.g., JWT/session
validator from the main application gateway). The development header fallback
(`X-Authenticated-User-Id`) is strictly disabled when `HUMAN_EXE_ENV=production`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from fastapi import Header, HTTPException, Request

from src.observability import log_audit_event


class AuthProvider(ABC):
    """Integration interface for the main HUMAN.EXE authentication service."""

    @abstractmethod
    def authenticate(self, request: Request, header_user_id: str | None) -> str:
        """Return verified pseudonymous user ID or raise HTTPException(401)."""


class NullProductionAuthProvider(AuthProvider):
    """Fail-closed default when no external auth provider is configured in production."""

    def authenticate(self, request: Request, header_user_id: str | None) -> str:
        log_audit_event(
            "auth_denied",
            outcome="denied",
            component="auth",
            level="WARNING",
            reason="provider_unconfigured",
        )
        raise HTTPException(
            status_code=401,
            detail="Authentication provider is not configured for production mode.",
        )


def get_authenticated_user_id(
    request: Request,
    x_authenticated_user_id: str | None = Header(default=None),
) -> str:
    """Fail-closed injectable identity dependency compatible with FastAPI dependency_overrides."""
    state = getattr(request.app.state, "ml_state", {})
    provider: AuthProvider | None = state.get("auth_provider")
    if provider is not None:
        return provider.authenticate(request, x_authenticated_user_id)

    sec_cfg = state.get("security_config")
    allow_dev_header = (
        bool(sec_cfg.allow_dev_auth_header) if sec_cfg is not None else False
    )
    is_prod = bool(sec_cfg.is_production) if sec_cfg is not None else False

    if is_prod or not allow_dev_header:
        log_audit_event(
            "auth_denied",
            outcome="denied",
            component="auth",
            level="WARNING",
            reason="prod_auth_required",
        )
        raise HTTPException(
            status_code=401,
            detail="Authentication required (production auth provider not configured).",
        )

    if not x_authenticated_user_id or not x_authenticated_user_id.strip():
        log_audit_event(
            "auth_denied",
            outcome="denied",
            component="auth",
            level="WARNING",
            reason="missing_identity",
        )
        raise HTTPException(status_code=401, detail="Authentication required.")

    uid = x_authenticated_user_id.strip()
    if len(uid) > 128:
        log_audit_event(
            "auth_denied",
            outcome="denied",
            component="auth",
            level="WARNING",
            reason="invalid_identity",
        )
        raise HTTPException(
            status_code=400, detail="Invalid authenticated user identifier."
        )
    return uid
