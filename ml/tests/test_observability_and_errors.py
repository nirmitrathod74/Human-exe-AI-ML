"""Failure-injection, privacy canary, structured logging & error-handling tests (Issue 05).

Covers all 28 required scenarios using unique synthetic secret canaries,
isolated temp SQLite DBs, and hard-blocked fitting/optimization calls.
Never touches real artifacts, developer databases, or sealed test labels.
"""

from __future__ import annotations

import io
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import optuna
import pytest
import scipy.optimize
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from api.config import APISecurityConfig
from api.main import create_app
from api.middleware import InMemorySlidingWindowLimiter
from src.db.repository import ConcurrencyConflictError
from src.db.session import DatabaseUnavailableError, init_schema
from src.models.registry import ArtifactIntegrityError, SchemaCompatibilityError
from src.observability import (
    METRICS,
    ObservabilityConfig,
    OperationalMetrics,
    configure_logging,
    get_current_request_id,
    load_observability_config_from_env,
    log_event,
    redact_text,
    redact_value,
    reset_request_id,
    set_request_id,
    validate_or_generate_request_id,
)

# Unique synthetic secret canaries (never real secrets)
CANARY_DB_URL = (
    "postgresql+psycopg://canary_user:CANARY_DB_PASS_9911@localhost:5432/canary_db"
)
CANARY_AUTH = "Bearer CANARY_JWT_TOKEN_8822.payload.sig"
CANARY_EMAIL = "canary_person_7733@example.org"
CANARY_PHONE = "+1-555-867-5309"
CANARY_ANSWER = "CANARY_SECRET_ANSWER_6644"
CANARY_DECISION = "CANARY_DECISION_NOTE_5555"
CANARY_PATH = r"C:\Users\CanaryDev\secret_folder\model.bin"


@pytest.fixture(autouse=True)
def forbid_training(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(
            "Training/optimization is strictly forbidden in Issue 05 tests"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked)
    monkeypatch.setattr(optuna.Study, "optimize", _blocked)


def _capture_json_logs(level: str = "DEBUG"):
    buf = io.StringIO()
    metrics = OperationalMetrics()
    cfg = ObservabilityConfig(
        log_level=level, log_format="json", environment="production"
    )
    configure_logging(cfg, stream=buf, metrics=metrics)
    return buf, metrics


def _parse_json_lines(buf: io.StringIO) -> list[dict]:
    lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines]


def _make_app(tmp_path: Path, **sec_kwargs) -> FastAPI:
    db_url = f"sqlite:///{(tmp_path / 'obs_test.db').as_posix()}"
    sec = (
        APISecurityConfig(**sec_kwargs)
        if sec_kwargs
        else APISecurityConfig(rate_limit_enabled=False)
    )
    app = create_app(database_url=db_url, security_config=sec)
    init_schema(app.state.ml_state["db_manager"].engine)
    return app


def test_1_2_20_21_json_format_utc_and_idempotent_init() -> None:
    buf, metrics = _capture_json_logs("INFO")
    # Calling configure_logging twice MUST NOT duplicate handlers
    logger1 = configure_logging(
        ObservabilityConfig(log_level="INFO", log_format="json"),
        stream=buf,
        metrics=metrics,
    )
    logger2 = configure_logging(
        ObservabilityConfig(log_level="INFO", log_format="json"),
        stream=buf,
        metrics=metrics,
    )
    assert logger1 is logger2
    assert len(logger1.handlers) == 1

    # Unrelated library logger untouched
    assert logging.getLogger("httpx").handlers != logger1.handlers

    log_event(
        "unit_check",
        component="test",
        status_code=200,
        duration_ms=12.5,
        secret_field=CANARY_ANSWER,
    )
    events = _parse_json_lines(buf)
    assert len(events) == 1
    ev = events[0]
    assert ev["timestamp"].endswith("Z") and "T" in ev["timestamp"]
    assert ev["level"] == "INFO"
    assert ev["event_name"] == "unit_check"
    assert ev["status_code"] == 200
    assert "secret_field" not in ev
    assert CANARY_ANSWER not in buf.getvalue()
    assert metrics.log_events_emitted == 1


def test_3_4_5_6_request_id_validation_and_context_isolation() -> None:
    # Valid ID preserved
    assert validate_or_generate_request_id("req-valid-123456") == "req-valid-123456"
    # Newlines, control chars, short, overly long -> replaced safely
    for bad in (
        "bad\ninjected",
        "bad\r\nid",
        "short",
        "x" * 128,
        "has spaces!!",
        "",
        None,
    ):
        generated = validate_or_generate_request_id(bad)
        assert "\n" not in generated and "\r" not in generated
        assert 8 <= len(generated) <= 64

    # Concurrent threads have isolated contextvars + cleanup
    def _task(idx: int) -> tuple[str | None, str | None]:
        rid = f"thread-rid-{idx:04d}"
        tok = set_request_id(rid)
        try:
            seen = get_current_request_id()
            assert seen == rid
        finally:
            reset_request_id(tok)
        return seen, get_current_request_id()

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(_task, range(64)))
    for i, (seen, after) in enumerate(results):
        assert seen == f"thread-rid-{i:04d}"
        assert after is None


def test_7_8_9_nested_secret_db_url_and_auth_redaction() -> None:
    raw = f"err db={CANARY_DB_URL} auth={CANARY_AUTH} mail={CANARY_EMAIL} phone={CANARY_PHONE} path={CANARY_PATH}"
    cleaned = redact_text(raw)
    for canary in (
        CANARY_DB_URL,
        "CANARY_DB_PASS_9911",
        "CANARY_JWT_TOKEN_8822",
        CANARY_EMAIL,
        CANARY_PHONE,
        CANARY_PATH,
    ):
        assert canary not in cleaned

    nested = {
        "safe_key": "ok",
        "password": CANARY_ANSWER,
        "nested": {
            "authorization": CANARY_AUTH,
            "questionnaire_response": CANARY_ANSWER,
            "decision_text": CANARY_DECISION,
            "user_id": "raw-uid-123",
            "database_url": CANARY_DB_URL,
            "msg": f"contact {CANARY_EMAIL}",
        },
    }
    red = redact_value(nested)
    serialized = json.dumps(red)
    for canary in (
        CANARY_ANSWER,
        CANARY_AUTH,
        CANARY_DECISION,
        CANARY_DB_URL,
        CANARY_EMAIL,
        "raw-uid-123",
    ):
        assert canary not in serialized
    assert red["safe_key"] == "ok"


def test_10_11_12_13_14_15_16_17_18_19_25_http_error_mapping_and_canaries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    app = _make_app(tmp_path, rate_limit_enabled=False, trust_request_id_header=True)
    buf, _ = _capture_json_logs("DEBUG")

    # Add synthetic failure routes strictly on isolated test app
    @app.get("/_test/unhandled")
    def _boom():
        raise RuntimeError(
            f"boom {CANARY_DB_URL} {CANARY_AUTH} {CANARY_ANSWER} {CANARY_PATH}"
        )

    @app.get("/_test/sql_err")
    def _sql_boom():
        raise OperationalError(
            f"SELECT '{CANARY_DECISION}'",
            {"p": CANARY_ANSWER},
            Exception(CANARY_DB_URL),
        )

    @app.get("/_test/db_unavail")
    def _db_unavail():
        raise DatabaseUnavailableError(CANARY_DB_URL)

    @app.get("/_test/integrity_err")
    def _integrity():
        raise ArtifactIntegrityError(CANARY_PATH)

    @app.get("/_test/schema_err")
    def _schema():
        raise SchemaCompatibilityError("bad_schema_" + CANARY_PATH)

    @app.get("/_test/conflict")
    def _conflict():
        raise ConcurrencyConflictError("conflict_" + CANARY_DECISION)

    @app.get("/_test/forbidden")
    def _forbidden():
        raise HTTPException(status_code=403, detail="Forbidden resource.")

    with TestClient(app, raise_server_exceptions=False) as client:
        cases = [
            ("/_test/unhandled", 500, "INTERNAL_ERROR"),
            ("/_test/sql_err", 503, "DATABASE_UNAVAILABLE"),
            ("/_test/db_unavail", 503, "DATABASE_UNAVAILABLE"),
            ("/_test/integrity_err", 503, "MODEL_INTEGRITY_ERROR"),
            ("/_test/schema_err", 503, "SCHEMA_MISMATCH"),
            ("/_test/conflict", 409, "CONFLICT"),
            ("/_test/forbidden", 403, "PERMISSION_DENIED"),
        ]
        for path, exp_status, exp_code in cases:
            r = client.get(
                path,
                headers={
                    "X-Request-ID": "valid-req-id-001",
                    "Authorization": CANARY_AUTH,
                },
            )
            assert r.status_code == exp_status
            body = r.json()
            assert body["error"]["code"] == exp_code
            assert body["error"]["request_id"] == "valid-req-id-001"
            assert r.headers.get("x-request-id") == "valid-req-id-001"
            assert r.headers.get("x-content-type-options") == "nosniff"
            assert r.headers.get("x-frame-options") == "DENY"
            assert r.headers.get("referrer-policy") == "no-referrer"

        # Validation error must not echo raw questionnaire answer canary
        r_val = client.post(
            "/v1/profile/personality", json={"responses": {"E1": CANARY_ANSWER}}
        )
        assert r_val.status_code == 422
        assert r_val.json()["error"]["code"] == "VALIDATION_ERROR"
        assert CANARY_ANSWER not in r_val.text
        assert r_val.headers.get("cache-control") == "no-store, private"

        # Malformed X-Request-ID with newline replaced safely
        r_bad_rid = client.get("/live", headers={"X-Request-ID": "bad\nid"})
        assert r_bad_rid.status_code == 200
        assert "\n" not in r_bad_rid.headers["x-request-id"]

    # Check stdout/stderr/structured JSON logs contain ZERO synthetic canaries!
    captured = capsys.readouterr()
    all_output = captured.out + captured.err + buf.getvalue()
    for canary in (
        CANARY_DB_URL,
        "CANARY_DB_PASS_9911",
        CANARY_AUTH,
        CANARY_EMAIL,
        CANARY_PHONE,
        CANARY_ANSWER,
        CANARY_DECISION,
        CANARY_PATH,
    ):
        assert canary not in all_output, f"Canary leaked into output: {canary}"


def test_18_25_rate_limit_headers_and_sensitive_no_store(tmp_path: Path) -> None:
    limiter = InMemorySlidingWindowLimiter()
    app = create_app(
        database_url=f"sqlite:///{(tmp_path / 'rl_obs.db').as_posix()}",
        security_config=APISecurityConfig(
            rate_limit_enabled=True,
            rate_limit_user_per_min=1,
            rate_limit_public_per_min=1,
            trust_request_id_header=True,
        ),
        rate_limiter=limiter,
    )
    init_schema(app.state.ml_state["db_manager"].engine)
    with TestClient(app) as client:
        hdr = {"X-Authenticated-User-Id": "obs_user", "X-Request-ID": "rl-req-123456"}
        assert client.get("/v1/consent", headers=hdr).status_code == 200
        r2 = client.get("/v1/consent", headers=hdr)
        assert r2.status_code == 429
        assert r2.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
        assert "retry-after" in {k.lower() for k in r2.headers}
        assert r2.headers.get("x-request-id") == "rl-req-123456"
        assert r2.headers.get("cache-control") == "no-store, private"
        assert r2.headers.get("x-content-type-options") == "nosniff"


def test_22_23_24_logging_destination_failure_bounded_metrics_and_shutdown(
    tmp_path: Path,
) -> None:
    class _BrokenStream:
        closed = False

        def write(self, s: str) -> int:
            raise BrokenPipeError("Simulated broken log destination")

        def flush(self) -> None:
            pass

    local_metrics = OperationalMetrics(max_status_keys=4)
    configure_logging(
        ObservabilityConfig(log_level="INFO", log_format="json"),
        stream=_BrokenStream(),
        metrics=local_metrics,
    )  # type: ignore[arg-type]
    # Logging failure MUST NOT raise
    log_event("should_not_crash", component="test")
    assert local_metrics.log_events_dropped == 1

    # Bounded metric storage: never stores raw duration list & caps status keys
    for i in range(500):
        local_metrics.record_http_request(200 + (i % 20), float(i))
    snap = local_metrics.snapshot()
    assert snap["scope"] == "process_local"
    assert snap["http"]["requests_total"] == 500
    assert len(snap["http"]["status_counts"]) <= 5  # 4 keys + 'other'
    assert snap["http"]["duration_ms"]["count"] == 500
    assert len(snap["http"]["duration_ms"]["buckets"]) == 11

    # Shutdown cleanup + /live and /ready behavior
    _buf, _ = _capture_json_logs("INFO")
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        assert client.get("/live").status_code == 200
        ready = client.get("/ready")
        assert ready.status_code in (200, 503)
        assert "required" in ready.json() and "optional" in ready.json()
    # App disposed cleanly, no leaked request context
    assert get_current_request_id() is None


def test_26_uvicorn_access_filter_strips_ip_and_query_string() -> None:
    from src.observability import _UvicornAccessPrivacyFilter

    flt = _UvicornAccessPrivacyFilter()
    rec = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg='%s - "%s %s HTTP/%s" %d',
        args=(
            "192.168.1.99:54321",
            "GET",
            f"/v1/decisions/history?token={CANARY_AUTH}&email={CANARY_EMAIL}",
            "1.1",
            200,
        ),
        exc_info=None,
    )
    assert flt.filter(rec) is True
    rendered = rec.getMessage()
    assert "192.168.1.99" not in rendered
    assert CANARY_AUTH not in rendered
    assert CANARY_EMAIL not in rendered
    assert "?" not in rendered


def test_27_28_concurrent_request_ids_and_dependency_recovery(tmp_path: Path) -> None:
    app = _make_app(tmp_path, rate_limit_enabled=False, trust_request_id_header=True)
    dbm = app.state.ml_state["db_manager"]

    # Concurrent requests never mix request IDs
    with TestClient(app) as client:

        def _hit(i: int) -> bool:
            rid = f"conc-req-{i:06d}"
            r = client.get("/live", headers={"X-Request-ID": rid})
            return r.status_code == 200 and r.headers.get("x-request-id") == rid

        with ThreadPoolExecutor(max_workers=16) as pool:
            assert all(pool.map(_hit, range(64)))

        # Temporary dependency failure -> recovers cleanly on next call
        orig_scope = dbm.session_scope

        def _fail_once():
            raise DatabaseUnavailableError("temp_outage")

        dbm.session_scope = _fail_once
        r_down = client.get("/v1/consent", headers={"X-Authenticated-User-Id": "rec_u"})
        assert r_down.status_code == 503
        dbm.session_scope = orig_scope
        r_up = client.get("/v1/consent", headers={"X-Authenticated-User-Id": "rec_u"})
        assert r_up.status_code == 200


def test_env_config_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HUMAN_EXE_LOG_LEVEL", "INVALID_LVL")
    with pytest.raises(ValueError, match="HUMAN_EXE_LOG_LEVEL"):
        load_observability_config_from_env()
    monkeypatch.setenv("HUMAN_EXE_LOG_LEVEL", "INFO")
    monkeypatch.setenv("HUMAN_EXE_LOG_FORMAT", "xml")
    with pytest.raises(ValueError, match="HUMAN_EXE_LOG_FORMAT"):
        load_observability_config_from_env()
    monkeypatch.setenv("HUMAN_EXE_LOG_FORMAT", "json")
    monkeypatch.setenv("HUMAN_EXE_SLOW_REQUEST_MS", "-5")
    with pytest.raises(ValueError, match="HUMAN_EXE_SLOW_REQUEST_MS"):
        load_observability_config_from_env()
    assert METRICS.snapshot()["scope"] == "process_local"
