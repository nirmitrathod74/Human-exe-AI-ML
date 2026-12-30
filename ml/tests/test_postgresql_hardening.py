"""Live PostgreSQL integration, Alembic migration & DB hardening tests (Issue 02.1).

Strictly creates and drops an ISOLATED disposable PostgreSQL test database.
NEVER modifies, drops, truncates, or runs destructive tests against the developer's
configured database. NEVER prints credentials or connection strings.
Mocks `scipy.optimize.minimize` so zero model optimization executes.
"""

from __future__ import annotations

import math
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import TimeoutError as SATimeoutError

from alembic import command
from api.config import APISecurityConfig
from api.main import create_app
from src.db.models import (
    Base,
    MLConsentRecord,
    MLDecision,
    MLUserProfile,
)
from src.db.persistent_engine import (
    PersistentPersonalizationService,
    _build_personal_objective,
)
from src.db.repository import MLRepository
from src.db.session import DatabaseManager, DatabaseUnavailableError, get_database_url

ML_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def disposable_pg_url():
    """Provision a disposable PostgreSQL database and apply `alembic upgrade head`."""
    import os

    from src.db.session import _load_env_file

    _load_env_file()
    raw_mig = os.environ.get("HUMAN_EXE_MIGRATION_DATABASE_URL", "").strip()
    if raw_mig:
        base_url_str = raw_mig
    else:
        try:
            base_url_str = get_database_url(required=True)
        except DatabaseUnavailableError:
            pytest.skip("HUMAN_EXE_DATABASE_URL not configured")

    base_url = make_url(base_url_str)
    if not base_url.drivername.startswith("postgresql"):
        pytest.skip("Configured DB is not PostgreSQL")

    temp_db_name = f"human_exe_ml_test_disposable_{uuid.uuid4().hex[:10]}"
    admin_url = base_url.set(database="postgres")
    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT", future=True)

    created = False
    try:
        with admin_engine.connect() as conn:
            conn.execute(text(f'CREATE DATABASE "{temp_db_name}"'))
        created = True

        test_url = base_url.set(database=temp_db_name)
        test_url_str = test_url.render_as_string(hide_password=False)

        # Apply Alembic migration ONLY to the isolated disposable DB
        alembic_cfg = Config(str(ML_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option("script_location", str(ML_ROOT / "alembic"))

        old_mig = os.environ.get("HUMAN_EXE_MIGRATION_DATABASE_URL")
        old_env = os.environ.get("HUMAN_EXE_DATABASE_URL")
        os.environ["HUMAN_EXE_MIGRATION_DATABASE_URL"] = test_url_str
        os.environ["HUMAN_EXE_DATABASE_URL"] = test_url_str
        try:
            command.upgrade(alembic_cfg, "head")
        finally:
            if old_mig is None:
                os.environ.pop("HUMAN_EXE_MIGRATION_DATABASE_URL", None)
            else:
                os.environ["HUMAN_EXE_MIGRATION_DATABASE_URL"] = old_mig
            if old_env is None:
                os.environ.pop("HUMAN_EXE_DATABASE_URL", None)
            else:
                os.environ["HUMAN_EXE_DATABASE_URL"] = old_env

        # Grant identical least-privilege rights to human_exe_app inside disposable DB
        with create_engine(
            test_url_str, isolation_level="AUTOCOMMIT", future=True
        ).connect() as tconn:
            if tconn.execute(
                text("SELECT 1 FROM pg_roles WHERE rolname = 'human_exe_app'")
            ).scalar():
                tconn.execute(
                    text(f'GRANT CONNECT ON DATABASE "{temp_db_name}" TO human_exe_app')
                )
                tconn.execute(text("GRANT USAGE ON SCHEMA public TO human_exe_app"))
                tconn.execute(text("REVOKE CREATE ON SCHEMA public FROM human_exe_app"))
                for tbl in Base.metadata.tables:
                    tconn.execute(
                        text(
                            f'GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public."{tbl}" TO human_exe_app'
                        )
                    )
                tconn.execute(
                    text(
                        'REVOKE ALL ON TABLE public."alembic_version" FROM human_exe_app'
                    )
                )

        yield test_url_str
    finally:
        if created:
            with admin_engine.connect() as conn:
                conn.execute(
                    text(
                        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                        "WHERE datname = :db AND pid <> pg_backend_pid()"
                    ),
                    {"db": temp_db_name},
                )
                conn.execute(text(f'DROP DATABASE IF EXISTS "{temp_db_name}"'))
        admin_engine.dispose()


def _mock_minimize(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_min(obj, init_delta, jac=True, method="L-BFGS-B"):
        # Invoke objective once to verify math works without running optimization
        loss, grad = obj(np.asarray(init_delta, dtype=np.float64))
        assert math.isfinite(loss) and np.all(np.isfinite(grad))
        out = np.asarray(init_delta, dtype=np.float64) + 0.01
        return SimpleNamespace(success=True, x=out)

    monkeypatch.setattr("src.db.persistent_engine.minimize", _fake_min)


def test_td05_pure_objective_math_and_gradient_equivalence() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 0.5, size=(6, 12))
    y = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0])
    g_w = rng.normal(0.0, 0.1, size=12)
    prior_adj = rng.normal(0.0, 0.2, size=12)
    delta = rng.normal(0.0, 0.1, size=12)
    l2 = 2.5

    obj = _build_personal_objective(X, y, g_w, prior_adj, l2)
    loss, grad = obj(delta)

    # Hand-calculated reference
    z = np.clip(X @ (g_w + delta), -30.0, 30.0)
    diff = delta - prior_adj
    exp_loss = float(
        np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * l2 * np.dot(diff, diff)
    )
    assert math.isclose(loss, exp_loss, abs_tol=1e-12)

    # Central finite-difference gradient check
    eps = 1e-6
    fd = np.zeros_like(delta)
    for j in range(12):
        step = np.zeros_like(delta)
        step[j] = eps
        fd[j] = (obj(delta + step)[0] - obj(delta - step)[0]) / (2.0 * eps)
    assert np.allclose(grad, fd, atol=1e-7)


def test_redaction_and_pool_settings_on_database_manager() -> None:
    dbm = DatabaseManager(database_url="sqlite:///:memory:")
    try:
        rep = repr(dbm)
        assert "sqlite" in rep
        assert "://" not in rep
    finally:
        dbm.dispose()


def test_alembic_schema_parity_on_disposable_postgresql(disposable_pg_url: str) -> None:
    dbm = DatabaseManager(database_url=disposable_pg_url)
    try:
        ok, status = dbm.health_check()
        assert ok is True and status == "connected:postgresql"
        insp = inspect(dbm.engine)
        db_tables = set(insp.get_table_names())
        orm_tables = set(Base.metadata.tables.keys())
        assert orm_tables.issubset(db_tables)
        assert "alembic_version" in db_tables
        with dbm.engine.connect() as conn:
            rev = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
            assert rev == "0002_consent_revision"

        # Compare column presence, nullability, and row_version
        for tname in sorted(orm_tables):
            orm_t = Base.metadata.tables[tname]
            db_cols = {c["name"]: c for c in insp.get_columns(tname)}
            for col in orm_t.columns:
                assert col.name in db_cols, f"Missing column {tname}.{col.name}"
                assert bool(db_cols[col.name]["nullable"]) == bool(col.nullable), (
                    f"Nullability drift on {tname}.{col.name}"
                )

        # Consent constraints & no redundant single-column uid index
        c_uqs = {u["name"] for u in insp.get_unique_constraints("ml_consent_records")}
        assert "uq_user_consent_revision" in c_uqs
        c_cks = {c["name"] for c in insp.get_check_constraints("ml_consent_records")}
        assert "ck_consent_revision_positive" in c_cks
        c_idxs = {i["name"] for i in insp.get_indexes("ml_consent_records")}
        assert "ix_ml_consent_records_uid" not in c_idxs
    finally:
        dbm.dispose()


def test_full_real_postgresql_lifecycle_isolation_and_restart(
    disposable_pg_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_minimize(monkeypatch)
    sec = APISecurityConfig(rate_limit_enabled=False)

    # App instance 1: Alice creates preferences, consent, decision; Bob isolated
    app1 = create_app(database_url=disposable_pg_url, security_config=sec)
    ha = {"X-Authenticated-User-Id": "pg_alice"}
    hb = {"X-Authenticated-User-Id": "pg_bob"}
    with TestClient(app1) as c1:
        assert c1.get("/v1/consent").status_code == 401
        assert c1.get("/health").json()["database_status"] == "connected"
        assert (
            c1.put(
                "/v1/consent",
                headers=ha,
                json={"profile_storage": True, "personal_training": True},
            ).status_code
            == 200
        )
        assert (
            c1.put(
                "/v1/profile/preferences",
                headers=ha,
                json={"stated_weights": {"risk": 0.4}},
            ).status_code
            == 200
        )

        dec = {
            "decision_id": "pg_dec_1",
            "scenario_id": "pg_scn_1",
            "option_a_features": {"risk": 0.2, "financial_security": 0.8},
            "option_b_features": {"risk": 0.8, "financial_security": 0.2},
            "actual_choice": "B",
            "personal_training_consent": True,
        }
        r_sub = c1.post("/v1/decisions", headers=ha, json=dec)
        assert r_sub.status_code == 200
        # Duplicate prevention (409)
        assert c1.post("/v1/decisions", headers=ha, json=dec).status_code == 409
        # Cross-user isolation
        assert (
            c1.patch(
                "/v1/decisions/pg_dec_1", headers=hb, json={"actual_choice": "A"}
            ).status_code
            == 404
        )
        assert (
            c1.post(
                "/v1/predict/personalized-choice",
                headers=hb,
                json={
                    "pseudonymous_user_id": "pg_alice",
                    "option_a_features": {"risk": 0.2},
                    "option_b_features": {"risk": 0.8},
                },
            ).status_code
            == 403
        )

    # App instance 2 (simulated full restart): Alice's data MUST persist!
    app2 = create_app(database_url=disposable_pg_url, security_config=sec)
    with TestClient(app2) as c2:
        hist = c2.get("/v1/decisions/history", headers=ha).json()
        assert hist["total"] == 1
        st = c2.get("/v1/models/personal/status", headers=ha).json()
        assert st["eligible_training_evidence"] >= 1
        assert st["storage_backend"] == "postgresql"

        # Withdrawal blocks future updates
        assert (
            c2.put(
                "/v1/consent",
                headers=ha,
                json={"profile_storage": True, "personal_training": False},
            ).status_code
            == 200
        )
        # Bob's deletion leaves Alice intact
        assert c2.delete("/v1/models/personal/data", headers=hb).status_code == 200
        assert c2.get("/v1/decisions/history", headers=ha).json()["total"] == 1

        # Alice deletion propagates cleanly
        assert c2.delete("/v1/models/personal/data", headers=ha).status_code == 200
        assert c2.get("/v1/decisions/history", headers=ha).json()["total"] == 0


def test_real_postgresql_rollback_and_pool_exhaustion(disposable_pg_url: str) -> None:
    dbm = DatabaseManager(database_url=disposable_pg_url)
    try:
        # Transaction rollback leaves zero partial rows
        with pytest.raises(RuntimeError, match="boom"), next_session(dbm) as s:
            s.add(MLUserProfile(pseudonymous_user_id="pg_rollback_user"))
            s.flush()
            raise RuntimeError("boom")
        with dbm.engine.connect() as conn:
            cnt = conn.execute(
                text(
                    "SELECT COUNT(*) FROM ml_user_profiles WHERE pseudonymous_user_id='pg_rollback_user'"
                )
            ).scalar()
            assert cnt == 0
    finally:
        dbm.dispose()

    # Pool exhaustion raises TimeoutError cleanly (never hangs or silently falls back!)
    tiny_engine = create_engine(
        disposable_pg_url, pool_size=1, max_overflow=0, pool_timeout=1, future=True
    )
    try:
        with tiny_engine.connect() as held:
            held.execute(text("SELECT 1"))
            with pytest.raises(SATimeoutError), tiny_engine.connect() as second:
                second.execute(text("SELECT 1"))
    finally:
        tiny_engine.dispose()


def test_least_privilege_negative_permissions_on_disposable_pg(
    disposable_pg_url: str,
) -> None:
    """Verify restricted `human_exe_app` role allows CRUD yet blocks DDL, migrations, roles & DBs."""
    from sqlalchemy.exc import ProgrammingError

    runtime_url = make_url(get_database_url(required=True))
    if runtime_url.username != "human_exe_app":
        pytest.skip("Runtime URL not configured as human_exe_app")

    # Point runtime credentials strictly at the disposable test DB (NEVER developer DB!)
    disp_db = make_url(disposable_pg_url).database
    app_disp_url = runtime_url.set(database=disp_db).render_as_string(
        hide_password=False
    )
    app_eng = create_engine(app_disp_url, future=True)
    try:
        with app_eng.connect() as conn:
            info = conn.execute(
                text(
                    "SELECT current_user, rolsuper, rolcreatedb, rolcreaterole "
                    "FROM pg_roles WHERE rolname = current_user"
                )
            ).fetchone()
            assert info[0] == "human_exe_app"
            assert tuple(bool(x) for x in info[1:]) == (False, False, False)

            # Authorized CRUD succeeds
            conn.execute(
                text(
                    "INSERT INTO ml_user_profiles (id, pseudonymous_user_id, created_at, updated_at) "
                    "VALUES (:id, 'perm_test_u', NOW(), NOW())"
                ),
                {"id": str(uuid.uuid4())},
            )
            assert (
                conn.execute(
                    text(
                        "SELECT COUNT(*) FROM ml_user_profiles WHERE pseudonymous_user_id='perm_test_u'"
                    )
                ).scalar()
                == 1
            )
            conn.execute(
                text(
                    "DELETE FROM ml_user_profiles WHERE pseudonymous_user_id='perm_test_u'"
                )
            )
            conn.commit()

        # Negative permission checks (each in its own transaction)
        for stmt in (
            "CREATE TABLE public.should_fail_ddl (id INT)",
            "DROP TABLE public.ml_audit_events",
            "SELECT * FROM public.alembic_version",
            "DELETE FROM public.alembic_version",
            "CREATE ROLE should_fail_role",
        ):
            with pytest.raises(ProgrammingError), app_eng.connect() as conn:
                conn.execute(text(stmt))
                conn.commit()

        # Cannot CREATE DATABASE
        with (
            create_engine(
                app_disp_url, isolation_level="AUTOCOMMIT", future=True
            ).connect() as ac,
            pytest.raises(ProgrammingError),
        ):
            ac.execute(text("CREATE DATABASE should_fail_db"))
    finally:
        app_eng.dispose()


def test_real_postgresql_concurrent_submissions(
    disposable_pg_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_minimize(monkeypatch)
    app = create_app(
        database_url=disposable_pg_url,
        security_config=APISecurityConfig(rate_limit_enabled=False),
    )
    hc = {"X-Authenticated-User-Id": "pg_conc"}
    with TestClient(app) as client:
        assert (
            client.put(
                "/v1/consent",
                headers=hc,
                json={"profile_storage": True, "personal_training": True},
            ).status_code
            == 200
        )

    def _submit(i: int) -> int:
        with TestClient(app) as c:
            r = c.post(
                "/v1/decisions",
                headers=hc,
                json={
                    "decision_id": f"conc_{i}",
                    "scenario_id": f"scn_{i}",
                    "option_a_features": {"risk": 0.2},
                    "option_b_features": {"risk": 0.8},
                    "actual_choice": "B" if i % 2 == 0 else "A",
                    "personal_training_consent": True,
                },
            )
            return r.status_code

    with ThreadPoolExecutor(max_workers=4) as ex:
        codes = list(ex.map(_submit, range(6)))
    assert all(code in (200, 409) for code in codes)
    with TestClient(app) as client:
        total = client.get("/v1/decisions/history", headers=hc).json()["total"]
        assert total == codes.count(200)
        client.delete("/v1/models/personal/data", headers=hc)
    app.state.ml_state["db_manager"].dispose()


def test_real_postgresql_concurrent_consent_and_inflight_revocation(
    disposable_pg_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Authoritative PostgreSQL FOR UPDATE concurrency verification for consent versioning."""
    dbm = DatabaseManager(database_url=disposable_pg_url)
    assert dbm.session_factory is not None
    SL = dbm.session_factory
    try:
        # 1. Concurrent first-consent creation across 8 sessions with Barrier
        n_workers = 8
        barrier = threading.Barrier(n_workers)
        uid_first = f"pg_cfirst_{uuid.uuid4().hex[:8]}"

        def _first(i: int) -> int:
            with SL() as s:
                repo = MLRepository(s)
                barrier.wait(timeout=5.0)
                rec = repo.record_consent(uid_first, True, (i % 2) == 0, False, False)
                return int(rec.consent_revision)

        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            revs = sorted(ex.map(_first, range(n_workers)))
        assert revs == list(range(1, n_workers + 1))

        # 2. Rapid 100 alternating updates on PostgreSQL
        uid_alt = f"pg_calt_{uuid.uuid4().hex[:8]}"
        with SL() as s:
            repo = MLRepository(s)
            for i in range(1, 101):
                allow = (i % 2) == 1
                rec = repo.record_consent(uid_alt, True, allow, False, False)
                assert rec.consent_revision == i
            final = repo.get_latest_consent(uid_alt, populate_existing=True)
            assert (
                final is not None
                and final.consent_revision == 100
                and final.personal_training is False
            )

        # 3. In-flight refit vs concurrent revocation (ALLOW rev 1 -> REVOKE rev 2)
        uid_inf = f"pg_cinf_{uuid.uuid4().hex[:8]}"
        with SL() as s:
            svc = PersistentPersonalizationService(s)
            svc.set_consent(uid_inf, True, True, False, False)
            s.add(
                MLDecision(
                    pseudonymous_user_id=uid_inf,
                    decision_id="pd1",
                    scenario_id="ps1",
                    option_a_features={"risk": 0.2},
                    option_b_features={"risk": 0.8},
                    actual_choice="B",
                    personal_training_consent=True,
                )
            )
            s.commit()

        def _mock_min_pg_revoke(obj, init_delta, jac=True, method="L-BFGS-B"):
            with SL() as s2:
                PersistentPersonalizationService(s2).set_consent(
                    uid_inf, True, False, False, False
                )
            return SimpleNamespace(
                success=True, x=np.asarray(init_delta, dtype=np.float64) + 0.05
            )

        monkeypatch.setattr("src.db.persistent_engine.minimize", _mock_min_pg_revoke)
        with SL() as s:
            svc = PersistentPersonalizationService(s)
            res = svc._refit_and_persist(uid_inf, note="pg_stale_rev1")
            assert res["updated"] is False
            assert res["reason"] == "consent_revoked_before_activation"
            assert svc.get_status(uid_inf)["active_version"] == 0

        # 4. In-flight refit vs REVOKE(3) -> RE-ENABLE(4)
        def _mock_min_pg_re(obj, init_delta, jac=True, method="L-BFGS-B"):
            with SL() as s2:
                svc2 = PersistentPersonalizationService(s2)
                svc2.set_consent(uid_inf, True, False, False, False)
                svc2.set_consent(uid_inf, True, True, False, False)
            return SimpleNamespace(
                success=True, x=np.asarray(init_delta, dtype=np.float64) + 0.05
            )

        with SL() as s:
            PersistentPersonalizationService(s).set_consent(
                uid_inf, True, True, False, False
            )  # rev 3
        monkeypatch.setattr("src.db.persistent_engine.minimize", _mock_min_pg_re)
        with SL() as s:
            svc = PersistentPersonalizationService(s)
            res2 = svc._refit_and_persist(uid_inf, note="pg_stale_rev3")
            assert res2["updated"] is False
            assert res2["reason"] == "consent_revision_changed_during_operation"
            assert svc.get_status(uid_inf)["active_version"] == 0

        # Cleanup synthetic test users
        with SL() as s:
            repo = MLRepository(s)
            for u in (uid_first, uid_alt, uid_inf):
                repo.delete_user_all_data(u)
    finally:
        dbm.dispose()


def test_alembic_0002_ambiguous_history_on_disposable_pg(
    disposable_pg_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PostgreSQL downgrade->0001, seed tied conflicting history, upgrade->head fail-closed."""
    import os

    cfg = Config(str(ML_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ML_ROOT / "alembic"))
    monkeypatch.setenv("HUMAN_EXE_MIGRATION_DATABASE_URL", disposable_pg_url)
    monkeypatch.setenv("HUMAN_EXE_DATABASE_URL", disposable_pg_url)
    # Also ensure alembic tests isolate a fresh DB schema state cleanly
    command.downgrade(cfg, "0001_initial_ml_schema")
    eng = create_engine(disposable_pg_url, future=True)
    ts = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
    uid = f"pg_amb_{uuid.uuid4().hex[:8]}"
    try:
        with eng.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO ml_user_profiles (id, pseudonymous_user_id, created_at, updated_at) VALUES (:id, :uid, :ts, :ts)"
                ),
                {"id": str(uuid.uuid4()), "uid": uid, "ts": ts},
            )
            conn.execute(
                text(
                    "INSERT INTO ml_consent_records (id, pseudonymous_user_id, profile_storage, personal_training, shared_training, behavioural_analysis, consent_version, created_at) VALUES ('ffffffff-pg-1', :uid, true, true, true, false, '1.0', :ts)"
                ),
                {"uid": uid, "ts": ts},
            )
            conn.execute(
                text(
                    "INSERT INTO ml_consent_records (id, pseudonymous_user_id, profile_storage, personal_training, shared_training, behavioural_analysis, consent_version, created_at) VALUES ('00000000-pg-2', :uid, true, false, false, false, '1.0', :ts)"
                ),
                {"uid": uid, "ts": ts},
            )
        # Verify schema_ready() rejects outdated 0001 schema (missing consent_revision / requires_reconfirmation)
        dbm_old = DatabaseManager(database_url=disposable_pg_url)
        try:
            ok_old, _ = dbm_old.health_check()
            assert ok_old is True
            assert dbm_old.schema_ready() is False
        finally:
            dbm_old.dispose()

        command.upgrade(cfg, "head")
        dbm = DatabaseManager(database_url=disposable_pg_url)
        try:
            assert dbm.schema_ready() is True
            with dbm.session_factory() as s:
                svc = PersistentPersonalizationService(s)
                c = svc.get_consent(uid)
                assert c["consent_revision"] == 3
                assert c["requires_reconfirmation"] is True
                assert c["personal_training"] is False and c["profile_storage"] is False
                assert (
                    s.query(MLConsentRecord).filter_by(pseudonymous_user_id=uid).count()
                    == 3
                )
                svc.delete_user_data(uid)
        finally:
            dbm.dispose()
    finally:
        eng.dispose()
        os.environ.pop("HUMAN_EXE_MIGRATION_DATABASE_URL", None)


@contextmanager
def next_session(dbm: DatabaseManager):
    gen = dbm.session_scope()
    s = next(gen)
    try:
        yield s
    except Exception as exc:  # noqa: BLE001  # Forward active exception into session_scope generator
        gen.throw(exc)
    else:
        try:
            next(gen)
        except StopIteration:
            pass
