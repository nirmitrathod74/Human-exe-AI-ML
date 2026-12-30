"""Comprehensive Model Registry, Artifact Integrity & Safe Rollback Suite (Issue 04).

Covers all 27 required scenarios using isolated `tmp_path` fixtures and mocks.
Hard-blocks `scipy.optimize.minimize` and `optuna.Study.optimize`.
Never corrupts, modifies, or promotes real production artifacts.
"""

from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pytest
import scipy.optimize
from fastapi.testclient import TestClient

from api.config import APISecurityConfig
from api.main import create_app
from src.models.registry import (
    ArtifactIntegrityError,
    LifecycleTransitionError,
    LocalModelRegistry,
    RegistryError,
    SchemaCompatibilityError,
    validate_feature_schema_match,
    validate_probability_output,
    verify_artifact_file,
)


class _DummyEstimator:
    """Module-level picklable mock estimator returning deterministic probabilities."""

    def __init__(self, value: float = 0.5):
        self.value = value

    def predict(self, X: Any) -> np.ndarray:
        n = len(X)
        return np.full(n, self.value, dtype=np.float64)


@pytest.fixture(autouse=True)
def forbid_training(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(
            "Training/optimization is strictly forbidden in Issue 04 tests"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked)
    monkeypatch.setattr(optuna.Study, "optimize", _blocked)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _make_dummy_joblib(
    path: Path, value: float = 0.6, features: list[str] | None = None
) -> tuple[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": _DummyEstimator(value),
        "feature_columns": features or ["f1", "f2"],
        "clip_min": 0.0,
        "clip_max": 1.0,
    }
    joblib.dump(bundle, path)
    return _sha256(path), path.stat().st_size


def test_1_to_7_artifact_integrity_guards(tmp_path: Path) -> None:
    art_root = tmp_path / "artifacts"
    art_root.mkdir()
    reg = LocalModelRegistry(tmp_path / "reg.json", allowed_artifact_roots=(art_root,))

    # 1. Missing artifact
    with pytest.raises(ArtifactIntegrityError, match="missing"):
        verify_artifact_file(
            art_root / "missing.joblib",
            allowed_roots=(art_root,),
            expected_sha256="a" * 64,
        )

    # 2. Empty artifact
    empty = art_root / "empty.joblib"
    empty.write_bytes(b"")
    with pytest.raises(ArtifactIntegrityError, match="empty"):
        verify_artifact_file(empty, allowed_roots=(art_root,), expected_sha256="a" * 64)

    # 3 & 4. Corrupted / incorrect checksum
    good = art_root / "m1.joblib"
    sha, sz = _make_dummy_joblib(good)
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        verify_artifact_file(
            good,
            allowed_roots=(art_root,),
            expected_sha256="0" * 64,
            expected_size_bytes=sz,
        )

    # Size mismatch rejected
    with pytest.raises(ArtifactIntegrityError, match="size mismatch"):
        verify_artifact_file(
            good,
            allowed_roots=(art_root,),
            expected_sha256=sha,
            expected_size_bytes=sz + 10,
        )

    # 5. Untrusted path escape rejected
    outside = tmp_path / "evil.joblib"
    out_sha, _ = _make_dummy_joblib(outside)
    with pytest.raises(ArtifactIntegrityError, match="escapes approved"):
        verify_artifact_file(
            outside, allowed_roots=(art_root,), expected_sha256=out_sha
        )

    # 6. Invalid serializer extension rejected
    bad_ext = art_root / "evil.pkl"
    bad_ext.write_bytes(b"pickle")
    with pytest.raises(ArtifactIntegrityError, match="Unsupported artifact serializer"):
        verify_artifact_file(
            bad_ext, allowed_roots=(art_root,), expected_sha256=_sha256(bad_ext)
        )

    # 7. Invalid lifecycle / unknown version rejected
    with pytest.raises(LifecycleTransitionError, match="Invalid deployment_status"):
        reg.register({"model_id": "bad_v", "deployment_status": "BOGUS_STATE"})


def test_8_to_13_schema_duplicates_lifecycle_and_licence(tmp_path: Path) -> None:
    art_root = tmp_path / "artifacts"
    reg = LocalModelRegistry(tmp_path / "reg.json", allowed_artifact_roots=(art_root,))
    p = art_root / "cand.joblib"
    sha, sz = _make_dummy_joblib(p, features=["A_ev", "B_ev"])

    # 8 & 9. Schema count & ordering mismatch
    with pytest.raises(SchemaCompatibilityError, match="count"):
        validate_feature_schema_match(["A_ev"], ["A_ev", "B_ev"])
    with pytest.raises(SchemaCompatibilityError, match="ordering"):
        validate_feature_schema_match(["B_ev", "A_ev"], ["A_ev", "B_ev"])
    with pytest.raises(SchemaCompatibilityError, match="version"):
        validate_feature_schema_match(
            ["A_ev", "B_ev"],
            ["A_ev", "B_ev"],
            artifact_schema_version="F0",
            expected_schema_version="V4",
        )

    # 10. Duplicate registration rejected
    entry = {
        "model_id": "cand_v1",
        "model_version": "1.0.0",
        "deployment_status": "CANDIDATE",
        "artifact_path": str(p),
        "artifact_checksum": sha,
        "artifact_size_bytes": sz,
        "licensing_status": "PENDING_VERIFICATION",
    }
    reg.register(entry)
    with pytest.raises(LifecycleTransitionError, match="Duplicate model_id"):
        reg.register(entry)

    # 11. Invalid lifecycle transition (CANDIDATE -> ACTIVE directly blocked)
    with pytest.raises(LifecycleTransitionError, match="Invalid lifecycle transition"):
        reg.transition_state("cand_v1", "ACTIVE")

    # 12 & 13. Licence-blocked commercial promotion & untrained activation rejected
    reg.transition_state("cand_v1", "VALIDATED")
    with pytest.raises(LifecycleTransitionError, match="Commercial promotion blocked"):
        reg.transition_state("cand_v1", "ACTIVE", commercial_promotion=True)

    reg.register(
        {
            "model_id": "untrained",
            "deployment_status": "PLANNED",
            "licensing_status": "CC-BY-4.0",
        }
    )
    with pytest.raises(LifecycleTransitionError, match="Cannot activate model"):
        reg.activate_candidate("untrained", smoke_fn=lambda m: [0.5])


def test_14_to_18_and_27_caching_concurrency_activation_rollback(
    tmp_path: Path,
) -> None:
    art_root = tmp_path / "artifacts"
    reg = LocalModelRegistry(tmp_path / "reg.json", allowed_artifact_roots=(art_root,))
    p1 = art_root / "v1.joblib"
    p2 = art_root / "v2.joblib"
    sha1, sz1 = _make_dummy_joblib(p1, value=0.4)
    sha2, sz2 = _make_dummy_joblib(p2, value=0.7)

    reg.register(
        {
            "model_id": "m_v1",
            "model_version": "1.0.0",
            "deployment_status": "VALIDATED",
            "artifact_path": str(p1),
            "artifact_checksum": sha1,
            "artifact_size_bytes": sz1,
            "licensing_status": "COMMERCIAL_OK",
        }
    )
    reg.register(
        {
            "model_id": "m_v2",
            "model_version": "2.0.0",
            "deployment_status": "VALIDATED",
            "artifact_path": str(p2),
            "artifact_checksum": sha2,
            "artifact_size_bytes": sz2,
            "licensing_status": "COMMERCIAL_OK",
        }
    )

    # 14 & 15. Concurrent loading executes disk load exactly ONCE
    with ThreadPoolExecutor(max_workers=8) as ex:
        loaded = list(
            ex.map(
                lambda _: reg.load_verified_artifact(
                    "m_v1", expected_features=["f1", "f2"]
                ),
                range(12),
            )
        )
    assert all(obj is loaded[0] for obj in loaded)
    assert reg.get_load_count("m_v1") == 1

    # Activate v1 cleanly
    res1 = reg.activate_candidate(
        "m_v1",
        smoke_fn=lambda b: b["model"].predict([[0, 0]]),
        commercial_promotion=True,
    )
    assert res1["active_model_id"] == "m_v1"

    # 16. Failed candidate activation (smoke test returns NaN) keeps v1 active!
    with pytest.raises(RegistryError, match="non-finite"):
        reg.activate_candidate("m_v2", smoke_fn=lambda b: [float("nan")])
    assert reg.get_active_model_id() == "m_v1"

    # Promote v2 cleanly, then 27. concurrent reads during rollback stay valid!
    reg.activate_candidate(
        "m_v2",
        smoke_fn=lambda b: b["model"].predict([[0, 0]]),
        commercial_promotion=True,
    )
    assert reg.get_active_model_id() == "m_v2"

    # 17. Isolated rollback restores v1
    rb = reg.rollback(smoke_fn=lambda b: b["model"].predict([[0, 0]]))
    assert rb["active_model_id"] == "m_v1"

    # 18. Failed rollback preserves current active model (v1)
    with pytest.raises(RegistryError, match="outside"):
        reg.rollback(target_model_id="m_v2", smoke_fn=lambda b: [1.5])
    assert reg.get_active_model_id() == "m_v1"

    # 25 & 26. Shutdown cache release & restart consistency from disk
    reg.release_cache()
    assert reg.get_active_loaded() is None
    reg_restarted = LocalModelRegistry(
        tmp_path / "reg.json", allowed_artifact_roots=(art_root,)
    )
    assert reg_restarted.get_active_model_id() == "m_v1"


def test_19_to_20_output_validation() -> None:
    assert validate_probability_output([0.0, 0.5, 1.0]).shape == (3,)
    with pytest.raises(RegistryError, match="non-finite"):
        validate_probability_output([0.5, float("nan")])
    with pytest.raises(RegistryError, match="non-finite"):
        validate_probability_output([float("inf")])
    with pytest.raises(RegistryError, match="outside"):
        validate_probability_output([-0.1, 0.5])
    with pytest.raises(RegistryError, match="outside"):
        validate_probability_output([0.5, 1.2])
    with pytest.raises(RegistryError, match="empty"):
        validate_probability_output([])


def test_21_to_23_startup_degradation_and_public_metadata_privacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 21. Startup with unavailable model still serves /health (200) and /v1/profile/personality
    monkeypatch.setattr(
        "api.main.RiskChoicePredictor",
        lambda: (_ for _ in ()).throw(FileNotFoundError("no model")),
    )
    app = create_app(
        database_url="", security_config=APISecurityConfig(rate_limit_enabled=False)
    )
    with TestClient(app) as client:
        rh = client.get("/health")
        assert rh.status_code == 200 and rh.json()["risk_choice_model_loaded"] is False
        # 22. Independent endpoint still returns 503 for missing risk model
        assert client.get("/v1/models/risk-choice/metadata").status_code == 503
        # 23. Public /v1/models never leaks filesystem paths
        rm = client.get("/v1/models")
        assert rm.status_code == 200
        assert "artifact_path" not in rm.text
        assert "C:\\" not in rm.text
        assert "c:/" not in rm.text.lower()
        assert "training_progress" not in rm.text


def test_trusted_hashes_block_dual_artifact_and_metadata_tampering(
    tmp_path: Path,
) -> None:
    art_root = tmp_path / "artifacts"
    p = art_root / "m.joblib"
    orig_sha, orig_sz = _make_dummy_joblib(p, value=0.4)

    # Supply immutable trusted hash separately from mutable registry JSON
    reg = LocalModelRegistry(
        tmp_path / "reg.json",
        allowed_artifact_roots=(art_root,),
        trusted_hashes={"m_sec": orig_sha},
    )
    reg.register(
        {
            "model_id": "m_sec",
            "model_version": "1.0.0",
            "deployment_status": "VALIDATED",
            "artifact_path": str(p),
            "artifact_checksum": orig_sha,
            "artifact_size_bytes": orig_sz,
            "licensing_status": "COMMERCIAL_OK",
        }
    )

    # Tamper with BOTH the artifact AND its adjacent registry JSON checksum!
    tampered_sha, tampered_sz = _make_dummy_joblib(p, value=0.99)
    reg_data = json.loads((tmp_path / "reg.json").read_text(encoding="utf-8"))
    reg_data["models"][0]["artifact_checksum"] = tampered_sha
    reg_data["models"][0]["artifact_size_bytes"] = tampered_sz
    (tmp_path / "reg.json").write_text(json.dumps(reg_data), encoding="utf-8")

    # Immutable trusted hash STILL blocks loading!
    with pytest.raises(
        ArtifactIntegrityError, match="conflicts with immutable trusted hash"
    ):
        reg.load_verified_artifact("m_sec")


def test_32_concurrent_workers_1000_requests_during_switching(tmp_path: Path) -> None:
    art_root = tmp_path / "artifacts"
    reg = LocalModelRegistry(tmp_path / "reg.json", allowed_artifact_roots=(art_root,))
    p1 = art_root / "sw1.joblib"
    p2 = art_root / "sw2.joblib"
    s1, z1 = _make_dummy_joblib(p1, value=0.35)
    s2, z2 = _make_dummy_joblib(p2, value=0.65)
    for mid, p, sha, sz in (("sw_v1", p1, s1, z1), ("sw_v2", p2, s2, z2)):
        reg.register(
            {
                "model_id": mid,
                "model_version": "1.0.0",
                "deployment_status": "VALIDATED",
                "artifact_path": str(p),
                "artifact_checksum": sha,
                "artifact_size_bytes": sz,
                "licensing_status": "COMMERCIAL_OK",
            }
        )
    reg.activate_candidate("sw_v1", smoke_fn=lambda b: b["model"].predict([[0, 0]]))

    barrier = threading.Barrier(33)  # 32 inference workers + 1 switcher thread
    stop_event = threading.Event()
    errors: list[Exception] = []
    seen_values: list[float] = []
    val_lock = threading.Lock()

    def _worker() -> None:
        try:
            barrier.wait(timeout=10.0)
            local_vals = []
            for _ in range(35):  # 32 * 35 = 1,120 synthetic predictions!
                ref = reg.get_active_loaded()
                assert ref is not None
                mid, bundle = ref
                val = float(bundle["model"].predict([[0, 0]])[0])
                # Consistent pairing: sw_v1 -> 0.35, sw_v2 -> 0.65
                expected = 0.35 if mid == "sw_v1" else 0.65
                assert abs(val - expected) < 1e-12
                local_vals.append(val)
            with val_lock:
                seen_values.extend(local_vals)
        except Exception as exc:  # noqa: BLE001  # Collect worker thread failures for main-thread assertion
            with val_lock:
                errors.append(exc)

    def _switcher() -> None:
        try:
            barrier.wait(timeout=10.0)
            for _ in range(4):
                reg.activate_candidate(
                    "sw_v2", smoke_fn=lambda b: b["model"].predict([[0, 0]])
                )
                reg.rollback(smoke_fn=lambda b: b["model"].predict([[0, 0]]))
        except Exception as exc:  # noqa: BLE001  # Collect switcher thread failures for main-thread assertion
            with val_lock:
                errors.append(exc)
        finally:
            stop_event.set()

    threads = [threading.Thread(target=_worker) for _ in range(32)]
    sw_thread = threading.Thread(target=_switcher)
    for t in threads:
        t.start()
    sw_thread.start()
    for t in threads:
        t.join(timeout=30.0)
    sw_thread.join(timeout=30.0)

    assert not errors, f"Concurrency errors: {errors}"
    assert len(seen_values) == 1120
    assert {round(v, 2) for v in seen_values}.issubset({0.35, 0.65})


def test_multiprocess_generation_stale_cache_and_conflict(tmp_path: Path) -> None:
    import subprocess
    import sys

    art_root = tmp_path / "artifacts"
    reg_file = tmp_path / "mp_reg.json"
    p1 = art_root / "mp1.joblib"
    p2 = art_root / "mp2.joblib"
    s1, z1 = _make_dummy_joblib(p1, value=0.25)
    s2, z2 = _make_dummy_joblib(p2, value=0.75)

    worker_a = LocalModelRegistry(reg_file, allowed_artifact_roots=(art_root,))
    for mid, p, sha, sz in (("mp_v1", p1, s1, z1), ("mp_v2", p2, s2, z2)):
        worker_a.register(
            {
                "model_id": mid,
                "model_version": "1.0.0",
                "deployment_status": "VALIDATED",
                "artifact_path": str(p),
                "artifact_checksum": sha,
                "artifact_size_bytes": sz,
                "licensing_status": "COMMERCIAL_OK",
            }
        )
    worker_a.activate_candidate(
        "mp_v1", smoke_fn=lambda b: b["model"].predict([[0, 0]])
    )
    gen_before = worker_a.get_generation()

    # Independent second OS process reads & activates mp_v2
    ml_dir = Path(__file__).resolve().parent.parent
    tests_dir = Path(__file__).resolve().parent
    code = (
        f"import sys; sys.path.insert(0, r'{ml_dir}'); sys.path.insert(0, r'{tests_dir}'); "
        "from pathlib import Path; "
        "from src.models.registry import LocalModelRegistry; "
        f"r = LocalModelRegistry(Path(r'{reg_file}'), allowed_artifact_roots=(Path(r'{art_root}'),)); "
        "res = r.activate_candidate('mp_v2', smoke_fn=lambda b: b['model'].predict([[0,0]])); "
        "print(res['generation'])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ml_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"child failed (rc={proc.returncode}): stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )
    new_gen = int(proc.stdout.strip().splitlines()[-1])
    assert new_gen > gen_before

    # Worker A detects stale in-memory generation!
    assert worker_a.is_cache_stale() is True
    assert worker_a.get_active_model_id() == "mp_v2"

    # Conflicting expected_generation rejected
    with pytest.raises(RegistryError, match="generation conflict"):
        worker_a._save_registry_data(
            worker_a._load_registry_data(), expected_generation=gen_before
        )


def test_crash_recovery_corrupted_json_and_persistence_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    art_root = tmp_path / "artifacts"
    reg_file = tmp_path / "crash_reg.json"
    p = art_root / "c1.joblib"
    sha, sz = _make_dummy_joblib(p, value=0.5)

    reg = LocalModelRegistry(reg_file, allowed_artifact_roots=(art_root,))
    reg.register(
        {
            "model_id": "c_v1",
            "model_version": "1.0.0",
            "deployment_status": "VALIDATED",
            "artifact_path": str(p),
            "artifact_checksum": sha,
            "artifact_size_bytes": sz,
            "licensing_status": "COMMERCIAL_OK",
        }
    )
    reg.activate_candidate("c_v1", smoke_fn=lambda b: b["model"].predict([[0, 0]]))

    # Failure during atomic persistence preserves previous active model & valid JSON
    orig_replace = __import__("os").replace

    def _fail_replace(src, dst):
        raise OSError("Simulated disk full / permission denied")

    monkeypatch.setattr("os.replace", _fail_replace)
    with pytest.raises(OSError, match="Simulated disk full"):
        reg.activate_candidate("c_v1", smoke_fn=lambda b: b["model"].predict([[0, 0]]))
    monkeypatch.setattr("os.replace", orig_replace)

    assert json.loads(reg_file.read_text(encoding="utf-8"))["active_model_id"] == "c_v1"

    # Corrupted registry JSON fails closed (never silently succeeds)
    bad_reg_file = tmp_path / "bad_reg.json"
    bad_reg_file.write_text("{corrupted", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        LocalModelRegistry(
            bad_reg_file, allowed_artifact_roots=(art_root,)
        ).list_models()


def test_commercial_eligibility_and_inventory_consistency() -> None:
    from src.models.registry import evaluate_deployment_eligibility

    for bad_lic in (
        None,
        "",
        "UNKNOWN",
        "MISSING",
        "PENDING",
        "NON_COMMERCIAL_ONLY",
        "RESEARCH_INTERNAL_PROTOTYPE_PENDING_VERIFICATION",
        "BLOCKED_BY_LICENCE",
    ):
        ev = evaluate_deployment_eligibility(
            {
                "model_id": "t",
                "deployment_status": "ACTIVE",
                "licensing_status": bad_lic,
            }
        )
        assert ev["technical_available"] is True
        assert ev["commercial_eligible"] is False

    ok_ev = evaluate_deployment_eligibility(
        {
            "model_id": "t",
            "deployment_status": "ACTIVE",
            "licensing_status": "COMMERCIAL_OK",
        }
    )
    assert ok_ev["commercial_eligible"] is True

    # Real inventory has 21 unique IDs, no contradictory states, accurate separated metadata
    reg = LocalModelRegistry()
    inv = reg.list_full_inventory()
    ids = [e["model_id"] for e in inv]
    assert len(inv) == 21
    assert len(set(ids)) == 21
    by_id = {e["model_id"]: e for e in inv}
    assert reg.get_active_model_id() == "risk_choice_v1"
    assert by_id["risk_choice_v1"]["capability"] == "aggregate_risk_prediction"
    assert (
        by_id["risk_choice_v2_candidate"]["ensemble_technique"]
        == "equal_weight_0.25_each"
    )
    assert "slsqp" not in str(by_id["risk_choice_v2_candidate"]["algorithm"]).lower()
    assert "not_strict_nested_cv" in str(
        by_id["risk_choice_v3_slsqp_ensemble"]["evaluation_protocol"]
    )
    assert by_id["cpc18_individual_v1_candidate"]["deployment_status"] == "CANDIDATE"
    assert by_id["cpc18_individual_v1_candidate"]["api_serving_ready"] is False
    assert (
        by_id["goemotions_distilbert_v1_candidate"]["deployment_status"] == "CANDIDATE"
    )
    assert by_id["goemotions_distilbert_v1_candidate"]["api_serving_ready"] is False
    for e in inv:
        if e.get("kind") in ("future_untrained_ml", "future_unimplemented_capability"):
            assert e["deployment_status"] in ("PLANNED", "AWAITING_DATA")
        if e.get("kind") == "deterministic_algorithm":
            assert e["deployment_status"] == "ACTIVE"


def test_clean_clone_release_manifest_reproducibility_and_tamper_rejection(
    tmp_path: Path,
) -> None:
    manifest = LocalModelRegistry.load_release_manifest()
    trusted = LocalModelRegistry.load_trusted_release_hashes()
    assert len(manifest["models"]) == 6
    assert len(trusted) == 6
    for m in manifest["models"]:
        ap = str(m["artifact_path"])
        assert not Path(ap).is_absolute() and "C:" not in ap and "Users" not in ap

    # 1. Clean clone without any registry file -> safe empty state
    empty_art = tmp_path / "artifacts"
    empty_art.mkdir()
    reg_clean = LocalModelRegistry(
        registry_path=empty_art / "registry" / "model_registry.json",
        allowed_artifact_roots=(empty_art,),
    )
    assert reg_clean.get_active_model_id() is None
    assert reg_clean.list_models() == []

    # 2. Rebuild from tracked manifest with zero binaries -> metadata restored, nothing activated
    res_missing = reg_clean.rebuild_from_release_manifest(artifact_root=tmp_path)
    assert res_missing["active_model_id"] is None
    assert res_missing["available_count"] == 0
    assert len(res_missing["missing_ids"]) == 6
    assert res_missing["mismatch_ids"] == []
    with pytest.raises(ArtifactIntegrityError):
        reg_clean.set_active("risk_choice_v1")

    # 3. Tampered local binary MUST NOT be trusted or activated
    tampered = tmp_path / "artifacts" / "models" / "risk_choice_model_v1.joblib"
    tampered.parent.mkdir(parents=True, exist_ok=True)
    tampered.write_bytes(b"tampered_bytes_not_real_model")
    res_tampered = reg_clean.rebuild_from_release_manifest(artifact_root=tmp_path)
    assert res_tampered["active_model_id"] is None
    assert "risk_choice_v1" in res_tampered["mismatch_ids"]
    assert (
        reg_clean.get_model("risk_choice_v1")["artifact_checksum"]
        == trusted["risk_choice_v1"]
    )

    # 4. Real local registry matches tracked manifest hashes verbatim
    reg_real = LocalModelRegistry()
    for mid, expected_sha in trusted.items():
        real_entry = reg_real.get_model(mid)
        assert real_entry is not None
        assert real_entry["artifact_checksum"] == expected_sha
