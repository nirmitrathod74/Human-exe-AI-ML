"""Centralized, thread-safe model registry, integrity verifier, and safe activation/rollback (Issue 04).

Extends the single authoritative `LocalModelRegistry` without creating a second
competing registry.

Key guarantees:
    - Canonical path confinement to approved artifact root(s) (blocks path traversal & symlinks).
    - Pre-deserialization integrity checks: existence, non-empty, size match, trusted SHA-256,
      approved serializer allow-list, dependency presence.
    - Validated lifecycle states & transitions (prevents activating untrained, corrupted,
      schema-incompatible, or commercially licence-blocked models).
    - Atomic active-pointer swap guarded by isolated load + synthetic smoke prediction,
      preserving previous validated version and full activation history.
    - Read-only `list_public_models()` stripping internal filesystem paths & raw config.
    - Never auto-promotes candidates or touches existing production artifacts on import.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.observability import METRICS, log_audit_event, log_event
from src.recovery.integrity import inspect_optuna_sqlite_readonly
from src.recovery.process_lock import ProcessLock
from src.utils.config import ML_ROOT, resolve_path
from src.utils.reproducibility import atomic_write_json, sha256_file, utc_now_iso

# Canonical lifecycle states (backward-compatible with legacy aliases mapped cleanly)
VALID_LIFECYCLE_STATES: frozenset[str] = frozenset(
    {
        "PLANNED",
        "AWAITING_DATA",
        "TRAINING_PAUSED",
        "CANDIDATE",
        "VALIDATED",
        "ACTIVE",
        "DEPRECATED",
        "QUARANTINED",
        "RETIRED",
        # Legacy states accepted on read only for existing model_registry.json compatibility
        "DEVELOPMENT",
        "TRAINED",
        "APPROVED",
    }
)

# Explicit state transition graph (strictly blocks invalid jumps like PLANNED -> ACTIVE)
ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "PLANNED": frozenset({"AWAITING_DATA", "CANDIDATE", "TRAINING_PAUSED", "RETIRED"}),
    "AWAITING_DATA": frozenset({"CANDIDATE", "TRAINING_PAUSED", "RETIRED"}),
    "TRAINING_PAUSED": frozenset({"CANDIDATE", "QUARANTINED", "RETIRED"}),
    "DEVELOPMENT": frozenset({"CANDIDATE", "TRAINING_PAUSED", "RETIRED"}),
    "TRAINED": frozenset({"CANDIDATE", "VALIDATED", "QUARANTINED", "RETIRED"}),
    "CANDIDATE": frozenset({"VALIDATED", "QUARANTINED", "DEPRECATED", "RETIRED"}),
    "VALIDATED": frozenset(
        {"ACTIVE", "CANDIDATE", "DEPRECATED", "QUARANTINED", "RETIRED"}
    ),
    "APPROVED": frozenset({"ACTIVE", "DEPRECATED", "QUARANTINED", "RETIRED"}),
    "ACTIVE": frozenset({"DEPRECATED", "QUARANTINED", "VALIDATED", "RETIRED"}),
    "DEPRECATED": frozenset({"VALIDATED", "RETIRED"}),
    "QUARANTINED": frozenset({"RETIRED", "CANDIDATE"}),
    "RETIRED": frozenset(),
}

ALLOWED_SERIALIZERS: frozenset[str] = frozenset({".joblib", ".cbm", ".ubj", ".json"})
LICENCE_BLOCKED_TOKENS: tuple[str, ...] = (
    "BLOCKED",
    "PENDING_VERIFICATION",
    "NON_COMMERCIAL_ONLY",
)


class RegistryError(RuntimeError):
    """Base error for centralized model registry violations."""


class ArtifactIntegrityError(RegistryError):
    """Raised when path confinement, size, SHA-256, or serializer checks fail BEFORE loading."""


class SchemaCompatibilityError(RegistryError):
    """Raised when an artifact's feature schema conflicts with the expected inference schema."""


class LifecycleTransitionError(RegistryError):
    """Raised on invalid lifecycle transitions, licence blocks, or duplicate registrations."""


def _is_within_root(candidate: Path, allowed_roots: Sequence[Path]) -> bool:
    cand_resolved = candidate.resolve(strict=False)
    for root in allowed_roots:
        root_resolved = root.resolve(strict=False)
        try:
            cand_resolved.relative_to(root_resolved)
            return True
        except ValueError:
            continue
    return False


_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
DEFAULT_MAX_ARTIFACT_BYTES = 512 * 1024 * 1024  # 512 MiB sanity ceiling


def _is_symlink_or_reparse_point(path: Path) -> bool:
    """Detect POSIX/Windows symlinks AND Windows NTFS reparse points/junctions."""
    if path.is_symlink():
        return True
    try:
        st = os.lstat(path)
    except OSError:
        return False
    attrs = getattr(st, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    return bool(attrs & reparse_flag)


def verify_artifact_file(
    artifact_path: Path,
    *,
    allowed_roots: Sequence[Path],
    expected_sha256: str | None,
    expected_size_bytes: int | None = None,
    max_size_bytes: int | None = DEFAULT_MAX_ARTIFACT_BYTES,
    allowed_serializers: frozenset[str] = ALLOWED_SERIALIZERS,
) -> Path:
    """Strictly verify an artifact file BEFORE deserialization.

    Returns the canonical resolved Path (caller should read/verify bytes once via
    `_safe_load_bytes_to_model`). Exception messages expose basename only.
    """
    if not isinstance(expected_sha256, str) or not _SHA256_HEX_RE.fullmatch(
        expected_sha256
    ):
        raise ArtifactIntegrityError(
            f"Valid 64-char lowercase hex SHA-256 checksum is required before loading '{artifact_path.name}'."
        )

    # Reject symlinks and Windows reparse points/junctions explicitly before resolving
    if _is_symlink_or_reparse_point(artifact_path):
        raise ArtifactIntegrityError(
            f"Refusing to load symlinked or reparse-point artifact: {artifact_path.name}"
        )

    resolved = artifact_path.resolve(strict=False)
    if not _is_within_root(resolved, allowed_roots):
        raise ArtifactIntegrityError(
            f"Artifact path escapes approved artifact directories: {artifact_path.name}"
        )

    if resolved.suffix.lower() not in allowed_serializers:
        raise ArtifactIntegrityError(
            f"Unsupported artifact serializer extension: {resolved.suffix!r}"
        )

    if not resolved.exists() or not resolved.is_file():
        raise ArtifactIntegrityError(f"Artifact file missing: {resolved.name}")

    actual_size = resolved.stat().st_size
    if actual_size <= 0:
        raise ArtifactIntegrityError(f"Artifact file is empty: {resolved.name}")
    if max_size_bytes is not None and actual_size > int(max_size_bytes):
        raise ArtifactIntegrityError(
            f"Artifact file exceeds maximum allowed size for {resolved.name}: {actual_size} > {max_size_bytes}"
        )
    if expected_size_bytes is not None and actual_size != int(expected_size_bytes):
        raise ArtifactIntegrityError(
            f"Artifact size mismatch for {resolved.name}: got {actual_size}, expected {expected_size_bytes}"
        )

    actual_sha = sha256_file(resolved)
    if actual_sha != expected_sha256:
        raise ArtifactIntegrityError(
            f"Artifact SHA-256 mismatch for {resolved.name}: got {actual_sha[:12]}..., expected {expected_sha256[:12]}..."
        )
    return resolved


def validate_feature_schema_match(
    artifact_features: Sequence[str],
    expected_features: Sequence[str],
    *,
    artifact_schema_version: str | None = None,
    expected_schema_version: str | None = None,
) -> None:
    """Enforce exact feature count, names, order, and optional schema version match."""
    art = list(artifact_features)
    exp = list(expected_features)
    if (
        expected_schema_version is not None
        and artifact_schema_version != expected_schema_version
    ):
        raise SchemaCompatibilityError(
            f"Schema version mismatch: got {artifact_schema_version!r}, expected {expected_schema_version!r}"
        )
    if len(art) != len(exp):
        raise SchemaCompatibilityError(
            f"Feature count mismatch: artifact has {len(art)}, expected {len(exp)}"
        )
    if art != exp:
        raise SchemaCompatibilityError(
            "Feature names or ordering do not match expected schema."
        )


def validate_probability_output(
    probs: Any, *, allow_multilabel: bool = False
) -> np.ndarray:
    """Validate prediction output finiteness, shape, and [0, 1] probability bounds."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.size == 0:
        raise RegistryError("Model returned empty prediction output.")
    if not np.all(np.isfinite(arr)):
        raise RegistryError("Model returned non-finite prediction output (NaN or Inf).")
    if bool((arr < -1e-6).any() or (arr > 1.0 + 1e-6).any()):
        raise RegistryError("Model returned probability output outside [0, 1].")
    if not allow_multilabel and arr.ndim > 2:
        raise RegistryError(f"Unexpected prediction output shape: {arr.shape}")
    return np.clip(arr, 0.0, 1.0)


def _is_licence_blocked_for_commercial(licence_status: str | None) -> bool:
    if not licence_status:
        return True
    upper = licence_status.upper()
    if upper in ("UNKNOWN", "MISSING", "PENDING", "NONE"):
        return True
    return any(tok in upper for tok in LICENCE_BLOCKED_TOKENS) or (
        "COMMERCIAL_OK" not in upper
        and "CC-BY-4.0" not in upper
        and "PUBLIC_DOMAIN" not in upper
        and "FIRST_PARTY_CODE" not in upper
        and "APACHE-2.0" not in upper
    )


def evaluate_deployment_eligibility(entry: dict[str, Any]) -> dict[str, Any]:
    """Separately evaluate technical, research, development, and commercial eligibility.

    Distinguishes binary integrity from semantic feature validity and commercial rights.
    Never infers commercial rights from dataset availability or matching SHA-256 alone.
    """
    status = str(entry.get("deployment_status", "PLANNED"))
    lic = entry.get("licensing_status")
    lic_upper = str(lic).upper() if lic else ""
    sem_val = str(entry.get("semantic_feature_validity", "UNSPECIFIED")).upper()
    sem_invalid = sem_val.startswith("INVALIDATED")
    explicit_blocked = entry.get("commercial_eligible") is False
    technical_ok = status in ("VALIDATED", "APPROVED", "ACTIVE", "CANDIDATE")
    blocked_commercial = _is_licence_blocked_for_commercial(lic)
    non_comm = "NON_COMMERCIAL" in lic_upper
    commercial_ok = (
        technical_ok
        and status in ("VALIDATED", "APPROVED", "ACTIVE")
        and not blocked_commercial
        and not non_comm
        and not sem_invalid
        and not explicit_blocked
    )
    if commercial_ok:
        block_reason = None
    elif sem_invalid or explicit_blocked:
        block_reason = str(
            entry.get("commercial_block_reason")
            or f"semantic_feature_validity={sem_val}"
        )
    else:
        block_reason = f"status={status}, licence={lic or 'MISSING'}"
    return {
        "model_id": entry.get("model_id"),
        "technical_available": technical_ok,
        "semantic_feature_validity": sem_val,
        "research_eligible": technical_ok and status != "QUARANTINED",
        "development_eligible": technical_ok
        and status not in ("QUARANTINED", "RETIRED")
        and not sem_invalid,
        "commercial_eligible": commercial_ok,
        "licensing_status": lic or "MISSING",
        "commercial_block_reason": block_reason,
    }


def _safe_load_bytes_to_model(canonical_path: Path, expected_sha256: str) -> Any:
    """Load verified file bytes to mitigate TOCTOU file-replacement races."""
    suffix = canonical_path.suffix.lower()
    raw_bytes = canonical_path.read_bytes()
    if hashlib.sha256(raw_bytes).hexdigest() != expected_sha256:
        raise ArtifactIntegrityError(
            f"TOCTOU integrity failure: {canonical_path.name} changed between check and load."
        )
    if suffix == ".joblib":
        import io

        return joblib.load(io.BytesIO(raw_bytes))
    if suffix == ".cbm":
        from catboost import CatBoostClassifier

        m = CatBoostClassifier()
        m.load_model(blob=raw_bytes)
        return m
    if suffix == ".ubj":
        import xgboost as xgb

        m = xgb.XGBClassifier()
        m.load_model(bytearray(raw_bytes))
        return m
    return json.loads(raw_bytes.decode("utf-8"))


def _public_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Strip internal filesystem paths and sensitive training internals for public API."""
    return {
        "model_id": entry.get("model_id"),
        "model_version": entry.get("model_version"),
        "capability": entry.get("capability", entry.get("model_family")),
        "model_family": entry.get("model_family"),
        "algorithm": entry.get("algorithm"),
        "ensemble_technique": entry.get("ensemble_technique"),
        "evaluation_protocol": entry.get("evaluation_protocol"),
        "api_serving_ready": entry.get("api_serving_ready"),
        "deployment_status": entry.get("deployment_status"),
        "licensing_status": entry.get("licensing_status"),
        "feature_schema_version": entry.get("feature_schema_version"),
        "validation_metrics": entry.get("validation_metrics"),
        "kind": entry.get("kind", "trained_ml_artifact"),
    }


def _read_cpc18_progress_snapshot() -> str:
    """Read CPC18 training progress dynamically (read-only) instead of hardcoding."""
    db_path = ML_ROOT / "experiments" / "issue08" / "optuna_cpc18.db"
    if not db_path.exists():
        return "snapshot_unavailable"
    info = inspect_optuna_sqlite_readonly(
        db_path, target_completed={"lgb": 20, "xgb": 15, "cb": 10}
    )
    if not info.get("integrity_ok"):
        return "db_check_unavailable"
    parts = []
    for key, tgt in (("lgb", 20), ("xgb", 15), ("cb", 10)):
        matched = next(
            (sd for sn, sd in info.get("studies", {}).items() if key in sn), None
        )
        done = int(matched["completed_trials"]) if matched else 0
        parts.append(f"{key}={done}/{tgt}")
    return ", ".join(parts)


def _static_capability_catalog(
    *, include_internal_progress: bool = False
) -> list[dict[str, Any]]:
    """Authoritative non-artifact capabilities co-listed read-only with trained artifacts."""
    cpc_entry: dict[str, Any] = {
        "model_id": "cpc18_individual_v1",
        "model_version": "1.0.0-paused",
        "capability": "individual_risky_choice",
        "kind": "research_training_paused",
        "deployment_status": "TRAINING_PAUSED",
        "feature_schema_version": "cpc18_combined_v1.0.0 (93 / ext 110)",
        "licensing_status": "CC-BY-4.0",
    }
    if include_internal_progress:
        cpc_entry["training_progress_snapshot"] = _read_cpc18_progress_snapshot()
    return [
        {
            "model_id": "risk_choice_v4_planned",
            "model_version": "4.0.0-planned",
            "capability": "aggregate_risk_prediction",
            "kind": "future_untrained_ml",
            "deployment_status": "PLANNED",
            "feature_schema_version": "risk_features_v4.0.0 (169)",
            "licensing_status": "BLOCKED_BY_CHOICES13K_COMMERCIAL_LICENCE",
        },
        cpc_entry,
        {
            "model_id": "hbd1_personalized_v2",
            "model_version": "2.0.0",
            "capability": "personalized_decision_prediction",
            "kind": "user_specific_postgresql_parameters",
            "deployment_status": "AWAITING_DATA",
            "feature_schema_version": "hbd1_v1 (12D)",
            "licensing_status": "FIRST_PARTY_CONSENT_REQUIRED",
        },
        {
            "model_id": "preference_learning_v2",
            "model_version": "2.0.0",
            "capability": "preference_learning",
            "kind": "user_specific_postgresql_parameters",
            "deployment_status": "AWAITING_DATA",
            "feature_schema_version": "hbd1_v1 (12D)",
            "licensing_status": "FIRST_PARTY_CONSENT_REQUIRED",
        },
        {
            "model_id": "adaptive_behavioural_learning_v2",
            "model_version": "2.0.0",
            "capability": "adaptive_behavioural_learning",
            "kind": "user_specific_postgresql_parameters",
            "deployment_status": "AWAITING_DATA",
            "feature_schema_version": "hbd1_v1 (12D)",
            "licensing_status": "FIRST_PARTY_CONSENT_REQUIRED",
        },
        {
            "model_id": "ipip_50_scoring",
            "model_version": "1.0.0",
            "capability": "personality_profiling",
            "kind": "deterministic_algorithm",
            "deployment_status": "ACTIVE",
            "feature_schema_version": "ipip_big5_50_goldberg_1992",
            "licensing_status": "PUBLIC_DOMAIN_IPIP_ORI_ORG",
        },
        {
            "model_id": "behavioural_change_mad",
            "model_version": "1.0.0",
            "capability": "behavioural_change_detection",
            "kind": "deterministic_algorithm",
            "deployment_status": "ACTIVE",
            "feature_schema_version": "scalar_history_min5",
            "licensing_status": "FIRST_PARTY_CODE",
        },
        {
            "model_id": "anomaly_detection_mad",
            "model_version": "1.0.0",
            "capability": "behavioural_anomaly_detection",
            "kind": "deterministic_algorithm",
            "deployment_status": "ACTIVE",
            "feature_schema_version": "scalar_history_min5",
            "licensing_status": "FIRST_PARTY_CODE",
        },
        {
            "model_id": "goemotions_multilabel_v1",
            "model_version": "1.0.0-planned",
            "capability": "text_emotion_classification",
            "kind": "future_untrained_ml",
            "deployment_status": "PLANNED",
            "feature_schema_version": "goemotions_norm_v1.0.0 (28 labels)",
            "licensing_status": "VERIFY_REDDIT_DATASET_TERMS",
        },
        *[
            {
                "model_id": f"roadmap_{cap}",
                "model_version": "0.0.0-contract",
                "capability": cap,
                "kind": "future_unimplemented_capability",
                "deployment_status": "AWAITING_DATA",
                "licensing_status": "FIRST_PARTY_CONSENT_REQUIRED",
            }
            for cap in (
                "memory_ranking",
                "task_completion",
                "goal_achievement",
                "productivity",
                "recommendation",
                "decision_satisfaction",
                "regret_prediction",
                "next_action_prediction",
            )
        ],
    ]


class LocalModelRegistry:
    """Thread-safe single authoritative registry with integrity verification, caching, and rollback."""

    def __init__(
        self,
        registry_path: str | Path = "artifacts/registry/model_registry.json",
        allowed_artifact_roots: Sequence[Path] | None = None,
        trusted_hashes: dict[str, str] | None = None,
    ):
        self.registry_path = resolve_path(registry_path)
        self.allowed_roots: tuple[Path, ...] = tuple(
            p.resolve(strict=False)
            for p in (allowed_artifact_roots or (ML_ROOT / "artifacts",))
        )
        # Separate immutable release hashes (cannot be bypassed by tampering adjacent JSON!)
        self._trusted_hashes: dict[str, str] = dict(trusted_hashes or {})
        self._lock = threading.RLock()
        self._xproc_lock_path = self.registry_path.with_suffix(".lock")
        # Bounded in-memory active object cache: maps model_id -> loaded estimator/bundle
        self._loaded_cache: dict[str, Any] = {}
        self._active_refs: dict[str, tuple[str, Any]] = {}
        self._cached_generation: int = 0
        self._load_counts: dict[str, int] = {}

    def _xproc_lock(self) -> ProcessLock:
        return ProcessLock(
            self._xproc_lock_path, run_id=f"registry:{self.registry_path.name}"
        )

    def _load_registry_data(self) -> dict[str, Any]:
        if not self.registry_path.exists():
            return {
                "generation": 0,
                "active_model_id": None,
                "previous_validated_model_id": None,
                "activation_history": [],
                "models": [],
            }
        data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        data.setdefault("generation", 0)
        data.setdefault("previous_validated_model_id", None)
        data.setdefault("activation_history", [])
        data.setdefault("models", [])
        return data

    def _save_registry_data(
        self, data: dict[str, Any], *, expected_generation: int | None = None
    ) -> int:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        with self._xproc_lock():
            current = self._load_registry_data()
            cur_gen = int(current.get("generation", 0))
            if expected_generation is not None and cur_gen != expected_generation:
                log_audit_event(
                    "registry_generation_conflict",
                    outcome="conflict",
                    component="registry",
                    level="WARNING",
                    generation=cur_gen,
                )
                raise RegistryError(
                    f"Registry generation conflict: expected {expected_generation}, found {cur_gen}."
                )
            new_gen = cur_gen + 1
            data["generation"] = new_gen
            atomic_write_json(self.registry_path, data)
            self._cached_generation = new_gen
            return new_gen

    def get_generation(self) -> int:
        with self._lock:
            return int(self._load_registry_data().get("generation", 0))

    def register(
        self, entry: dict[str, Any], *, allow_overwrite: bool = False
    ) -> dict[str, Any]:
        """Register a model entry without silently rewriting trusted checksums or duplicates."""
        model_id = str(entry.get("model_id", "")).strip()
        if not model_id:
            raise RegistryError("model_id is required.")
        status = str(entry.get("deployment_status", "CANDIDATE"))
        if status not in VALID_LIFECYCLE_STATES:
            raise LifecycleTransitionError(f"Invalid deployment_status: {status!r}")

        new_entry = dict(entry)
        new_entry.setdefault("registered_at_utc", utc_now_iso())

        with self._lock:
            data = self._load_registry_data()
            existing_ids = {m.get("model_id") for m in data["models"]}
            if model_id in existing_ids and not allow_overwrite:
                raise LifecycleTransitionError(
                    f"Duplicate model_id registration rejected: {model_id!r}"
                )
            # Require explicit trusted checksum when registering an artifact path
            if new_entry.get("artifact_path") and not new_entry.get(
                "artifact_checksum"
            ):
                raise ArtifactIntegrityError(
                    f"Trusted artifact_checksum is required when registering '{model_id}'."
                )
            data["models"] = [
                m for m in data["models"] if m.get("model_id") != model_id
            ]
            data["models"].append(new_entry)
            self._save_registry_data(data)
            return new_entry

    def list_models(self) -> list[dict[str, Any]]:
        """Return safe public entries (strips internal filesystem paths)."""
        with self._lock:
            return [
                _public_entry(m) for m in self._load_registry_data().get("models", [])
            ]

    def list_full_inventory(self) -> list[dict[str, Any]]:
        """Return unified authoritative inventory (trained artifacts + non-artifact capabilities)."""
        with self._lock:
            reg = self._load_registry_data()
            active_id = reg.get("active_model_id")
            items = []
            trained_caps: set[str] = set()
            for m in reg.get("models", []):
                pub = _public_entry(m)
                pub["is_active"] = m.get("model_id") == active_id
                cap = m.get("capability")
                if isinstance(cap, str) and cap:
                    trained_caps.add(cap)
                items.append(pub)
            # Omit superseded static placeholders once a trained artifact exists for that capability
            cap_aliases = {
                "individual_risky_choice": "individual_risky_choice_prediction"
            }
            for entry in _static_capability_catalog():
                ecap = str(entry.get("capability", ""))
                if ecap == "aggregate_risk_prediction":
                    # Always retain planned V4 alongside active/candidate V1-V3 entries
                    items.append(entry)
                    continue
                if ecap in trained_caps or cap_aliases.get(ecap, "") in trained_caps:
                    continue
                items.append(entry)
            return items

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        with self._lock:
            for m in self._load_registry_data().get("models", []):
                if m.get("model_id") == model_id:
                    return dict(m)
            return None

    def get_active_model_id(self) -> str | None:
        with self._lock:
            return self._load_registry_data().get("active_model_id")

    def verify_artifact_checksum(self, model_id: str) -> bool:
        m = self.get_model(model_id)
        if not m or not m.get("artifact_path") or not m.get("artifact_checksum"):
            return False
        try:
            verify_artifact_file(
                resolve_path(m["artifact_path"]),
                allowed_roots=self.allowed_roots,
                expected_sha256=m["artifact_checksum"],
                expected_size_bytes=m.get("artifact_size_bytes"),
            )
            return True
        except ArtifactIntegrityError:
            return False

    def transition_state(
        self, model_id: str, target_state: str, *, commercial_promotion: bool = False
    ) -> dict[str, Any]:
        """Enforce strict lifecycle state machine and commercial licence gating."""
        if target_state not in VALID_LIFECYCLE_STATES:
            raise LifecycleTransitionError(
                f"Unknown target lifecycle state: {target_state!r}"
            )
        with self._lock:
            data = self._load_registry_data()
            target = next(
                (m for m in data["models"] if m.get("model_id") == model_id), None
            )
            if target is None:
                raise RegistryError(f"Model not registered: {model_id!r}")
            cur = str(target.get("deployment_status", "CANDIDATE"))
            allowed = ALLOWED_TRANSITIONS.get(cur, frozenset())
            if target_state not in allowed:
                raise LifecycleTransitionError(
                    f"Invalid lifecycle transition for '{model_id}': {cur!r} -> {target_state!r}"
                )
            if (
                commercial_promotion
                and target_state == "ACTIVE"
                and _is_licence_blocked_for_commercial(target.get("licensing_status"))
            ):
                raise LifecycleTransitionError(
                    f"Commercial promotion blocked by licence status: {target.get('licensing_status')!r}"
                )
            target["deployment_status"] = target_state
            target["updated_at_utc"] = utc_now_iso()
            self._save_registry_data(data)
            return dict(target)

    def load_verified_artifact(
        self,
        model_id: str,
        *,
        expected_features: Sequence[str] | None = None,
        expected_schema_version: str | None = None,
        use_cache: bool = True,
    ) -> Any:
        """Load a registered artifact once per worker with pre-deserialization integrity checks."""
        with self._lock:
            if use_cache and model_id in self._loaded_cache:
                return self._loaded_cache[model_id]

            entry = self.get_model(model_id)
            if entry is None:
                raise RegistryError(f"Model not found in registry: {model_id!r}")
            art_rel = entry.get("artifact_path")
            if not art_rel:
                raise ArtifactIntegrityError(
                    f"Model '{model_id}' has no serialized artifact path."
                )

            expected_sha = self._trusted_hashes.get(model_id) or entry.get(
                "artifact_checksum"
            )
            if (
                model_id in self._trusted_hashes
                and entry.get("artifact_checksum") != self._trusted_hashes[model_id]
            ):
                METRICS.record_ml_error("integrity")
                log_audit_event(
                    "model_integrity_failure",
                    outcome="rejected",
                    component="registry",
                    level="CRITICAL",
                    model_id=model_id,
                    error_code="MODEL_INTEGRITY_ERROR",
                )
                raise ArtifactIntegrityError(
                    f"Registry metadata hash for '{model_id}' conflicts with immutable trusted hash."
                )

            try:
                canonical = verify_artifact_file(
                    resolve_path(art_rel),
                    allowed_roots=self.allowed_roots,
                    expected_sha256=expected_sha,
                    expected_size_bytes=entry.get("artifact_size_bytes"),
                )
                obj = _safe_load_bytes_to_model(canonical, str(expected_sha))
            except ArtifactIntegrityError:
                METRICS.record_ml_error("integrity")
                log_audit_event(
                    "model_integrity_failure",
                    outcome="rejected",
                    component="registry",
                    level="CRITICAL",
                    model_id=model_id,
                    error_code="MODEL_INTEGRITY_ERROR",
                )
                raise

            if (
                expected_features is not None
                and isinstance(obj, dict)
                and "feature_columns" in obj
            ):
                try:
                    validate_feature_schema_match(
                        obj["feature_columns"],
                        expected_features,
                        artifact_schema_version=entry.get("feature_schema_version"),
                        expected_schema_version=expected_schema_version,
                    )
                except SchemaCompatibilityError:
                    METRICS.record_ml_error("schema_mismatch")
                    log_event(
                        "model_schema_mismatch",
                        level="ERROR",
                        component="registry",
                        model_id=model_id,
                        error_code="SCHEMA_MISMATCH",
                    )
                    raise

            self._load_counts[model_id] = self._load_counts.get(model_id, 0) + 1
            if use_cache:
                self._loaded_cache[model_id] = obj
            return obj

    def get_load_count(self, model_id: str) -> int:
        with self._lock:
            return self._load_counts.get(model_id, 0)

    def activate_candidate(
        self,
        model_id: str,
        *,
        smoke_fn: Callable[[Any], Any],
        expected_features: Sequence[str] | None = None,
        expected_schema_version: str | None = None,
        commercial_promotion: bool = False,
        capability: str = "aggregate_risk_prediction",
    ) -> dict[str, Any]:
        """Atomically activate a verified candidate after isolated load + smoke prediction.

        If ANY check or smoke test fails, the previous active model remains untouched.
        """
        entry = self.get_model(model_id)
        if entry is None:
            raise RegistryError(f"Candidate not registered: {model_id!r}")
        status = str(entry.get("deployment_status", ""))
        if status in (
            "PLANNED",
            "AWAITING_DATA",
            "TRAINING_PAUSED",
            "QUARANTINED",
            "RETIRED",
        ):
            raise LifecycleTransitionError(
                f"Cannot activate model '{model_id}' in state {status!r}."
            )
        if commercial_promotion and _is_licence_blocked_for_commercial(
            entry.get("licensing_status")
        ):
            raise LifecycleTransitionError(
                f"Cannot commercially promote '{model_id}': licence status={entry.get('licensing_status')!r}"
            )

        # Load & smoke-test in ISOLATION outside the global inference path
        candidate_obj = self.load_verified_artifact(
            model_id,
            expected_features=expected_features,
            expected_schema_version=expected_schema_version,
            use_cache=False,
        )
        raw_out = smoke_fn(candidate_obj)
        validate_probability_output(raw_out)

        # Atomic pointer swap under lock with optimistic generation check
        with self._lock:
            data = self._load_registry_data()
            expected_gen = int(data.get("generation", 0))
            prev_id = data.get("active_model_id")
            if prev_id and prev_id != model_id:
                data["previous_validated_model_id"] = prev_id
            data["active_model_id"] = model_id
            data["activation_history"].append(
                {
                    "timestamp_utc": utc_now_iso(),
                    "action": "activate",
                    "capability": capability,
                    "from_model_id": prev_id,
                    "to_model_id": model_id,
                }
            )
            new_gen = self._save_registry_data(data, expected_generation=expected_gen)
            self._loaded_cache[model_id] = candidate_obj
            self._active_refs[capability] = (model_id, candidate_obj)
            log_audit_event(
                "model_activated",
                outcome="success",
                component="registry",
                model_id=model_id,
                from_model_id=prev_id,
                to_model_id=model_id,
                capability=capability,
                generation=new_gen,
            )
            return {
                "activated": True,
                "active_model_id": model_id,
                "previous_model_id": prev_id,
                "generation": new_gen,
            }

    def is_cache_stale(self) -> bool:
        """True iff another process has persisted a newer registry generation on disk."""
        with self._lock:
            return self.get_generation() > self._cached_generation

    def rollback(
        self,
        *,
        target_model_id: str | None = None,
        smoke_fn: Callable[[Any], Any],
        expected_features: Sequence[str] | None = None,
        capability: str = "aggregate_risk_prediction",
    ) -> dict[str, Any]:
        """Safely roll back to `target_model_id` (or `previous_validated_model_id`)."""
        with self._lock:
            data = self._load_registry_data()
            target = target_model_id or data.get("previous_validated_model_id")
            if not target:
                raise RegistryError(
                    "No previous validated model available for rollback."
                )
        res = self.activate_candidate(
            target,
            smoke_fn=smoke_fn,
            expected_features=expected_features,
            commercial_promotion=False,
            capability=capability,
        )
        log_audit_event(
            "model_rolled_back",
            outcome="success",
            component="registry",
            model_id=target,
            capability=capability,
            generation=res.get("generation"),
        )
        return res

    def get_active_loaded(
        self, capability: str = "aggregate_risk_prediction"
    ) -> tuple[str, Any] | None:
        with self._lock:
            return self._active_refs.get(capability)

    def release_cache(self) -> None:
        """Release cached model references on application shutdown."""
        with self._lock:
            self._loaded_cache.clear()
            self._active_refs.clear()

    def set_active(self, model_id: str) -> bool:
        """Backward-compatible guarded setter (rejects missing/corrupted/untrained entries)."""
        entry = self.get_model(model_id)
        if entry is None:
            return False
        if entry.get("deployment_status") in (
            "PLANNED",
            "AWAITING_DATA",
            "TRAINING_PAUSED",
            "QUARANTINED",
            "RETIRED",
        ):
            raise LifecycleTransitionError(
                f"Cannot set active model in state {entry.get('deployment_status')!r}"
            )
        if entry.get("artifact_path") and not self.verify_artifact_checksum(model_id):
            raise ArtifactIntegrityError(
                f"Cannot set active model '{model_id}': checksum verification failed."
            )
        with self._lock:
            data = self._load_registry_data()
            data["previous_validated_model_id"] = data.get("active_model_id")
            data["active_model_id"] = model_id
            self._save_registry_data(data)
            return True

    @staticmethod
    def load_release_manifest(
        manifest_path: str | Path = "configs/model_release_manifest.json",
    ) -> dict[str, Any]:
        """Load the tracked authoritative release metadata manifest (no binaries or secrets)."""
        p = resolve_path(manifest_path)
        if not p.exists():
            raise RegistryError(f"Release manifest not found: {p.name}")
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("models"), list):
            raise RegistryError("Release manifest has invalid structure.")
        return data

    @classmethod
    def load_trusted_release_hashes(
        cls,
        manifest_path: str | Path = "configs/model_release_manifest.json",
    ) -> dict[str, str]:
        """Return immutable {model_id: sha256} map strictly from the tracked release manifest."""
        data = cls.load_release_manifest(manifest_path)
        hashes: dict[str, str] = {}
        for m in data["models"]:
            mid = str(m.get("model_id", "")).strip()
            sha = str(m.get("artifact_checksum", "")).strip()
            if mid and len(sha) >= 16:
                hashes[mid] = sha
        return hashes

    def rebuild_from_release_manifest(
        self,
        manifest_path: str | Path = "configs/model_release_manifest.json",
        *,
        artifact_root: Path | None = None,
    ) -> dict[str, Any]:
        """Deterministically reconstruct registry metadata from the tracked release manifest.

        Never computes or trusts checksums from arbitrary local files and never sets
        `active_model_id` unless the artifact exists and matches its trusted release SHA-256.
        """
        manifest = self.load_release_manifest(manifest_path)
        base_root = (artifact_root or ML_ROOT).resolve(strict=False)
        rebuilt_models: list[dict[str, Any]] = []
        available_ids: set[str] = set()
        missing_ids: list[str] = []
        mismatch_ids: list[str] = []

        for raw in manifest["models"]:
            entry = dict(raw)
            mid = str(entry.get("model_id", "")).strip()
            rel_path = entry.get("artifact_path")
            expected_sha = entry.get("artifact_checksum")
            expected_size = entry.get("artifact_size_bytes")
            if not mid or not rel_path or not expected_sha:
                raise RegistryError(f"Incomplete release manifest entry for {mid!r}.")
            target_path = base_root / str(rel_path)
            try:
                verify_artifact_file(
                    target_path,
                    allowed_roots=self.allowed_roots,
                    expected_sha256=str(expected_sha),
                    expected_size_bytes=int(expected_size)
                    if expected_size is not None
                    else None,
                    allowed_serializers=ALLOWED_SERIALIZERS | {".safetensors"},
                )
                entry["artifact_available"] = True
                available_ids.add(mid)
            except ArtifactIntegrityError as exc:
                entry["artifact_available"] = False
                if "missing" in str(exc).lower():
                    missing_ids.append(mid)
                else:
                    mismatch_ids.append(mid)
            entry.setdefault("registered_at_utc", utc_now_iso())
            rebuilt_models.append(entry)

        desired_active = manifest.get("active_model_id")
        active_id = desired_active if desired_active in available_ids else None
        payload = {
            "active_model_id": active_id,
            "previous_validated_model_id": None,
            "activation_history": [],
            "models": rebuilt_models,
        }
        with self._lock:
            self._trusted_hashes = {
                str(m["model_id"]): str(m["artifact_checksum"]) for m in rebuilt_models
            }
            gen = self._save_registry_data(payload)
        return {
            "generation": gen,
            "active_model_id": active_id,
            "available_count": len(available_ids),
            "missing_ids": missing_ids,
            "mismatch_ids": mismatch_ids,
        }
