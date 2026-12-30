"""Atomic checkpoint persistence, SHA-256 checks, prediction validation, and read-only DB inspection."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np


class RecoveryIntegrityError(RuntimeError):
    """Raised when checkpoint validation, atomic persistence, or integrity verification fails."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(payload: Any) -> str:
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return sha256_bytes(raw)


def _fsync_file(f: Any) -> None:
    f.flush()
    try:
        os.fsync(f.fileno())
    except OSError:
        # Some virtual/network filesystems do not support fsync on regular descriptors
        pass


def atomic_write_bytes(
    dest: Path,
    data: bytes,
    validator: Callable[[Path], None] | None = None,
    keep_backup: bool = True,
) -> str:
    """Write bytes atomically: tmp -> flush -> fsync -> validate -> sha256 -> replace.

    Preserves the last known-good destination file as `<name>.bak` on overwrite so
    interrupted writes never corrupt valid artifacts.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    bak = dest.with_name(f"{dest.name}.bak")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            _fsync_file(f)

        if tmp.stat().st_size != len(data):
            raise RecoveryIntegrityError(f"Truncated temporary write for {dest.name}")

        if validator is not None:
            validator(tmp)

        digest = sha256_file(tmp)

        if keep_backup and dest.exists():
            try:
                shutil.copy2(dest, bak)
            except OSError:
                pass

        os.replace(tmp, dest)
        return digest
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def atomic_write_json(
    dest: Path,
    payload: Any,
    keep_backup: bool = True,
) -> str:
    encoded = json.dumps(payload, indent=2, default=str).encode("utf-8")

    def _validate_json(p: Path) -> None:
        raw = p.read_text(encoding="utf-8")
        if not raw.strip():
            raise RecoveryIntegrityError(f"Empty JSON temp file: {p.name}")
        json.loads(raw)

    return atomic_write_bytes(
        dest, encoded, validator=_validate_json, keep_backup=keep_backup
    )


def atomic_save_npy(
    dest: Path,
    array: np.ndarray,
    expected_len: int | None = None,
    prob_bounds: tuple[float, float] | None = (0.0, 1.0),
    keep_backup: bool = True,
) -> str:
    """Atomically save a NumPy array after validating finiteness, length, and bounds."""
    arr = np.asarray(array)
    if expected_len is not None and len(arr) != expected_len:
        raise RecoveryIntegrityError(
            f"Array length mismatch for {dest.name}: {len(arr)} != {expected_len}"
        )
    if not np.all(np.isfinite(arr)):
        raise RecoveryIntegrityError(f"Non-finite values in array for {dest.name}")
    if prob_bounds is not None:
        lo, hi = prob_bounds
        if bool((arr < lo).any() or (arr > hi).any()):
            raise RecoveryIntegrityError(f"Values out of [{lo}, {hi}] in {dest.name}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp.npy")
    bak = dest.with_name(f"{dest.name}.bak")
    try:
        with tmp.open("wb") as f:
            np.save(f, arr)
            _fsync_file(f)

        reloaded = np.load(tmp)
        if reloaded.shape != arr.shape or not np.all(np.isfinite(reloaded)):
            raise RecoveryIntegrityError(f"Reload validation failed for {dest.name}")
        digest = sha256_file(tmp)

        if keep_backup and dest.exists():
            try:
                shutil.copy2(dest, bak)
            except OSError:
                pass
        os.replace(tmp, dest)
        return digest
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def load_json_verified(
    path: Path, expected_sha256: str | None = None
) -> dict[str, Any]:
    """Load JSON safely, rejecting empty, truncated, invalid, or checksum-mismatched files."""
    if not path.exists():
        raise RecoveryIntegrityError(f"JSON file missing: {path}")
    if path.stat().st_size == 0:
        raise RecoveryIntegrityError(f"JSON file is empty: {path}")
    if expected_sha256 is not None:
        actual = sha256_file(path)
        if actual != expected_sha256:
            raise RecoveryIntegrityError(
                f"Checksum mismatch for {path.name}: got {actual[:12]}..., expected {expected_sha256[:12]}..."
            )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RecoveryIntegrityError(
            f"Corrupted or truncated JSON in {path.name}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise RecoveryIntegrityError(f"Expected JSON object in {path.name}")
    return data


def validate_prediction_npy(
    path: Path,
    expected_len: int | None = None,
    prob_bounds: tuple[float, float] = (0.0, 1.0),
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate a saved prediction `.npy` array without trusting its filename."""
    result: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "valid": False,
        "errors": [],
    }
    if not path.exists():
        result["errors"].append("file_missing")
        return result
    if path.stat().st_size == 0:
        result["errors"].append("file_empty")
        return result

    try:
        actual_sha = sha256_file(path)
        result["sha256"] = actual_sha
        if expected_sha256 is not None and actual_sha != expected_sha256:
            result["errors"].append("checksum_mismatch")
            return result

        arr = np.load(path, allow_pickle=False)
        result["shape"] = list(arr.shape)
        result["dtype"] = str(arr.dtype)

        if arr.ndim != 1:
            result["errors"].append(f"expected_1d_got_{arr.ndim}d")
        if expected_len is not None and len(arr) != expected_len:
            result["errors"].append(f"length_mismatch_{len(arr)}_vs_{expected_len}")
        if not np.all(np.isfinite(arr)):
            result["errors"].append("contains_nan_or_inf")
        else:
            lo, hi = float(np.min(arr)), float(np.max(arr))
            result["min"] = lo
            result["max"] = hi
            if lo < prob_bounds[0] - 1e-6 or hi > prob_bounds[1] + 1e-6:
                result["errors"].append(f"out_of_bounds_[{lo:.4f},{hi:.4f}]")
    except (OSError, ValueError, EOFError, TypeError) as exc:
        result["errors"].append(f"load_error:{type(exc).__name__}")
        return result

    result["valid"] = len(result["errors"]) == 0
    return result


def inspect_optuna_sqlite_readonly(
    db_path: Path,
    target_completed: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Read-only inspection of an Optuna SQLite database using URI `mode=ro`.

    NEVER modifies tables, studies, directions, or trial records.
    """
    report: dict[str, Any] = {
        "db_path": str(db_path),
        "exists": db_path.exists(),
        "integrity_ok": False,
        "studies": {},
        "errors": [],
    }
    if not db_path.exists():
        report["errors"].append("db_missing")
        return report

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        cur = conn.cursor()
        chk = cur.execute("PRAGMA integrity_check;").fetchall()
        report["integrity_ok"] = chk == [("ok",)]
        if not report["integrity_ok"]:
            report["errors"].append(f"integrity_check_failed:{chk}")

        targets = target_completed or {}
        for study_name, study_id in cur.execute(
            "SELECT study_name, study_id FROM studies ORDER BY study_id"
        ).fetchall():
            dir_row = cur.execute(
                "SELECT direction FROM study_directions WHERE study_id=? ORDER BY objective LIMIT 1",
                (study_id,),
            ).fetchone()
            direction = str(dir_row[0]) if dir_row else "UNKNOWN"

            counts_raw = dict(
                cur.execute(
                    "SELECT state, COUNT(*) FROM trials WHERE study_id=? GROUP BY state",
                    (study_id,),
                ).fetchall()
            )
            completed = int(counts_raw.get("COMPLETE", 0))
            failed = int(counts_raw.get("FAIL", 0))
            pruned = int(counts_raw.get("PRUNED", 0))
            running = int(counts_raw.get("RUNNING", 0))
            waiting = int(counts_raw.get("WAITING", 0))

            # Count unique parameter signatures across COMPLETE trials (distinguish duplicate re-samples)
            unique_param_sigs: set[tuple[tuple[str, float], ...]] = set()
            if completed > 0:
                comp_ids = [
                    r[0]
                    for r in cur.execute(
                        "SELECT trial_id FROM trials WHERE study_id=? AND state='COMPLETE'",
                        (study_id,),
                    ).fetchall()
                ]
                for tid in comp_ids:
                    ps = tuple(
                        sorted(
                            cur.execute(
                                "SELECT param_name, param_value FROM trial_params WHERE trial_id=?",
                                (tid,),
                            ).fetchall()
                        )
                    )
                    unique_param_sigs.add(ps)
            unique_completed = len(unique_param_sigs)
            duplicate_completed = max(0, completed - unique_completed)

            best_val = None
            best_trial_num = None
            if completed > 0:
                order_sql = "ASC" if direction == "MINIMIZE" else "DESC"
                brow = cur.execute(
                    f"""
                    SELECT t.number, v.value
                    FROM trials t
                    JOIN trial_values v ON t.trial_id = v.trial_id
                    WHERE t.study_id = ? AND t.state = 'COMPLETE'
                    ORDER BY v.value {order_sql}
                    LIMIT 1
                    """,
                    (study_id,),
                ).fetchone()
                if brow:
                    best_trial_num = int(brow[0])
                    best_val = float(brow[1])

            # Match study target by prefix/substring key if provided
            target = None
            for key, tgt in targets.items():
                if key == study_name or key in study_name:
                    target = int(tgt)
                    break

            remaining = max(0, target - completed) if target is not None else None
            report["studies"][study_name] = {
                "study_id": int(study_id),
                "direction": direction,
                "completed_trials": completed,
                "unique_completed_trials": unique_completed,
                "duplicate_completed_trials": duplicate_completed,
                "failed_trials": failed,
                "pruned_trials": pruned,
                "running_trials": running,
                "waiting_trials": waiting,
                "target_completed_trials": target,
                "remaining_successful_trials": remaining,
                "best_trial": best_trial_num,
                "best_validation_metric": round(best_val, 6)
                if best_val is not None
                else None,
            }
    except sqlite3.Error as exc:
        report["errors"].append(f"sqlite_error:{type(exc).__name__}:{exc}")
    finally:
        if conn is not None:
            conn.close()
    return report
