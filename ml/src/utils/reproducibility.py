"""Reproducibility, hashing, atomic IO, and environment inspection helpers."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic random seeds for Python and NumPy."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_safe_cpu_threads(max_threads: int = 12, reserve_threads: int = 2) -> int:
    """Return a safe number of CPU threads reserving at least `reserve_threads`."""
    total = os.cpu_count() or 4
    available = max(1, total - reserve_threads)
    return max(1, min(max_threads, available))


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def atomic_write_bytes(target_path: str | Path, data: bytes) -> None:
    """Atomically write bytes to target_path using a temp file in the same directory."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def atomic_write_text(
    target_path: str | Path, text: str, encoding: str = "utf-8"
) -> None:
    """Atomically write UTF-8 text to target_path."""
    atomic_write_bytes(target_path, text.encode(encoding))


def atomic_write_json(target_path: str | Path, payload: Any, indent: int = 2) -> None:
    """Atomically write JSON payload to target_path."""
    text = json.dumps(payload, indent=indent, sort_keys=False, default=str)
    atomic_write_text(target_path, text)


def collect_environment_info() -> dict[str, Any]:
    """Collect runtime Python, hardware, and library version metadata."""
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(Path.cwd())
    packages: dict[str, str] = {}
    for pkg in [
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "xgboost",
        "lightgbm",
        "catboost",
        "optuna",
        "matplotlib",
        "seaborn",
        "shap",
        "joblib",
        "pydantic",
        "yaml",
        "requests",
        "pyarrow",
        "fastapi",
        "uvicorn",
        "pytest",
    ]:
        try:
            mod = __import__(pkg)
            packages[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            packages[pkg] = "not_installed"

    return {
        "timestamp_utc": utc_now_iso(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "packages": packages,
    }
