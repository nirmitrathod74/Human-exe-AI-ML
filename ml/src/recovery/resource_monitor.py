"""Read-only runtime resource & environment safety checks (Issue 01).

Never modifies operating system settings, power profiles, or GPU drivers.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import psutil


def check_disk_space(path: Path, min_free_gb: float = 2.0) -> dict[str, Any]:
    target = path if path.exists() else path.parent
    while not target.exists() and target != target.parent:
        target = target.parent
    usage = shutil.disk_usage(str(target))
    free_gb = usage.free / (1024**3)
    return {
        "check": "disk_space",
        "path": str(target),
        "free_gb": round(free_gb, 2),
        "min_required_gb": min_free_gb,
        "ok": free_gb >= min_free_gb,
        "remediation": None
        if free_gb >= min_free_gb
        else f"Free at least {min_free_gb:.1f} GB on {target}",
    }


def check_ram(min_available_gb: float = 1.5) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    avail_gb = vm.available / (1024**3)
    total_gb = vm.total / (1024**3)
    return {
        "check": "ram",
        "total_gb": round(total_gb, 2),
        "available_gb": round(avail_gb, 2),
        "min_required_gb": min_available_gb,
        "ok": avail_gb >= min_available_gb,
        "remediation": None
        if avail_gb >= min_available_gb
        else "Close heavy background apps or reduce batch/thread count",
    }


def check_directory_writable(path: Path) -> dict[str, Any]:
    exists = path.exists()
    check_target = path if exists else path.parent
    writable = os.access(str(check_target), os.W_OK)
    return {
        "check": "checkpoint_dir_permissions",
        "path": str(path),
        "exists": exists,
        "writable": writable,
        "ok": writable,
        "remediation": None
        if writable
        else f"Ensure current user has write permission on {check_target}",
    }


def check_sqlite_readonly(db_path: Path) -> dict[str, Any]:
    if not db_path.exists():
        return {
            "check": "optuna_db_access",
            "path": str(db_path),
            "ok": False,
            "reason": "db_missing",
        }
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=3.0)
        try:
            res = conn.execute("PRAGMA quick_check;").fetchall()
            ok = res == [("ok",)]
        finally:
            conn.close()
        return {
            "check": "optuna_db_access",
            "path": str(db_path),
            "ok": ok,
            "quick_check": str(res),
        }
    except sqlite3.Error as exc:
        return {
            "check": "optuna_db_access",
            "path": str(db_path),
            "ok": False,
            "reason": f"{type(exc).__name__}:{exc}",
            "remediation": "Ensure no other process holds an exclusive SQLite lock",
        }


def run_resource_checks(
    checkpoint_dir: Path,
    db_path: Path | None = None,
    min_free_gb: float = 2.0,
    min_ram_gb: float = 1.5,
) -> dict[str, Any]:
    checks = [
        check_disk_space(checkpoint_dir, min_free_gb=min_free_gb),
        check_ram(min_available_gb=min_ram_gb),
        check_directory_writable(checkpoint_dir),
    ]
    if db_path is not None:
        checks.append(check_sqlite_readonly(db_path))
    return {
        "all_ok": all(c.get("ok", False) for c in checks),
        "checks": checks,
    }
