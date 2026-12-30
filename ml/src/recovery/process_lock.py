"""Cross-process experiment lock with PID-reuse protection and stale-lock recovery.

Never removes a lock owned by a live, verified process.
"""

from __future__ import annotations

import json
import os
import socket
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import psutil

from src.recovery.integrity import load_json_verified


class ProcessLockError(RuntimeError):
    """Raised when an experiment lock is actively held by another running process."""


@dataclass(frozen=True)
class LockRecord:
    run_id: str
    pid: int
    pid_create_time: float
    hostname: str
    acquired_at_utc: str


def _current_pid_create_time(pid: int) -> float:
    try:
        return round(float(psutil.Process(pid).create_time()), 3)
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        return 0.0


def _is_lock_owner_alive(record: LockRecord) -> bool:
    """True iff the exact same process (matching hostname, PID, AND create_time) is alive.

    Protects against PID reuse across restarts or crashed processes.
    """
    if record.hostname != socket.gethostname():
        # Cannot inspect a remote host's PID table; fail closed to stay safe
        return True
    if not psutil.pid_exists(record.pid):
        return False
    try:
        proc = psutil.Process(record.pid)
        if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
            return False
        actual_ct = round(float(proc.create_time()), 3)
        # Allow tiny float tolerance (<= 1.0s) for OS clock granularity
        return not (
            record.pid_create_time > 0.0
            and abs(actual_ct - record.pid_create_time) > 1.0
        )
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


class ProcessLock:
    """Exclusive cross-process lock file using atomic O_CREAT|O_EXCL semantics."""

    def __init__(self, lock_path: Path, run_id: str) -> None:
        self.lock_path = Path(lock_path)
        self.run_id = run_id
        self._held = False
        self._record: LockRecord | None = None

    def acquire(self) -> LockRecord:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        now_pid = os.getpid()
        rec = LockRecord(
            run_id=self.run_id,
            pid=now_pid,
            pid_create_time=_current_pid_create_time(now_pid),
            hostname=socket.gethostname(),
            acquired_at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        payload = json.dumps(asdict(rec), indent=2).encode("utf-8")

        for _attempt in range(2):
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(fd, payload)
                    os.fsync(fd)
                finally:
                    os.close(fd)
                self._held = True
                self._record = rec
                return rec
            except FileExistsError:
                existing = self._read_existing()
                if existing is not None and _is_lock_owner_alive(existing):
                    raise ProcessLockError(
                        f"Experiment '{self.run_id}' is already locked by active process "
                        f"pid={existing.pid} host={existing.hostname} run_id={existing.run_id} "
                        f"acquired={existing.acquired_at_utc}"
                    ) from None
                # Lock is stale (dead process or reused PID) -> safely replace
                try:
                    self.lock_path.unlink()
                except FileNotFoundError:
                    pass
                time.sleep(0.05)

        raise ProcessLockError(
            f"Failed to acquire lock at {self.lock_path} after stale cleanup"
        )

    def _read_existing(self) -> LockRecord | None:
        try:
            data = load_json_verified(self.lock_path)
            return LockRecord(
                run_id=str(data["run_id"]),
                pid=int(data["pid"]),
                pid_create_time=float(data["pid_create_time"]),
                hostname=str(data["hostname"]),
                acquired_at_utc=str(data["acquired_at_utc"]),
            )
        except (OSError, ValueError, KeyError, TypeError):
            # Corrupted/empty lock file treated as stale only if older than 5s
            try:
                age = time.time() - self.lock_path.stat().st_mtime
                if age < 5.0:
                    raise ProcessLockError(
                        f"Unreadable fresh lock file at {self.lock_path}"
                    )
            except FileNotFoundError:
                pass
            return None

    def release(self) -> None:
        if not self._held:
            return
        try:
            existing = self._read_existing()
            if (
                existing is not None
                and existing.pid == os.getpid()
                and existing.run_id == self.run_id
            ):
                self.lock_path.unlink(missing_ok=True)
        finally:
            self._held = False
            self._record = None

    def __enter__(self) -> LockRecord:
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        self.release()
