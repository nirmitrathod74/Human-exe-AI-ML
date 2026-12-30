"""Idempotent, pinned-commit downloader for the Choices13K dataset.

Discovers the official repository default branch and latest commit SHA via the
GitHub REST API, downloads required files atomically over HTTPS with retry and
exponential backoff, verifies content is not an HTML error page, and records
SHA-256 checksums, sizes, timestamps, and source URLs in a manifest.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import requests

from src.utils.config import load_yaml, resolve_path
from src.utils.logging_utils import get_logger
from src.utils.reproducibility import (
    atomic_write_bytes,
    atomic_write_json,
    sha256_file,
    utc_now_iso,
)

logger = get_logger("human_exe_ml.download")


def _looks_like_html(content: bytes) -> bool:
    """Detect HTML error pages masquerading as CSV/JSON."""
    prefix = content[:512].lstrip().lower()
    return (
        prefix.startswith((b"<!doctype html", b"<html"))
        or b"<head>" in prefix[:256]
        or b"<body" in prefix[:256]
    )


def _request_with_retry(
    url: str,
    timeout: int = 60,
    max_retries: int = 4,
    backoff_base: float = 2.0,
    user_agent: str = "HUMAN.EXE-ML-Pipeline/1.0",
) -> requests.Response:
    """Execute HTTPS GET with exponential backoff retry."""
    headers = {"User-Agent": user_agent, "Accept": "*/*"}
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = backoff_base**attempt
                logger.warning(
                    "HTTP %s for %s (attempt %d/%d). Retrying in %.1fs...",
                    resp.status_code,
                    url,
                    attempt,
                    max_retries,
                    wait,
                )
                time.sleep(wait)
                continue
            resp.raise_for_status()
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_retries:
                wait = backoff_base**attempt
                logger.warning(
                    "Request error for %s (attempt %d/%d): %s. Retrying in %.1fs...",
                    url,
                    attempt,
                    max_retries,
                    exc,
                    wait,
                )
                time.sleep(wait)
    raise RuntimeError(
        f"Failed to fetch {url} after {max_retries} attempts: {last_exc}"
    )


def discover_pinned_revision(
    owner: str,
    repo: str,
    timeout: int = 30,
    user_agent: str = "HUMAN.EXE-ML-Pipeline/1.0",
) -> tuple[str, str, dict[str, Any]]:
    """Discover the repository's default branch, latest commit SHA, and license metadata."""
    repo_url = f"https://api.github.com/repos/{owner}/{repo}"
    resp = _request_with_retry(repo_url, timeout=timeout, user_agent=user_agent)
    repo_meta = resp.json()
    default_branch = repo_meta.get("default_branch")
    if not default_branch:
        raise RuntimeError(f"Could not determine default_branch for {owner}/{repo}")

    branch_url = (
        f"https://api.github.com/repos/{owner}/{repo}/branches/{default_branch}"
    )
    b_resp = _request_with_retry(branch_url, timeout=timeout, user_agent=user_agent)
    branch_meta = b_resp.json()
    commit_sha = branch_meta.get("commit", {}).get("sha")
    if not commit_sha:
        raise RuntimeError(
            f"Could not determine commit SHA for {owner}/{repo}@{default_branch}"
        )

    license_info = repo_meta.get("license") or {}
    return (
        default_branch,
        commit_sha,
        {
            "repo_full_name": repo_meta.get("full_name", f"{owner}/{repo}"),
            "html_url": repo_meta.get("html_url", f"https://github.com/{owner}/{repo}"),
            "description": repo_meta.get("description"),
            "default_branch": default_branch,
            "commit_sha": commit_sha,
            "license_spdx": license_info.get("spdx_id"),
            "license_name": license_info.get("name"),
            "pushed_at": repo_meta.get("pushed_at"),
        },
    )


def _validate_downloaded_content(filename: str, content: bytes) -> None:
    """Validate that downloaded bytes are non-empty and match expected format."""
    if len(content) < 10:
        raise ValueError(
            f"Downloaded file {filename} is unexpectedly small ({len(content)} bytes)."
        )

    lower = filename.lower()
    if not lower.endswith(".md") and _looks_like_html(content):
        raise ValueError(
            f"Downloaded file {filename} appears to be an HTML error page, not raw data."
        )

    if lower.endswith(".json"):
        parsed = json.loads(content.decode("utf-8"))
        if not isinstance(parsed, (dict, list)) or len(parsed) == 0:
            raise ValueError(f"JSON file {filename} is empty or unexpected type.")
    elif lower.endswith(".csv"):
        text_head = content[:4096].decode("utf-8", errors="replace")
        first_line = text_head.splitlines()[0] if text_head.splitlines() else ""
        if "," not in first_line:
            raise ValueError(
                f"CSV file {filename} header does not contain commas: {first_line!r}"
            )


def _validate_existing_file(path: Path) -> bool:
    """Check whether an existing raw file is valid and non-corrupted."""
    if not path.exists() or path.stat().st_size < 10:
        return False
    try:
        data = path.read_bytes()
        _validate_downloaded_content(path.name, data)
        return True
    except (OSError, ValueError):
        return False


def download_choices13k(
    config_path: str | Path = "configs/data.yaml", force: bool = False
) -> dict[str, Any]:
    """Download Choices13K files idempotently from a pinned GitHub commit."""
    cfg = load_yaml(config_path)
    ds_cfg = cfg["dataset"]
    dl_cfg = cfg["download"]
    lic_cfg = cfg["licensing"]

    owner = ds_cfg["github_owner"]
    repo = ds_cfg["github_repo"]
    required_files: list[str] = ds_cfg["required_files"]
    raw_dir = resolve_path(ds_cfg["raw_dir"])
    manifests_dir = resolve_path(ds_cfg["manifests_dir"])
    meta_dir = resolve_path("artifacts/metadata")
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = manifests_dir / "choices13k_manifest.json"
    existing_manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            existing_manifest = {}

    all_exist_valid = all(_validate_existing_file(raw_dir / f) for f in required_files)
    if all_exist_valid and not force and existing_manifest.get("commit_sha"):
        logger.info(
            "All Choices13K raw files already exist and pass validation (pinned commit %s). Skipping download.",
            existing_manifest["commit_sha"][:10],
        )
        return existing_manifest

    logger.info("Discovering official repository metadata for %s/%s...", owner, repo)
    default_branch, commit_sha, repo_info = discover_pinned_revision(
        owner, repo, timeout=dl_cfg["timeout_seconds"], user_agent=dl_cfg["user_agent"]
    )
    logger.info("Pinned revision: %s @ %s", default_branch, commit_sha)

    files_record: dict[str, Any] = {}
    for filename in required_files:
        target = raw_dir / filename
        raw_url = (
            f"https://raw.githubusercontent.com/{owner}/{repo}/{commit_sha}/{filename}"
        )
        if target.exists() and not force and _validate_existing_file(target):
            logger.info("Keeping valid existing file: %s", target)
            files_record[filename] = {
                "path": str(target.relative_to(resolve_path("."))).replace("\\", "/"),
                "source_url": raw_url,
                "size_bytes": target.stat().st_size,
                "sha256": sha256_file(target),
                "status": "kept_existing",
                "checked_at_utc": utc_now_iso(),
            }
            continue

        logger.info("Downloading %s from %s ...", filename, raw_url)
        resp = _request_with_retry(
            raw_url,
            timeout=dl_cfg["timeout_seconds"],
            max_retries=dl_cfg["max_retries"],
            backoff_base=dl_cfg["backoff_base_seconds"],
            user_agent=dl_cfg["user_agent"],
        )
        content = resp.content
        _validate_downloaded_content(filename, content)
        atomic_write_bytes(target, content)
        checksum = sha256_file(target)
        logger.info(
            "Saved %s (%d bytes, sha256=%s...)", filename, len(content), checksum[:12]
        )
        files_record[filename] = {
            "path": str(target.relative_to(resolve_path("."))).replace("\\", "/"),
            "source_url": raw_url,
            "size_bytes": len(content),
            "sha256": checksum,
            "status": "downloaded",
            "downloaded_at_utc": utc_now_iso(),
        }

    license_spdx = repo_info.get("license_spdx")
    commercial_explicit = license_spdx in {
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC0-1.0",
        "ISC",
    }
    license_status = (
        f"EXPLICIT_PERMISSIVE ({license_spdx})"
        if commercial_explicit
        else lic_cfg["default_status"]
    )

    manifest: dict[str, Any] = {
        "dataset_name": "choices13k",
        "repository": repo_info,
        "default_branch": default_branch,
        "commit_sha": commit_sha,
        "manifest_created_utc": utc_now_iso(),
        "licensing_status": license_status,
        "licensing_note": lic_cfg["note"],
        "files": files_record,
    }

    atomic_write_json(manifest_path, manifest)
    atomic_write_json(meta_dir / "dataset_manifest.json", manifest)
    logger.info("Dataset manifest written to %s", manifest_path)
    return manifest


if __name__ == "__main__":
    download_choices13k()
