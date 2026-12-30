"""Tests for ML BUG FIX 01: leak-free user-independent GroupKFold evaluation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib

import train_personalized as tp
from src.models.personalized_choice_v2 import PersonalizedChoiceEngineV2


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def _make_record(
    did: str,
    uid: str,
    choice: str,
    risk_a: float = 0.1,
    risk_b: float = 0.9,
    ts: str = "2026-12-01T10:00:00+00:00",
    consent: bool = True,
    assisted: bool = False,
) -> dict:
    return {
        "decision_id": did,
        "pseudonymous_user_id": uid,
        "scenario_id": f"sc_{did}",
        "option_a_features": {"risk": risk_a, "financial_security": 1.0 - risk_a},
        "option_b_features": {"risk": risk_b, "financial_security": 1.0 - risk_b},
        "actual_choice": choice,
        "personal_training_consent": consent,
        "shared_training_consent": consent,
        "assistance_shown": assisted,
        "choice_timestamp": ts,
    }


def _multi_user_fixture() -> list[dict]:
    # 6 independent users, 2 choices each (mix of A and B) -> n_splits = 5
    rows = []
    for i in range(6):
        uid = f"user_{i:02d}"
        rows.append(
            _make_record(
                f"d_{i}_1",
                uid,
                "B",
                risk_a=0.1,
                risk_b=0.9,
                ts=f"2026-12-01T10:0{i}:00+00:00",
            )
        )
        rows.append(
            _make_record(
                f"d_{i}_2",
                uid,
                "A",
                risk_a=0.9,
                risk_b=0.1,
                ts=f"2026-12-01T11:0{i}:00+00:00",
            )
        )
    return rows


def test_zero_user_overlap_and_exact_oof_coverage(tmp_path: Path):
    ds = _write_jsonl(tmp_path / "decisions.jsonl", _multi_user_fixture())
    res = tp.evaluate_global_model(ds)

    assert res["evaluated"] is True
    assert res["evaluation_protocol"] == "user_independent_group_kfold_oof"
    assert res["n_splits"] == 5
    assert res["total_user_overlap_count"] == 0
    assert res["all_records_exactly_one_oof"] is True
    assert res["all_folds_converged"] is True
    assert res["loaded_saved_artifact"] is False
    assert len(res["oof_predictions"]) == 12
    assert len({p["decision_id"] for p in res["oof_predictions"]}) == 12

    for fold in res["folds"]:
        assert fold["user_overlap_count"] == 0
        assert fold["converged"] is True

    for key in ("accuracy", "precision", "recall", "f1", "brier_score", "log_loss"):
        assert key in res
        assert key in res["fold_summary"]
        assert key in res["per_user_macro"]
        assert math.isfinite(res[key])


def test_fresh_model_trained_per_fold_and_no_artifact_loaded(
    tmp_path: Path, monkeypatch
):
    ds = _write_jsonl(tmp_path / "decisions.jsonl", _multi_user_fixture())

    # 1. Fail loudly if evaluate_global_model tries to load any saved .joblib file
    def _forbid_load(*args, **kwargs):
        raise AssertionError("evaluate_global_model() must NEVER call joblib.load!")

    monkeypatch.setattr(joblib, "load", _forbid_load)

    # 2. Spy on fit_shared_global_model to confirm fresh training once per fold with disjoint users
    call_user_sets: list[set[str]] = []
    orig_fit = PersonalizedChoiceEngineV2.fit_shared_global_model

    def _spy_fit(records, *args, **kwargs):
        call_user_sets.append({r.pseudonymous_user_id for r in records})
        return orig_fit(records, *args, **kwargs)

    monkeypatch.setattr(
        PersonalizedChoiceEngineV2, "fit_shared_global_model", staticmethod(_spy_fit)
    )

    res = tp.evaluate_global_model(ds)
    assert res["evaluated"] is True
    assert len(call_user_sets) == res["n_splits"] == 5
    # Each fold must leave out at least 1 user (strictly fewer than all 6 users)
    assert all(0 < len(us) < 6 for us in call_user_sets)


def test_single_user_and_empty_datasets_return_awaiting_real_data(tmp_path: Path):
    empty_ds = _write_jsonl(tmp_path / "empty.jsonl", [])
    r_empty = tp.evaluate_global_model(empty_ds)
    assert r_empty["status"] == "AWAITING_REAL_DATA"
    assert r_empty["evaluated"] is False
    assert r_empty["total_user_overlap_count"] == 0

    single_user = [
        _make_record("d1", "only_u1", "B"),
        _make_record("d2", "only_u1", "A", risk_a=0.9, risk_b=0.1),
    ]
    su_ds = _write_jsonl(tmp_path / "single.jsonl", single_user)
    r_single = tp.evaluate_global_model(su_ds)
    assert r_single["status"] == "AWAITING_REAL_DATA"
    assert r_single["evaluated"] is False
    assert r_single["unique_users"] == 1


def test_single_class_training_fold_handled_explicitly(tmp_path: Path):
    # 2 users, every record has choice "B" -> each fold trains on single class B
    rows = [
        _make_record("d1", "u1", "B"),
        _make_record("d2", "u2", "B"),
    ]
    ds = _write_jsonl(tmp_path / "single_class.jsonl", rows)
    res = tp.evaluate_global_model(ds)

    assert res["evaluated"] is True
    assert res["status"] == "EVALUATED_WITH_SINGLE_CLASS_FOLDS"
    assert res["any_single_class_train_fold"] is True
    assert res["total_user_overlap_count"] == 0
    assert all(f["single_class_train_fold"] is True for f in res["folds"])


def test_duplicates_consent_and_assisted_excluded_before_cv(tmp_path: Path):
    rows = _multi_user_fixture()
    # Add duplicate, non-consented, assisted, and skipped records
    rows.append(_make_record("d_0_1", "user_00", "B"))  # duplicate
    rows.append(
        _make_record("d_no_c", "user_09", "A", consent=False)
    )  # no shared consent
    rows.append(_make_record("d_asst", "user_10", "B", assisted=True))  # assisted
    rows.append(_make_record("d_skip", "user_11", "SKIPPED"))  # skipped

    ds = _write_jsonl(tmp_path / "filtered.jsonl", rows)
    res = tp.evaluate_global_model(ds)
    assert res["evaluated"] is True
    assert res["n_records"] == 12
    assert res["unique_users"] == 6
    assert res["validation_stats"]["dedup_or_superseded"] == 1
    assert res["validation_stats"]["excluded_no_shared_consent"] == 1
    assert res["validation_stats"]["excluded_assisted"] == 1
    assert res["validation_stats"]["excluded_skipped"] == 1


def test_deterministic_evaluation_and_no_artifact_overwrite(tmp_path: Path):
    rows = _multi_user_fixture()
    ds1 = _write_jsonl(tmp_path / "ordered.jsonl", rows)
    ds2 = _write_jsonl(tmp_path / "reversed.jsonl", list(reversed(rows)))

    # Sentinel file inside artifact dir must remain untouched
    art_dir = tmp_path / "art"
    art_dir.mkdir()
    sentinel = art_dir / "personalized_global_model_v3.joblib"
    sentinel.write_bytes(b"UNCHANGED_SENTINEL")

    r1 = tp.evaluate_global_model(ds1, artifact_dir=art_dir)
    r2 = tp.evaluate_global_model(ds2, artifact_dir=art_dir)

    assert sentinel.read_bytes() == b"UNCHANGED_SENTINEL"
    assert r1["oof_predictions"] == r2["oof_predictions"]
    assert r1["brier_score"] == r2["brier_score"]
    assert r1["log_loss"] == r2["log_loss"]
