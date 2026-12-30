"""Deterministic non-training integrity tests for HUMAN.EXE ISSUE 05.1."""

from __future__ import annotations

import json

import pandas as pd

from src.data.display_order import (
    assign_display_order,
    map_displayed_choice_to_canonical,
)
from src.utils.config import resolve_path


def test_cpc18_partition_zero_overlap_and_completeness():
    manifest = pd.read_csv(
        resolve_path("reports/datasets/CPC18_PARTITION_MANIFEST.csv")
    )
    integrity = json.loads(
        resolve_path("reports/datasets/CPC18_PARTITION_INTEGRITY.json").read_text(
            encoding="utf-8"
        )
    )

    assert len(manifest) == integrity["total_participants"] == 926
    assert manifest["SubjID"].nunique() == 926
    assert int(manifest["n_trials"].sum()) == integrity["total_trials"] == 694500

    tr = set(manifest.loc[manifest["partition"] == "train", "SubjID"])
    va = set(manifest.loc[manifest["partition"] == "val", "SubjID"])
    te = set(manifest.loc[manifest["partition"] == "test", "SubjID"])
    assert len(tr & va) == 0
    assert len(tr & te) == 0
    assert len(va & te) == 0
    assert len(tr) + len(va) + len(te) == 926
    assert integrity["participant_overlap"] == 0
    assert integrity["agg_ood_trials"] == 580250
    assert integrity["remaining_trials"] == 114250
    assert integrity["remaining_participants"] == 605


def test_cpc18_forbidden_current_trial_features_excluded():
    df = pd.read_csv(resolve_path("reports/datasets/CPC18_FEATURE_ELIGIBILITY.csv"))
    elig_map = dict(zip(df["column"], df["eligible_before_decision"]))
    for forbidden in (
        "B",
        "Button",
        "Payoff",
        "Forgone",
        "RT",
        "Apay",
        "Bpay",
        "SubjID",
        "GameID",
        "Set",
    ):
        assert elig_map[forbidden] is False, (
            f"Forbidden column marked eligible: {forbidden}"
        )
    assert elig_map["Ha"] is True
    assert elig_map["Order"] is True
    assert elig_map["Trial"] is True


def test_hbd1_randomized_display_order_and_canonical_mapping():
    # Canonical reconstruction invariants
    assert map_displayed_choice_to_canonical("LEFT", "A_FIRST") == "A"
    assert map_displayed_choice_to_canonical("RIGHT", "A_FIRST") == "B"
    assert map_displayed_choice_to_canonical("LEFT", "B_FIRST") == "B"
    assert map_displayed_choice_to_canonical("RIGHT", "B_FIRST") == "A"
    assert map_displayed_choice_to_canonical("SKIPPED", "B_FIRST") == "SKIPPED"

    # Near 50/50 deterministic balance across 200 users
    orders = [
        assign_display_order(f"u_{i}", "hbd1v3_01_01").display_order for i in range(200)
    ]
    a_first_pct = orders.count("A_FIRST") / len(orders)
    assert 0.35 <= a_first_pct <= 0.65

    # Separate candidate bank preserved original bank untouched
    orig = json.loads(
        resolve_path("data/scenarios/hbd1_scenario_bank_300.json").read_text(
            encoding="utf-8"
        )
    )
    cand = json.loads(
        resolve_path(
            "data/scenarios/hbd1_scenario_bank_300_v3_1_candidate.json"
        ).read_text(encoding="utf-8")
    )
    assert orig["count"] == cand["count"] == 300
    assert cand["contains_human_labels"] is False
    assert all(s["review_status"] == "NEEDS_HUMAN_REVIEW" for s in cand["scenarios"])


def test_goemotions_label_validity_and_leakage_manifest():
    emos = [
        l.strip()
        for l in resolve_path("data/external/goemotions/emotions.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if l.strip()
    ]
    assert len(emos) == 28
    for sp in ("train", "dev", "test"):
        df = pd.read_csv(
            resolve_path(f"data/external/goemotions/{sp}.tsv"),
            sep="\t",
            header=None,
            names=["text", "labels", "comment_id"],
            keep_default_na=False,
        )
        assert (df["text"].str.strip() == "").sum() == 0
        assert df["comment_id"].duplicated().sum() == 0
        for ls in df["labels"]:
            ids = [int(x) for x in str(ls).split(",") if x.strip() != ""]
            assert len(ids) >= 1 and all(0 <= x < 28 for x in ids)

    manifest = json.loads(
        resolve_path("reports/datasets/goemotions_clean_eval_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["dev_rows_no_train_norm_overlap"] <= manifest["dev_rows_original"]
    assert (
        manifest["test_rows_no_train_or_dev_norm_overlap"]
        <= manifest["test_rows_original"]
    )
