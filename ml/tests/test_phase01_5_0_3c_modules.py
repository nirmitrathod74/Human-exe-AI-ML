"""Phase 01.5.0.3C Track B & C end-to-end verification tests (isolated stores, ZERO DB/env/training)."""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from src.beta import (
    BetaFlowError,
    BetaSessionStore,
    BetaWorkflowService,
    ConsentScopeError,
)
from src.data.hbd1_onboarding import (
    deterministic_display_order,
    map_displayed_choice_to_canonical,
)
from src.inference.localization import (
    OPTION_LABELS,
    analyze_multilingual_text,
)
from src.intelligence import (
    AGENT_TOOL_REGISTRY,
    EXPLANATION_TEMPLATES,
    AgentExecutionContext,
    BehaviouralMemoryStore,
    ScenarioOption,
    build_grounded_explanation,
    compare_what_if_options,
    compute_drift_report,
    compute_evidence_sufficiency,
    detect_stated_observed_differences,
    evaluate_behavioural_evolution,
    get_backend_contract_catalog,
    run_parallel_future_simulation,
)
from src.models.cold_start_framework import IndependentConsentFlags
from src.profiling.behavioural_scoring import validate_game_event


def _all_consents() -> IndependentConsentFlags:
    return IndependentConsentFlags(
        profile_storage=True,
        individual_personalization=True,
        shared_training=False,
        behavioural_analysis=True,
    )


def test_complete_beta_flow_retries_spoofing_withdrawal_deletion_and_restart(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "beta_isolated.sqlite3"
    store = BetaSessionStore(db_file)
    svc = BetaWorkflowService(
        store,
        forecast_fn=lambda uid, sc, hist_n: (0.60, 0.72, "beta_mock_v1", "hbd1_v3.1"),
    )

    # 1. Consent enrollment
    enr = svc.enroll_and_set_consent(
        pseudonymous_id="usr_alpha_01",
        flags=_all_consents(),
        locale="en",
        human_cluster_tag="human_1",
    )
    assert enr["consent_revision"] == 1

    # Two accounts controlled by same person count as 1 distinct human!
    svc.enroll_and_set_consent(
        pseudonymous_id="usr_alpha_alt",
        flags=_all_consents(),
        locale="hi",
        human_cluster_tag="human_1",
    )

    # 2. Adaptive vs random onboarding arms with reserved fresh targets
    sess_a = svc.start_onboarding_session(
        pseudonymous_id="usr_alpha_01", arm="adaptive_5", expected_consent_revision=1
    )
    sess_r = svc.start_onboarding_session(
        pseudonymous_id="usr_alpha_01", arm="random_5", expected_consent_revision=1
    )
    assert sess_a["budget"] == 5 and sess_r["budget"] == 5
    sc1 = svc.select_next_scenario(session_id=sess_a["session_id"])
    assert sc1["scenario_id"] not in set(sess_a["reserved_target_ids"])

    # 3. Anti-spoofing: reject client-supplied probabilities / model version / timestamps
    with pytest.raises(BetaFlowError, match="forbidden"):
        svc.present_and_persist_forecast(
            session_id=sess_a["session_id"],
            pseudonymous_id="usr_alpha_01",
            scenario_id=sc1["scenario_id"],
            idempotency_key="idem_spoof",
            expected_consent_revision=1,
            client_extra={"prediction_probability": 0.99, "model_version": "hacked"},
        )

    # 4. Persist hidden forecast & verify retry idempotency + hidden before answer
    f1 = svc.present_and_persist_forecast(
        session_id=sess_a["session_id"],
        pseudonymous_id="usr_alpha_01",
        scenario_id=sc1["scenario_id"],
        idempotency_key="idem_001",
        expected_consent_revision=1,
    )
    assert f1["forecast_persisted_ack"] is True
    assert f1["forecast_revealed"] is False
    assert "population_prob_b" not in f1
    assert "personalized_prob_b" not in f1

    # Retry preserves EXACT original forecast identity even after model version change!
    svc_new_model = BetaWorkflowService(store, default_model_version="beta_v2")
    f1_retry = svc_new_model.present_and_persist_forecast(
        session_id=sess_a["session_id"],
        pseudonymous_id="usr_alpha_01",
        scenario_id=sc1["scenario_id"],
        idempotency_key="idem_001",
        expected_consent_revision=1,
    )
    assert f1_retry["decision_id"] == f1["decision_id"]

    # 5. Concurrent answer submissions remain safe & idempotent
    results: list[dict[str, object]] = []
    errors: list[Exception] = []

    def _submit() -> None:
        try:
            results.append(
                svc.submit_answer(
                    decision_id=f1["decision_id"],
                    pseudonymous_id="usr_alpha_01",
                    displayed_choice="FIRST",
                )
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_submit) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len({r["canonical_choice"] for r in results}) == 1
    assert results[0]["forecast_revealed"] is True
    assert results[0]["eligible_for_history"] is True
    assert results[0]["scored_pop_ll"] is not None
    assert results[0]["scored_pers_ll"] is not None

    # 6. User correction preserves original canonical choice & original forecast score!
    orig_choice = results[0]["canonical_choice"]
    orig_ll = results[0]["scored_pers_ll"]
    alt_choice = "B" if orig_choice == "A" else "A"
    corr = svc.apply_correction(
        decision_id=f1["decision_id"],
        pseudonymous_id="usr_alpha_01",
        corrected_choice=alt_choice,  # type: ignore[arg-type]
    )
    assert corr["canonical_choice"] == orig_choice
    assert corr["corrected_choice"] == alt_choice
    assert corr["correction_revision"] == 1
    assert corr["scored_pers_ll"] == orig_ll

    # 7. Later user-confirmed outcome separated from prediction
    oc = svc.record_followup_outcome(
        decision_id=f1["decision_id"],
        pseudonymous_id="usr_alpha_01",
        outcome_text="Felt comfortable after 30 days",
        satisfaction_rating=4,
        regret_rating=2,
    )
    assert oc["separated_from_prediction"] is True

    # 8. Skip handling excludes decision from eligible history
    sc2 = svc.select_next_scenario(session_id=sess_a["session_id"])
    f2 = svc.present_and_persist_forecast(
        session_id=sess_a["session_id"],
        pseudonymous_id="usr_alpha_01",
        scenario_id=sc2["scenario_id"],
        idempotency_key="idem_002",
        expected_consent_revision=1,
    )
    sk = svc.submit_answer(
        decision_id=f2["decision_id"],
        pseudonymous_id="usr_alpha_01",
        displayed_choice="SKIPPED",
    )
    assert sk["skip_status"] is True and sk["eligible_for_history"] is False

    # 9. Restart persistence: fresh service instance reading same SQLite store
    svc_restarted = BetaWorkflowService(BetaSessionStore(db_file))
    hist = svc_restarted.get_eligible_history(pseudonymous_id="usr_alpha_01")
    assert len(hist) == 1
    assert hist[0]["decision_id"] == f1["decision_id"]

    # 10. Distinct human clustering check
    ps = svc_restarted.pilot_summary()
    assert ps["active_accounts"] == 2
    assert ps["distinct_human_participants"] == 1

    # 11. Withdrawal BETWEEN forecast persistence and answer submission rejects answer!
    sc3 = svc_restarted.select_next_scenario(session_id=sess_a["session_id"])
    f3 = svc_restarted.present_and_persist_forecast(
        session_id=sess_a["session_id"],
        pseudonymous_id="usr_alpha_01",
        scenario_id=sc3["scenario_id"],
        idempotency_key="idem_003",
        expected_consent_revision=1,
    )
    svc_restarted.enroll_and_set_consent(
        pseudonymous_id="usr_alpha_01",
        flags=IndependentConsentFlags(
            profile_storage=False,
            individual_personalization=False,
            shared_training=False,
            behavioural_analysis=False,
        ),
    )
    with pytest.raises(ConsentScopeError, match="withdrawn"):
        svc_restarted.submit_answer(
            decision_id=f3["decision_id"],
            pseudonymous_id="usr_alpha_01",
            displayed_choice="SECOND",
        )
    # Stale consent rejected on new forecast too
    with pytest.raises(ConsentScopeError):
        svc_restarted.present_and_persist_forecast(
            session_id=sess_a["session_id"],
            pseudonymous_id="usr_alpha_01",
            scenario_id=sc3["scenario_id"],
            idempotency_key="idem_004",
            expected_consent_revision=1,
        )

    # 12. Full deletion purges eligible history immediately
    del_res = svc_restarted.delete_participant_data(pseudonymous_id="usr_alpha_01")
    assert del_res["deleted"] is True
    assert svc_restarted.get_eligible_history(pseudonymous_id="usr_alpha_01") == []


def test_behavioural_memory_evolution_contradictions_and_explanations() -> None:
    mem = BehaviouralMemoryStore()
    m1 = mem.add(
        pseudonymous_user_id="u1",
        memory_type="explicit_user_fact",
        domain="goals",
        key="target",
        value="career_growth",
        source="user_form",
        consent_revision=1,
        ttl_days=30,
    )
    mem.add(
        pseudonymous_user_id="u2",
        memory_type="explicit_user_fact",
        domain="goals",
        key="target",
        value="private_other",
        source="user_form",
        consent_revision=1,
    )
    # Owner isolation
    assert len(mem.retrieve(pseudonymous_user_id="u1")) == 1
    assert mem.retrieve(pseudonymous_user_id="u1")[0].value == "career_growth"
    # Supersession hides old item
    m2 = mem.add(
        pseudonymous_user_id="u1",
        memory_type="corrected_evidence",
        domain="goals",
        key="target",
        value="work_life_balance",
        source="user_correction",
        consent_revision=2,
        ttl_days=30,
    )
    mem.supersede(old_memory_id=m1.memory_id, new_memory=m2)
    got = mem.retrieve(pseudonymous_user_id="u1")
    assert [g.value for g in got] == ["work_life_balance"]
    # TTL expiry hides record
    future = datetime.now(UTC) + timedelta(days=45)
    assert mem.retrieve(pseudonymous_user_id="u1", now_utc=future) == []
    # Consent revocation & deletion
    assert (
        mem.revoke_user_consent_before(pseudonymous_user_id="u1", active_revision=3)
        >= 1
    )
    assert mem.retrieve(pseudonymous_user_id="u1") == []
    assert mem.delete_user(pseudonymous_user_id="u2") == 1
    assert mem.retrieve(pseudonymous_user_id="u2") == []

    # MAD evolution (sparse + computed + zero-MAD)
    assert (
        evaluate_behavioural_evolution(
            metric_name="risk", current_value=0.8, historical_values=[0.2, 0.3]
        )["change_status"]
        == "INSUFFICIENT_EVIDENCE"
    )
    assert (
        evaluate_behavioural_evolution(
            metric_name="risk",
            current_value=0.95,
            historical_values=[0.2, 0.25, 0.22, 0.28, 0.21, 0.24],
        )["change_status"]
        == "NOTABLE_VARIATION"
    )
    assert (
        evaluate_behavioural_evolution(
            metric_name="risk",
            current_value=0.5,
            historical_values=[0.5, 0.5, 0.5, 0.5, 0.5],
        )["change_status"]
        == "UNCHANGED"
    )

    # Contradiction detection + explanation placeholder parity across en / hi / gu
    diffs = detect_stated_observed_differences(
        stated={"security": 0.9},
        observed={"security": 0.2},
        observed_counts={"security": 4},
        locale="gu",
    )
    assert len(diffs) == 1 and diffs[0]["allow_user_correction"] is True
    for k, langs in EXPLANATION_TEMPLATES.items():
        assert set(langs.keys()) == {"en", "hi", "gu"}, f"Missing locale in {k}"
        sample_params = {
            "n_decisions": 3,
            "domain": "medical",
            "factor": "certainty",
            "option": "A",
            "dimension": "risk",
            "n_observed": 4,
        }
        for loc in ("en", "hi", "gu"):
            exp = build_grounded_explanation(
                explanation_key=k,
                params=sample_params,
                evidence_ids=["d1"],
                model_version="v1",
                locale=loc,
            )
            assert exp["causal_claim"] is False and exp["evidence_ids"] == ["d1"]

    ev = compute_evidence_sufficiency(
        n_decisions=4,
        n_distinct_scenarios=4,
        domains_covered=["risk", "time"],
        required_dimensions=["risk", "time", "autonomy"],
        observed_dimensions=["risk", "time"],
    )
    assert ev["sufficiency_tier"] == "DEVELOPING_EVIDENCE"
    assert ev["missing_dimensions"] == ["autonomy"]


def test_what_if_and_parallel_future_simulations_reproducible() -> None:
    opts = [
        ScenarioOption(
            option_id="stable_employment",
            label="Stable Employment",
            attributes={
                "stability": 0.9,
                "learning_opportunity": 0.5,
                "financial_upside": 0.5,
                "flexibility": 0.4,
                "risk_level": 0.2,
            },
            assumptions=["Fixed monthly salary"],
            uncertainty_ranges={"financial_upside": (0.4, 0.6)},
        ),
        ScenarioOption(
            option_id="startup",
            label="Startup",
            attributes={
                "stability": 0.2,
                "learning_opportunity": 0.95,
                "financial_upside": 0.9,
                "flexibility": 0.6,
                "risk_level": 0.9,
            },
            assumptions=["Uncertain runway"],
            uncertainty_ranges={
                "financial_upside": (0.1, 1.0),
                "stability": (0.1, 0.5),
            },
        ),
        ScenarioOption(
            option_id="hybrid",
            label="Hybrid Employment + Independent",
            attributes={
                "stability": 0.65,
                "learning_opportunity": 0.8,
                "financial_upside": 0.75,
                "flexibility": 0.75,
                "risk_level": 0.5,
            },
            assumptions=["Part-time independent work permitted"],
            uncertainty_ranges={"flexibility": (0.5, 0.9)},
        ),
    ]
    priorities = {
        "stability": 0.5,
        "learning_opportunity": 0.2,
        "financial_upside": 0.15,
        "flexibility": 0.15,
        "risk_level": 0.3,
    }
    cmp = compare_what_if_options(
        options=opts, priorities=priorities, risk_tolerance=0.25
    )
    assert len(cmp["ranking"]) == 3
    assert (
        cmp["comparison_type"]
        == "CONDITIONAL_PREFERENCE_ALIGNMENT_NOT_OUTCOME_FORECAST"
    )
    assert len(cmp["ranking_flip_drivers"]) >= 1

    dists = {"startup": {"financial_upside": (0.1, 1.0)}}
    s1 = run_parallel_future_simulation(
        options=opts,
        priorities=priorities,
        user_supplied_distributions=dists,
        n_samples=200,
        seed=42,
    )
    s2 = run_parallel_future_simulation(
        options=opts,
        priorities=priorities,
        user_supplied_distributions=dists,
        n_samples=200,
        seed=42,
    )
    assert (
        s1["path_projections"]["startup"]["monte_carlo_quantiles"]
        == s2["path_projections"]["startup"]["monte_carlo_quantiles"]
    )


def test_multilingual_game_agent_tools_and_drift_contracts() -> None:
    samples = [
        ("I prefer the safer option.", "en"),
        ("मुझे सुरक्षित विकल्प पसंद है।", "hi"),
        ("મને સુરક્ષિત વિકલ્પ ગમે છે.", "gu"),
        ("aaje office ma khub kaam hatu", "gu-Latn"),
        ("mujhe lagta hai safe option lena chahiye", "hi-Latn"),
        ("", "und"),
        ("😀🎉", "und"),
        ("Bonjour tout le monde", None),
    ]
    for txt, exp in samples:
        res = analyze_multilingual_text(txt)
        if exp is not None:
            assert res.detected_language == exp or res.is_language_uncertain is True

    # Canonical A/B option order mapping stays invariant across locales
    sc = {"canonical_option_a_id": "opt_a", "canonical_option_b_id": "opt_b"}
    assert map_displayed_choice_to_canonical("FIRST", "B_FIRST", sc) == ("B", "opt_b")
    assert map_displayed_choice_to_canonical("SECOND", "B_FIRST", sc) == ("A", "opt_a")
    assert deterministic_display_order("u1", "s1") in ("A_FIRST", "B_FIRST")
    assert set(OPTION_LABELS.keys()) == {"en", "hi", "gu", "hi-Latn", "gu-Latn"}

    # Game event validation rejects unsupported game / negative RT / missing fields
    issues = validate_game_event({"game_id": "unknown_game", "response_time_ms": -5})
    assert "unsupported_game_id:unknown_game" in issues
    assert "invalid_response_time_ms:-5" in issues
    assert any(i.startswith("missing_field:") for i in issues)

    # Agent tools & contracts
    ctx = AgentExecutionContext(
        server_authenticated_user_id="usr_server_1",
        consent_revision=2,
        profile_storage_consent=True,
        behavioural_analysis_consent=True,
        request_correlation_id="req_abc12345",
    )
    assert ctx.consent_revision == 2
    assert "compare_options" in AGENT_TOOL_REGISTRY
    assert (
        AGENT_TOOL_REGISTRY["record_beta_decision_answer"].side_effect
        == "STATE_CHANGING"
    )
    assert AGENT_TOOL_REGISTRY["get_relevant_decisions"].side_effect == "READ_ONLY"
    cat = get_backend_contract_catalog()
    assert cat["first_agent_workflow_gate"]["llm_orchestration_implemented"] is False

    # Drift monitor
    assert (
        compute_drift_report(feature_name="f", ref_values=[1.0, 2.0], cur_values=[1.0])[
            "status"
        ]
        == "INSUFFICIENT_SAMPLE_SIZE"
    )
    rng = np.random.default_rng(1)
    dr = compute_drift_report(
        feature_name="f",
        ref_values=rng.normal(size=200),
        cur_values=rng.normal(loc=0.5, size=200),
    )
    assert (
        dr["status"] == "COMPUTED" and dr["psi"] > 0.0 and dr["auto_retrain"] is False
    )
