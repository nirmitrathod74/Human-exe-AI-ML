"""HUMAN.EXE Phase 01.5.0.3C behavioural intelligence, simulations, contracts, and agent-ready tools."""

from src.intelligence.agent_tools import (
    AGENT_TOOL_REGISTRY,
    AgentExecutionContext,
    compute_drift_report,
    get_backend_contract_catalog,
)
from src.intelligence.behavioural_intel import (
    EXPLANATION_TEMPLATES,
    BehaviouralMemoryStore,
    BehaviouralProfile,
    MemoryItem,
    build_grounded_explanation,
    compute_evidence_sufficiency,
    detect_stated_observed_differences,
    evaluate_behavioural_evolution,
)
from src.intelligence.simulations import (
    ScenarioOption,
    compare_what_if_options,
    run_parallel_future_simulation,
)

__all__ = [
    "AGENT_TOOL_REGISTRY",
    "EXPLANATION_TEMPLATES",
    "AgentExecutionContext",
    "BehaviouralMemoryStore",
    "BehaviouralProfile",
    "MemoryItem",
    "ScenarioOption",
    "build_grounded_explanation",
    "compare_what_if_options",
    "compute_drift_report",
    "compute_evidence_sufficiency",
    "detect_stated_observed_differences",
    "evaluate_behavioural_evolution",
    "get_backend_contract_catalog",
    "run_parallel_future_simulation",
]
