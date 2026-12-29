"""Verify import safety, dry-run zero-fitting guarantee, and explicit --train guard."""

from __future__ import annotations

import pytest
import scipy.optimize

from training import train_cpc18, train_goemotions, train_personalized, train_risk_v4


@pytest.fixture(autouse=True)
def forbid_optimizer(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("scipy.optimize.minimize is strictly forbidden in Issue 07 dry-run tests")

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked)


@pytest.mark.parametrize(
    "module",
    [train_cpc18, train_goemotions, train_risk_v4, train_personalized],
)
def test_dry_run_never_trains_and_train_requires_authorization(module) -> None:  # type: ignore[no-untyped-def]
    dr = module.dry_run()
    assert dr["mode"] == "DRY_RUN_NO_TRAINING"
    assert dr["training_executed"] is False
    assert dr["fitting_calls"] == 0

    # Default CLI invocation exits cleanly with 0 (never starts training)
    assert module.main([]) == 0
    assert module.main(["--check-readiness"]) == 0
    assert module.main(["--dry-run"]) == 0

    # Explicit --train guard raises without modifying any artifacts
    with pytest.raises(RuntimeError, match="blocked"):
        module.run_training()
