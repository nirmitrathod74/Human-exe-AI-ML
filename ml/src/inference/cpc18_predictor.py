"""Reusable inference interface for saved CPC18 Individual Risky-Choice artifacts (Issue 08).

Supports:
    - Safe versioned artifact reload (checks SHA-256 checksum & feature ordering).
    - New participant initialization & reset.
    - Context-only prediction (cold start).
    - History-aware sequential prediction (predict BEFORE update).
    - Masked outcome state update (hidden feedback never enters history).
    - Batch prediction.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features.cpc18_context import compute_cpc18_context_row
from src.features.cpc18_temporal import HISTORY_WINDOWS


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class ParticipantHistoryState:
    """Isolated per-participant sequential history buffer (never shares across users)."""

    participant_id: str
    subj_choices: list[float] = field(default_factory=list)
    subj_feedback: list[float] = field(default_factory=list)
    subj_disp_payoffs: list[float] = field(default_factory=list)
    subj_disp_forgone: list[float] = field(default_factory=list)
    subj_disp_losses: list[float] = field(default_factory=list)
    subj_switches: list[float] = field(default_factory=list)
    game_histories: dict[int, dict[str, list[float]]] = field(default_factory=dict)
    chrono_step: int = 0

    def _game_buf(self, game_id: int) -> dict[str, list[float]]:
        if game_id not in self.game_histories:
            self.game_histories[game_id] = {
                "choices": [],
                "feedback": [],
                "disp_payoffs": [],
                "disp_forgone": [],
                "disp_losses": [],
                "switches": [],
            }
        return self.game_histories[game_id]

    def _scope_features(
        self, buf: dict[str, list[float]], scope: str
    ) -> dict[str, float]:
        choices = buf["choices"]
        fbs = buf["feedback"]
        pays = buf["disp_payoffs"]
        forgs = buf["disp_forgone"]
        losses = buf["disp_losses"]
        sws = buf["switches"]
        cnt = len(choices)

        def _mean_finite(arr: list[float]) -> float:
            vals = [v for v in arr if np.isfinite(v)]
            return float(np.mean(vals)) if vals else float("nan")

        out: dict[str, float] = {
            f"prior_trial_count_{scope}": float(cnt),
            f"prev_choice_b_{scope}": float(choices[-1]) if cnt >= 1 else float("nan"),
            f"prev_feedback_{scope}": float(fbs[-1]) if cnt >= 1 else float("nan"),
            f"prev_displayed_payoff_{scope}": float(pays[-1])
            if cnt >= 1
            else float("nan"),
            f"prev_displayed_forgone_{scope}": float(forgs[-1])
            if cnt >= 1
            else float("nan"),
            f"prev_displayed_loss_{scope}": float(losses[-1])
            if cnt >= 1
            else float("nan"),
            f"hist_choice_b_rate_{scope}": _mean_finite(choices),
            f"hist_displayed_payoff_mean_{scope}": _mean_finite(pays),
            f"hist_choice_switch_rate_{scope}": _mean_finite(sws),
        }
        for w in HISTORY_WINDOWS:
            out[f"roll{w}_choice_b_rate_{scope}"] = _mean_finite(choices[-w:])
            out[f"roll{w}_displayed_payoff_mean_{scope}"] = _mean_finite(pays[-w:])
            out[f"roll{w}_choice_switch_rate_{scope}"] = _mean_finite(sws[-w:])
        return out

    def build_temporal_dict(
        self,
        game_id: int,
        trial_position: int,
        game_order: int,
        experimental_block: int,
        feedback_available: int,
        chrono_phase: int = 0,
    ) -> dict[str, float]:
        subj_buf = {
            "choices": self.subj_choices,
            "feedback": self.subj_feedback,
            "disp_payoffs": self.subj_disp_payoffs,
            "disp_forgone": self.subj_disp_forgone,
            "disp_losses": self.subj_disp_losses,
            "switches": self.subj_switches,
        }
        game_buf = self._game_buf(game_id)
        out: dict[str, float] = {
            "trial_position": float(trial_position),
            "game_order": float(game_order),
            "experimental_block": float(experimental_block),
            "feedback_available": float(feedback_available),
            "chrono_phase": float(chrono_phase),
            "chrono_step": float(self.chrono_step + 1),
        }
        out.update(self._scope_features(game_buf, "game"))
        out.update(self._scope_features(subj_buf, "subj"))
        out["has_prior_game_obs"] = 1.0 if len(game_buf["choices"]) > 0 else 0.0
        out["has_prior_subj_obs"] = 1.0 if len(self.subj_choices) > 0 else 0.0
        out["has_prior_game_feedback"] = (
            1.0 if any(np.isfinite(v) for v in game_buf["disp_payoffs"]) else 0.0
        )
        out["has_prior_subj_feedback"] = (
            1.0 if any(np.isfinite(v) for v in self.subj_disp_payoffs) else 0.0
        )
        return out

    def observe(
        self,
        game_id: int,
        actual_choice_b: int,
        feedback_available: int,
        payoff: float | None = None,
        forgone: float | None = None,
    ) -> None:
        if actual_choice_b not in (0, 1):
            raise ValueError(f"actual_choice_b must be 0 or 1, got {actual_choice_b!r}")
        if feedback_available not in (0, 1):
            raise ValueError(
                f"feedback_available must be 0 or 1, got {feedback_available!r}"
            )

        b_val = float(actual_choice_b)
        fb_val = float(feedback_available)
        if feedback_available == 1 and payoff is not None and np.isfinite(payoff):
            d_pay = float(payoff)
            d_loss = 1.0 if d_pay < 0.0 else 0.0
        else:
            d_pay = float("nan")
            d_loss = float("nan")
        d_forg = (
            float(forgone)
            if (
                feedback_available == 1 and forgone is not None and np.isfinite(forgone)
            )
            else float("nan")
        )

        # Across-game update
        if len(self.subj_choices) >= 1:
            self.subj_switches.append(1.0 if b_val != self.subj_choices[-1] else 0.0)
        self.subj_choices.append(b_val)
        self.subj_feedback.append(fb_val)
        self.subj_disp_payoffs.append(d_pay)
        self.subj_disp_forgone.append(d_forg)
        self.subj_disp_losses.append(d_loss)

        # Within-game update
        gb = self._game_buf(game_id)
        if len(gb["choices"]) >= 1:
            gb["switches"].append(1.0 if b_val != gb["choices"][-1] else 0.0)
        gb["choices"].append(b_val)
        gb["feedback"].append(fb_val)
        gb["disp_payoffs"].append(d_pay)
        gb["disp_forgone"].append(d_forg)
        gb["disp_losses"].append(d_loss)
        self.chrono_step += 1

    def reset(self) -> None:
        self.subj_choices.clear()
        self.subj_feedback.clear()
        self.subj_disp_payoffs.clear()
        self.subj_disp_forgone.clear()
        self.subj_disp_losses.clear()
        self.subj_switches.clear()
        self.game_histories.clear()
        self.chrono_step = 0


def initialize_participant_state(participant_id: str) -> ParticipantHistoryState:
    return ParticipantHistoryState(participant_id=str(participant_id))


def reset_participant_state(state: ParticipantHistoryState) -> ParticipantHistoryState:
    state.reset()
    return state


class CPC18Predictor:
    """Thread-safe inference wrapper around a saved CPC18 v1 champion artifact."""

    def __init__(self, artifact_dir: str | Path, verify_checksums: bool = True) -> None:
        self.artifact_dir = Path(artifact_dir)
        meta_path = self.artifact_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"CPC18 metadata not found: {meta_path}")
        self.metadata: dict[str, Any] = json.loads(
            meta_path.read_text(encoding="utf-8")
        )
        self.feature_columns: list[str] = list(self.metadata["feature_columns"])
        self.threshold: float = float(self.metadata["decision_threshold"])
        self.calibration_method: str = str(
            self.metadata.get("calibration_method", "none")
        )
        self.model_family: str = str(self.metadata["model_family"])

        model_file = self.artifact_dir / self.metadata["model_filename"]
        if verify_checksums and "model_sha256" in self.metadata:
            actual = _sha256(model_file)
            if actual != self.metadata["model_sha256"]:
                raise ValueError(f"Model checksum mismatch for {model_file.name}")

        self.model = self._load_model(model_file)
        cal_file = self.metadata.get("calibrator_filename")
        self.calibrator = (
            joblib.load(self.artifact_dir / cal_file) if cal_file else None
        )
        prep_file = self.metadata.get("preprocessor_filename")
        self.preprocessor = (
            joblib.load(self.artifact_dir / prep_file) if prep_file else None
        )

    def _load_model(self, model_file: Path) -> Any:
        suffix = model_file.suffix.lower()
        if suffix == ".cbm":
            from catboost import CatBoostClassifier

            m = CatBoostClassifier()
            m.load_model(str(model_file))
            return m
        if suffix in (".json", ".ubj"):
            import xgboost as xgb

            m = xgb.XGBClassifier()
            m.load_model(str(model_file))
            return m
        return joblib.load(model_file)

    def _apply_calibration(self, probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
        if self.calibrator is None or self.calibration_method == "none":
            return p
        if self.calibration_method == "platt":
            logits = np.log(p / (1.0 - p)).reshape(-1, 1)
            return np.clip(
                self.calibrator.predict_proba(logits)[:, 1], 1e-7, 1.0 - 1e-7
            )
        if self.calibration_method == "isotonic":
            return np.clip(self.calibrator.predict(p), 1e-7, 1.0 - 1e-7)
        return p

    def predict_batch(self, features_df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.feature_columns if c not in features_df.columns]
        if missing:
            raise ValueError(f"Missing required CPC18 feature(s): {missing[:5]}")
        X = features_df[self.feature_columns].to_numpy(dtype=np.float32)
        if self.preprocessor is not None:
            X = self.preprocessor.transform(X)
        raw_p = self.model.predict_proba(X)[:, 1]
        return self._apply_calibration(raw_p)

    def predict_context_only(
        self, context_row: dict[str, Any]
    ) -> dict[str, float | int]:
        empty_state = initialize_participant_state("__cold_start__")
        return self.predict_next(empty_state, context_row)

    def predict_next(
        self, state: ParticipantHistoryState, context_row: dict[str, Any]
    ) -> dict[str, float | int]:
        """Predict P(B|X) strictly BEFORE observing the current trial's choice."""
        ctx_feats = compute_cpc18_context_row(context_row)
        temp_feats = state.build_temporal_dict(
            game_id=int(context_row.get("GameID", 0)),
            trial_position=int(context_row.get("Trial", 1)),
            game_order=int(context_row.get("Order", 1)),
            experimental_block=int(context_row.get("block", 1)),
            feedback_available=int(context_row.get("Feedback", 0)),
            chrono_phase=int(context_row.get("Feedback", 0))
            if str(context_row.get("Condition", "ByProb")) == "ByFB"
            else 0,
        )
        merged = {**ctx_feats, **temp_feats}
        row_df = pd.DataFrame(
            [{c: merged.get(c, float("nan")) for c in self.feature_columns}]
        )
        p_b = float(self.predict_batch(row_df)[0])
        return {
            "p_b": p_b,
            "p_a": 1.0 - p_b,
            "predicted_choice_b": int(p_b >= self.threshold),
            "threshold": self.threshold,
            "prior_subj_obs": len(state.subj_choices),
        }

    def update_state(
        self,
        state: ParticipantHistoryState,
        game_id: int,
        actual_choice_b: int,
        feedback_available: int,
        payoff: float | None = None,
        forgone: float | None = None,
    ) -> None:
        state.observe(
            game_id=game_id,
            actual_choice_b=actual_choice_b,
            feedback_available=feedback_available,
            payoff=payoff,
            forgone=forgone,
        )
