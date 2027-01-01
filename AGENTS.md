# HUMAN.EXE AI/ML — Repository Engineering Rules

These rules apply to all engineering agents and contributors working in this repository.

## Mandatory Model-Training Approval Rule

1. **Explicit user approval is required** before executing any:
   - model training, retraining, or fine-tuning,
   - hyperparameter optimization or search (e.g., Optuna),
   - cross-validation model fitting or preprocessing fitting,
   - evaluation that fits personalization parameters (e.g., `fit_delta`),
   - population model fitting or model artifact regeneration,
   - tests that perform actual estimator or preprocessor fitting.

2. **Before requesting training approval**, always present:
   - Model name and purpose.
   - Dataset and exact feature set / prediction horizon.
   - Expected runtime.
   - CPU, GPU, RAM, and VRAM requirements.
   - Expected improvements and known limitations.
   - Output artifact and experiment paths.
   - Risks and rollback strategy.

3. **Permitted without separate training approval:**
   - Read-only inspection and static analysis.
   - Code implementation, documentation, linting (`ruff`), and formatting.
   - Genuinely non-training tests (verified to perform no fitting/optimization, preserving `pyproject.toml` pytest marker exclusions).

## Data, Artifact, Privacy & Release Safeguards

4. **Never access sealed evaluation data** (e.g., `partition == 'test'` in `CPC18_PARTITION_MANIFEST.csv`) without separate explicit authorization.
5. **Never overwrite historical experiment artifacts**, frozen run manifests, population OOF caches, existing trained model binaries, or applied Alembic migrations. Write new runs to fresh versioned directories.
6. **Never promote candidate models to production** or change `commercial_eligible` / `api_serving_ready` status without explicit approval.
7. **Always preserve the distinction** between development/benchmark metrics and real-user product validation (e.g., CPC18/Twin-2K/UCI administrative datasets vs genuine first-party HUMAN.EXE user data).
8. **Never expose credentials, `.env` values, API keys, database connection strings, private user records, or secrets** in code, logs, reports, or commits.

## Repository Conventions

- Python environment: `ml/.venv/Scripts/python.exe` (managed with `uv`, Python `>=3.11`).
- Default pytest excludes `real_training`, `sealed_evaluation`, `live_database`, and `external_network`.
- Stage only intended files explicitly (never use `git add .` or force-add gitignored artifacts, raw datasets, caches, or model binaries).
- Keep commits small, conventional, and scoped to verified work.
