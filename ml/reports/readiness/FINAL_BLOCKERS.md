# HUMAN.EXE Final Blockers Before Training / Production

1. **Explicit Training Authorization**: All Issue 07 entry points guard `--train` against accidental execution; no new model training is authorized yet.
2. **Real Consented First-Party Data (`HBD-1`)**: Zero real consented user decision, memory, task, goal, check-in, or outcome records exist (`AWAITING_CONSENTED_USER_DATA` for capabilities `03–05` and `08–15`).
3. **Live PostgreSQL Credentials**: `HUMAN_EXE_DATABASE_URL` is unset (service `postgresql-x64-18` is running); Fix 02 persistence code awaits live DB credential verification.
4. **Choices13K Commercial Licence Verification**: Required before commercial deployment or training `v4` aggregate risk models.
5. **GoEmotions Reddit Data Redistribution Terms**: Verify dataset-specific terms beyond `Apache-2.0` repo source licence. Also note **English-only** supervision (no Gujarati, Hindi, or Roman Gujarati validation).
6. **CPC18 Aggregate OOD Non-Independence**: Any future CPC18 individual model must be evaluated strictly on the held-out `139`-participant test split, not CPC18 aggregate OOD.
7. **Remaining Minor Software Items**: Optional PyTorch/Transformers dependencies only needed if pursuing GRU / DistilBERT / RoBERTa paths; trainers for roadmap capabilities `08–15` deferred until HBD-1 datasets exist.
