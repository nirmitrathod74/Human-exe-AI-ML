# HUMAN.EXE ML Training Readiness Summary (Issue 05)

## Ready for Authorized Training (No Training Executed in Issue 05)
1. **Text Emotion Classification** (`goemotions`, `Apache-2.0`): `54,263` labelled rows (`43,410 / 5,426 / 5,427` official splits), `0` missing, `0` duplicate IDs — ready once explicitly authorized.
2. **Individual Risky-Choice Modelling (Separate Research Prototype)** (`cpc18`, `CC-BY-4.0`): `694,500` individual choices (`926` humans × `750` trials, `0` duplicate rows) — strictly separate from both aggregate Choices13K models AND real-world career/life HBD-1 personalization; preserve existing `1,160` aggregate OOD evaluation records separately!
3. **Aggregate Risk Prediction** (`choices13k`): Already trained & verified (`v1`, `v2`, `v3`); commercial license still requires explicit verification.

## NOT Ready (`AWAITING_CONSENTED_USER_DATA` — 10 Capabilities)
Personalized career/life decision prediction, preference learning, adaptive learning, memory ranking, task completion, goal achievement, productivity, recommendation ranking, decision satisfaction, regret prediction, next-action prediction.

## Deterministic / Non-ML Ready
- **IPIP-50 Personality Scoring**: Verified official key (`VERIFIED_OFFICIAL_IPIP_ORI_ORG`), not an ML model.
- **Behavioural Anomaly Detection**: MAD robust Z-score descriptive baseline ready (needs user baseline history).

## Licence-Restricted / Excluded
- **OpenPsychometrics BIG5** (`CC-BY-NC-SA` non-commercial) — excluded.
- **MovieLens** (research-only) — excluded.
- **CPC15** (`CC-BY-4.0`, subset of CPC18) — excluded to prevent duplicate counting.
