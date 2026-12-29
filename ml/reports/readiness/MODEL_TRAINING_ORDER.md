# HUMAN.EXE Recommended Model Training Order

| Order | Model / Task | Status | Why This Position | Primary Blocker |
|---:|---|---|---|---|
| **1** | **CPC18 Individual Risky-Choice** | `TRAINING_PIPELINE_READY` | Already downloaded, **`CC-BY-4.0`**, `694,500` real repeated trials (`926` users), directly validates HUMAN.EXE's core sequential personalization & prequential update design | Explicit authorization to train |
| **2** | **GoEmotions Multi-Label Emotion (English)** | `TRAINING_PIPELINE_READY` | Already downloaded (`54,263` rows, `28` labels), canonical zero-overlap manifest ready; fast TF-IDF baseline before optional Transformer | Explicit authorization + verify Reddit data terms |
| **3** | **HBD-1 Personalized Choice (Core Product)** | `AWAITING_REAL_DATA` | Software & Fix 01/02/04 fully complete; highest commercial priority once real consented decisions exist | Real consented HBD-1 user decisions + live PostgreSQL credentials |
| **4** | **Aggregate Risk Prediction V4** | `BLOCKED_BY_LICENCE` | Software, `169`-feature V4 schema, and strict `5×3` nested CV ready; existing v1/v2/v3 already verified | Choices13K commercial licence verification + low marginal ROI |
| **5+** | Roadmap Capabilities `08–15` | `AWAITING_REAL_DATA` | Contracts exist in `roadmap_models.py`; require first-party consented interaction & outcome logs | Real HBD-1 longitudinal datasets |

> **Already Complete (No Training Needed)**: `06` IPIP-50 Personality Profiling, `07` Behavioural Change Detection (MAD), `16` Behavioural Anomaly Detection (MAD baseline).
