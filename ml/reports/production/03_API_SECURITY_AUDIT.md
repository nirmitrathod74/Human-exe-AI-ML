# HUMAN.EXE — Production Engineering Issue 03: API Security Audit (Consolidated)

**Status**: `DEFENSIVE_HARDENING_COMPLETE_DEPLOYMENT_CONFIG_PENDING`  
**Strict Compliance**: Zero training resumed, zero fitting, zero Optuna calls, zero artifact/checkpoint edits, zero sealed test access, zero external scanning, zero Git commits/pushes.  
**Machine-Readable Companions**: [`03_ENDPOINT_INVENTORY.csv`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/reports/production/03_ENDPOINT_INVENTORY.csv), [`03_AUTHORIZATION_MATRIX.csv`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/reports/production/03_AUTHORIZATION_MATRIX.csv).

---

## 1. Confirmed Defects Discovered & Corrections Applied

| # | Severity | Defect | Correction | Files Modified / Created |
|---|---|---|---|---|
| 1 | **HIGH** | Unverified `X-Authenticated-User-Id` header accepted unconditionally | Added `AuthProvider` interface; header override disabled (`401`) whenever `HUMAN_EXE_ENV=production` | [`api/config.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/api/config.py), [`api/dependencies.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/api/dependencies.py) |
| 2 | **HIGH** | No request body size limit (`413`) | Enforced `max_request_bytes=262_144` on both `Content-Length` and actual body bytes | [`api/middleware.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/api/middleware.py) |
| 3 | **HIGH** | No rate limiting (`429` + `Retry-After`) | Added `RateLimiter` ABC + `InMemorySlidingWindowLimiter` (bounded buckets, single-worker caveat documented) | [`api/middleware.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/api/middleware.py) |
| 4 | **HIGH** | No standardized sanitized error envelope; raw Pydantic validation errors echoed private values | Added unified `{"error": {"code", "message", "request_id"}}` handlers; stripped raw values from `422` and internals from `500` | [`api/error_handlers.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/api/error_handlers.py) |
| 5 | **MEDIUM** | Weak numeric/bool/NaN/inf/dim validation on feature, preference, decision & questionnaire inputs | Strict validators reject `bool`, `NaN`, `Inf`, unknown dimensions, out-of-range values, and enforce `abs(sum(p)-1) <= 1e-6` while preserving `"0"` legacy `LotShapeB` & negative payoffs | [`api/schemas.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/api/schemas.py), [`src/inference/schemas.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/inference/schemas.py) |
| 6 | **MEDIUM** | Missing CORS policy, security headers, and `Cache-Control: no-store` | Env-based CORS (blocks `*` + credentials), `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, prod-only HSTS, `no-store, private` on personalized routes, `X-Request-ID` | [`api/config.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/api/config.py), [`api/middleware.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/api/middleware.py) |
| 7 | **MEDIUM** | Unbounded `GET /v1/decisions/history` pagination | Added `limit` (`1..100`) and `offset` (`0..100_000`) query bounds | [`api/routes/personal.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/api/routes/personal.py) |
| 8 | **MEDIUM** | Raw `pred.metadata` returned from `/v1/models/risk-choice/metadata` | Allow-listed safe public keys only (no local filesystem paths or internal details) | [`api/routes/risk.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/api/routes/risk.py) |
| 9 | **LOW** | Oversized `api/main.py` (`442` lines, `create_app` `CC=43`) | Extracted cohesive routers (`health`, `risk`, `personality`, `personal`) + config/auth/middleware/error modules; `api/main.py` reduced to `145` lines | [`api/main.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/api/main.py), `api/routes/*.py` |

---

## 2. Input Validation Rules
- **Strict extra-field rejection**: `ConfigDict(extra="forbid")` on all request models (blocks client injection of `evidence_count`, `learned_weights`, `model_version`, `validation_status`, etc.).
- **Boolean/non-finite rejection**: Custom Pydantic `before` validators reject `bool`, `NaN`, `+Inf`, and `-Inf` on all numeric fields (`probability`, `payoff`, `Corr`, `option_a/b_features`, `stated_weights`, `responses`, `corrections`, `target_version`).
- **Risk-choice probabilities**: `0 <= p <= 1`, `1..50` outcomes per gamble, `abs(sum(p) - 1.0) <= 1e-6`, finite payoffs (negative losses preserved), `LotShapeB` allow-list (`{"-", "0", "Symm", "L-skew", "R-skew", "UNKNOWN_AMB"}`).
- **12D behavioural features**: Only canonical `BEHAVIOURAL_DIMENSIONS` accepted; option attributes bounded `[0.0, 1.0]` (`None` preserved distinct from `0.0`); preference weights bounded `[-1.0, 1.0]`.
- **IPIP-50 questionnaire**: Strict integer values `1..5` (rejects booleans, fractional floats, out-of-range values, `>60` items); raw values are **never** echoed back in `422` validation error envelopes.
- **Pagination & size limits**: `limit` in `1..100`, `offset` in `0..100_000`, `max_request_bytes = 262_144` (`413`).

---

## 3. Security Test Evidence
Command: `pytest tests/test_api_security.py tests/test_api.py tests/test_ipip_integration.py tests/test_postgres_api_integration.py -k "not live_postgresql" -v`  
Result: **`30 passed, 1 deselected, 1 warning in 4.35s`** (`test_api_security.py`: `5/5`, `test_api.py`: `5/5`, `test_ipip_integration.py`: `12/12`, `test_postgres_api_integration.py`: `8/8` + `1` `live_postgresql` deselected).

*(Initial run caught 3 real compatibility items — legacy `LotShapeB: "0"`, `health.database_status == "unconfigured"` contract, and `.env`-independent DB-unavailable mocking — all resolved cleanly before final pass.)*

---

## 4. Remaining Security Risks & Deployment Dependencies

| Risk | Classification | Detail & Required Action |
|---|---|---|
| Real authentication gateway / JWT provider not wired | **REQUIRES_DEPLOYMENT_CONFIGURATION** | `NullProductionAuthProvider` / `allow_dev_auth_header=False` fails closed (`401`) in production; inject verified `AuthProvider` from main backend |
| Multi-worker distributed rate limiting | **REQUIRES_DEPLOYMENT_CONFIGURATION** | `InMemorySlidingWindowLimiter` is single-worker only; back the `RateLimiter` ABC with Redis before scaling workers |
| HTTPS / TLS termination & trusted proxy config | **REQUIRES_DEPLOYMENT_CONFIGURATION** | Terminate TLS at reverse proxy/gateway; set `HUMAN_EXE_ENABLE_HSTS=true` and `HUMAN_EXE_TRUST_PROXY_HEADERS=true` only behind trusted proxy |
| Explicit production CORS origins | **REQUIRES_DEPLOYMENT_CONFIGURATION** | Set `HUMAN_EXE_CORS_ORIGINS` to exact frontend origins (never `*` with credentials) |
| Live PostgreSQL persistence & least-privilege role | **MEDIUM** | Verified separately on disposable PG 18.4 in Issue 02.1; migrate `human_exe_ml` and replace dev `SUPERUSER` role in staging |
| No structured audit log sink yet | **MEDIUM** | Sanitized error logs currently use stdlib logging (dedicated observability issue) |
| Starlette/httpx deprecation warning | **LOW** | Pre-existing TestClient warning only |

> **Do NOT claim the entire application is secure or production-ready solely because unit/integration tests pass.**
