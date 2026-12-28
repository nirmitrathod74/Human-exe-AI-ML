# HBD-1 Behavioural Game Event Schema

Formal JSON schema: `data/schemas/hbd1_game_event.schema.json`  
CSV template: `data/schemas/hbd1_game_events_template.csv`

## Supported Games

1. `balloon_risk` — Sequential pump-vs-cash-out risk-taking task
2. `resource_allocation` — Trade-off allocation across competing goals
3. `delay_reward` — Intertemporal choice (smaller-sooner vs larger-later)
4. `memory_match` — Working memory and recall consistency task
5. `route_planner` — Multi-step planning and backtracking under constraints
6. `virtual_life` — Simulated multi-domain life trade-off scenarios

## Required Fields

| Field | Type | Description |
|---|---|---|
| `game_id` | string enum | One of the 6 supported games above |
| `game_version` | string | Semantic version of the game rules/UI |
| `session_id` | string | Unique session identifier |
| `pseudonymous_user_id` | string | Pseudonymous user ID (no raw PII) |
| `trial_id` | integer | 0-indexed trial number within session |
| `difficulty` | string / number | Task difficulty tier |
| `event_type` | string | e.g., `trial_start`, `action_selected`, `trial_end`, `skipped` |
| `event_timestamp` | ISO-8601 UTC | Event creation timestamp |
| `available_actions` | array[string] | Valid action labels at decision time |
| `selected_action` | string / null | Chosen action (`null` if skipped) |
| `outcome` | object | Realized trial outcome payload |
| `response_time_ms` | number / null | Elapsed time in milliseconds ($\ge 0$) |
| `consent_status` | enum | `GRANTED_PERSONAL`, `GRANTED_SHARED`, `REVOKED`, `NONE` |

> **Important**: Game telemetry is strictly descriptive and behavioural. It must **never** be used to infer clinical, medical, or psychological diagnoses.
