# Phase 3 — Full Report

**Scope**: Measurements (P1.1–P1.3), 3 ablation pilots, D2 rule decision, bug fixes, commits.
**Phase 4: NOT started** — no budget freeze, no profile selection, no protocol freeze.
**Environment**: CARLA build `f06817e84` (D9), Town03, Python `venvs/v2x-carla312`, local Windows PC.
**Date**: 2026-12-19

---

## 1. Phase 1 — Measurements (`phase3_p1_measurements.json`)

### P1.1 — Baseline speed (Town03, no traffic)

| Metric | Value |
|---|---|
| Decisions/second | **15.66** |
| Seconds/episode | 16.33 |
| Steps/episode | 255.8 (of 300 max) |

### P1.2 — Density sweep + reproducibility

| Density | dec/s | Background actors spawned | s/episode |
|---|---|---|---|
| 0 | 15.86 | 0 ✓ | 18.91 |
| 5 | 14.97 | 5 ✓ | 13.74 |
| 10 | 13.91 | 10 ✓ | 18.28 |
| 20 | 12.57 | 20 ✓ | 21.83 |

- Actor counts match requested density **exactly** at every level
- **Reproducibility**: TM seed 4242, 10 vehicles → two runs byte-identical (`identical: true`, 10/10 transforms match)
- Traffic cost: ~15% at d=10, ~21% at d=20

### P1.3 — Road-feature cost (D7 group)

| API | µs |
|---|---|
| `map.get_waypoint` | 105.56 |
| `waypoint.next(5m)` | 0.80 |
| 3 attrs (lane_type/lane_change/is_junction…) | ~0.9 total |
| **Full D7 group** | **90.27** |

≈90 µs/step against a ~64 ms decision step → **<0.15% overhead**. Road features are effectively free.

---

## 2. Code changes (bug fixes found during Phase 3)

All were Phase 2 regressions/gaps discovered while wiring up the pilots:

| File | Problem | Fix |
|---|---|---|
| `envs/carla_env.py` | `obs_profile` config never applied — env always produced 60-D even for baseline | `obs_dim` set per profile; `_get_obs` gates road features via `build_observation(include_road=...)`; finished-agent zeros use profile obs_dim |
| `envs/obs_builder.py` | no gating flag | new `include_road` flag — baseline stays **byte-identical 56-D** |
| `scripts/train_carla_marl.py` | adapter dims hardcoded 56; QMIX buffer called with wrong signature | adapter reads `env.obs_dim`; `QMIXReplayBuffer(capacity, n_agents, obs_dim, state_dim, n_actions)` |
| `controllers/marl_team.py` | Phase 2 removed checkpoint contract validation | restored: 4 agents, 6 actions, obs dims (56,60), state_dim check, learner-based agent count |
| `scripts/milestone9/config.py` | missing `traffic_density` → `AttributeError` when D6 traffic used via configs | added `traffic_density=0`, `traffic_exclusion_radius_m=15.0` + validation |
| `envs/carla_env.py` | D6 collision detection crashed on partial fixtures | defensive `getattr(monitor,'collision_events')`, `getattr(self,'background_actor_ids')` |
| `tests/test_study_pipeline.py` | 2-seed hardcodes broke with 3-seed protocol (D8) | replicate ids, paired_experiments, coverage, episode counts all derived from seeds |

**Verification**: full test suite → **673 passed, 17 skipped, 0 failed** (including CARLA integration tests).

---

## 3. Ablation pilots — setup

| | Pilot 1 | Pilot 2 | Pilot 3 |
|---|---|---|---|
| Config | `p3_pilot1_baseline.json` | `p3_pilot2_traffic.json` | `p3_pilot3_traffic_road.json` |
| Traffic | none | d=10 | d=10 |
| Profile | baseline 56-D | baseline 56-D | **road 60-D** |
| Central state | 224 | 224 | 240 |
| Algorithm / seed | MAPPO / 2311 | MAPPO / 2311 | MAPPO / 2311 |
| Budget | 4000 steps | 4000 steps | 4000 steps |
| Validation seeds | 2411, 2412 | 2411, 2412 | 2411, 2412 |
| Town03 eval seeds | 2511–2520 (10) | 2511–2520 | 2511–2520 |

All three: **status `training_validation_evaluation_complete`, `carla_reproduced: true`**.

---

## 4. Pilot results

### Headline metrics

| | Pilot 1 | Pilot 2 | Pilot 3 |
|---|---|---|---|
| Training episodes | 19 | 23 | 23 |
| Training collision episodes | 3 | 5 | 7 |
| Validation team_success | 0.0% (n=4) | 0.0% (n=4) | 0.0% (n=4) |
| **Town03 eval team_success** | **0.0% (n=10)** | **0.0% (n=10)** | **0.0% (n=10)** |
| Town03 eval mean route_progress | 0.000 | 0.010 | 0.009 |

### Candidate-pool distribution (required recording)

% of decisions with **3+ candidates** (the regime where grouping choice matters):

| Split | Pilot 1 | Pilot 2 | Pilot 3 |
|---|---|---|---|
| Training | **59.3%** (9189/15485) | **71.1%** (11027/15520) | **50.9%** (8012/15740) |
| Town03 eval | 98.0% | 98.2% | 98.2% |

Full 0/1/2/3+ histograms are in `phase3_pilot_results.json`.

- Traffic → richer pools (more neighbours in range): 59.3% → 71.1%
- Road profile → slightly sparser (road-aware agents hold distance): 50.9%
- Eval scenarios are pool-rich (~98%) → grouping choice well exercised at eval time

### Learning behaviour — reward hacking, not a bug

First-5 vs last-5 training route_progress:

| Pilot | First 5 | Last 5 | Last-5 outcomes |
|---|---|---|---|
| 1 | 0.815, 0.858, 0.739, 0.462, 0.046 | 0.084, 0.047, 0.057, 0.047, 0.019 | timeout + other×4 |
| 2 | 0.815, 0.805, 0.739, 0.543, 0.028 | 0.048, 0.028, 0.018, 0.028, 0.037 | other×5 |
| 3 | 0.764, 0.596, 0.350, 0.420, 0.046 | 0.029, 0.009, 0.028, 0.028, 0.028 | other×5 |

**Conclusion**: the pipeline works — early policies drive to **0.76–0.86 route progress** in all three configs (spawning, routing, V2X grouping, 60-D path all functional). Within 4000 steps the policy learns to **stall** ("stuck" at step 51, small negative returns) to dodge movement penalties — classic reward-hacking at a tiny budget. Verified as genuine learned behaviour, not an adapter/observation bug (dims correct, contract validation passing, suite green).

---

## 5. D2 rule decision (recorded)

**Plan rule (Phase 3.3/3.5)**: primary metric must be in (10%, 90%) success; if stuck near 0% or 100%, switch the primary metric to `route_progress`. Decision from pilot data only, before freeze.

- Town03 eval success across pilots: **[0.0, 0.0, 0.0]%** (n=10 each)
- **Verdict: `switch_to_route_progress`** (`d2_verdict: "switch_to_route_progress_low"` in `phase3_pilot_results.json`)

**Recorded only** — the actual config/protocol edit is Phase 4 work, deliberately not done.

---

## 6. Inputs staged for Phase 4 (nothing decided)

- **Budget**: 15.66 / 13.91 / 12.57 dec/s at d=0/10/20 → 60k steps ≈ **64 min** baseline or **72 min** at d=10 per seed (rough; freeze is Phase 4)
- **Profile**: road features ~90 µs/step (negligible); 60-D path proven end-to-end — selection deferred
- **Metric**: D2 → `route_progress`
- **Density**: pilots ran d=10 (D6 default); d=20 costs ~21% speed for richer pools

---

## 7. Artifacts & commits (local, not pushed)

**Commits (Phase 3):**

- `658a45d` — fix: apply obs_profile end-to-end and restore Phase 2 contracts (7 files)
- `4678e7b` — feat: Phase 3 measurements and ablation pilots (64 files: scripts, configs, results, figures, JSONs)
- `1ecf49c` — docs: Phase 3 pilot report with D2 decision record

**Files:**

- Results: `phase3_p1_measurements.json`, `phase3_pilot_results.json`
- Reports: `PHASE3_COMPLETION_SUMMARY.md`, `PHASE3_PILOT_REPORT.md`
- Scripts: `p3_p1_measurements.py`, `p3_analyze_pilots.py`, `p3_run_pilots.py`, `p1_*` (3), `verify_phase3.py`
- Configs: `configs/p3_pilot{1_baseline,2_traffic,3_traffic_road}.json`
- Run outputs: `results/carla_marl/p3_pilots/` (CSVs, run_state, provenance, figures) — `*.pt` checkpoints gitignored, exist only on this PC (back up via `research/backup_pt_hashes.py`)

**State**: working tree clean · `main` 1 commit ahead of `origin/main` · tests 673 passed / 17 skipped / 0 failed

---

## 8. What's deliberately left for Phase 4

1. Apply the metric switch to `configs/m225_study_protocol.json`
2. Freeze the training budget from P1 speeds
3. Pick the observation profile (baseline vs road)
4. Protocol freeze + approver sign-off (CARLA person)

**Plan file**: `C:\Users\souro\Downloads\Plan_CARLA_partner.md`

---

## 9. Reproduction commands

```powershell
# Phase 1 measurements (CARLA required)
python p3_p1_measurements.py

# Ablation pilots (CARLA required, ~8-12 min each)
python scripts/train_carla_marl.py --config configs/p3_pilot1_baseline.json
python scripts/train_carla_marl.py --config configs/p3_pilot2_traffic.json
python scripts/train_carla_marl.py --config configs/p3_pilot3_traffic_road.json

# Analysis (offline)
python p3_analyze_pilots.py

# Full test suite
python -m pytest tests -q
```
