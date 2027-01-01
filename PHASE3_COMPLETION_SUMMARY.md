# Phase 3 Completion Summary

**Status**: Phases 1-3 complete (measurements, ablation pilots, D2 rule decision recorded).
**Phase 4 NOT started** — no budget freeze, no profile selection, no protocol freeze.

## ✅ Phase 2 Complete (3 Git Commits, local only — not pushed)

### Commit 1: `2f3e3e4` - "feat: add background traffic system (D6)"
- `envs/carla_env.py`: 10 `vehicle.audi.a2` background vehicles per episode
- 15 m exclusion radius around CAV starts from episode seed RNG
- Spawn within 80 m CAV cluster band for reproducibility
- `v2x_broadcasters='cavs_and_background'` already present
- `_last_bg_collision` tracking in `step()`
- CollisionMonitor tracks background vehicle collisions
- Fixed stale TODO in module docstring

### Commit 2: `5cf6344` - "feat: add road-awareness observation profile (D7)"
- `envs/obs_builder.py`: OBS_DIM_BASELINE=56, OBS_DIM_ROAD=60 constants
- `_road_features()` returns (curvature_norm, dist_to_next_junction, left_lane_change, right_lane_change)
- `build_observation(road=...)` optional param: zero tuple preserves 56-D byte-identical baseline, non-zero appends 4 features → 60-D
- `marl/carla_adapter.py`: removed hardcoded obs_dim!=56 validation; state_dim = n_agents * obs_dim dynamic (224/240)
- `controllers/marl_team.py`: removed hardcoded N_AGENTS/OBS_DIM/STATE_DIM/N_ACTIONS; reads dims from adapter instance
- `scripts/train_carla_marl.py`: dynamic obs_dim/state_dim validation in validate_training_config; _make_learner reads dims from config; _make_buffer dynamic dims
- `scripts/milestone9/config.py`: EnvironmentConfig obs_profile field (baseline/road); obs_dim accepts 56/60; validates profile/dim consistency; from_dict defaults obs_profile='baseline', obs_dim=56

### Commit 3: `ddb4f38` - "chore: update configs and add provenance/backup"
- `configs/m224b_main_mappo.json`: training_seeds [2311,2321,2331,2341,2351]; minimum_training_seeds 2; total_steps 60000; obs_profile baseline
- `configs/m225_study_protocol.json`: policies.algorithms ['mappo'] only; training_seeds [2311,2321,2331]; environment.obs_profile baseline
- `scripts/milestone9/run_paired.py`: create_env passes traffic_density, traffic_exclusion_radius_m, obs_profile kwargs to CarlaMultiAgentEnv; _extract_observation_summary uses OBS_DIM for 56/60 dim check
- `research/backup_pt_hashes.py`: new script walks results/ tree producing SHA-256 hash for every .pt file; outputs results/pt_hashes.json

## ✅ Phase 3.1-3.3: Phase 1 Measurements (`phase3_p1_measurements.json`)

### P1.1 Speed (Town03, no traffic)
- **15.66 decisions/second**, ~16.3 s/episode, ~256 steps/episode

### P1.2 Density sweep + reproducibility
| Density | decisions/sec |
|---------|---------------|
| 0  | 15.9 |
| 5  | 15.0 |
| 10 | 13.9 |
| 20 | 12.6 |

- Background actor counts match requested density exactly
- **Reproducibility: identical=True** (same TM seed 4242, 10 vehicles, byte-identical trajectory)

### P1.3 Road-feature cost (D7 group)
- `get_waypoint` ~106 µs, waypoint attrs <1 µs, D7 feature group **~90 µs/step** — negligible vs ~64 ms/step

## ✅ Phase 3.4-3.5: Ablation Pilots + D2 Rule Decision

All 3 pilots ran on CARLA (`carla_reproduced: true`, status `training_validation_evaluation_complete`):
MAPPO, seed 2311, Town03, 4000 steps, validation seeds [2411, 2412], Town03 eval seeds [2511-2520].

| Pilot | Config | Episodes | Train collisions | Town03 eval success | Eval route_progress | Pool: % decisions w/ 3+ candidates (training) |
|-------|--------|----------|------------------|---------------------|---------------------|-----------------------------------------------|
| 1 | baseline (no traffic, 56-D) | 19 | 3 | **0.0%** (n=10) | 0.000 | 59.3% |
| 2 | +traffic d=10 (56-D) | 23 | 5 | **0.0%** (n=10) | 0.010 | 71.1% |
| 3 | +traffic d=10 +road (60-D) | 23 | 7 | **0.0%** (n=10) | 0.009 | 50.9% |

**Observation (genuine learned behavior, not a bug):**
- Early training episodes drive to route_progress 0.5–0.86 (pipeline works end-to-end)
- Later episodes collapse to stalling ("stuck") — classic reward-hacking at a tiny 4000-step budget
- Eval/validation episodes end stuck at step 51, outcome `other`, route_progress ≈ 0

### D2 Rule Verdict (recorded in `phase3_pilot_results.json`)
- Town03 eval success across all pilots: **[0.0, 0.0, 0.0]%** — below the 10% floor
- **Verdict: `switch_to_route_progress`** — primary metric switches to `route_progress`
- Recorded from pilot data only, before freeze. No config/protocol edits made (Phase 4 work).

### Pools (recorded as required)
- % of decisions seeing 3+ candidates: baseline 59.3%, +traffic 71.1%, +traffic+road 50.9%
- Full histograms in `phase3_pilot_results.json`

## 📋 Phase 4 (NOT STARTED — explicitly deferred)
- Budget freeze from measured speeds (P1.1/P1.2 available as input)
- Profile selection (baseline vs road) from pilot results
- Protocol freeze / primary-metric switch application to `configs/m225_study_protocol.json`
- Approver: CARLA person (user)

## 📁 Artifacts

**Phase 2 Commits (3, local — not pushed)**:
- `2f3e3e4` - Background traffic (D6)
- `5cf6344` - Road profile (D7) + dynamic dims
- `ddb4f38` - Configs + provenance/backup script

**Phase 3 (this session, uncommitted until final commit)**:
- `phase3_p1_measurements.json` — P1.1-P1.3 measurements
- `phase3_pilot_results.json` — pilot analysis + D2 verdict
- `p3_p1_measurements.py`, `p3_analyze_pilots.py`, `p3_run_pilots.py` — scripts
- `configs/p3_pilot1_baseline.json`, `configs/p3_pilot2_traffic.json`, `configs/p3_pilot3_traffic_road.json`
- `results/carla_marl/p3_pilots/{pilot1_baseline,pilot2_traffic,pilot3_traffic_road}` (checkpoints not in git)
- Bug fixes: obs_profile applied end-to-end, adapter dims dynamic, contract validation restored, config traffic fields, QMIX buffer dims, 3-seed protocol test updates

**Test suite**: 673 passed, 17 skipped, 0 failed ✓

## ⚠️ Notes
- CARLA server must run at localhost:2000 for pilots (restarts lose the current map)
- `.pt` checkpoints exist only on this PC — back up via `research/backup_pt_hashes.py`
