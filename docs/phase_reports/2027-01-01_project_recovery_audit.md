# Project Recovery Audit — 2027-01-01

Scope: read-only inspection of `C:\Users\SINORFI\Desktop\V2X-MARL` at clean `HEAD e71ca39` (`main`, up to date with `origin/main`). No code, config, tests, results, or git state were modified; this report is the only file written.

Evidence tags used throughout: **[CODE]** current working-tree source; **[CARLA RUN]** artifacts produced by a real CARLA server on the partner machine; **[REPORT]** statements in Markdown reports (historical, not re-executed); **[OFFLINE]** non-CARLA artifacts/checks.

## Executive summary

- **Objective [CODE]:** determine whether intelligent V2X teammate selection improves cooperative driving beyond group size alone, with 4 connected autonomous vehicles (CAVs), `k=2` selected teammates, MAPPO/VDN/QMIX, CARLA Town03 training and Town04/Town05 held-out evaluation (`README.md:3-7`, `configs/m225_study_protocol.json:4`).
- **Implementation [CODE]:** complete offline pipeline: 4-agent 6-action CARLA env, 56-D baseline / 60-D road obs, V2X broadcast channel, 4 neighbor selectors + group-size control, MAPPO/VDN/QMIX learners, trainer/validator/freeze gates, Highway-Env adapter with VDN/QMIX/MAPPO trainers, and 701 collected tests.
- **Empirical status [CARLA RUN]:** **9** MARL training runs completed in real CARLA on the partner PC (Nov 30, Dec 1, Dec 19 2026), all with `selection_mode="nearest_k"`, no local `.pt` checkpoints, and no runs frozen on current code (source-hash drift + missing local checkpoints). Town03 team success on their eval episodes was **0% in 7/9 runs** and **50% on 2-episode evals in 2/9**. No MARL policy has ever been evaluated in Town04/Town05 (`scripts/train_carla_marl.py:103-107`).
- **Dominant failure mode [REPORT + CARLA RUN]:** Phase 3 MAPPO pilots learned to stall within 4000 steps (early route progress 0.76–0.86 collapsing to ~0.01–0.08), consistent with reward hacking under the reward/budget rather than an adapter bug (`PHASE3_PILOT_REPORT.md:94-113`). Phase 4 applied D2 (`route_progress` primary) and `-10.0` stuck/off-road terminal penalties **offline only**; no CARLA run has confirmed the fix (`docs/phase_reports/PHASE4_REPORT.md:4,96-106`).
- **Protocol status [CODE + REPORT]:** `configs/m225_study_protocol.json` is still DRAFT (`:2-4`); `docs/DECISIONS.md` D0–D9 contains 11 unresolved contradictions from the recent merge (`docs/phase_reports/MERGE_RECONCILIATION_REPORT.md:24-36`), including missing supervisor confirmations, 2-vs-5 seeds, D6 traffic 10 vs config default 0, D7 road layout/junction mismatch, and D9 `carla_build` not recorded.
- **Testing [CODE + MEASURED]:** `python -m pytest --collect-only -q -rs -p no:cacheprovider tests` collects 701 tests, matching `684 passed, 17 skipped`; all 17 skips are in `tests/test_contract.py` (5 from `pytest.importorskip("carla")`, 12 from `CONTRACT_STRICT` unset). 3 root-level pytest collection errors exist outside `tests/`.
- **Bottom line:** the repo is code-complete and offline-verified, but the scientific claim is unestablished. Next actionable work is (a) local resolution of protocol/config contradictions, (b) a bounded partner CARLA pilot on Phase 4 code, and (c) fresh frozen-protocol 5-seed runs on committed current code.

---

## 1. Project objective and architecture

### Verified facts
- **Research question [CODE]:** `"Does intelligent V2X teammate selection improve cooperative driving beyond the effect of group size alone?"` (`configs/m225_study_protocol.json:4`, `README.md:3`).
- **V2X role [CODE]:** pure-NumPy broadcast channel (`envs/v2x_channel.py:1-9,28-39,84-90`) with 6-field messages `[x, y, vx, vy, heading, intent]`, `range_m=50.0`, `delay_steps=0`, `loss_prob=0.0` defaults. Candidate observations come from the V2X inbox when `candidate_source="v2x"` (`envs/carla_env.py:1892-1896`); D6 sets `v2x_broadcasters="cavs_and_background"` (`docs/DECISIONS.md:599-631`).
- **Environments [CODE]:** primary CARLA env `CarlaMultiAgentEnv` (Town03/04/05, `envs/carla_env.py`) and fast Highway-Env adapter `HighwayV2XEnv` (`envs/highway_env.py`).
- **Agents/actions [CODE]:** 4 CAVs (`cav_0..cav_3`), `k=2` selected teammates, 6 discrete actions `KEEP=0, ACCEL=1, DECEL=2, EMERGENCY_BRAKE=3, LANE_LEFT=4, LANE_RIGHT=5` (`envs/obs_builder.py:30`, `envs/carla_env.py:1505-1521`, `grouping/__init__.py:32-37`). Action masks block unavailable lane changes and disable lane changes for finished agents (`envs/carla_env.py:1524-1547,2018-2034`).
- **Observations [CODE]:**
  - CARLA baseline 56-D = `ego(8) + route(6) + candidates(36 = 6 slots × 6 features) + mask(6)` (`envs/obs_builder.py:10-18,205-231`); candidate features occupy indices 14–49; mask 50–55; with `k=2`, slots 2–5 (24 features) stay zero (`envs/carla_env.py:1916`, `research/phase1_carla/phase1_report.md:119-121`).
  - Road profile 60-D (`obs_profile="road"`) appends 4 unscaled features **after the action mask and after the `[-1,1]` clip** at indices 56–59 (`envs/obs_builder.py:105-131,232-245`); junction distance is literal `2.0` if `waypoint.next(2.0)` contains a junction, else `0.0` (`envs/obs_builder.py:107-115,131`).
  - Highway-Env supports `kinematics25` (25-D) or `contract56` (56-D via `obs_builder.build_observation`); scenarios require `contract56` (`envs/highway_env.py:25-44,108-112,149-165,227-282`).
- **State contract [CODE]:** `env.state()` is a 24-D vector (`n_agents * 6`: `[x,y,vx,vy,yaw_rad,distance_to_goal]` per agent, `envs/carla_env.py:1997-2016`), but **MARL training never uses it**. `CarlaMARLAdapter` defines centralized `state = obs.reshape(-1)` → `state_dim = 224` (baseline) or `240` (road) (`marl/carla_adapter.py:23-27,37,60-72`, `train_carla_marl.py:142,146,520-524`, `configs/m224b_main_mappo.json:67-70`). Highway `state()` is 20-D (`5 × 4`, `envs/highway_env.py:535-547`).
- **Rewards [CODE]:** `RewardCalculator.DEFAULT_WEIGHTS` = `progress 1.0, collision -10.0, ttc -0.5 (threshold 3.0 s), comfort -0.05, goal +10.0, idle -0.1, team_collision -10.0` (`envs/reward.py:23-32`); Phase 4 added `off_road_terminal` and `stuck_terminal` with `TERMINAL_FAILURE_PENALTY = -10.0` (`envs/reward_integration.py:10,26-28,68-74`, `envs/carla_env.py:1340-1358`). `team_reward` is the **mean** of agent rewards per step (`envs/reward.py:138-151`, `marl/carla_adapter.py:106-111`), so `team_reward_total` is the step-summed mean, not the sum over agents.
- **Truncation bootstrap [CODE]:** on timeout the env returns zero observations plus `info["final_observation"]` and `final_inactive_agents` (`envs/carla_env.py:1276-1313`); `CarlaMARLAdapter.transition_target` uses `final_observation` for TD targets while `terminated` vs `truncated` is passed separately (`marl/carla_adapter.py:74-98`, `train_carla_marl.py:623-645,686-692`).
- **Evaluation [CODE]:** Town03 training/dev, Town04/Town05 held-out (`scripts/milestone9/protocol.py:31-37`); trainer hard-rejects `run_heldout_evaluation` (`train_carla_marl.py:103-107,148`) and records `heldout_towns_evaluated_by_training: False`. `authorize_paired_run` allows Town04/Town05 unfrozen only for non-MARL heuristic pilots (`protocol.py:441-461`).

### Assumptions
- `v2x_broadcasters="cavs_and_background"` (D6) is intended for the main study, but main configs do not set `traffic_density`, so background broadcasters are effectively absent unless configured (`MERGE_RECONCILIATION_REPORT.md:21`).
- The `ObservationHeuristicController` is a legitimate runtime/probe driver, not a substitute for trained-policy evidence (`PHASE3_PILOT_REPORT.md` usage).

### Unresolved questions
- Is `env.state()` supposed to be the centralized state for QMIX/MAPPO, or is the concatenation of local observations the intended design? Code uses the latter; `docs/env_spec.md` / `QMIX_CARLA_INTEGRATION.md` predate this contract.
- Should `intent` in V2X messages be populated from policy/planning, and should background vehicles broadcast realistic kinematic intent?
- Is the coarse `2.0`/`0.0` junction feature acceptable for the D7 road profile?

### Recommendations
- Document explicitly that centralized MARL state is concatenated local observations (224/240-D), separate from `env.state()` (24-D), and fix stale docstring TODOs in `envs/carla_env.py:10-12`.
- Resolve the `traffic_density` default before any new study run so background V2X broadcast matches D6.
- Decide whether to align D7's documented road layout/feature definition with `envs/obs_builder.py` or change the implementation.

---

## 2. Highway-Env track

### Verified facts
- **Adapter [CODE]:** `envs/highway_env.py` (`envs/highway_adapter.py` does not exist): 4 CAVs, `N_ACTIONS=6`, `_NATIVE_ACTIONS=(1,3,4,1,0,2)`, `DECISION_DT=1/5`, `PROGRESS_DISTANCE=6 m`, `CONTRACT_MIN_VEHICLES=12`, `CONTRACT_VEHICLES_DENSITY=3.0`, `ROUTE_LOOKAHEAD_M=min(10, ROUTE_FRAME_MAX)`, `TOWN="highway"` (`:25-44`). `scenario` argument requires `obs_layout="contract56"` (`:63-66`). Contract56 builds 56-D observations with stable per-episode vehicle IDs and up to 6 nearest candidates sorted by `(distance, actor_id)` (`:168-210,227-282`), route stand-ins `at_intersection=False`, `traffic_light_state="none"` (`:232-282`), action masks for lane availability (`:549-567`).
- **Scenario profiles [CODE]:** `envs/scenarios/highway_scenarios.py` + `configs/scenarios.yaml:3-52` define `h1_moderate` (12 bg, 24±0.75 m spacing, 20–25 m/s), `h1_dense` (20 bg, 15±0.5 m, 18–25 m/s), `h1_mixed_speed` (17 bg, 19±0.5 m, speed groups 15–18/21–23/26–28); validation requires 4 lanes, ≥12 bg, ≥8 m post-jitter gap (`:24-27,78-171,174-210,231-279`).
- **Trainers [CODE]:** `scripts/train_qmix_highway.py` (QMIX + VDN), `scripts/train_mappo_highway.py`, `scripts/train_common.py:24-34` (`make_env` passes only `obs_layout`, `background_vehicles`, `duration` — **no H1 scenario argument**). Defaults: 15,000 steps, eval every 3000, eval seeds 7001–7003, test seeds 9001–9030, `contract56`, `obs_dim=56`, duration 60 / 300 max steps (`train_qmix_highway.py:519-585,597-631`, `train_mappo_highway.py:526-636`).
- **Completed training artifacts [OFFLINE]:** `results/qmix_highway/highway_training_metrics.csv` has 60 rows (30 QMIX + 30 VDN, `seed==episode` 0–29, epsilon 1.0→0.05, TD loss starts ep18/ep21); e.g. QMIX ep12 return 226.77 / 300 steps / 0 collision, VDN ep26 return 260.99 / 300 steps / 0 collision (`:1,14,16,53,59`). `results/qmix_highway/qmix_highway.pt` and `vdn_highway.pt` are **Highway 25-D checkpoints**, not CARLA (`QMIX_CARLA_INTEGRATION.md:1-16`).
- **H1 scenario evaluation [OFFLINE]:** 3 JSONs under `scenario_results/` (10 seeds 100–109, 300 max steps, contract56; `docs/H1_SCENARIO_EVALUATION_REPORT.md:6-27`). In `h1_moderate`, keep-speed: 10/10 truncations, 0 collisions, return 197.70±0.53, mean min TTC 6.40; random: 10/10 collisions, 2.3 steps, return -16.04; accelerate: 10/10 collisions, 11.1 steps, return -9.50 (`scenario_results/h1_h1_moderate_20261120T211123Z.json:1418-1516`). Keep-speed survives all H1 profiles and fails the scenario gate (`docs/H1_SCENARIO_EVALUATION_REPORT.md:39-118`).
- **Three-way doc [REPORT]:** `docs/three_way_results.md:9-29,38-67,108-117` reports contract56/56-D/20-D state, 15k steps/seed, held-out means: QMIX -63.32 / collision 0.956; VDN -118.95 / 0.556; MAPPO 59.20 / 0.678 (bimodal: seeds 1,4 keep-speed clones, seeds 0/2/3 crash early); baselines random -21.40 / 1.0, keep-speed 199.74 / 0.033, accelerate -12.17 / 1.0. Raw comparison CSVs under `results/raw/` are absent; numbers are doc-reported, not recomputed.

### Assumptions
- The Highway track is a fast prototype/testbed; its `contract56` is intentionally separate from CARLA's 56-D layout (same `obs_builder` but different route/candidate sources).
- `docs/three_way_results.md` numbers come from an earlier snapshot/commit not currently reproducible from `results/raw/`.

### Unresolved questions
- Is the Highway-Env line intended to produce any CARLA-transferable policy? `QMIX_CARLA_INTEGRATION.md:5-18,63-87` says old 25-D / 20-D-state checkpoints are **not directly loadable** into CARLA's 56/60-D contract (and references absent `SpecV2X`).
- Should H1 scenarios be wired into training (`train_common.py` currently never passes `scenario`), or remain evaluation-only?
- Should keep-speed be treated as a valid baseline or a scenario/reward-design failure? No learner beats it in the three-way doc (`docs/three_way_results.md:100-151`).

### Recommendations
- Keep Highway-Env as a fast contract/unit/integration testbed rather than scientific evidence for the V2X selection claim.
- If retained for experiments, align reward, goal, and scenario pressure so trivial keep-speed is not optimal, and preserve `obs_layout`/`state_dim`/seed metadata in CSVs.
- Explicitly mark old 25-D `.pt` checkpoints as incompatible with CARLA to prevent accidental transfer.

---

## 3. CARLA track

### Verified facts

#### 3.1 MAPPO / VDN / QMIX implementation [CODE]
- Single trainer `scripts/train_carla_marl.py` (994 lines) drives all three algorithms through `CarlaMARLAdapter` (`marl/carla_adapter.py`): 4-agent 6-action contract, action masks, shared `obs_dim=env.obs_dim`, `state_dim=n_agents*obs_dim` (`train_carla_marl.py:520-524`, `marl/carla_adapter.py:23-72`).
- **MAPPO** (`marl/mappo.py`): shared masked actor `obs_dim + n_agents → 128 → 128 → 6`, centralized critic `state_dim → 2×128 → 1`, GAE with separate `terminated`/`truncated` (bootstraps on truncation, breaks recursion on either boundary), clipped PPO surrogate, entropy/value losses, defaults `lr=3e-4, gamma=0.99, gae_lambda=0.95, clip_ratio=0.2, ppo_epochs=4, minibatch_size=256` (`:23-74,77-104,281-296,393-428,525-622`). Trainer updates once per `rollout_steps` environment steps (`train_carla_marl.py:611-634`).
- **VDN** (`marl/vdn.py`): shared `AgentQNet` with one-hot agent id (`marl/networks.py:1-22`), `q_tot = sum_i Q_i`, masked ε-greedy, optional double-Q, soft target `tau=0.01`, MSE loss, `ReplayBuffer` sample via global `np.random.randint` (`:16-29,48-123`, `marl/buffers.py:12-31`). Trainer performs one update per env step after `warmup` (`train_carla_marl.py:605,635-637,642-645`).
- **QMIX** (`marl/qmix.py`): shared per-agent Q + `QMixer(mixing_dim=32, hypernet_dim=64)` with `LayerNorm(state_dim)`, softplus hypernet weights, ELU mixing + state bias, target mixer on normalized states (`:16-100,236-248,307-346,373-400`). `QMIXReplayBuffer` stores centralized states, masks, `terminated` (`:103-149,193-216`).
- **Training/eval semantics [CODE]:** `train_seed` stops on `total_steps < budget`, writes `training_metrics.csv` per episode, saves periodic checkpoints, and raises `RunStopped("training_failed_exclusion_limit", ...)` after `max_excluded_episodes_per_seed` (default 3) (`train_carla_marl.py:711-747`). `status="complete"` includes timeouts and collisions, not just success (`:701-706`); `carla_reproduced: true` means only selected checkpoint exists, status complete, `isolation_verified`, `training_updates>0`, and all checkpoints load-tested (`:943-949`) — **not task success**. Evaluation uses greedy actions (`controllers/marl_team.py:76-113`, `train_carla_marl.py:266-304`), records `collision_severity: None, collision_severity_recorded: False` (`:302`), and reports `route_completion_fraction` as **goal fraction**, while `route_progress` is mean agent route progress (`:236-263`).

#### 3.2 Phases 1–4 changes [REPORT + CODE]
- **Phase 1** (`research/phase1_carla/phase1_report.md`, CARLA build `f06817e84`, 2026-12-13): runtime/throughput and D7 road-RPC measurements with `ObservationHeuristicController`; no MARL training (`:1-31,169-183`).
- **Phase 2** (`PHASE2_FULL_REPORT.md`, 2026-12-19): D6 background traffic (`traffic_density`, `traffic_exclusion_radius_m`, `vehicle.audi.a2`, 15 m exclusion, 80 m spawn band, `v2x_broadcasters="cavs_and_background"`, `:11-22`) and D7 `obs_profile: baseline|road` 56/60-D (`:23-35`); **offline-only verification** (import checks, config validation, array checks, `:162-176`).
- **Phase 3** (`PHASE3_FULL_REPORT.md`, `PHASE3_PILOT_REPORT.md`, `PHASE3_COMPLETION_SUMMARY.md`): wired `obs_profile` end-to-end (fixing Phase 2's hardcoded 60-D env / 56-D adapter), restored `marl_team.py` contract checks, added `traffic_density`/`traffic_exclusion_radius_m` to trainer config, hardened collision handling (`:46-58`); ran 3 MAPPO CARLA pilots (2026-12-19); recorded D2 `switch_to_route_progress_low` verdict without applying config edits (`PHASE3_PILOT_REPORT.md:117-129`).
- **Phase 4** (`docs/phase_reports/PHASE4_REPORT.md`, merged via `fc65ad6`): applied D2 (`route_progress` primary, `team_success` secondary), new checkpoint rule `highest_mean_route_progress_then_team_success_on_complete_validation_episodes` with tie-breakers `validation_team_success, -validation_collision_rate, -validation_timeout_rate, -total_steps`, explicit outcomes `success/collision/off_road/stuck/timeout/other`, `off_road_terminal`/`stuck_terminal` `-10.0` penalties, 5 seeds in all main configs, stricter protocol checks (Holm, bounds, `USED_HELDOUT_SEEDS`). **Offline only:** 38 reward/termination tests, `protocol check` valid, MAPPO `--dry-run`, targeted 77 passed, full offline 638 passed / 1 deselected (`:78-107`).

#### 3.3 Learned / fixed / random neighbor selection [CODE]
- Factory `grouping/__init__.py:32-100`: `nearest_k → NearestSelector` (deterministic nearest k by Euclidean `(x,y)`, ignores 25 m radius, `:3-10,24-60`), `fixed_radius_k → FixedRadiusSelector` (up to k inside inclusive 25 m, pads empty slots → realizes group size 0/1/2, `grouping/radius.py:105-138`), `random_k → RandomSelector` (k without replacement from 50 m V2X pool, driven by `env._selection_rng` / `selection_seed`, `grouping/__init__.py:10`), `learned_k → LearnedSelector` (deterministic linear scorer over 7 ego-frame relative features `ego_frame_v2`, ridge `fit` or ES `from_weights`, `.npz` persistence with `allow_pickle=False`, `grouping/learned_sel.py:25-35,216-259,319`).
- `SizeMatchedSelector` (`grouping/size_matched.py:1-15,49-74`) wraps any strategy with `FixedRadiusSelector(25.0)` as reference: `cap = reference.selected_count`; if `cap==0` returns empty, else runs inner strategy with `k=cap` and re-pads to `k`. Equalizes group size **per identical pool/decision**, not after trajectories diverge.
- `carla_env.py:301-318,1890-1921` builds the selector and feeds only `selection.selected_records()` into `obs_builder`; `obs_builder` pads to 6 fixed slots, so strategy changes never alter 56/60-D vector length.
- `scripts/milestone9/run_paired.py:515-545,1108-1109` creates a fresh env per episode and uses **one shared controller across arms**; heuristic paired runs therefore measure selection rules under a heuristic driver, not trained MARL.
- ES selector training (`scripts/milestone9/train_learned_selector.py:325,372-382,396-408,431-432`): `seeded_rank_weighted_evolution_strategy`, requires `Town03`, `selection_k=2`, `group_size_control=NATURAL`, uses a cached frozen driving controller, optimizes `team_reward_total` over `complete` episodes (including timeouts/stuck), saves `.npz` + provenance; `check_training_follows_protocol` is a no-op when protocol is unfrozen.

#### 3.4 Tested in CARLA vs offline-only inventory [CARLA RUN + OFFLINE]
- **Real CARLA environment manifest [CARLA RUN]:** `results/validation/environment_manifest.json:2-15` — Python 3.12.10, CARLA client/server `f06817e84`, `CarlaUE4.exe` on partner PC, connectivity smoke Town10HD_Opt `2026-11-29T10:18:02Z`, git `c3c98f09...`, `git_dirty:true`, `smoke_actor_leak:false`.
- **9 MARL training runs in CARLA [CARLA RUN]**, all under `results/carla_marl/`, all `selection_mode="nearest_k"`, all `carla_reproduced:true`, none with local `.pt` files or `carla_build` in provenance:
  - M2.24 bounded (`5bc4b4e`, 2026-11-30, 1200 steps, d=0, train `[307,317]`, val `[357,367]`, eval `[377,387]` n=2): VDN success 0.0 / reward -7.365; QMIX success 0.0 / route_completion 0.0 / reward -7.890; MAPPO success 0.5 (1/2) / route_completion 0.875 / timeout 0.5 / reward 13.28.
  - M2.24b pilots (`5ad7e86`, 2026-12-01, 6000 steps, 1 seed `[2301]`, val `[2401-2403]`, eval `[2501,2502]` n=2): VDN success 0.0 / route_progress 0.150457 / reward -17.372; QMIX success 0.0 / route_progress 0.263314 / reward -38.387; MAPPO success 0.5 (1/2) / route_progress 0.861191 / reward -12.781.
  - Phase 3 MAPPO pilots (`4398b06`, 2026-12-19, 1 seed `[2311]`, 4000 steps, 16 updates, val `[2411,2412]`, eval `2511-2520` n=10): P1 baseline d=0 / 56-D → success 0.0, route_progress 0.0, reward -5.101; P2 traffic d=10 / 56-D (`working_tree_dirty:true`) → 0.0, 0.010126, -11.371; P3 traffic d=10 / road 60-D + state 240-D (`configs/p3_pilot3_traffic_road.json:15-17`) → 0.0, 0.009184, -11.370. P3 is concrete end-to-end CARLA proof of the 60-D road profile.
- **Not run [CODE + CARLA RUN]:** `configs/m224b_main_{vdn,qmix,mappo}.json` 5-seed main campaign (`results/carla_marl/m224b/main/` absent); any MARL training with `selection_mode != "nearest_k"`; any MARL evaluation in Town04/Town05 (blocked by `train_carla_marl.py:103-107`); any Phase 4 CARLA run; any `learned_k` ES run (0 `.npz` under `results/`).
- **26 paired-runner CARLA manifests [CARLA RUN]:** 24 under `results/milestone9/` (14 Town03, 10 held-out Town04/Town05 heuristic pilots) + `results/m217_smoke/m217_smoke_town03/` + `results/smoke/smoke_grouping_v1/`. All 24 `milestone9` pairs are `nearest_k` vs `random_k` under `ObservationHeuristicController`, `group_size_control` natural (default). The 10 held-out pilots used seeds in `USED_HELDOUT_SEEDS={8804,8805,8904,8905,9204,9205,9326,9327}` now blacklisted from confirmatory held-out sets (`protocol.py:35-37`).
- **`smoke_grouping_v1` [CARLA RUN]:** the **only** CARLA run with `fixed_radius_k` / `matched_fixed_radius` (`configs/smoke_grouping_town03.json`, 2026-12-01, commit `5ad7e86`, heuristic controller, scenario seed 9401 ep0, `fixed_radius_k` vs `random_k`). Both arms timed out at 300 steps, `execution_status:success`, `validation.valid:true` (`summaries/smoke_grouping_v1__seed9401__ep0.json:11-30`). `learned_k` has **0** CARLA episodes.
- **Other genuine CARLA [CARLA RUN]:** `research/phase1_carla/` P1.1/P1.2/P1.3 (2026-12-13), `phase3_p1_measurements.json`, `results/milestone7/*.json` (9 scripted V2X/neighbor ablations, 2026-11-20), `results/milestone8*` heuristic smokes, `results/api_carla.txt`.
- **Offline-only [OFFLINE]:** `results/qmix_highway/` (25-D Highway checkpoints), `scenario_results/` (Highway scripted), `results/train_log*.txt` (toy/interrupted traces), `p3_run_pilots.py` (30 s random throughput script, not the P3 training pilots), `--dry-run`, unit tests, offline comparison aggregates in `results/carla_marl/m224/*comparison*`.

### Assumptions
- Partner-machine artifacts (`C:\Users\souro\Desktop\V2X-MARL`) are authoritative for what ran; their `git_commit` and `working_tree_dirty` fields are trusted as recorded.
- `carla_reproduced:true` in existing provenance is interpreted per current code (`:943-949`) as pipeline completion, not behavioral success.

### Unresolved questions
- Where are the 9 trained `.pt` checkpoints now? None exist under `results/carla_marl/` on this machine (`0` matches).
- Will the Phase 4 terminal penalties and route-progress checkpoint rule reduce stalling in CARLA? No run exists.
- Should D6 background traffic (10 vehicles) be in the main protocol, given main configs currently default to 0?
- How should `learned_k` be trained (ES under `natural` vs evaluation under `matched_fixed_radius`) and how should `complete` be defined for ES utility?

### Recommendations
- Ask the partner for a bounded Phase 4 MAPPO pilot (same shape as P3 pilots) returning `config.json`, `run_state.json`, `provenance.json`, `training_metrics.csv`, `validation_metrics.csv`, `town03_evaluation.csv`, and selected `.pt` + sha256 (`docs/phase_reports/PHASE4_REPORT.md:114-121`).
- Before freezing, decide `traffic_density`, `obs_profile`, and `group_size_control` so training and evaluation configurations are consistent.
- Freeze protocol only after committing current code; note `collect_replicates` refuses runs whose `BEHAVIOUR_SOURCES` hashes differ from current code (`protocol.py:299-305`), so all 9 existing runs are unfreezable on `HEAD e71ca39`.

---

## 4. Research protocol

### Verified facts
- **Draft protocol [CODE]:** `configs/m225_study_protocol.json` is `"status": "DRAFT: review with the team after the M2.24b Town03 results, then freeze"` (`:2-4`). `policies.algorithms=["mappo"]`, `training_town="Town03"`, `training_seeds=[2311,2321,2331,2341,2351]`, `selection_mode="nearest_k"`, `training_configs` lists vdn/qmix/mappo (`:5-22`). Grouping strategies `["learned_k","fixed_radius_k","random_k"]`, `selection_k=2`, `fixed_radius_m=25.0`, `group_size_controls=["natural","matched_fixed_radius"]`, `primary_control="matched_fixed_radius"` (`:24-37`). `environment.obs_profile="baseline"` with **no `traffic_density` key** (`:45-47`). Development `Town03` seeds 2811–2820; held-out `Town04/Town05` seeds 2611–2630; `episodes_per_seed=1` (`:70-111`). `analysis.primary_metric="route_progress"`, `secondary_metric="team_success"`, `alpha=0.05`, `holm`, `bootstrap_resamples=10000`, `minimum_replicates_confirmatory=5`, `minimum_scenarios_confirmatory=20` (`:112-122`).
- **Main configs [CODE]:** `configs/m224b_main_mappo.json` has 5 seeds, `minimum_training_seeds=2`, `total_steps=60000`, `obs_dim=56`, `state_dim=224`, new route-progress checkpoint rule (`:13-25,67-70,74,86`); `configs/m224b_main_vdn.json:71` and `qmix.json:73` have `total_steps=20000` and the same 5 seeds / `minimum_training_seeds=2` (`PHASE4_REPORT.md:11,17,105`).
- **Validation/checkpoint selection [CODE]:** `train_carla_marl.py` validates 5 validation seeds and 10 Town03 eval seeds, requires `validation_complete_count >= ceil(len(validation_seeds) * minimum_validation_complete_fraction)` (default 1.0), scores by `validation_route_progress`, then `validation_team_success`, `-validation_collision_rate`, `-validation_timeout_rate`, `-total_steps` (`:35-40,117,477-508,557-562,755-774`). `select_checkpoints` copies selected checkpoints to `selected_<algorithm>_seed<seed>.pt`.
- **Protocol/holdout gates [CODE]:** `scripts/milestone9/protocol.py` constants `TRAINING_TOWN=Town03`, `HELDOUT_TOWNS=("Town04","Town05")`, `STRATEGIES=("learned_k","fixed_radius_k","random_k")` (**`nearest_k` is not a study arm**), `METRICS` includes `route_progress`/`team_success`, `USED_HELDOUT_SEEDS` (`:31-47`). `check_protocol` (`:158-198,234-247`) requires policies.algorithms subset of `MARL_ALGORITHMS`, Town03, ≥2 distinct training seeds, training config prefix match and shared validation/eval seeds, pairwise disjoint seed lists, held-out seeds disjoint from `USED_HELDOUT_SEEDS`, Holm and numeric bounds; **does not check `total_steps` equality across algorithms**. Frozen runs require exact ordered `tuple(cfg.strategies)==grouping["strategies"]`, exact radius/V2X match, scenario seeds in declared dev/heldout sets, and `episode_index < episodes_per_seed` (`:463-493`). `freeze_protocol` (`:336-378`) requires named approver and git-clean runtime sources + training configs; `collect_replicates` requires source-hash match and selected checkpoints (`:295-318`).
- **Seed hygiene [CODE]:** `scripts/milestone9/config.py:7-16` separates `scenario_seed` (env/spawn/route/TM), `selection_seed` (random-k RNG), `v2x_seed` (channel RNG); `scenario_seed` and `v2x_seed` are shared across paired arms.
- **Decisions D0–D9 [REPORT]:** `docs/DECISIONS.md` preserves D0–D5 with `[superseded by Dx]` markers plus incoming D6–D9 (`MERGE_RECONCILIATION_REPORT.md:5-12`). D0/D1/D3/D4 remain `NEEDS SUPERVISOR CONFIRMATION`; D3's email is "not sent"; D5's freeze approver/date placeholders are unfilled; D6–D9 say `DECIDED` with no recorded supervisor answer (`MERGE_RECONCILIATION_REPORT.md:26,36`).

### Assumptions
- D8's 5-seed MAPPO-only scope is currently the operative plan because `m225_study_protocol.json` selects `["mappo"]`, while `training_configs` still lists VDN/QMIX for potential broader comparison.

### Unresolved questions
- Are the D0/D1/D3/D4 supervisor confirmations granted, and who is the D5 freeze approver? No evidence in code/config.
- Does D8's 5-seed protocol supersede D0/D3/D4's 2-seed design for `evidence_level` (`scripts/milestone9/analyze_grouping.py:471-472` marks confirmatory at ≥5 seeds and ≥20 scenarios)?
- Should VDN/QMIX remain in the main study at 20k steps, or be dropped/explicitly bounded as exploratory?

### Recommendations
- Resolve the 11 contradictions in the table below with the supervisor before touching protocol/config, recording the answer in `docs/DECISIONS.md` without inventing approval.
- Decide whether to keep `nearest_k` as a fourth study arm or document why policies trained under `nearest_k` are evaluated zero-shot on `learned_k/fixed_radius_k/random_k` only.
- Align `traffic_density` and `obs_profile` between training configs and `m225_study_protocol.json`, and add explicit `total_steps` checks to `protocol.check_protocol` if cross-algorithm budgets matter.

---

## Contradiction table

| # | Conflict | Verified code/config state | Source |
|---|---|---|---|
| 1 | Supervisor confirmation for D0, D1 "teammate", D3, D4; D5 approver/date | D0–D4 `NEEDS SUPERVISOR CONFIRMATION`; D3 email "not sent"; D5 placeholders blank; D6–D9 `DECIDED` without recorded approval | `MERGE_RECONCILIATION_REPORT.md:26,36` |
| 2 | 2 seeds (D0/D3/D4) vs 5 seeds (D8 + configs) | `analyze_grouping.py:471-472` confirmatory at ≥5 seeds/≥20 scenarios; incoming known limitation #2 says exploratory | `MERGE_RECONCILIATION_REPORT.md:27` |
| 3 | "2 seeds per variant" under 5-seed protocol | `minimum_training_seeds=2` vs protocol requiring selected checkpoint for every seed | `MERGE_RECONCILIATION_REPORT.md:28`, `protocol.py:306-310` |
| 4 | D8 internal protocol-seed contradiction | D8 text says 5 seeds; rationale says protocol `[2311,2321]` "passes unchanged"; config has 5 | `MERGE_RECONCILIATION_REPORT.md:29` |
| 5 | D6 traffic 10 vs main config 0 | `carla_env.py` / `config.py` / `train_carla_marl.py` default `traffic_density=0`; only P3 pilot configs set 10 | `MERGE_RECONCILIATION_REPORT.md:21,30` |
| 6 | D1/D6 "enough choice" threshold | still `TO DECIDE`; no numeric threshold in code/config | `MERGE_RECONCILIATION_REPORT.md:31` |
| 7 | D2 fallback pre-registration | applied after 0% pilots; ≤10%/≥90% threshold not documented as pre-agreed | `MERGE_RECONCILIATION_REPORT.md:32`, `PHASE3_PILOT_REPORT.md:117-129` |
| 8 | 60k step budget scope | MAPPO `60000`; VDN/QMIX `20000`; `protocol.py` does not compare budgets | `MERGE_RECONCILIATION_REPORT.md:33`, `PHASE4_REPORT.md:105` |
| 9 | D9 CARLA build provenance | `Milestone9Config.carla_version="0.9.16"`; no `carla_build` in provenance; `preflight.py main()` exits 1 on mismatch (`f06817e84`) | `MERGE_RECONCILIATION_REPORT.md:22,34`, `docs/DECISIONS.md:737-754` |
| 10 | D7 road layout / junction feature | D7 says `ego+route+candidates+road+mask`; code appends road after mask and returns constant `2.0` within 2 m, not metres | `MERGE_RECONCILIATION_REPORT.md:22,35`, `envs/obs_builder.py:107-131,224-245` |
| 11 | D0 "one method short of brief" (2–3 methods) + D5 approver/date | no code/config record of sign-off or named approver | `MERGE_RECONCILIATION_REPORT.md:36` |
| 12 | README result status | `README.md:7` says `"No experimental results are reported yet."` despite 9 CARLA MARL runs and Phase 1/3 measurements | `README.md:7`, `results/carla_marl/` |
| 13 | Training vs evaluation selection modes | policies trained on `nearest_k`; frozen study arms exclude `nearest_k`; `learned_k` ES uses `natural` but primary eval uses `matched_fixed_radius` | `configs/m225_study_protocol.json:17,25-37`, `protocol.py:33`, `train_learned_selector.py:372-377` |

---

## 5. Results and limitations

### Verified facts
- **Runtime/throughput [CARLA RUN]:** P1.1 baseline (5 seeds 9101–9105, 56-D, `nearest_k`, 300 max steps): `13.548724 ± 0.395385` decisions/s (range 13.07–14.18), mean episode wall 14.14 s, mean reset 2.29 s (`research/phase1_carla/results/p1_1_baseline/summary.json:597-615`). Local P1 re-measurement (`phase3_p1_measurements.json:3-47`): 15.66 dec/s, 16.33 s/episode, 255.8/300 steps, ep1 `collision_steps=1`.
- **Background traffic [CARLA RUN]:** P1.2 density sweep (d=0/5/10/20, 3 seeds each): `13.57/11.89/11.60/10.37` dec/s; pool ≥3 percentage `10.1/74.5/87.9/94.2`; `max_pool` 3/8/13/19; CAV–background collisions `0/2/1/1`; spawn failures 0 (`research/phase1_carla/results/p1_2_density/summary.json:2-79`; `phase3_p1_measurements.json:49-468` gives local dec/s `15.86/14.97/13.91/12.57`). 10-vehicle TM determinism: two runs `identical: true`, `10/10` transforms match, TM seed 4242 (`phase3_pilot_results.json:5-11`).
- **Phase 3 pilots [CARLA RUN]:** all 3 MAPPO pilots (4000 steps, 1 seed 2311) had Town03 eval `team_success_rate=0.0` over n=10 (`PHASE3_FULL_REPORT.md:93-106`, `results_summary.json:23,26,33` of each pilot). Pool ≥3 during training: 59.3% (P1), 71.1% (P2), 50.9% (P3); Town03 eval ~98% (`PHASE3_FULL_REPORT.md:93-106`).
- **Stalling evidence [CARLA RUN + REPORT]:** first-5 vs last-5 training `route_progress`:
  - P1 baseline: `0.815, 0.858, 0.739, 0.462, 0.046` → `0.084, 0.047, 0.057, 0.047, 0.019` (outcomes timeout, other×4).
  - P2 +traffic: `0.815, 0.805, 0.739, 0.543, 0.028` → `0.048, 0.028, 0.018, 0.028, 0.037` (other×5).
  - P3 +traffic+road: `0.764, 0.596, 0.350, 0.420, 0.046` → `0.029, 0.009, 0.028, 0.028, 0.028` (other×5).
  - Eval seed 2511 ended at step 51 with `stuck=True`, `outcome=other`, `route_progress=0.0` (`PHASE3_PILOT_REPORT.md:94-113`, `PHASE4_REPORT.md:9-10`).
- **All 9 MARL runs [CARLA RUN]:** 7/9 have 0% Town03 eval team success; 2/9 (1200-step M2.24 MAPPO and 6000-step M2.24b MAPPO) report 0.5 on 2-episode evals. No run reaches the 10–90% band specified in original D2 (`docs/DECISIONS.md:282-296`).
- **Measured limitations [CODE + CARLA RUN]:** `collision_severity_recorded=False` in trainer episodes (`train_carla_marl.py:302`, `PHASE4_REPORT.md:106`); `route_completion_fraction` is goal fraction, not route distance (`train_carla_marl.py:255-258`); `status="complete"` includes timeouts/collisions (`:701-706`); `carla_reproduced` ignores task metrics (`:943-949`).

### Assumptions
- The "reward hacking" label in `PHASE3_PILOT_REPORT.md:94-113` is a plausible interpretation of first-5/last-5 CSV trajectories, not a proven causal mechanism; 4000 steps / 16 MAPPO updates is a tiny training budget.

### Unresolved questions
- Does adding `off_road_terminal`/`stuck_terminal = -10.0` and route-progress checkpoint selection actually prevent stalling? Unverified in CARLA.
- Does `traffic_density=10` plus 60-D road observations improve selection pressure or merely slow throughput further?
- Are the 9 historical runs comparable to current code given source drift and `working_tree_dirty:true` on P3 pilot2?

### Recommendations
- Report only exploratory/observed differences; avoid significance or "improves" claims until frozen-protocol runs exist (D4, `docs/DECISIONS.md:456-467`).
- Separate **measured facts** (throughput, pool richness, 0% success, stalling CSV trajectories) from **hypotheses** (reward hacking, fix efficacy) in all future reports.
- Require collision severity recording and explicit outcome/stuck counters in the next CARLA run folder.

---

## 6. Testing

### Verified facts
- **Config [CODE]:** `pytest.ini:1-2` contains only `[pytest]` and `pythonpath = .`; no `addopts`, `markers`, `norecursedirs`, skip/ignore rules. No `conftest.py` outside `.venv`.
- **Suite layout [CODE]:** `tests/` has 56 `test_*.py` modules + 3 helpers (`carla_stub.py`, `fake_study_env.py`, `study_helpers.py`) + `tests/data/highway_no_scenario_baseline.json`.
- **Collection [MEASURED]:** `python -m pytest --collect-only -q -rs -p no:cacheprovider tests` → **701 tests collected in 56 modules**, consistent with user-verified `684 passed, 17 skipped`.
- **Exact 17 skips [MEASURED]:** `python -m pytest tests/test_contract.py -q -rs -p no:cacheprovider` → `10 passed, 17 skipped in 6.38s`:
  - 5 skips: `SKIPPED [1] tests\test_contract.py:{88,97,107,114,129}: could not import 'carla': No module named 'carla'` — core contract tests `test_reset_format`, `test_action_masks`, `test_state`, `test_step_format`, `test_episode_terminates` for the `carla` fixture (`_make_carla` calls `pytest.importorskip("carla")` at `:50`).
  - 12 skips: `SKIPPED [3] tests\test_contract.py:{139,148,156,164}: set CONTRACT_STRICT=1 to run` — strict checks `test_attributes`, `test_seed_determinism`, `test_seed_changes_episode`, `test_info_keys` for toy/highway/carla fixtures (`strict_only = pytest.mark.skipif(not STRICT, reason="set CONTRACT_STRICT=1 to run")` at `:22-23`).
- **Root-level collection errors [MEASURED]:** running pytest from repo root without `tests` adds 3 errors: `research\phase1_carla\_report_fixture_test.py:149` (`KeyError: 'source_hashes'`), `scripts\test_env.py:12` and `scripts\test_termination.py:15` (`No module named 'carla'`). Not part of the 701 test suite.
- **Environment [MEASURED]:** Python 3.13.5; `pytest`, `gymnasium`, `highway_env`, `torch`, `yaml`, `numpy` present; `carla` absent; `CONTRACT_STRICT` unset.

### Assumptions
- The user's `684 passed, 17 skipped` refers to the `tests/` suite on this same environment; collection count 701 confirms the arithmetic.

### Unresolved questions
- Do the strict contract checks pass for toy/highway (and CARLA on the partner PC) when `CONTRACT_STRICT=1` is set?
- Were the CARLA integration tests claimed in `PHASE3_FULL_REPORT.md:60` (`673 passed, 17 skipped`) run on the partner PC with `carla` importable, and where are their logs?
- Should the 3 root-level collection errors be fixed or explicitly excluded in `pytest.ini`?

### Recommendations
- Run `CONTRACT_STRICT=1; python -m pytest tests/test_contract.py -q -rs -p no:cacheprovider` locally to cover the 12 opt-in strict checks (no CARLA needed for toy/highway).
- Fix or explicitly ignore the 3 root-level test files so bare `python -m pytest` is clean, and document the canonical test command in README.
- Keep the CARLA import skips explicit in reports: 684 passing tests do **not** exercise the real CARLA client/server.

### What 684 passing tests establish / do not establish
- **Establish [CODE]:** config validation (training/campaign/protocol), 56/60-D observation and action-mask contracts on toy/Highway/stubs, selector behavior (`nearest_k`, `random_k`, `fixed_radius_k`, `learned_k`, `SizeMatchedSelector`), MARL learner update/serialization and truncation bootstrap with `CarlaMARLAdapter`/stubs, protocol check/freeze/replicate gates on fixtures, reward/termination logic, paired-runner lifecycle with mocked CARLA (`tests/carla_stub.py`).
- **Do not establish:** live CARLA server/gym dynamics, Town03/04/05 driving success, real V2X message delivery under CARLA actors, collision severity, wall-clock throughput, learned policy quality, stalling fix efficacy, or frozen-study reproducibility.

---

## 7. Next steps (prioritized, small, independent)

### Verified facts
- `docs/PROJECT_STATUS.md:9-24` lists Phase 4 completed offline, Phases 5–8 not started, and partner actions: offline checks from `PHASE4_REPORT.md` + bounded CARLA MAPPO pilot returning named artifacts.
- Local machine has no `carla` module and no CARLA server (`tests/test_contract.py:50`, `results/validation/environment_manifest.json` identifies partner PC `C:\Users\souro\...`); local hardware is limited (Highway scenario metadata shows CPU-only i3 in `docs/H1_SCENARIO_EVALUATION_REPORT.md`).
- `protocol.py:299-305,359-364` blocks freezing/replicates unless current `BEHAVIOUR_SOURCES` hashes match training provenance and runtime sources/configs are git-clean.

### Assumptions
- The teammate on the CARLA machine continues to own CARLA training/evaluation runs; local work should remain offline and lightweight.

### Unresolved questions
- Which of the 11+ contradictions are supervisor decisions vs local bug fixes?
- Is the final study MAPPO-only (D8 / `m225_study_protocol.json:6-8`) or all three algorithms?
- Are frozen held-out Town04/Town05 seeds 2611–2630 acceptable given `USED_HELDOUT_SEEDS` blacklists 8 older seeds?

### Recommendations
1. **P0 — local, no CARLA (supervisor): settle the decision sheet.** Resolve the contradiction table (especially supervisor confirmations D0/D1/D3/D4, D5 approver, D6 traffic 10 vs 0, D8 2-vs-5 seeds and 60k scope, D7 road spec, D9 build provenance) and record answers in `docs/DECISIONS.md` without inventing approval.
2. **P0 — local, small config/doc fixes after P0 decisions:** align `configs/m225_study_protocol.json` and `configs/m224b_main_*.json` on `traffic_density`, `obs_profile`, seeds and budgets; update `README.md:7` stale result claim; fix stale `envs/carla_env.py:10-12` docstrings; add `carla_build` to provenance or update `preflight.py`/`config.py` to D9.
3. **P0 — local, small test hygiene:** run the strict contract checks with `CONTRACT_STRICT=1` (`-p no:cacheprovider`); fix or explicitly ignore the 3 root-level collection errors (`_report_fixture_test.py`, `scripts/test_env.py`, `scripts/test_termination.py`).
4. **P1 — partner, bounded CARLA (offline checks first):** from committed current code run `python -m scripts.milestone9.protocol check --protocol configs/m225_study_protocol.json`, `python -m scripts.train_carla_marl --config configs/m224b_main_mappo.json --dry-run`, the Phase 4 offline test command, then one short MAPPO pilot (Phase 3 pilot shape, e.g. 4000 steps) and return the full run folder + `.pt` + sha256 + `carla_build` (`docs/phase_reports/PHASE4_REPORT.md:79-94,114-121`).
5. **P1 — local, analyze returned pilot:** compare training/eval `route_progress`, `outcome` counts (`stuck`/`off_road`), selected-checkpoint validation metrics vs Phase 3 pilots; verify no near-zero-progress policy is selected when better checkpoints exist; if stalling persists, adjust reward/termination/budget as a separate small change rather than editing protocol mid-study.
6. **P2 — local, finalize/freeze protocol:** set `configs/m225_study_protocol.json` status from DRAFT, name the D5 approver, ensure training config and strategy order match `protocol.py` exactness, confirm git-clean runtime sources/configs, and run `freeze_protocol`.
7. **P2 — partner, fresh main runs on current code:** because all 9 historical runs have source-hash drift and no local checkpoints, run fresh 5-seed main training (MAPPO 60k; VDN/QMIX only if retained with explicit budget), then frozen paired evaluation across `learned_k/fixed_radius_k/random_k` under `natural` and `matched_fixed_radius`, with 10 development + 20 held-out scenarios/town using non-blacklisted seeds.
8. **P3 — local, analysis/deliverables:** run Holm-corrected grouping analysis with realized `group_size`/`size_cap` checks, label evidence level per resolved D4, and produce final reports/figures from partner-returned artifacts only.

---

## Appendix — verification commands used (read-only)

- `git status --short; git log --oneline -20`
- `python -m pytest --collect-only -q -rs -p no:cacheprovider tests`
- `python -m pytest tests/test_contract.py -q -rs -p no:cacheprovider` (with `PYTHONDONTWRITEBYTECODE=1`)
- All other findings from `read`, `glob`, `grep` inspection of working-tree files and result artifacts; no training, CARLA execution, install, git mutation, or pytest cache write.
