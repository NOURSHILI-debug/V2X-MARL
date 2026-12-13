# Phase 0 inspection — CARLA side (P1.1–P1.3)

Date: 2026-12-13. Read-only. No project source, config, result or manifest was
modified. New files live only under `research/phase1_carla/`.

Repository HEAD at inspection: `ff28a017d89800ddcefd373a0e91e6ea47fc00c2` (branch `main`, `git status --porcelain` empty).

## 1. CARLA connection and environment assumptions

- Client: `envs/carla_env.py:145-147`; `carla.Client(host, port)` with
  `host="localhost"`, `port=2000`, timeout 30 s (`:146`); non-local hosts are
  rejected (`:148-152`).
- Server executable from the last recorded manifest:
  `C:\Users\souro\Downloads\CARLA_Latest\CarlaUE4.exe`
  (`results/validation/environment_manifest.json`). Windowed, default quality,
  no graphics flags (`docs/env_spec.md:14`).
- Client and server both report build `f06817e84`, identical to the 2026-11-29
  manifest. The pip wheel is `carla 0.9.16`. `scripts/milestone9/preflight.py:80`
  compares the string to `"0.9.16"` and therefore reports this build as a
  mismatch even though client and server match; same build as the M2.24b smoke
  run.
- Preflight also requires >=10 GB free disk (`preflight.py`, disk check). At the
  time of writing: 16.69 GB free on C:, commit-free 12.94 GB.

## 2. Initialization and cleanup

- Constructor: validates town, loads the map only if the requested town differs
  (`_load_town`, `envs/carla_env.py:198-224`), captures the original world
  settings (`:154`), captures the actor inventory (`:155`), acquires an
  experiment-owned local Traffic Manager lease (`:158`), then sets the world
  synchronous (`:162`).
- Every reset destroys all owned actors and refuses to start if cleanup or
  world-settings restoration is not verified (`:946-954`).
- `close()` restores world settings, destroys owned actors and sensors, and
  disposes the TM lease (`:611-674`). Cleanup is verified against a batch
  response and an actor-inventory check (`_destroy_actors`, `:485-610`).
- Owned actors are registered through `_track_actor` (`:268-274`); the collision
  monitor sensors are registered too (`:1058-1060`, `envs/safety.py:28-57`).

## 3. Synchronous mode and time steps

- Simulation step `SIM_DT = 0.05` (20 Hz), decision step 0.2 s (5 Hz),
  `TICKS_PER_STEP = 4` (`envs/carla_env.py:62-63`; `envs/metrics.py:8`
  `DECISION_DT_SECONDS = 0.2`).
- `MAX_STEPS = 300` decisions = 60 s simulated (`envs/carla_env.py:64`;
  `configs/m224b_main_mappo.json:68`).
- The world is switched synchronous at construction (`:161-163`) and in every
  reset (`:955-956`). The preflight checks that a fresh server is not left in
  synchronous mode (`scripts/milestone9/preflight.py:84-88`).

## 4. Traffic Manager configuration and ownership

- Dedicated local TM port **18000** (`envs/carla_env.py:87`; `:925-929`).
  Not the shared 8000 that `scripts/smoke_connect.py` uses.
- `TrafficManagerLease.acquire` inspects the Windows TCP table and fails closed
  if another CARLA client or a foreign TM listener/owner is present
  (`envs/traffic_manager_ownership.py:33-89`, `:108-190`); `step()` re-verifies
  exclusivity every decision (`envs/carla_env.py:1114`).
- Per episode: `tm.set_random_device_seed(self.seed)` (`:959`), CAV target speed
  9 m/s (`CRUISE_SPEED_MPS`, `:76`; `_set_tm_target_speed`, `:1394-1404`),
  `auto_lane_change(..., False)` and `ignore_lights_percentage(..., 0)` for the
  CAVs (`:995-996`).

## 5. Background vehicles

- **No background vehicle spawning exists.** `reset()` spawns one
  `vehicle.tesla.model3` per controlled agent and nothing else
  (`:962-1004`). The trainer passes no traffic parameter
  (`scripts/train_carla_marl.py:331-347`), and the paired-run config has none
  (`scripts/milestone9/config.py:89-119`).
- The **receive/send path already supports** background vehicles:
  `_build_v2x_senders` adds every non-CAV vehicle when
  `v2x_broadcasters="cavs_and_background"` (`:1538-1563`), and
  `_v2x_candidates` keeps those within 50 m (`:1565-1625`). Ground-truth
  `get_candidates` also scans all `vehicle.*` actors (`:1467-1494`).
- Protocol and configs already demand `cavs_and_background`
  (`configs/m225_study_protocol.json:42`;
  `scripts/milestone9/protocol.py:212-215`;
  `scripts/milestone9/config.py:154-155`).
- Consequence: with background traffic, `candidate_pool_size` grows, but the
  observation still receives only the `selection_k=2` selected records (§7).

## 6. Candidate selection and logging

- Observation: 8 ego + 6 route + 6×6 candidate + 6 action mask = 56
  (`envs/obs_builder.py:10-16`).
- Candidate pool: up to 50 m, sorted by distance then actor id
  (`envs/carla_env.py:1455-1494`; `envs/obs_builder.py:25`, `:133-142`).
- With a selector installed (all study configs), only
  `selection.selected_records()` reach the observation
  (`envs/carla_env.py:1788-1817`; `grouping/base.py:58-60`). At most `k`
  slots can be non-zero.
- Per-decision metadata: pool size, selected ids/scores, missing slots, size cap
  (`_selection_metadata`, `:313-331`), exposed in `info["per_agent"][a]["selection"]`
  (`:1312-1317`) and in the V2X receive metadata (`:1305-1311`).
- Episode/step CSVs written by the M9 runner contain `candidate_pool_size`,
  `selected_count`, `candidate_ids`, `selected_candidate_ids`,
  `observation_summary` (candidate block, slot ids, valid count), etc.
  (columns of
  `results/smoke/smoke_grouping_v1/episodes/smoke_grouping_v1__seed9401__ep0__fixed_radius_k_steps.csv`).

## 7. Verified answers about `selection_k` and the 24 zero values

1. **Does any study arm use `selection_k > 2`?** No. Every config in
   `configs/` sets `selection_k: 2`, the draft protocol sets 2
   (`configs/m225_study_protocol.json:29`), the protocol check requires 2
   (`scripts/milestone9/protocol.py:204-206`), the paired-run config requires 2
   (`scripts/milestone9/config.py:117-119`), and the trainer rejects anything
   else (`scripts/train_carla_marl.py:77-78`).
2. **Actual `selection_k` per arm:** all 12 planned arms (3 strategies × 2
   group-size controls × 2 seeds) use `k = 2`; only the strategy and the
   group-size control differ.
3. **Natural vs size-matched:** both use `k = 2`. The matched condition wraps
   the strategy in `SizeMatchedSelector` capped by the fixed-radius (25 m)
   count (`grouping/__init__.py:56-72`); it only removes teammates, never adds
   any.
4. **The 56 values** (`envs/obs_builder.py:110-171`):
   - ego (0–7): speed, longitudinal accel, heading error, lateral offset,
     lane index, lane count, distance to goal, route progress;
   - route (8–13): next waypoint x/y in ego frame, speed limit, at-intersection
     flag, traffic-light state, distance to next waypoint;
   - candidates (14–49): 6 slots × 6 features (relative x, y, vx, vy, heading
     delta, constant 1.0 valid flag);
   - action mask (50–55): keep/accel/decel/brake/left/right.
5. **The 24 permanently zero values:** candidate slots 3–6, i.e. flat indices
   **26–49** (0-based), because only `k=2` selected records are passed to the
   builder. Verified empirically on both smoke arms: in 1200/1200 agent-steps
   the four tail rows of the candidate block were all zero
   (`results/smoke/.../{fixed_radius_k,random_k}_steps.csv`,
   `observation_summary.candidate_block`).
6. **Unused capacity or padding?** They are unused **capacity**, not masked
   padding. There is no per-candidate mask feature; slot 6's 1.0 is a validity
   flag only. The 6 driving-action mask bits are unrelated.
7. **Could background vehicles make them non-zero?** Not while `k=2`. Background
   traffic enlarges the *pool* fed to the selector, but the observation only
   ever receives the 2 selected records. The 24 values become reachable only if
   `selection_k >= 3` (up to 6 with enough neighbours) or if selection is
   disabled (legacy full-pool mode, which with 4 CAVs alone fills at most 3
   slots). This is the key confirmation for the partner: the 24 zeros are a
   `k=2` design consequence, not a bug, and adding traffic alone will not
   change them.

## 8. Collision monitoring

- One collision sensor per CAV (`envs/safety.py:28-57`), recording the
  collision event and `other_actor_id` (`:98-119`).
- The sensor is attached after the 5 physics-settle ticks in `reset()`
  (`envs/carla_env.py:1056-1060`).
- Therefore collisions with background vehicles are observable; collision
  severity is not recorded (DECISIONS D2 limitation 9).

## 9. Existing MAPPO pilot checkpoints

- The pilot provenance records `selected_checkpoint =
  results\carla_marl\m224b\pilot\mappo_seed2301_20261130_v1\selected_mappo.pt`
  with SHA-256 `cfad60a8…` (`.../mappo_seed2301_20261130_v1/provenance.json`,
  `selected_checkpoint` keys).
- **The file is absent.** A recursive `*.pt` scan of the repository finds only
  `results/qmix_highway/{qmix_highway,vdn_highway}.pt`. `.pt` files are
  git-ignored (`.gitignore:8`). The P1.2(E) checkpoint evaluation is therefore
  blocked unless the file is recovered from a backup.

## 10. Protocol and configurations

- `configs/m225_study_protocol.json`: algorithms vdn/qmix/mappo (`:6-10`),
  seeds 2311/2321 (`:12-15`), `nearest_k` (`:16`), k=2, radius 25 m, range 50 m
  (`:29-31`), controls natural + matched (`:32-35`), V2X 50 m / no loss / no
  delay / cavs_and_background (`:39-42`), Town03 development, Town04/Town05
  held-out (`:67`, `:80-83`), primary metric `team_success` (`:109`).
- `configs/m224b_main_mappo.json`: Town03, cluster spawn within 45 m (`:4-7`),
  v2x (`:8-9`), seeds 2311/2321/2331 (`:11-15`), 4 agents / 56-D / 224 state /
  6 actions / 300 steps (`:63-68`), nearest_k k=2 (`:69-70`), 20 000 training
  steps (`:71`), checkpoint rule on validation reward (`:83`).
  Note: the config trains 3 seeds while the protocol uses 2 (open decision D0).
- All `BEHAVIOUR_SOURCES` hashes (25 files under `envs/`, `grouping/`, `marl/`)
  match the MAPPO pilot provenance exactly; `envs/carla_env.py` is
  `2c64090081c0…` in both. The runtime code is unchanged since the pilots.

## 11. Existing scripts and tests relevant to measurement

- `scripts/check_tick.py`: 20 KEEP steps, **2 agents**, legacy selection — not
  the study configuration.
- `scripts/check_obs.py`: 100 episodes × 300 steps, random legal actions,
  legacy selection, ground-truth candidates — measures the wrong contract for
  P1.1 and is long.
- `scripts/demo_carla.py`: scripted demo, 4 agents, spectator camera.
- `tests/test_contract.py`: 9 CARLA contract tests (reset, masks, state, step
  format, termination, attributes, seed determinism, info keys). It waits for a
  live server and is skipped/ignored in offline runs.
- None of these measures the study configuration's decision throughput, so
  P1.1 needs a new scratch script under `research/phase1_carla/`.

## 12. Blockers and observations

- **CARLA is not running** at the end of this inspection (no `CarlaUE4`
  process, port 2000 closed).
- Earlier in the session CARLA exited twice; one captured stderr snippet
  reported "The paging file is too small for this operation to complete"
  while free disk was 2.1 GB and commit-free 0.6 GB. Free space and commit
  headroom are now healthy (16.7 GB / 12.9 GB); stability must be confirmed by
  the first timed run.
- MAPPO pilot checkpoint file missing (§9).
- Preflight's version gate is a strict string comparison and will stay red for
  build `f06817e84` even though client and server match.

## 13. Planned measurement design (for approval, not yet run)

- Scratch scripts only: `research/phase1_carla/`.
- P1.1: the study environment settings (`nearest_k`, k=2, v2x,
  `cavs_and_background`, cluster ≤45 m, 4 CAVs, 300 steps, Town03), a
  deterministic controller, scratch seeds outside the study seed lists,
  repeated episodes; record wall time, decision count, decisions/s, sim
  steps/s, seconds/episode, termination reason, cleanup status. Report reset
  time separately from step time.
- P1.2: spawn 0/5/10/20 TM-driven background vehicles in the scratch script
  (never in `envs/`), track and destroy them explicitly, keep the CAV setup
  identical, and measure speed, pool distribution, collisions, spawn failures,
  and paired-seed reproducibility.
- P1.3: time the waypoint/speed-limit/junction/adjacent-lane queries per step on
  a live server; list availability, normalization needs and leakage risks.

## 14. Exact command to start CARLA (per guide)

```powershell
Start-Process "C:\Users\souro\Downloads\CARLA_Latest\CarlaUE4.exe"
```

Wait until the map is visible and `Test-NetConnection localhost -Port 2000`
reports `TcpTestSucceeded : True` before any measurement run.
