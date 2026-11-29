# CARLA Experiment Readiness Report

**Date:** 2026-11-29
**Author:** CARLA-side execution / research validation
**Scope:** Read-only verification of the current repository plus one bounded, reversible CARLA smoke/pilot. No learned-selector implementation, no training, no commits, no merges, no destructive git operations. Existing work was not modified.
**Evidence base:** direct code inspection, a full offline test run, live CARLA 0.9.16 client/server checks, and a 3-step 4-CAV V2X pilot. Raw pilot evidence is stored outside the repo at `C:\Users\souro\AppData\Local\Temp\opencode\carla_pilot_evidence.json`.

This report intentionally does **not** repeat the planning in `docs/research/RESEARCH_DESIGN.md` or `docs/research/OPEN_RESEARCH_DECISIONS.md`; it records engineering readiness only.

---

## 1. Repository snapshot

| Item | Value |
|---|---|
| Branch | `main` |
| HEAD | `c3c98f09aed448673910f24afbd9e25ca54e6792` |
| HEAD subject | Merge PR #8 `feat/scenario-h1-dense-highway` |
| Working tree | No tracked modifications; only pre-existing untracked audit/research/evidence files |
| Recent history | PR #7 (`feat/teammate-selection`) and PR #8 (H1 scenario) merged |
| System Python | 3.13.3 |
| CARLA Python env | `C:\Users\souro\venvs\v2x-carla312` (Python 3.12.10) |
| CARLA package | `carla` **0.9.16** (pip metadata) |
| CARLA install | `C:\Users\souro\Downloads\CARLA_Latest` |

Untracked files present before this audit (unchanged): `docs/BRANCH_HANDOFF_FEAT_TEAMMATE_SELECTION.md`, `docs/REPO_STATUS_AUDIT.md`, `docs/audit/*`, `docs/research/*`, `results/validation/*`, `scripts/smoke_connect.py`. This report adds one new file (`docs/research/CARLA_READINESS_REPORT.md`). The follow-up M9 runner pilot-pair attempts created three untracked artifact directories under `results/milestone9/readiness_pilot_seed7*`; **no tracked files were modified or overwritten**.

### Architecture (source map)

- `envs/base.py` — env contract v1 (`MultiAgentEnv`), 6-action enum, candidate constants (`M_CANDIDATES=6`, `CAND_FEATURES=6`), required info keys.
- `envs/carla_env.py` — CARLA multi-agent env (synchronous 20 Hz, 5 Hz decisions, 56-D obs, selection + V2X wiring, reward, termination).
- `envs/highway_env.py` + `envs/scenarios/highway_scenarios.py` + `configs/scenarios.yaml` — Highway-Env 4-CAV scenarios (H1).
- `envs/obs_builder.py` — pure-NumPy 56-D observation builder.
- `envs/v2x_channel.py`, `envs/v2x_adapter.py` — pure-NumPy V2X broadcast channel and message→candidate adapter.
- `envs/reward.py`, `envs/reward_integration.py`, `envs/metrics.py`, `envs/termination.py`, `envs/safety.py`, `envs/control.py`.
- `grouping/` — `Selection` result, `NearestSelector`, `RandomSelector`, `LearnedSelector` placeholder, `make_selector` factory.
- `marl/` — VDN, QMIX, MAPPO, networks, buffers, normalization, heuristic controller.
- `controllers/` and `policies/` — observation-conditioned heuristic controllers.
- `scripts/milestone9/` — paired nearest/random CARLA runner (config, logging, validation).
- `tests/` — 415 collected tests.

### Contracts verified

- **Observation (56-D):** `ego 8 + route 6 + candidates 6×6 + mask 6` (`envs/obs_builder.py:10-16`). Normalized to `[-1, 1]`, `float32`, candidate range 50 m, candidates sorted by distance then actor id, zero-padded with `valid` flag (`build_observation`, `envs/obs_builder.py:84-175`). Verified by tests and live pilot (all obs `(56,)`, `float32`, finite).
- **Actions:** canonical 6 (`KEEP, ACCEL, DECEL, BRAKE, LANE_LEFT, LANE_RIGHT`, `envs/base.py:30-39`). CARLA applies them through the Traffic Manager (target speed / forced lane change); lane changes that violate the mask are downgraded to `KEEP` and counted as `invalid_action` (`envs/carla_env.py:770-798`).
- **Termination:** priority `collision → goal(all) → off_road(51) → stuck(50, grace 25) → timeout` (`envs/termination.py:38-101`). Step info exposes `collision`, `goal_reached`, `steps`; final step adds `success`, `min_ttc`, `jerk` (`envs/termination.py:104-180`).
- **Reward:** progress, collision, TTC safety, comfort, goal, idle, team-collision; `team_reward = mean(r_i) + team_collision` (`envs/reward.py:20-151`, `envs/reward_integration.py`).
- **Metrics:** capped longitudinal TTC (10 s), jerk and longitudinal dynamics (`envs/metrics.py`).
- **V2X channel:** pure NumPy, seeded, range + Bernoulli loss + fixed delay; messages `[x, y, vx, vy, heading, intent]` (`envs/v2x_channel.py`). Adapter preserves `age`/`intent` metadata (`envs/v2x_adapter.py`).
- **Selectors:** `nearest_k` deterministic; `random_k` without replacement using an explicit `numpy.random.Generator`; `learned_k` is a placeholder that raises `NotImplementedError` (`grouping/learned_sel.py:24-42`). Factory rejects unknown modes without silent fallback (`grouping/__init__.py:34-61`).

### Learned-selector status

**Not implemented.** `LearnedSelector.select` raises `NotImplementedError` (`grouping/learned_sel.py:39-42`). The M9 config hard-limits strategies to `("nearest_k", "random_k")` and Town03 (`scripts/milestone9/config.py:24-25, 83-106, 202-205`). The paired runner therefore cannot execute a 3-variant comparison.

### Current runners

| Script | Purpose | CARLA needed |
|---|---|---|
| `scripts/milestone9/run_paired.py` | Paired `nearest_k`/`random_k` CARLA episodes; `--pilot` one pair, `--dry-run-config` plan only | Yes (except dry-run) |
| `scripts/smoke_heuristic_carla.py` | M8 heuristic smoke, nearest + random, writes `results/milestone8/` | Yes |
| `scripts/evaluate_h1_scenarios.py` | H1 Highway scripted-policy evaluation | No |
| `scripts/train_qmix_highway.py`, `train_mappo_highway.py` | Highway MARL training | No |
| `scripts/evaluate_comparison.py`, `plot_comparison.py` | Held-out comparison / plots | No |
| `scripts/smoke_connect.py` (untracked) | Minimal connectivity/spawn smoke | Yes |

---

## 2. Verified existing engineering progress

- Full 56-D observation, 6-action, reward, termination, metrics, safety and V2X stack are implemented and unit/integration tested.
- V2X candidate source (`candidate_source="v2x"`) is wired into the CARLA env, including broadcaster selection and per-step channel statistics.
- Nearest and random selection are wired into the observation path (selected records feed `build_observation`).
- A reproducible paired-experiment scaffold exists (validated config, seed derivation, atomic logging, pair validation, checksums).
- Highway MARL (VDN/QMIX/MAPPO) and a three-way comparison exist, but only on Highway-Env, not CARLA.
- Prior live-CARLA evidence exists (M7 comm-sensitivity JSON, M8 heuristic smoke, M9B preflight, today's 10:18 connectivity manifest).

---

## 3. Current test evidence

Run in `C:\Users\souro\venvs\v2x-carla312` (Python 3.12.10, CARLA 0.9.16 installed).

| Command | Result |
|---|---|
| `python -m pytest tests -q` | **398 passed, 17 skipped** in 272.66 s |
| `pytest tests/test_contract.py -k carla -q` (live CARLA) | **5 passed, 4 skipped**, 18 deselected in 38.39 s |
| `CONTRACT_STRICT=1 pytest tests/test_contract.py -k carla -q` (live) | **9 passed**, 18 deselected in 64.40 s |
| `python -m scripts.milestone9.run_paired --pilot --scenario-seed 7` (live, warm Town03) | **Failed** — runner defects, `pairs_valid_for_analysis=0` (see §7.1); no pair completed |

- The 17 skips in the full run are expected: strict-only contract tests (`CONTRACT_STRICT` unset) and CARLA-server-dependent tests (server was not running during that run). They were covered by the two live runs above.
- Unit/integration and contract tests are green. The **live M9 runner path is not yet green** because of two pre-existing runner defects plus a cold-load timeout (detailed in §7.1); these are not caught by the test suite because the tests call `main()`/helpers in-process rather than executing the CLI against a live server.

---

## 4. CARLA readiness

Checked immediately before launch: **no CARLA process and no listener on port 2000**, so no other experiment was running.

| Check | Result |
|---|---|
| CARLA Python client package | `carla` **0.9.16** |
| Client/server version strings | both `f06817e84` (match) |
| Server semver via API | Not readable (hash only) — see caveat |
| Simulator startup | `CarlaUE4.exe` launched (windowed, default quality) |
| RPC port | 2000 listening |
| Map load | `Carla/Maps/Town03` loaded successfully |
| Town03 assets | present (`Town03.umap`, `Town03_Opt.umap`, etc.) |
| Traffic Manager | port 8000 reachable |
| Synchronous mode | set (`synchronous_mode=True`, `fixed_delta_seconds=0.05`) and restored |
| Basic spawn/cleanup | 1 vehicle spawned, 2 ticks, destroyed; `0 → 0` vehicles, **no actor leak** |
| Shutdown | CarlaUE4 + `CarlaUE4-Win64-Shipping` stopped; port 2000 closed; no CARLA processes remain |

**Caveats (honest):**
1. Town03 load exceeded the 20 s default client timeout; it succeeded with a 180 s timeout. Budget ~1–3 min for map loads on this laptop.
2. The server binary is a `CARLA_Latest` build whose CHANGELOG contains post-0.9.16 entries; the Python client dist is 0.9.16 and client/server hashes match. The exact server semver is not exposed by the API. This matches the earlier M9B `A_connectivity_version_map = PARTIAL` finding.
3. TM settings read-back is limited (known M9B limitation).

---

## 5. Scenario inventory

### 5.1 CARLA M9 free-drive / cluster scenario (current main)

- **Purpose:** 4-CAV cooperative free driving on Town03 with background traffic; the actual CARLA experiment used by M9.
- **Vehicles:** 4 CAVs (`cav_0..cav_3`) + CARLA background traffic; cluster spawn within 45 m; Town03.
- **V2X:** Yes — `candidate_source="v2x"`, range 50 m, loss 0, delay 0, broadcasters `cavs_and_background`.
- **Selection influence:** Yes — `nearest_k`/`random_k`, `k=2`, selected records feed the 56-D observation.
- **Suitability:** Good for smoke/pilot; usable as a first main-experiment scenario with explicit scoping.
- **Limitations:** Single free-drive scenario, no forcing/lane-change roles; no unseen-town split; first decision step has an empty V2X inbox (cold start); TM nondeterminism.

### 5.2 H1 Highway-Env profiles (current main)

`h1_moderate`, `h1_dense`, `h1_mixed_speed` in `configs/scenarios.yaml` / `envs/scenarios/highway_scenarios.py`.

- **Purpose:** Configuration-driven Highway-Env benchmark for 4 CAVs with controlled background traffic.
- **Vehicles:** 4 CAVs + 12 / 20 / 17 background vehicles; 4 lanes; 60 s / 300 steps.
- **V2X:** **No** — `envs/highway_env.py` has no V2X channel integration; candidates come from ground-truth `get_candidates`.
- **Selection influence:** **Not wired** — no grouping/selector call in the Highway env; selection cannot influence behavior there today.
- **Suitability:** Highway scripted-policy benchmark only; not a CARLA or V2X teammate-selection experiment.
- **Limitations:** Documented gate failure — keep-speed survives all three profiles, so they are not yet cooperation benchmarks; no V2X; no selection.

### 5.3 Unmerged `origin/feat/scenario-suite` (do not merge)

Adds Highway scenarios `h1_forcing` and `h2_lane_change` with reusable forcing roles (slow blocker, fast approacher, alongside, scheduled hazard), a shared forcing layer, and gate scripts (`scripts/evaluate_scenario_gate.py`, `tests/test_scenario_suite.py`).

- **V2X / selection:** Still Highway-only; no V2X channel or selector wiring.
- **CARLA relevance:** `docs/SCENARIO_SPEC_FOR_CARLA.md` is a *translation spec* (roles, seeds 100–109, acceptance gates G1–G6) for the CARLA partner. No CARLA implementation exists; the spec itself notes G6 (value-of-information) currently fails.
- **Status:** Not merged; not available on `main`. Do not merge.

**Bottom line for scenarios:** The only runnable CARLA scenario is M9 free-drive Town03. The more research-relevant forcing/lane-change scenarios exist only as unmerged Highway code plus a CARLA translation spec.

---

## 6. Teammate-selection pathway (end-to-end trace)

Exact chain in the current code:

1. **Received V2X messages** — `V2XChannel.step(senders)` returns `received[ego_actor_id]` (`envs/v2x_channel.py:129-199`).
2. **Candidate pool** — `_v2x_candidates` excludes self/finished actors, keeps ≤ 50 m, deduplicates to the freshest message, sorts by distance then id (`envs/carla_env.py:1187-1247`).
3. **Selector** — `selector.select(pool, k, ego=ego_ref, rng=...)` (`envs/carla_env.py:1415-1423`).
4. **Selected teammates** — `Selection.selected_records()` (`grouping/base.py:52-54`).
5. **Observation** — selected records are passed to `build_observation`, populating the 6×6 candidate block (`envs/carla_env.py:1427`, `envs/obs_builder.py:133-175`).
6. **Driving policy** — `ObservationHeuristicController`/`HeuristicController` explicitly parse and use candidate slots for braking, lane-clearance and speed gating (`controllers/observation_heuristic.py:160-271`, `marl/heuristic_controller.py:184-339`). The 56-D observation is also the input to the learned MARL networks (`marl/networks.py`, `marl/mappo.py`).
7. **Action** — `env.step` validates, applies via TM, ticks 5× at 20 Hz (`envs/carla_env.py:770-801`).
8. **Environment outcome** — collision/goal/off-road/stuck/timeout, rewards, `team_reward`, `min_ttc`, `jerk`, V2X stats, selection metadata (`envs/carla_env.py:803-970`).

| Component | Status |
|---|---|
| V2X channel + adapter | Verified (code + tests + live pilot) |
| V2X candidate eligibility | Verified |
| Nearest selector | Verified |
| Random selector | Verified |
| Selected records → observation | Verified (tests + live pilot) |
| Observation → heuristic action | Verified (code + tests + live demonstration) |
| Action → env outcome | Verified (live pilot) |
| Learned selector | **Placeholder only** (`NotImplementedError`) |
| Learned CARLA driving policy consuming selected slots | **Not established** (no validated checkpoint) |

### Does selection affect actual driving, or only metadata?

**It affects actual driving behavior with the observation-conditioned heuristic — it is not metadata-only.** A controlled CARLA-free check (same ego/route, same controller) gave:

- Only an ahead closing candidate selected → action **3 (BRAKE)**.
- Only a behind candidate selected → action **1 (ACCEL)**.
- `nearest_k` selected the ahead candidate → **BRAKE**; `random_k` (seed 3) selected the behind candidate → **ACCEL**.
- `SELECTION_CHANGES_ACTION = True`.

Caveat: the effect is policy-dependent. Any policy that ignores the candidate slots (e.g., a learned network that learns to ignore them) would not be affected, and no learned CARLA driving policy has been validated to consume them. The wiring is correct; the scientific claim still depends on the chosen driving policy.

---

## 7. Pilot evidence (bounded, reversible)

Performed only after Tasks 1–4 established safety and feasibility, and after confirming no other CARLA experiment was running.

**Setup:** Town03, 4 CAVs, cluster spawn 45 m, `candidate_source="v2x"`, V2X `(range 50, loss 0, delay 0)`, `cavs_and_background`, `k=2`, `max_steps=3`, `ObservationHeuristicController`. Two short episodes: `nearest_k` and `random_k`. Not a training run, not a performance experiment, no statistical claim.

| Check | nearest_k | random_k |
|---|---|---|
| Steps executed | 3 | 3 |
| Observation | `(56,)`, `float32`, finite | same |
| Candidate pool / selected | pool 3, selected 2, missing 0 | pool 3, selected 2, missing 0 |
| V2X | 12 sent / 12 delivered per active step; 24/24 episode; mean age 0 | same |
| Rewards / team reward | finite | finite |
| Episode end | truncated at `max_steps=3` | truncated at `max_steps=3` |
| Collision / off-road / goal | none in 3 steps | none in 3 steps |
| `min_ttc` / `jerk` | 10.0 / 8.55 | 10.0 / 8.55 |
| Teardown | `env.close()`, no actor leak | same |

**Observed selection behavior:** `nearest_k` selected stable nearest ids; `random_k` changed selected ids across steps (e.g., `cav_0`: `[120,121] → [119,121]`), confirming both strategies are live and produce different observations. The pilot also confirmed `reset` exposes selection/V2X metadata and `step` exposes per-agent selection, V2X reception, rewards and termination flags.

**Not exercised:** collision/goal/stuck termination events (only timeout), long-horizon stability, learned policy, or any performance metric. The 3-step horizon is deliberately too short for research claims.

### 7.1 M9 paired-runner attempt (blocked by runner defects)

After the direct-env pilot, I tried the real paired pipeline `scripts/milestone9/run_paired.py --pilot --scenario-seed 7`. It did **not** produce a valid pair. Three distinct, pre-existing defects were found; **no code was changed** (the runner is colleague-owned, so fixes need approval).

1. **Script-path invocation shadows stdlib `logging`.** Running `python scripts/milestone9/run_paired.py ...` puts `scripts/milestone9/` on `sys.path[0]`, so `import logging` resolves to the sibling project helper `scripts/milestone9/logging.py` (which has no `getLogger`). Both episodes failed instantly with `AttributeError: module 'logging' has no attribute 'getLogger'`. Workaround: run as a module, `python -m scripts.milestone9.run_paired ...`.
2. **Cold Town03 load exceeds the env's hardcoded 30 s timeout.** The server boots on `Town10HD`; the env does `client.set_timeout(30)` then `load_world("Town03")`, which exceeds 30 s here (`RuntimeError: time-out of 30000ms while waiting for the simulator`). Workaround: pre-warm Town03 with a separate 180 s client so `_load_town` sees it already current. A durable fix is to raise the timeout in `envs/carla_env.py:131` (needs approval).
3. **`collect_initial_scenario` reads `.location`/`.rotation` off a `carla.Location`.** After a successful reset (`route_applied=true`, per-agent selection metadata present), `nearest_k` failed with `AttributeError: 'Location' object has no attribute 'location'`. `env.goal[aid]` is a `carla.Location` (`envs/carla_env.py:141,678`), but `run_paired.py:265-266,273` treat it as a waypoint/transform (`goal.location`, `goal.rotation`). `random_k` then hit the 30 s timeout, most likely as a consequence of the first episode aborting mid-run. This bug blocks **every** live M9 pair.

Net: the environment + selection + V2X stack is sound (direct-env pilot in §7 passes), but the **paired runner cannot currently complete a pair** on this code. The three fixes are small (module invocation or a `sys.path` guard; timeout bump; `goal` passed directly with a rotation fallback), but they touch colleague-owned files and were left untouched pending approval.

---

## 8. Blockers

1. **`learned_k` not implemented** — `NotImplementedError`; blocks the 3-variant research question.
2. **M9 runner/config are 2-variant and Town03-only** — no 3-way matched blocks, no unseen-town split.
3. **No frozen protocol** — no `docs/protocol.md`; primary metric, alpha, exclusion rules and minimum N are not frozen.
4. **No paired statistical analysis for 3 variants** — no bootstrap/permutation/effect-size pipeline for `learned_k` vs baselines.
5. **No validated learned CARLA driving policy** — no checkpoint proven to consume selected candidate slots; the heuristic may have a performance ceiling.
6. **Scenario coverage** — only CARLA free-drive Town03 is runnable; forcing/lane-change scenarios exist only on an unmerged Highway branch plus a translation spec.
7. **CARLA semver ambiguity** — client dist 0.9.16, client/server hashes match, but the server is a `CARLA_Latest` build; exact server semver is not API-readable.
8. **Logging gap** — `build_step_info` does not emit a top-level `ending_reason` key (it is passed in but not stored); reason must be inferred from flags/`truncated`. Minor but worth fixing before main runs.
9. **V2X cold start** — the reset observation is built with an empty inbox, so the first action is teammate-blind (documented behavior).
10. **CARLA nondeterminism / TM read-back limits** — scenario equivalence cannot be fully guaranteed.
11. **M9 runner CLI invocation bug** — script-path execution shadows stdlib `logging` via `scripts/milestone9/logging.py`; must run as `python -m scripts.milestone9.run_paired` until fixed.
12. **M9 runner `collect_initial_scenario` AttributeError** — `goal.location`/`goal.rotation` on a `carla.Location` (`run_paired.py:265-266,273`) blocks every live pair.
13. **M9 env cold-load timeout** — hardcoded 30 s (`envs/carla_env.py:131`) is too short for a cold Town03 load; pre-warm Town03 or raise the timeout (needs approval).

---

## 9. My next three tasks

1. **Freeze the CARLA protocol inputs with the supervisor/colleague:** scenario (free-drive vs translated forcing/lane-change), `k=2`, V2X config, seed set (`7, 17, 27, 37, 47`), primary metric, invalid-block rule, and minimum N. This is a decision task, not code.
2. **Fix the three M9 runner defects (needs owner approval), then run one matched `nearest_k` vs `random_k` pilot pair** on Town03 and verify checksummed artifacts, selection divergence, per-step V2X/selection/outcome logs, and clean teardown. Fixes: run as `-m` (or add a `sys.path` guard), raise the cold-load timeout, and pass `env.goal[aid]` (a `Location`) directly with a rotation fallback. This proves the paired CARLA pipeline end-to-end before any 3-variant attempt.
3. **Prepare the CARLA integration seam for `learned_k` and scenario parity:** (a) add `ending_reason` to step info (small, approved logging fix); (b) validate that a delivered `learned_k` checkpoint can be dropped into `make_selector` and changes selected records/observation without contract changes; (c) translate or explicitly descope `h1_forcing`/`h2_lane_change` per `docs/SCENARIO_SPEC_FOR_CARLA.md`. Do not implement the learned selector.

---

## 10. What I can truthfully present to supervisors

- The repository is substantial and **test-green**: 398 offline tests pass; the live CARLA contract passes 9/9 in strict mode on Town03.
- **CARLA 0.9.16 client works**: connection, Town03, Traffic Manager, synchronous mode, vehicle spawn and leak-free cleanup are verified.
- A **bounded 4-CAV V2X pilot** runs with both `nearest_k` and `random_k` when driven directly through the env: 56-D observations are finite, actions execute, rewards/termination/logging are populated, and teardown is clean.
- The **M9 paired runner is not yet green**: two pre-existing runner defects (script-path `logging` shadowing; `goal.location` on a `carla.Location`) plus the cold-load timeout block a completed pair. So the end-to-end *paired* pipeline is **not yet demonstrated**; the pilot above is direct-env, not the runner.
- **Teammate selection is a real treatment**, not metadata: nearest vs random changes the observation and the heuristic action (BRAKE vs ACCEL) in a controlled check.
- **However, the central research question is not yet answerable.** `learned_k` is missing, the runner is nearest/random-only and Town03-only, there is no frozen protocol or paired 3-variant statistics, and no learned CARLA driving policy is validated to consume selected slots. No performance claim is warranted.
- The critical path is: freeze protocol → fix the M9 runner defects → prove the matched 2-variant CARLA pilot pair → deliver/validate `learned_k` + 3-variant runner → paired analysis. Scenario forcing/lane-change and unseen-town generalization remain open.

**Do not present** the 3-step pilot, M7/M8/M9B smokes, or Highway-only results as evidence that learned selection improves cooperative V2X driving.
