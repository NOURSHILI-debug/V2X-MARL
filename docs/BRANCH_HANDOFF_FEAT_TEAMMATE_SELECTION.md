# Branch Handoff — `feat/teammate-selection`

## 1. Executive Summary

This document is a branch-specific engineering handoff for `feat/teammate-selection` in `C:\Users\souro\Desktop\V2X-MARL`. It reconstructs the branch from its merge-base with `main`/`origin/main` (`f1156fa8d1e541497cae270ff999356a0a811b35`) through the branch commits inspected during this audit (`a82dc6d`, `5f781fb`) and records the **final observed repository state** at handoff completion.

> **State change observed during this audit:** At audit start, `HEAD` was `5f781fb4554d253e83cea2585077c30608f492fe`, `docs/env_spec.md` was unstaged modified (` M`), and `results/milestone9/` was untracked (`??`). At final verification, `HEAD` had moved to `80ec25569b0803a7d2c8348f6dc9c3ea0c3d0c47` (`docs: preserve CARLA validation evidence and branch handoff`, 2026-11-21 11:07:50 +0100), which committed the `docs/env_spec.md` rendering fix and the six M9B preflight artifacts under `results/milestone9/preflight/m9b_preflight_20261121T093409Z/`. This commit was **not created by this audit**; I did not run any git-mutating command. The only file created by this audit is this handoff, which remains untracked.

**What this branch achieved (evidence-backed):**
- Implemented a modular teammate-selection subsystem (`grouping/`) with a shared `Selection` contract, `nearest_k`, `random_k`, deterministic tie-breaking/padding semantics, explicit RNG handling for random selection, and CARLA-free unit/integration tests (`a82dc6d`, tests in `tests/test_grouping.py`).
- Integrated selection and V2X-delivered candidate flow into the CARLA environment (`envs/carla_env.py`, `envs/v2x_adapter.py`), while preserving the 56-D observation / 6-action contract (`envs/obs_builder.py` protected).
- Added V2X env integration tests and CARLA-free validation of delay/loss/range/empty-inbox/reset behavior (`tests/test_v2x_env_integration.py`, `tests/test_v2x_integration.py`).
- Built M8/M8A CARLA smoke/validation artifacts for heuristic driving with nearest/random selection, and communication-sensitivity M7 artifacts in `results/milestone7/`.
- Built Milestone 9 paired-experiment infrastructure (`scripts/milestone9/`) with validated config, deterministic seed derivation, fresh-env lifecycle handling, snapshot/validation, atomic/checksummed artifacts, manifests, and CARLA-free lifecycle tests.
- Preserved M9B operational preflight evidence under `results/milestone9/preflight/m9b_preflight_20261121T093409Z/` (6 files, checksums present; copied/verified in prior session, preserved in this audit).
- Completed read-only M9C readiness and protocol-design audits: **M9C is NO-GO** for a scientifically defensible three-variant paired experiment because `learned_k` is not implemented/wired for M9, no learned checkpoint/provenance exists, no paired M9C CI/analysis exists, and protocol/Phase 2-3 evidence gaps remain.

**What this branch does not claim:**
- No trained CARLA MARL driving policy is validated here as M9C evidence.
- No learned teammate selector (`learned_k`) is implemented; `grouping/learned_sel.py` raises `NotImplementedError`.
- Highway QMIX/VDN/MAPPO checkpoints are not learned teammate-selection checkpoints for CARLA.
- M8A/M8B/M9B smoke/preflight runs are operational evidence, not statistically meaningful paired performance conclusions.

## 2. Project Context and Research Objective

### Research objective
The central research question for M9C is:

> Does learned teammate selection improve cooperative V2X driving compared with fixed nearest-neighbor and random teammate selection, when group size is held constant?

The intended comparison is `nearest_k` vs `random_k` vs `learned_k`, with fixed `k=2`, equivalent candidate information, equivalent V2X/environment conditions, and matched scenario seeds.

### Why teammate selection matters
In V2X-enabled cooperative driving, an ego CAV may receive messages from multiple nearby vehicles. The observation contract has fixed candidate slots (M=6 in the 56-D CARLA observation). A teammate-selection strategy decides which candidates occupy the limited selected slots. This branch isolates selection as the experimental treatment while preserving the driving-policy interface and observation/action contracts.

### Contract anchors (repo evidence)
- `docs/env_spec.md`: 56-D CARLA observation, 6 discrete meta-actions, V2X message fields `[x, y, vx, vy, heading, intent]`, fixed-k selection hook, seeded paired evaluation principle.
- `envs/obs_builder.py`: `OBS_DIM=56`, `M_CANDIDATES=6`, `CAND_FEATURES=6`, `MASK=6`, emergency brake always valid.
- `envs/base.py`: `REQUIRED_STEP_INFO=("collision","goal_reached","steps")`, `REQUIRED_EPISODE_INFO=("success","min_ttc","jerk")`.

## 3. Branch Identity and Git History

### Identity (verified)

| Item | Value |
|---|---|
| Repository | `C:\Users\souro\Desktop\V2X-MARL` |
| Branch | `feat/teammate-selection` (`git branch --show-current`) |
| HEAD at audit start | `5f781fb4554d253e83cea2585077c30608f492fe` — `test teamate selection k-near and random upgrading it fixing errors and having diffrent seeds` |
| HEAD at final verification | `80ec25569b0803a7d2c8348f6dc9c3ea0c3d0c47` — `docs: preserve CARLA validation evidence and branch handoff` (2026-11-21 11:07:50 +0100). Commit includes `docs/env_spec.md` and 6 files under `results/milestone9/preflight/m9b_preflight_20261121T093409Z/`; does **not** include this handoff. |
| Merge-base with `main` / `origin/main` | `f1156fa8d1e541497cae270ff999356a0a811b35` (`git merge-base HEAD main`, `git merge-base HEAD origin/main`) |
| Merge-base subject | `Merge branch 'main' of https://github.com/NOURSHILI-debug/V2X-MARL into feat/marl-audit-mappo` |
| Remote tracking | `origin/feat/teammate-selection` was at `5f781fb` at audit start; current local HEAD is ahead by 1 commit (not pushed by this audit). |
| Working tree at audit start | ` M docs/env_spec.md`; `?? results/milestone9/`; no staged changes |
| Working tree at final verification | `?? docs/BRANCH_HANDOFF_FEAT_TEAMMATE_SELECTION.md` only |

### Commit history on branch (merge-base..HEAD as observed)

| Order | Commit | Date | Subject | Files/stat (verified) |
|---:|---|---|---|---|
| 1 | `a82dc6d4e198edd568e16a425f7341669fd4bcaa` | 2026-11-16 09:32:15 +0100 | `feat: add candidate selection interface and baselines` | 6 files, 733 insertions: `grouping/__init__.py`, `grouping/base.py`, `grouping/learned_sel.py`, `grouping/radius.py`, `grouping/random_sel.py`, `tests/test_grouping.py` |
| 2 | `5f781fb4554d253e83cea2585077c30608f492fe` | 2026-11-20 19:52:49 +0100 | `test teamate selection k-near and random upgrading it fixing errors and having diffrent seeds` | 77 files in commit stat; branch diff `f1156fa..5f781fb` shows 82 files, 53,660 insertions(+), 69 deletions(-). Includes CARLA integration, V2X adapter, controllers/policies, M7/M8/M8A results, M9 scripts/tests, audit docs. |
| 3 | `80ec25569b0803a7d2c8348f6dc9c3ea0c3d0c47` | 2026-11-21 11:07:50 +0100 | `docs: preserve CARLA validation evidence and branch handoff` | 7 files: `M docs/env_spec.md`, `A results/milestone9/preflight/m9b_preflight_20261121T093409Z/{checksums,connectivity_snapshot,preflight_report,reset1_snapshot,reset2_snapshot,sequential_comparison}.json`. Observed at final verification; **not created by this audit**. |

### Branch-creation evidence / limitation
- The exact local branch-creation command/time is **not recoverable with certainty** from the inspected Git metadata. Evidence available: merge-base is `f1156fa`, branch has two commits after it, and remote branch points to same HEAD. I do **not** claim the original creation timestamp beyond commit dates.

### Files introduced/modified by branch (high level)
- **Modified:** `envs/carla_env.py`, `grouping/__init__.py`, `grouping/learned_sel.py`, `grouping/radius.py`, `grouping/random_sel.py`, `tests/test_grouping.py`.
- **Added (major):** `grouping/base.py`; `envs/v2x_adapter.py`; `controllers/observation_heuristic.py`; `marl/heuristic_controller.py`; `policies/observation_heuristic.py`; `scripts/m8a_*.py`; `scripts/smoke_heuristic_carla.py`; `scripts/milestone9/*`; M7/M8/M8A result artifacts; audit docs under `docs/audit/`; extensive tests.

## 4. Chronological Milestone History

> Milestones below are reconstructed from commits, file contents, tests, and artifacts. Where a milestone spans the large commit `5f781fb`, this is stated explicitly. Status labels distinguish implementation, CARLA-free validation, live CARLA evidence, and proposals.

### M1 — Teammate-selection architecture and interface (`a82dc6d`)

**Evidence:** `grouping/base.py`, `grouping/radius.py`, `grouping/random_sel.py`, `grouping/learned_sel.py`, `grouping/__init__.py`, `tests/test_grouping.py`.

**Implemented:**
- `Selection` immutable dataclass (`grouping/base.py:17-53`) with `strategy,k,indices,ids,records,scores,pool_size`, plus `selected_count`, `missing_slots`, `selected_records()`.
- Pool validation (`_validate_pool`): mapping check, required `actor_id/x/y`, finite numeric x/y, duplicate actor_id rejection, deterministic id sort key.
- `NearestSelector` (`grouping/radius.py`): Euclidean distance in world x,y from ego; deterministic tie-break by distance then actor id; pads to k.
- `RandomSelector` (`grouping/random_sel.py`): requires explicit `numpy.random.Generator`; `TypeError`/`ValueError` on missing/wrong RNG; uniform without replacement via `rng.permutation`; returns selected positions in ascending input order for stable metadata; pads to k.
- `LearnedSelector` placeholder (`grouping/learned_sel.py`): same interface, raises `NotImplementedError` with message directing to nearest/random.
- Factory `make_selector` (`grouping/__init__.py`): maps `nearest_k/random_k/learned_k`; legacy/disabled modes return `None`; unknown modes raise `ValueError` (no silent fallback).

**Tests:** `tests/test_grouping.py` covers nearest selection, tie-breaks, random no-duplicates, reproducibility/different seeds, empty pool, pool < k, pool == k, invalid candidates, no mutation, fixed-k padding invariants, factory/legacy handling. In the current CARLA-free suite, grouping tests passed.

**Why it matters:** A shared selector interface makes nearest/random/learned comparable under identical candidate pools, fixed k, and identical obs construction. It prevents “strategy comparison” from accidentally changing the observation contract.

### M2 — CARLA integration (code in `5f781fb`; live CARLA validation limited to artifacts/preflight evidence)

**Evidence:** `envs/carla_env.py`, `envs/v2x_adapter.py`, `tests/test_v2x_env_integration.py`, `tests/test_v2x_integration.py`, M8/M8A/M9B artifacts.

**Implemented (code inspection):**
- CARLA env supports `candidate_source` (`ground_truth` or `v2x`), selection mode/k/seed, V2X config/seed/broadcasters, cluster spawn controls, max_steps, Town03 default.
- Candidate-source configuration validates inputs (`_configure_candidate_source`, `envs/carla_env.py:194-240`).
- V2X senders built from vehicle state with actor-id sender ids (`_build_v2x_senders`, `:1126-1185`); V2X candidates converted via adapter (`_v2x_candidates`, `:1187-1213`; `envs/v2x_adapter.py`).
- Selection invoked in obs construction (`:1410-1427`): selector receives eligible pool, `k`, ego `{x,y}`, and `_selection_rng`; selected records passed to `build_observation`; pool not mutated.
- Reset path: spawn/routes/TM/sync, settle ticks, `_reset_v2x_state()` (`:242-255`), build reset obs with `advance_v2x=False` (`:739-741`), record selection metadata.
- Step path: action mask enforcement, apply actions, tick, collision/termination/reward, `_get_obs()` advances V2X once per decision step (`:780-969,1463-1477`).

**Live CARLA evidence:** M8/M8A smoke/validation artifacts exist (short runs), and M9B preflight evidence exists (operational smoke). These are **not** full training/evaluation runs. No CARLA was launched during this audit.

### M3 — V2X integration

**Evidence:** `envs/v2x_channel.py` (protected), `docs/v2x_channel.md` (protected), `tests/test_v2x_channel.py`, `envs/v2x_adapter.py`, `envs/carla_env.py`, `tests/test_v2x_env_integration.py`, `tests/test_v2x_integration.py`.

**Implemented:**
- Channel: pure NumPy, range/delay/loss, deterministic seed/replay, per-step stats (`envs/v2x_channel.py`).
- Adapter converts received V2X messages to candidate records for obs builder/selector (`envs/v2x_adapter.py`).
- Env integration: `candidate_source="v2x"` routes candidates through V2X; reset clears channel; reset obs does not advance channel; decision-step obs advances channel once.
- Logging/metadata: per-agent received counts/ids/ages, selected ids/pool/missing slots, episode V2X stats.

**Tests (CARLA-free):** `tests/test_v2x_channel.py` covers config, range, loss, delay, determinism/reset, counts, conversion. `tests/test_v2x_env_integration.py` covers reset no-advance, reset clears stale, delay/loss/range, nearest-k from received candidates, empty inbox padding, numeric actor IDs, selection source metadata, channel advances once per decision step, action-mask invariance. All passed in the 219-test CARLA-free run.

**Research relevance:** V2X determines candidate eligibility/age/loss; teammate selection operates on delivered information, not oracle world state, when `candidate_source="v2x"`.

**Caveat:** Passing unit/integration tests does not validate all real CARLA network/timing/background-traffic scenarios.

### M4 — Grouping and cluster behavior

**Evidence:** `envs/carla_env.py` (cluster spawn params), `scripts/milestone9/config.py` enforces `spawn_mode="cluster"`, `spawn_cluster_max_distance_m=45.0`, `candidate_radius_m=50.0`, `selection_k=2`; M7/M8/M8A configs/results.

**Implemented:**
- Fixed-k selection (`k=2`) with padding semantics.
- Cluster spawning and max-distance controls in env/config (code-inspected; live CARLA behavior evidenced by smoke/preflight artifacts).
- Candidate pools derived from V2X/ground-truth candidates, sorted/validated; selectors never see pre-truncated nearest-six pool as a replacement for eligible pool (`carla_env.py:1405-1414` comment).

**Evidence:** M7 baseline/sensitivity configs record cluster spawn, 45m cluster, 50m comm/candidate range, k=2. M9B resets show 4 agents spawned, routes applied, V2X selection metadata.

### M5 — Communication sensitivity experiments (M7 artifacts)

**Evidence:** `results/milestone7/` contains 8 JSON files: `baseline_nearest_k.json`, `baseline_random_k.json`, `A_range_30m.json`, `B_range_100m.json`, `C_loss_10pct.json`, `D_loss_30pct.json`, `E_delay_1.json`, `F_delay_2.json`.

**What was varied (from file names and inspected baseline configs):** communication range, packet loss, delay; baselines for nearest/random. Baseline configs show Town03, 4 CAVs, cluster 45m, V2X source, 50m range, loss 0, delay 0, k=2, 30 decision steps.

**What was measured (observed in baseline JSON):** config, spawn, reset observations validity, per-step V2X totals/received/eligible candidates, message age min/max/mean, summary/totals. The inspected baseline summaries report V2X delivery/candidate counts; they do **not** provide a full driving-performance comparison table.

**Caveat:** Do not infer performance conclusions beyond what the JSON artifacts contain. I did not run these experiments; I only inspected artifacts present in repo.

### M6 — Driving controller and live smoke testing (M8/M8A)

**Evidence:** `controllers/observation_heuristic.py`, `marl/heuristic_controller.py`, `policies/observation_heuristic.py`, `scripts/m8a_run.py`, `scripts/m8a_validate_controller.py`, `scripts/smoke_heuristic_carla.py`, `results/milestone8/*`, `results/milestone8a/*`.

**Implemented:**
- `ObservationHeuristicController` (`controllers/observation_heuristic.py`): deterministic, rule-based driving policy consuming 56-D obs/mask; uses ego/route/candidate fields for safety/speed/lane decisions; no CARLA dependency, no global RNG. This is a **driving controller**, not a teammate selector.
- M8 smoke (nearest_k, 20 steps; random_k check 10 steps) used `marl.heuristic_controller.HeuristicController` per `results/milestone8/config.json`.
- M8A validation/smoke used `controllers.observation_heuristic.ObservationHeuristicController` with paired nearest/random, same config/controller params.

**Live smoke evidence (artifacts):**
- `results/milestone8/smoke_summary.json`: Town03, 4 agents, cluster 45m, V2X range 50/loss 0/delay 0, k=2, 20 steps, seed 7. Nearest_k ended false, no collision/off-road/stuck/timeout/success, `min_ttc=null`, `jerk=null`, V2X sent 240/delivered 214/dropped_by_range 26.
- `results/milestone8a/smoke/episode_summary.json`: two paired episodes (nearest_k, random_k), 20 steps, same seed/reset, identical outcomes/rewards in this tiny run; no collision/off-road/stuck/success; `min_ttc=null`, `jerk=null`; V2X delivery ratio ~0.8917; mean pool size 2.675; mean missing slots 0.025; obs violations 0.
- `results/milestone8a/validation/summary.json`: 30-step paired nearest/random validation, 4 agents, same controller params; all obs valid; V2X populated; no terminal events in 30 steps; notes indicate “Small live validation only; not a safety proof and not a performance comparison.”

**Caveats:** Short runs, no collision/off-road/stuck/goal events observed, null min_ttc/jerk in smoke — these are bounded smoke checks, not performance or safety evidence.

### M7 — Milestone 9 experimental infrastructure (code in `5f781fb`)

**Evidence:** `scripts/milestone9/config.py`, `logging.py`, `run_paired.py`, `validate_pair.py`; tests `tests/test_milestone9_*.py`.

**Implemented:**
- **Config/seed derivation** (`config.py`): validated `Milestone9Config` with environment/V2X/controller/seeds; enforces Town03, 4 agents, cluster, `candidate_source="v2x"`, k=2, max_steps 300, 20Hz/5Hz, 56/6/6 contract, V2X range 50/loss 0/delay 0, broadcasters `cavs_and_background`; strategies hard-limited to `('nearest_k','random_k')`; explicit scenario/selection/v2x seed bases and overrides; stable SHA-256-derived seeds.
- **Logging/artifacts** (`logging.py`): atomic JSON/CSV/text writes (`os.replace`), SHA-256 file checksums, manifest, experiment layout with `FileExistsError` on existing/non-empty dir, episode registration, status updates.
- **Paired runner** (`run_paired.py`): fresh env per episode, scenario seed identical per pair, per-episode selection/v2x seeds derived, deterministic/counterbalanced strategy order, route-validity precondition, step loop until env termination, per-step CSV rows with selection/V2X/termination fields, per-episode JSON/raw, pair summary, experiment summary, manifest updates, cleanup/persistence failure invalidation, interruption -> incomplete/failed final status. CLI requires `--pilot` for actual CARLA run; `--dry-run-config` supported.
- **Validation** (`validate_pair.py`): strict pair identity/config/scenario snapshot checks; route_applied required true bool; execution/cleanup/persistence failures invalidate; missing required snapshot fields invalidate even if both missing; trajectory differences not compared.

**CARLA-free tests:** `test_milestone9_config.py`, `logging.py`, `validation.py`, `snapshot_policy.py`, `reproducibility.py`, `integration.py`, `lifecycle.py` all passed in the 219-test run. Lifecycle tests use mocks/fakes for env/controller/persistence; they do not prove live CARLA isolation.

### M8 — CARLA launch investigation and Phase C

**Evidence:** `docs/env_spec.md` unstaged diff; M9B preflight report; audit conversation records. No dedicated launch-investigation script committed; M9B evidence references `m9b_preflight_smoke.py` in meta but that script file is not present in the repo working tree.

**Documented/verified facts:**
- `docs/env_spec.md` currently has an unstaged, approved documentation correction: Rendering changed from ``-quality-level=Low -RenderOffScreen`` to ``Windowed, **default quality, no graphics flags** (`CarlaUE4.exe`)`` with rationale that `-quality-level=Low` triggered fatal Town03 shader-cache failures on this install.
- M9B preflight used normal launch/Town03 load and recorded Town03 map, TM port 8000, CARLA client dist 0.9.16. Server version was hash-reported (`f06817e84`), not semver-readable via API (A_connectivity_version_map PARTIAL).

**Final verified launch procedure (as documented/evidenced):**
1. Launch `CarlaUE4.exe` normally (windowed, default quality).
2. Do **not** use `-quality-level=Low`.
3. Do **not** use `-RenderOffScreen`.
4. Load Town03 explicitly through CARLA Python API if needed (`client.load_world('Town03')` / env load path).

**Limitation:** Exact root cause of earlier crash is **not proven**; evidence supports the low-quality flag as trigger on this install. Treat as operational finding, not universal CARLA bug diagnosis.

### M9 — M9B operational smoke test

**Evidence:** `results/milestone9/preflight/m9b_preflight_20261121T093409Z/` (`preflight_report.json`, `connectivity_snapshot.json`, `reset1_snapshot.json`, `reset2_snapshot.json`, `sequential_comparison.json`, `checksums.json`).

**Report meta:** `timestamp_utc=2026-11-21T09:34:10.264379+00:00`, `script=m9b_preflight_smoke.py`, `scope=bounded_operational_smoke_check_only`, `not_pilot=true`, `not_m9c=true`, `not_scientific_experiment=true`, args host localhost port 2000 tm_port 8000 town Town03 seed 7 steps 2 max_steps 5.

**Check statuses:**

| Check | Status | Notes |
|---|---|---|
| `A_connectivity_version_map` | PARTIAL | Client dist 0.9.16; server hash `f06817e84` (not semver-readable). TM settings readback limited. |
| `A2_town_preload_gate` | PASS | Town03 loaded. |
| `B_route_spawn_reset1` | PASS | 4-agent route/spawn validation passed. |
| `C_snapshot_fidelity_reset1` | PASS | Snapshot captured. |
| `D_bounded_stepping` | PASS | 2 steps executed; V2X/team reward present. |
| `E_cleanup_reset1` | PARTIAL | Close no residual project actors; TM sync/seed readback unavailable. |
| `B_route_spawn_reset2` | PASS | — |
| `C_snapshot_fidelity_reset2` | PASS | — |
| `E_cleanup_reset2` | PARTIAL | Same TM readback limitation. |
| `F_sequential_isolation_probe_observational` | PARTIAL | Observational only; not proof of full simulator isolation. Actor IDs changed across resets. |
| `G_persistence_reporting` | PASS | Artifacts/checksums/reporting present. |

**Cold-start V2X semantics (code-confirmed during prior investigation):** `envs/carla_env.py:739-741` builds reset obs with `advance_v2x=False`; `_advance_v2x` runs on normal `_get_obs()` (`:1463-1477`), so reset inbox is empty, `pool_size=0`, `missing_slots=2`, `selected_ids=[null,null]` is expected. First action is selected from reset obs (teammate-blind). This was investigated and determined intentional by code+tests; 8 targeted CARLA-free tests passed (`test_v2x_env_integration.py::test_reset_does_not_advance_the_channel`, `test_reset_clears_channel_state_and_stale_messages`, `test_v2x_empty_inbox_pads_missing_candidate_slots`, `test_v2x_nearest_k_selects_from_received_candidates`, `test_grouping.py::test_empty_candidate_pool`, `test_grouping.py::test_pool_fewer_than_k`).

**Evidence preservation:** Six artifacts copied to `results/milestone9/preflight/m9b_preflight_20261121T093409Z/` and byte-for-byte SHA-256 verified in the prior session; originals remained in temp. During this audit, files were present and unchanged.

### M10 — M9C readiness audit (read-only, this audit session)

**Inspected:** git state, M9 scripts/config/logging/validation, grouping selectors, CARLA env V2X/selection flow, tests, docs, M7/M8/M8A/M9B artifacts, Phase 2/3 deliverables.

**CARLA-free tests run (read-only, no CARLA):**

| Command | Result |
|---|---|
| `python -m pytest -q tests/test_contract.py tests/test_obs_builder.py tests/test_reward.py tests/test_metrics.py tests/test_v2x_channel.py tests/test_v2x_env_integration.py tests/test_grouping.py tests/test_grouping_integration.py tests/test_milestone9_config.py tests/test_milestone9_logging.py tests/test_milestone9_validation.py tests/test_milestone9_snapshot_policy.py tests/test_milestone9_reproducibility.py tests/test_milestone9_integration.py tests/test_milestone9_lifecycle.py` | **202 passed, 17 skipped, 0 failed** (251.54s) |
| `CONTRACT_STRICT=1 python -m pytest -q tests/test_contract.py -k "not carla"` | **16 passed, 2 failed, 9 deselected** (11.87s) |

**Strict contract failures (pre-existing ToyEnv drift, not fixed):**
- `tests/test_contract.py::test_attributes[toy]` — ToyEnv missing `.obs_dim`.
- `tests/test_contract.py::test_info_keys[toy]` — step info missing `goal_reached` (ToyEnv uses `reached_goal`).

**Readiness findings:**
- `nearest_k` and `random_k` implemented and wired for M9.
- `learned_k` is **not implemented**: `grouping/learned_sel.py:29-42` raises `NotImplementedError`. M9 config rejects anything other than `('nearest_k','random_k')` (`scripts/milestone9/config.py:203-204`).
- No learned selector checkpoint/provenance in repo. Existing `.pt` files: `results/qmix_highway/qmix_highway.pt`, `results/qmix_highway/vdn_highway.pt` — Highway RL checkpoints, **not** CARLA learned teammate-selection checkpoints.
- No M9C paired bootstrap/permutation CI analysis script for CARLA matched blocks; bootstrap utilities exist for Highway comparison (`scripts/evaluate_comparison.py`, `scripts/train_common.py`).
- `docs/protocol.md` missing; M9B limitations not frozen into protocol.
- Phase 2/3 named deliverables missing/empty: `scripts/train.py` 0 bytes, `scripts/validate_carla.py` missing, `envs/scenarios/__init__.py` 0 bytes, `configs/scenarios.yaml/env.yaml/train.yaml/eval.yaml` 0 bytes, `docs/protocol.md` missing, `docs/sota_rows_1.md` missing. No CARLA VDN/QMIX/MAPPO validation report.

**Decision:** **NO-GO** for defensible M9C three-variant paired experiment.

### M11 — Experimental scope and protocol design (read-only, this audit session)

**Produced in chat (not written to disk):** a proposed `docs/protocol.md` structure and detailed protocol draft covering architecture separation, 3-variant spec, training/eval separation, metrics/statistics, M9B limitation handling, blockers, roadmap, and acceptance criteria.

**Key design clarifications:**
- Separate **driving policy/action selection**, **teammate selection**, **V2X communication**, and **fixed group-size control**.
- `learned_k` must be a selector over eligible candidate pool producing `Selection` (top-k/padding semantics), not a driving policy replacement.
- Highway-to-CARLA transfer for learned selector is **not legitimate by default**; requires explicit compatibility checks and likely CARLA-native validation/fine-tuning.
- 5 paired seeds are exploratory only; confirmatory claims require pre-registered adequate N/power.

**Human decisions required** (see Section 14).

## 5. Architecture and Technical Contributions

### 5.1 Selection subsystem (`grouping/`)
- **Contract:** `Selection` immutable result; padding with `-1/None`; `pool_size`, `selected_count`, `missing_slots`.
- **Nearest:** deterministic distance + actor-id tie-break.
- **Random:** explicit `np.random.Generator`, no global RNG, without replacement.
- **Learned placeholder:** interface-compatible failure mode (`NotImplementedError`) prevents silent fake comparisons.
- **Factory:** strict mode parsing; legacy disabled modes map to `None`.

### 5.2 CARLA+V2X integration (`envs/carla_env.py`, `envs/v2x_adapter.py`)
- Candidate source switch: `ground_truth` or `v2x`.
- V2X reset semantics: clear channel, do not advance on reset obs.
- Per-decision-step V2X advance: build senders post-action-tick, step channel once, select from received candidates.
- Selection metadata recorded per agent for logging/validation.

### 5.3 Observation contract preservation (`envs/obs_builder.py`, protected)
- Fixed 56-D layout: ego 8 + route 6 + candidates 36 (6x6) + mask 6.
- Candidate slots contain selected records; padding slots have `valid=0`.
- Emergency brake mask forced valid.

### 5.4 Paired experiment infrastructure (`scripts/milestone9/`)
- Validated config and deterministic seed derivation for scenario/selection/V2X streams.
- Fresh env per episode, route-validity precondition, cleanup/persistence failure invalidation.
- Atomic writes, checksums, manifest, no-overwrite experiment dirs.
- Strict pair validator for identity/scenario/config/snapshot/route/lifecycle/persistence.

### 5.5 Driving controller baseline (`controllers/observation_heuristic.py`)
- Deterministic observation-conditioned heuristic for CARLA smoke/validation; separates driving action selection from teammate selection.

## 6. Engineering Achievements and Their Impact

| Achievement | Engineering impact | Evidence |
|---|---|---|
| Modular selector interface | Enables controlled A/B/C comparison by changing only selection rule. | `grouping/base.py`, `__init__.py`, tests |
| Explicit RNG and deterministic tie-breaking | Makes random/nearest behavior reproducible and auditable. | `random_sel.py`, `radius.py`, reproducibility tests |
| V2X-gated candidate eligibility | Aligns selection with delivered communication, not oracle world state. | `carla_env.py` v2x path, v2x tests |
| Fixed obs/action contract | Prevents selector comparison from being confounded by input shape changes. | `obs_builder.py`, config validation 56/6/6 |
| Paired-run infrastructure with integrity safeguards | Reduces accidental overwrite/data corruption; supports auditable M9C runs. | `scripts/milestone9/logging.py`, manifests/checksums/atomic writes |
| Strict pair validation | Prevents invalid/unmatched episodes from being silently analyzed. | `validate_pair.py`, snapshot/lifecycle tests |
| CARLA launch/preflight investigation | Converted repeated startup failures into documented normal-launch procedure and preserved preflight evidence. | `docs/env_spec.md` diff, M9B artifacts |
| Cold-start V2X investigation | Clarified reset semantics; avoided unnecessary code changes based on misread symptom. | code comments, v2x tests, M9B reset snapshots |
| Readiness audit before M9C | Prevents scientifically invalid 3-variant claim from being run prematurely. | M9C audit report in chat; NO-GO decision |

## 7. Validation and Experimental Evidence

### 7.1 CARLA-free automated tests (run in this audit)

- **Main CARLA-free subset:** 202 passed, 17 skipped, 0 failed (251.54s). Command listed in M10.
- **Contract strict (non-CARLA):** 16 passed, 2 failed, 9 deselected (11.87s). Two ToyEnv drift failures.
- **Targeted V2X cold-start/selector tests (prior session):** 8 passed (0.29s) for reset-no-advance, reset-clear-stale, empty inbox padding, nearest-k from received candidates, empty pool, pool < k.

### 7.2 Live CARLA artifacts (not run in this audit)

| Artifact | What it shows | Limitation |
|---|---|---|
| `results/milestone7/*.json` (8 files) | Comm sensitivity/baseline runs with V2X/selection configs; baseline summaries show delivery/candidate counts. | Not re-run; not full driving-performance comparison; interpret by file contents only. |
| `results/milestone8/*` | 20-step nearest_k smoke + 10-step random_k check; obs/mask/v2x checks populated. | Short smoke; no terminal success/collision events; null min_ttc/jerk. |
| `results/milestone8a/validation/*` | 30-step paired nearest/random validation with identical controller. | Small live validation only; no safety/performance claim. |
| `results/milestone8a/smoke/*` | 20-step paired smoke; identical metrics in this tiny run. | Not statistically meaningful. |
| `results/milestone9/preflight/m9b_preflight_20261121T093409Z/*` | Bounded operational preflight PASS/PARTIAL checks; two resets; 2 bounded steps; checksums. | Not pilot/M9C; isolation observational; TM readback unavailable; no background vehicles; server version hash-only. |

### 7.3 Evidence not present / not run
- No M9C paired experiment results.
- No 3-variant learned_k comparison.
- No CARLA validation report for VDN/QMIX/MAPPO.
- No `m9b_preflight_smoke.py` script in repo (only preflight outputs).

## 8. Current Implementation Status Matrix

| Area | Implementation status | Validation evidence | Remaining work |
|---|---|---|---|
| Selector abstraction | Implemented and unit-tested | `grouping/base.py`, `__init__.py`, `tests/test_grouping.py`, 219-suite pass | Keep interface stable; extend docs if learned_k adds params. |
| `nearest_k` | Implemented and unit-tested; CARLA smoke observed | `grouping/radius.py`, grouping tests, M7/M8/M8A/M9B artifacts | Full paired CARLA evaluation pending. |
| `random_k` | Implemented and unit-tested; CARLA smoke observed | `grouping/random_sel.py`, RNG/repro tests, M7/M8/M8A artifacts | Full paired CARLA evaluation pending. |
| `learned_k` | Not implemented (placeholder only) | `grouping/learned_sel.py` raises `NotImplementedError` | Implement scoring/selection, training signal, checkpoint, tests, config wiring. |
| Fixed-k and padding | Implemented and unit-tested | `k=2` config enforcement; base/radius/random padding; grouping tests | Ensure learned_k preserves identical semantics. |
| CARLA integration | Implemented; partially CARLA-tested | `envs/carla_env.py` integration; M8/M8A/M9B artifacts; CARLA-free env integration tests | Larger live runs, isolation/background verification. |
| V2X channel | Implemented and unit-tested (protected) | `envs/v2x_channel.py`, `tests/test_v2x_channel.py`, env integration tests | No protected-file changes without agreement. |
| V2X adapter/candidate extraction | Implemented and unit-tested | `envs/v2x_adapter.py`, v2x env integration tests | Validate under richer CARLA/background traffic scenarios. |
| Observation construction | Implemented and unit-tested (protected) | `envs/obs_builder.py`, `tests/test_obs_builder.py` | Any layout change requires contract review. |
| Driving heuristic | Implemented and CARLA smoke-tested | `controllers/observation_heuristic.py`, M8A validation/smoke | Not a trained MARL policy; limited safety evidence. |
| CARLA lifecycle/reset/cleanup | Implemented; partially CARLA-tested | M9 lifecycle mocks/tests; M9B cleanup PASS/partial checks | Prove isolation/readback limitations in protocol or engineering. |
| Cluster spawning | Implemented; CARLA smoke-tested | Config/env spawn params; M7/M8/M8A/M9B artifacts | Stress test with background vehicles and longer runs. |
| Communication sensitivity experiments | Experimentally evaluated (artifact presence) | `results/milestone7/` 8 files | Re-run/re-analyze with documented protocol if used in claims. |
| Paired runner | Implemented and CARLA-free tested | `scripts/milestone9/run_paired.py`, lifecycle/integration tests | Extend to 3-way matched blocks. |
| Snapshot validation | Implemented and CARLA-free tested | `scripts/milestone9/validate_pair.py`, snapshot/validation tests | Extend to 3-variant block validation. |
| Persistence/checksums | Implemented and CARLA-free tested | `scripts/milestone9/logging.py`, logging tests, M9B checksums | Keep schema/versioned. |
| CARLA preflight | Partially validated (M9B) | `results/milestone9/preflight/m9b_preflight_20261121T093409Z/*` | Resolve/record PARTIALs; add background/isolation probes. |
| M9B | Operationally smoke-tested (bounded) | M9B report/checksums | Not a pilot; follow-up per limitations. |
| M9C readiness | Audited — NO-GO | Read-only audit, 219-test CARLA-free run | Resolve blockers in Section 13/15. |
| Paired statistical analysis | Not implemented for M9C | Highway bootstrap exists elsewhere, not M9C paired block CI | Implement and test paired delta/CI/effect-size pipeline. |
| Frozen protocol | Proposed only | Protocol draft in chat; `docs/protocol.md` missing | Write, review, sign off. |

## 9. Important Repository Files and Responsibilities

| Path | Responsibility | Notes |
|---|---|---|
| `grouping/base.py` | `Selection` dataclass, pool validation, id sort key | Core selector contract. |
| `grouping/radius.py` | `NearestSelector` (distance + deterministic tie-break) | Baseline. |
| `grouping/random_sel.py` | `RandomSelector` (explicit RNG, no replacement) | Baseline. |
| `grouping/learned_sel.py` | `LearnedSelector` placeholder | Raises `NotImplementedError`. |
| `grouping/__init__.py` | `make_selector` factory and exports | No silent fallback. |
| `envs/base.py` | `MultiAgentEnv` ABC, required info keys | Contract anchor. |
| `envs/obs_builder.py` | 56-D obs construction, masks, normalization | **Protected**. |
| `envs/v2x_channel.py` | V2X range/delay/loss channel | **Protected**. |
| `envs/v2x_adapter.py` | Received V2X -> candidate records | Integration adapter. |
| `envs/carla_env.py` | CARLA env: spawn/reset/step/V2X/selection/obs/reward/termination | Large integration surface. |
| `controllers/observation_heuristic.py` | Deterministic driving controller | Driving policy, not selector. |
| `marl/heuristic_controller.py` | Heuristic controller variant used in M8 smoke | Check before reuse. |
| `policies/observation_heuristic.py` | Policy wrapper/variant | Inspect before extending. |
| `scripts/milestone9/config.py` | M9 validated config, seed derivation | Currently nearest/random only. |
| `scripts/milestone9/logging.py` | Atomic writes, checksums, manifest/layout | No-overwrite behavior. |
| `scripts/milestone9/run_paired.py` | Paired episode runner, lifecycle/persistence | `--pilot` required for live run. |
| `scripts/milestone9/validate_pair.py` | Strict pair equivalence/failure validation | Extensible to 3-way blocks. |
| `scripts/m8a_run.py` | M8A paired CARLA smoke runner | Artifact-producing script. |
| `scripts/m8a_validate_controller.py` | M8A live validation | Small bounded validation. |
| `scripts/smoke_heuristic_carla.py` | Heuristic CARLA smoke | Operational smoke. |
| `tests/test_grouping*.py` | Selector unit/integration tests | CARLA-free. |
| `tests/test_v2x_channel.py` | V2X channel tests | **Protected**. |
| `tests/test_v2x_env_integration.py` | CARLA-env V2X integration (mocked CARLA objects) | CARLA-free. |
| `tests/test_milestone9_*.py` | M9 config/logging/validation/snapshot/repro/lifecycle/integration | Mostly mocked CARLA-free. |
| `docs/env_spec.md` | Environment contract/spec | **Protected in effect; launch-fix line committed at HEAD 80ec255.** |
| `docs/v2x_channel.md` | V2X channel contract | **Protected**. |
| `docs/audit/*.md` | Audit/readiness/fix documentation | Useful context; not protocol sign-off. |
| `results/milestone9/preflight/m9b_preflight_20261121T093409Z/` | Preserved M9B preflight evidence | **Committed in HEAD 80ec255; preserve.** |

## 10. CARLA, Python, and Runtime Setup

| Item | Value / evidence | Confidence |
|---|---|---|
| Repo path | `C:\Users\souro\Desktop\V2X-MARL` | Verified |
| Branch / HEAD | `feat/teammate-selection` @ `5f781fb4554d253e83cea2585077c30608f492fe` | Verified |
| Python venv | `C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe` | Verified (present; used in tests) |
| Python version | `Python 3.12.10` | Verified |
| CARLA version (client dist) | `0.9.16` per M9B report | Verified in M9B artifact |
| CARLA server version | Hash `f06817e84` reported; semver not API-readable | Partial |
| CARLA executable path | **Not verified by file existence in this audit.** Common install referenced in docs: `CarlaUE4.exe` normal launch; do not assume path. | Unverified |
| Town | `Town03` | Verified in config/M9B |
| Ports | CARLA 2000, TM 8000 (M9B args/defaults) | Verified in M9B/config |
| Launch procedure | `CarlaUE4.exe` normal windowed, default quality; no `-quality-level=Low`; no `-RenderOffScreen`; load Town03 via Python API if needed | Verified by doc change + M9B evidence; root cause of old crash not proven |

## 11. Preserved Experiment Evidence

### Must-preserve paths
- `docs/env_spec.md` — contains approved CARLA launch documentation correction (rendering launch line); committed in HEAD `80ec255`.
- `results/milestone9/preflight/m9b_preflight_20261121T093409Z/` — M9B preflight evidence; committed in HEAD `80ec255`.

### M9B artifact set
- `checksums.json` (491 B)
- `connectivity_snapshot.json` (13,698 B)
- `preflight_report.json` (16,635 B)
- `reset1_snapshot.json` (43,706 B)
- `reset2_snapshot.json` (43,320 B)
- `sequential_comparison.json` (6,943 B)

The prior session copied these from temp to this path and verified byte-for-byte SHA-256; this audit did not modify them. Use `checksums.json` as the internal integrity index.

### Other relevant artifacts
- `results/milestone7/` — 8 communication sensitivity/baseline JSONs.
- `results/milestone8/` — heuristic smoke config/summary/evidence/CSV/figures.
- `results/milestone8a/` — smoke and validation artifacts, including paired comparisons and per-step CSV.

## 12. Known Limitations and Technical Debt

- **`learned_k` missing:** placeholder only; no training pipeline, checkpoint, provenance, or M9 wiring.
- **M9 scope hard-limited:** config enforces nearest/random only.
- **No paired M9C statistical analysis:** no matched-block delta/CI/permutation/effect-size script for M9C artifacts.
- **No frozen protocol:** `docs/protocol.md` missing.
- **M9B limitations unresolved:** TM sync/seed readback unavailable; server semver hash-only; sequential isolation observational; no background vehicles observed; actor IDs differ across resets.
- **Cold-start teammate-blind first action:** intentional by design; must be documented in protocol/analysis.
- **ToyEnv contract drift:** strict contract tests expose missing `.obs_dim/.n_actions` and `goal_reached` info key mismatch.
- **Phase 2/3 gaps:** empty/missing named deliverables (`scripts/train.py`, `scripts/validate_carla.py`, scenario YAMLs, `envs/scenarios/__init__.py`, `docs/sota_rows_1.md`, `docs/protocol.md`).
- **CARLA validation gaps:** no CARLA VDN/QMIX/MAPPO validation report; Highway checkpoints not CARLA selector checkpoints.
- **M8A tiny smoke equivalence:** identical nearest/random outcomes in 20-step smoke are not evidence of no effect.
- **`m9b_preflight_smoke.py` not in repo:** only outputs preserved; script provenance should be recovered/committed if intended.

## 13. M9C Readiness Assessment

**Status: NO-GO** (read-only audit).

### Blocking
1. `learned_k` unimplemented/not wired; no learned checkpoint/provenance.
2. M9 runner/config cannot execute 3-variant matched-block comparison.
3. No M9C paired CI/effect-size/missing-block analysis.
4. No frozen `docs/protocol.md` handling M9B limitations and decision rules.
5. Key Phase 2/3 deliverables/evidence missing or empty.

### Non-blocking but required to document/handle
- M9B isolation/TM/background/cold-start limitations.
- ToyEnv strict-contract drift.
- Metric aggregation definitions (travel time, throughput/completion, jerk/TTC null handling).
- Small-N exploratory limitation.

## 14. Decisions Requiring Human Approval

| ID | Decision | Why needed |
|---|---|---|
| D1 | M9C scope: 3-variant selector comparison under fixed heuristic driving policy, or broader MARL-driving claims? | Determines required training/eval artifacts. |
| D2 | What `learned_k` learns and training signal (supervised ranking, RL/end-to-end with fixed controller, joint training, other). | Determines implementation, data, leakage risks. |
| D3 | Training domain: CARLA-native, Highway pretrain + CARLA adaptation, or Highway-only. | Highway-only not legitimate by default for CARLA claim. |
| D4 | Scenario/town scope: Town03 only or include unseen-town/scenario suite before M9C. | Affects external validity and required deliverables. |
| D5 | Budget/statistics: exploratory small-N pilot vs pre-registered powered confirmatory design. | 5 seeds exploratory only. |
| D6 | Background traffic requirement for M9C. | M9B had no background vehicles; config says cavs_and_background. |
| D7 | First-action teammate-blind cold start handling: document-only, exclude step 1 from selector-effect metrics, or redesign reset semantics. | Redesign changes semantics. |
| D8 | Phase 2/3 named deliverable disposition: implement, replace with equivalent, or explicitly de-scope. | Avoid silent scope drift. |

## 15. Recommended Continuation Roadmap

### Human decisions (before implementation)
1. Approve protocol scope and M9C claim boundary.
2. Decide learned_k learning objective, training signal, and domain.
3. Decide town/scenario/background-traffic scope and budget.
4. Decide handling of cold-start first action and M9B limitations.

### Engineering tasks (dependency-ordered)
1. **Freeze protocol** — create/approve `docs/protocol.md` (after decision). Include metrics, seed streams, invalid-block rules, CI method, M9B limitations.
2. **Design learned_k spec** — inputs/features, model, determinism, checkpoint schema, tie-breaking, compatibility with `Selection`.
3. **Implement learned_k + tests** — CARLA-free unit/integration; no obs/reward/termination/V2X contract change.
4. **Build training/provenance pipeline** — reproducible training command/config, split manifest, checkpoint hash, selection rule.
5. **Extend M9 runner/validator to 3-way matched blocks** — config support, per-variant logs, block validation, failure handling.
6. **Implement paired statistical analysis** — CARLA-free tested script for deltas, bootstrap/permutation CIs, effect sizes, missing-block exclusion.
7. **CARLA preflight hardening** — isolation probe, background-vehicle verification, TM limitation reporting, cold-start documentation.
8. **One controlled 3-variant CARLA pilot** — single matched block, inspect artifacts/manifests/checksums/analysis.
9. **Exploratory M9C** — only after pilot passes; label exploratory.
10. **Confirmatory M9C** — only after power/variance review and pre-registration.

## 16. Git State and Handoff Safety Notes

### Final observed git state (at handoff completion)
- Branch: `feat/teammate-selection`
- HEAD: `80ec25569b0803a7d2c8348f6dc9c3ea0c3d0c47` (`docs: preserve CARLA validation evidence and branch handoff`)
- Staged: none
- Unstaged: none
- Untracked: `?? docs/BRANCH_HANDOFF_FEAT_TEAMMATE_SELECTION.md` (this file; created by this audit)

### State-change note
- Audit start: HEAD `5f781fb`, ` M docs/env_spec.md`, `?? results/milestone9/`.
- Final verification: HEAD moved to `80ec255` and those two prior changes were committed by an external action during the session. I did not run git-mutating commands. I updated this handoff to reflect the final verified state.

### Safety notes
- **Preserve committed M9B evidence** under `results/milestone9/preflight/m9b_preflight_20261121T093409Z/` (now tracked in HEAD 80ec255). Do not delete/move/overwrite.
- **Preserve `docs/env_spec.md`** launch-fix content (now committed in HEAD 80ec255).
- **Do not overwrite this handoff** if future updates are needed; create a new dated/versioned handoff or get explicit approval.
- Protected files requiring explicit agreement before modification: `envs/v2x_channel.py`, `tests/test_v2x_channel.py`, `docs/v2x_channel.md`, `envs/obs_builder.py`. Also treat reward/termination/obs layout/normalization/V2X semantics/selector contracts as frozen unless explicitly reviewed.

## 17. Final Handoff Checklist

- [ ] Read this handoff and inspect `git status --short`.
- [ ] Confirm `docs/env_spec.md` contains the approved CARLA launch-fix rendering line (now committed in HEAD 80ec255).
- [ ] Confirm `results/milestone9/preflight/m9b_preflight_20261121T093409Z/` is preserved and checksums match (now committed in HEAD 80ec255).
- [ ] Review M9B report and limitations before any CARLA run.
- [ ] Review M9C NO-GO blockers and human decisions.
- [ ] Do not run M9C until learned_k, 3-way runner/validation, paired analysis, and protocol are ready.
- [ ] If running CARLA, use normal `CarlaUE4.exe` windowed/default quality; no `-quality-level=Low`; no `-RenderOffScreen`.
- [ ] Record any new evidence under a new non-overwriting results path and update manifest/checksums.

---

## Appendix A — Commands/evidence used in this audit (read-only)

```powershell
git branch --show-current
git status --short
git diff --stat
git diff --cached --stat
git log -1 --oneline
git branch --all --verbose --no-abbrev
git merge-base HEAD main
git merge-base HEAD origin/main
git log --oneline --decorate --graph --all --max-count=30
git diff --name-status f1156fa8d1e541497cae270ff999356a0a811b35..HEAD
git show --stat a82dc6d
git show --stat 5f781fb
python -m pytest -q <CARLA-free subset>  # 202 passed, 17 skipped
CONTRACT_STRICT=1 python -m pytest -q tests/test_contract.py -k "not carla"  # 16 passed, 2 failed
```

## Appendix B — Artifact quick reference

- M9B preflight: `results/milestone9/preflight/m9b_preflight_20261121T093409Z/`
- M8A smoke: `results/milestone8a/smoke/`
- M8A validation: `results/milestone8a/validation/`
- M8 smoke: `results/milestone8/`
- M7 sensitivity: `results/milestone7/`
- Audit docs: `docs/audit/`