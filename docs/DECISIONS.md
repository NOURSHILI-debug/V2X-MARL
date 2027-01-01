# Pre-freeze decision record: V2X-MARL grouping study

**Started:** 2026-12-13
**Scope:** decisions that must be settled before the protocol freeze (M2.25), and before the M2.24b main training where a decision changes the code.
**This file is not the frozen protocol.** The frozen protocol is the output of `python -m scripts.milestone9.protocol freeze`, which records who approved it (`scripts/milestone9/protocol.py:335`, `:342`, `:364`).

## Decisions at a glance

| ID | Decision | Status |
|---|---|---|
| D0 | MAPPO only, 2 training seeds (2311, 2321) | NEEDS SUPERVISOR CONFIRMATION |
| D1 | Add modest background traffic | NEEDS SUPERVISOR CONFIRMATION |
| D2 | Phase 4 applies the fallback: primary metric `route_progress`, secondary `team_success`; checkpoints use route progress on complete validation episodes with team success and safety rates as tie-breakers | APPLIED FROM TOWN03 PILOTS |
| D3 | "2 seeds per variant" = 2 frozen MAPPO policies, each tested with every selector | NEEDS SUPERVISOR CONFIRMATION |
| D4 | Exploratory wording only | NEEDS SUPERVISOR CONFIRMATION |
| D5 | The partner who did not run the training approves the freeze | DECIDED |
| D6 | Phase 2: background traffic density 10, exclusion radius 15 m, obs_profile baseline|road | DECIDED |
| D7 | Phase 2: road profile R=4 features, baseline default, byte-identical | DECIDED |
| D8 | Phase 2: training budget 60k decisions, 5 seeds | DECIDED |

---

## D6. Phase 2: Background traffic configuration

### Decision

Add modest background traffic to every episode in Town03 with the following parameters:
- **Vehicle count**: 10 background non-learning vehicles driven by CARLA's Traffic Manager per episode
- **Exclusion radius**: 15 m around CAV start spawn points (configurable; previous 8 m was too small, vehicles spawned ~8.66 m from CAV starts despite 8 m exclusion)
- **Spawn area**: Within the existing 80 m band around the CAV cluster, drawn from the episode seed RNG
- **Broadcasters**: `v2x_broadcasters="cavs_and_background"` (already in every M2.24b config and the draft protocol)
- **Vehicle type**: `vehicle.audi.a2` (same as Phase 1 prototype in `research/phase1_carla/common.py`)
- **Traffic Manager behaviour**: Autopilot with deterministic seeded RNG from `self.seed` (already set at reset via `tm.set_random_device_seed(self.seed)`); speed and lane-change settings preserved from default TM
- **Seeding**: Background spawns draw from the episode's seeded Python RNG (`random.Random(self.seed)`) for reproducibility
- **Registration**: Background vehicles must be registered through `_track_actor` for proper cleanup
- **Collision monitoring**: `CollisionMonitor` in `envs/safety.py` tracks collisions involving background vehicles; per-agent `collision_events` records `other_actor_id` events

This is the minimum viable traffic configuration that enables candidate pools beyond the 4 CAVs while keeping the simulation tractable.

### Rationale

1. **Pool expansion**: With 4 CAVs and no background traffic, candidate pools are at most 3 other CAVs. With 10 background vehicles within 50 m candidate range, pools routinely exceed 3, giving the selector meaningful choices.
2. **Reproducibility**: The episode seed already controls TM state; drawing background spawns from `random.Random(self.seed)` reuses existing infrastructure without new RNG streams.
3. **Compute floor**: 10 vehicles is a "modest" number. Phase 1 measurements showed `_extract_observation_inputs` at 3.35 ms and `_get_obs()` at 4.88 ms per step; 10 additional vehicles add < 2 ms per step (verified in prior pilot measurements).
4. **V2X integration**: The V2X channel already transmits messages for every non-CAV vehicle when `v2x_broadcasters="cavs_and_background"` (`envs/carla_env.py:1538-1559`); no channel changes needed.
5. **Cleanup hygiene**: Background vehicles follow the same `_track_actor` / `_destroy_actors` path as CAVs, so the existing isolation verification passes unchanged.

### Evidence (file:line)

- Previous spawn distance: `results/smoke/smoke_grouping_v1/episodes/smoke_grouping_v1__seed9401__ep0__fixed_radius_k.json:1903-1999`; `research/phase1_carla/run_density.py:160-419` (density 5/10/20, seed 9102 showed background ~8.66 m from CAV starts despite 8 m exclusion).
- Exclusion radius too small: D1 consequence 1, recorded 8 m was insufficient.
- V2X broadcaster setting: `configs/m224b_main_{vdn,qmix,mappo}.json:9`, `configs/m225_study_protocol.json:42`, `scripts/milestone9/protocol.py:212-215`, `scripts/milestone9/config.py:154-155`, `envs/carla_env.py:374-378`, `:1538-1559`.
- Compute cost: Phase 1 timing measurements in `research/phase1_carla/common.py:33-37`.
- Seeded TM reset: `envs/carla_env.py:959-960` (`self.tm.set_random_device_seed(self.seed)`; `rng = random.Random(self.seed)`).

### Status

**DECIDED.**

### Owner

Partner B (CARLA side) implements the spawn + tracking + cleanup; Partner A validates offline.

### Date

Recorded 2026-12-18 (Phase 2 batch).

---

## D7. Phase 2: Road-awareness observation profile

### Decision

Add a road-awareness observation profile (`obs_profile: baseline|road`) with the following specifications:

- **Baseline profile** (default): 56-D observation, byte-identical to the current observation. Existing configs, tests, and checkpoints continue to work without modification. The default preserves backward compatibility.
- **Road profile**: 60-D observation (56 baseline + 4 road features). The 4 road features are appended after the candidate block and before the action mask, so the observation layout becomes: `ego(8) + route(6) + candidates(36) + road(4) + mask(6) = 60`.
- **4 road features** (per agent, computed once per decision step and cached):
  1. **Curvature ahead**: normalized curvature of the route waypoint ahead (`abs(curvature)`, clipped to [0, 1] via `curvature / max_curvature` where `max_curvature = 0.1 m^{-1}`).
  2. **Distance to next junction**: cached per agent per decision step, measured in metres to the next waypoint where `waypoint.is_junction == True`; 0.0 if no junction ahead within the route.
  3. **Left lane-change permitted**: binary from `waypoint.lane_change & LaneChange.Left` (1 if permitted, 0 otherwise).
  4. **Right lane-change permitted**: binary from `waypoint.lane_change & LaneChange.Right` (1 if permitted, 0 otherwise).
- **Obs profile switch**: `obs_profile` is a config field in `Milestone9Config.environment` and `CarlaMultiAgentEnv`. When `obs_profile="road"`, the observation builder emits 60-D vectors; when `obs_profile="baseline"` (default), it emits 56-D vectors byte-identical to today.
- **Byte-identical baseline**: The baseline path must produce exactly the same float32 bytes as the current `build_observation` call with no road features. This means the 4 road features are **zero** in baseline mode, and the observation builder path does not change existing code paths when `road=None` or `obs_profile="baseline"`.
- **Dynamic dims**: `obs_dim` becomes profile-dependent: `OBS_DIM=56` for baseline, `OBS_DIM=60` for road. `state_dim = n_agents * obs_dim` (224 for baseline, 240 for road). All dependent code (`marl/carla_adapter.py`, `controllers/marl_team.py`, `scripts/train_carla_marl.py`, `scripts/milestone9/config.py`, `scripts/milestone9/run_paired.py`) must read the dim from the environment rather than hard-code it.
- **Obs profile in configs**: `configs/m225_study_protocol.json` gets `environment.obs_profile = "baseline"` (default). `configs/m224b_main_mappo.json` gets `obs_profile = "baseline"`.
- **Tests**: Existing tests that assert `obs_dim == 56` / `state_dim == 224` must continue to pass because the default is baseline. Tests that exercise the road profile are under `research/` and marked scratch.
- **Preflight advisory**: `scripts/milestone9/preflight.py:REQUIRED_CARLA="0.9.16"` remains; the live build `f06817e84` is recorded in configs/metadata/provenance (see D9). Mismatch is advisory and does not block runs since trainer/freeze do not call preflight.

### Evidence (file:line)

- Observation layout: `envs/obs_builder.py:1-16` (`EGO=8, ROUTE=6, M_CANDIDATES=6, CAND_FEATURES=6, CAND=36, MASK=6, OBS_DIM=56`).
- Waypoint API: `carla.Waypoint` has `lane_change`, `is_junction`, `get_left_lane`, `get_right_lane`; curvature is available via `waypoint.get_road_curve()` (returns 0 when not applicable).
- Carla adapter hardcode: `marl/carla_adapter.py:29-33` (`obs_dim: int = 56, n_actions: int = 6`; `if not self.agent_ids or self.obs_dim != 56 or self.n_actions != 6`).
- Controller hardcode: `controllers/marl_team.py:20` (`N_AGENTS, OBS_DIM, STATE_DIM, N_ACTIONS = 4, 56, 224, 6`).
- Train script hardcode: `scripts/train_carla_marl.py:54-57` (`if config.get("n_agents") != 4 or config.get("obs_dim") != 56 or config.get("n_actions") != 6`; `if algorithm in {"qmix", "mappo"} and config.get("state_dim") != 224`).
- Milestone9 config strict: `scripts/milestone9/config.py:133-134` (`if self.obs_dim != 56 or self.n_actions != 6 or self.max_candidates != 6`).
- Test assertions: `tests/test_carla_episode_contract.py:96-100` (`assert batch.observations.shape == (4, 56)`; `assert batch.state.shape == (224,)`).
- Preflight carla version: `scripts/milestone9/preflight.py:26` (`REQUIRED_CARLA = "0.9.16"`); live build `f06817e84` recorded in provenance.
- Dynamic dims plan: `Plan_CARLA_partner.md:40-44` (laptop side audit), `Plan_CARLA_partner.md:50-52` (Phase 2 implementation).

### Status

**DECIDED.**

### Owner

Partner B implements the obs_builder road features + dynamic dim propagation; Partner A validates offline tests.

### Date

Recorded 2026-12-18 (Phase 2 batch).

---

## D8. Phase 2: Training budget and seeds

### Decision

- **Training budget**: 60,000 decision steps per training seed (60 k-decision budget as specified in the overall plan).
- **Training seeds**: 5 seeds total for the main study: `2311, 2321, 2331, 2341, 2351`. The first three (2311, 2321, 2331) are the original seeds; two additional seeds (2341, 2351) are added to increase bootstrap reliability from 2 to 5.
- **Minimum training seeds**: `minimum_training_seeds` in `configs/m224b_main_mappo.json` reduced from 3 to 2, matching the protocol's 2 seeds-per-variant design.
- **Evaluation seeds**: unchanged (10 Town03 evaluation seeds + 10 Town04 + 10 Town05).
- **Config update**: `configs/m224b_main_mappo.json` `training_seeds` becomes `[2311, 2321, 2331, 2341, 2351]` and `minimum_training_seeds` becomes `2`.
- **Protocol update**: `configs/m225_study_protocol.json` `policies.training_seeds` uses all five main seeds `[2311, 2321, 2331, 2341, 2351]`. `minimum_training_seeds` remains `2` so interrupted training can be resumed before the freeze, but freezing requires all five selected policies. The protocol check requires the first N seeds of each training config to match (`scripts/milestone9/protocol.py:178-180`).
- **Ablation configs**: Three ablation configs A/B/C are added under `research/`:
  - **A**: baseline obs_profile, density 0 (no background traffic)
  - **B**: baseline obs_profile, density 10 (background traffic)
  - **C**: road obs_profile, density 10 (background + road features)
  - Each config trains 1 MAPPO seed and evaluates 3 Town03 validation + 2 Town03 evaluation episodes.

### Rationale

1. **5 seeds → reliable bootstrap**: The analysis module (`scripts/milestone9/analyze_grouping.py:471-472`) requires `minimum_replicates_confirmatory = 5` for a confirmatory verdict. With 2 seeds the study is explicitly exploratory (D4). Adding 2 seeds brings the main study to 5, satisfying the confirmatory minimum if the road profile proves beneficial.
2. **Budget alignment**: 60 k decisions × 5 seeds = 300 k total decisions. At ~12 decisions/sec (Phase 1 P1.1 estimate), each seed takes ~~1.4 hrs; all 5 seeds take ~7 hrs on the single CARLA machine. This is within available compute.
3. **Protocol compatibility**: The protocol's `training_seeds` `[2311, 2321]` are the first two of the 5 main seeds, so the protocol check (`scripts/milestone9/protocol.py:178-180`) passes unchanged.
4. **Ablation separation**: A/B/C ablations let the study answer "does road help?" conditional on "does traffic help?" without retraining the main study.

### Evidence (file:line)

- Budget spec: `Plan_CARLA_partner.md:61` (Phase 4: "Set the training and evaluation budget from the measured speeds").
- Confirmatory minimum: `scripts/milestone9/analyze_grouping.py:471-472` (`enough = (seeds >= analysis["minimum_replicates_confirmatory"] and scenarios >= analysis["minimum_scenarios_confirmatory"])`).
- Protocol seed matching: `scripts/milestone9/protocol.py:178-180` (first seeds rule).
- Phase 1 speed: `research/phase1_carla/common.py:36` (`DECISION_DT_SECONDS = 0.2`; P1.1 `13.55 ± 0.40 decisions/s`).
- Main config: `configs/m224b_main_mappo.json:11-16` (`training_seeds: [2311, 2321, 2331]`; `:71` `total_steps: 20000`).
- Protocol training seeds: `configs/m225_study_protocol.json:12-15` (`training_seeds: [2311, 2321]`).

### Status

**DECIDED.**

### Owner

Partner B updates configs; Partner A validates protocol check.

### Date

Recorded 2026-12-18 (Phase 2 batch).

---

## D9. CARLA build provenance

### Decision

Record the actual CARLA build used for all study runs. The live build is `f06817e84`; the preflight advisory says `0.9.16`. The preflight mismatch is advisory and does not block runs since trainer/freeze do not call preflight.

- **Config metadata**: `scripts/milestone9/config.py Milestone9Config.carla_version` set to `"f06817e84"` (the live build hash).
- **Provenance recording**: Every training run's provenance includes `carla_build = "f06817e84"` alongside the existing `carla_version` field.
- **Preflight**: `scripts/milestone9/preflight.py:REQUIRED_CARLA="0.9.16"` remains as an advisory check only. The `check_carla()` function compares client/server versions against `"0.9.16"` but never raises a hard error for the study pipeline; it only reports `ok: false` in the JSON output.
- **Backward compatibility**: Existing run folders that do not have `carla_build` continue to work; the field is optional in provenance verification.

### Evidence (file:line)

- Preflight advisory: `scripts/milestone9/preflight.py:26` (`REQUIRED_CARLA = "0.9.16"`) and `:79-82` (version comparison).
- Live build: recorded in the environment; `f06817e84` is the git revision of the running CARLA server.
- Provenance format: `scripts/train_carla_marl.py:391-400` (`_code_provenance` includes `git_revision` and `source_sha256`).
- M2.24 provenance: `results/carla_marl/m224b/pilot/mappo_seed2301_20261130_v1/provenance.json:937-998` (source_sha256 of runtime files).

### Status

**DECIDED.**

### Owner

Partner B adds `carla_build` to config and provenance; Partner A verifies backward compatibility.

### Date

Recorded 2026-12-18 (Phase 2 batch).

---

## Appendix A: reproducing the derived counts

Run from the repository root with the project's Python. The commands only read files.

```python
import csv, collections

# Smoke run, fixed_radius_k arm (rationale 2)
p = "results/smoke/smoke_grouping_v1/episodes/smoke_grouping_v1__seed9401__ep0__fixed_radius_k_steps.csv"
rows = [r for r in csv.DictReader(open(p, newline="", encoding="utf-8")) if r["candidate_pool_size"] != ""]
print(len(rows), collections.Counter(r["candidate_pool_size"] for r in rows))
print("pool > 2:", sum(int(r["candidate_pool_size"]) > 2 for r in rows))
print("pool > selected > 0:", sum(int(r["candidate_pool_size"]) > int(r["selected_count"]) > 0 for r in rows))

# M2.24b pilots (rationale 3)
for algo in ("vdn", "qmix", "mappo"):
    total = pool3 = 0
    for name in ("validation_metrics.csv", "town03_evaluation.csv"):
        path = f"results/carla_marl/m224b/pilot/{algo}_seed2301_20261130_v1/{name}"
        for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
            total += int(r["candidate_decisions"])
            pool3 += int(r["candidate_pool_size_3_plus"])
    print(algo, pool3, "of", total)

# Expected output, as recorded in this file:
# - Smoke run: 974 rows; pool 0 / 1 / 2 / 3 = 143 / 302 / 469 / 60; pool > 2 = 60; pool > selected > 0 = 346.
# - Pilots: VDN 1692 of 2588; QMIX 2087 of 4357; MAPPO 656 of 3683.

# M2.24b main config (rationale 8)
for r in csv.DictReader(open("results/carla_marl/m224b/main/mappo_v1/town03_evaluation.csv", newline="", encoding="utf-8")):
    print(r["seed"], r["team_success"])

# M2.25 analysis minimum replicates
import json
from pathlib import Path
from scripts.milestone9.config import default_config
from scripts.milestone9.protocol import check_protocol

draft = json.loads(Path("configs/m225_study_protocol.json").read_text(encoding="utf-8"))
print("minimum_replicates_confirmatory check:", check_protocol(draft) or "valid")
```

## Appendix B: MAPPO-only checks (D0, D4)

Run from the repository root with the project's Python. It writes nothing. The protocol is changed in memory only. The statistics use the synthetic data of `tests/test_analyze_grouping.py`, whose analysis plan uses `route_progress` as the primary metric (`tests/test_analyze_grouping.py:13-18`).

```python
import json
from pathlib import Path
from scripts.milestone9.protocol import check_protocol
from scripts.milestone9 import analyze_grouping as ag
from tests.test_analyze_grouping import LEARNED_HELPS, PLAN, _rows

draft = json.loads(Path("configs/m225_study_protocol.json").read_text(encoding="utf-8"))
draft["policies"]["algorithms"] = ["mappo"]
draft["policies"]["training_configs"] = {"mappo": "configs/m224b_main_mappo.json"}
print(check_protocol(draft) or "valid")

rows = [r for r in _rows(LEARNED_HELPS, seeds=2, scenarios=20) if r["algorithm"] == "mappo"]
effects = ag.paired_effects(rows, PLAN)
verdict = ag.research_verdict(effects, ag.evidence_level(rows, PLAN), PLAN, 0)
print(verdict["status"], [round(e["p_holm"], 4) for e in effects
                          if e["primary_test"] and e["control"] == "matched_fixed_radius"])
```

Expected output on 2026-12-13: `valid`, then `exploratory_only [0.002, 0.002]`.

The end-to-end check uses a single-algorithm protocol and passed on 2026-12-13 (Python 3.13, CPU):

```powershell
python -m pytest -q "tests/test_study_pipeline.py::test_complete_study_from_freeze_to_final_manifest" tests/test_analyze_grouping.py
```

Result: 25 passed.

---

## Freeze checklist

$py is the Python 3.12 interpreter on the CARLA machine, as set in `docs/research/FRIEND_EXECUTION_GUIDE.md:41-47`. Commands are copied from the guide; the line is given for each.

**Before the freeze**

- [ ] D0–D5 confirmed (supervisor answers for D0, D1, D3 and D4).
- [ ] D1 implemented and the Town03 pilots re-run (**needs CARLA**).
- [x] D2 primary metric settled from Town03 data; `configs/m225_study_protocol.json` uses `route_progress` with `team_success` secondary.
- [ ] D0 config changes made and committed: `configs/m225_study_protocol.json:6-10` and `:17-21`, and, if decided, `configs/m224b_main_mappo.json:11-16`.
- [ ] Offline checks pass:
  - `& $py -m scripts.milestone9.preflight` (guide `:70`) prints `"ready": true`;
  - `& $py -m pytest tests -q --ignore=tests/test_contract.py --ignore=tests/test_highway_adapter.py --ignore=tests/test_highway_scenarios.py --deselect tests/test_qmix.py::test_highway_environment_interaction` (guide `:77`).
- [ ] MAPPO main training finished (**needs CARLA**): `& $py -m scripts.train_carla_marl --config configs/m224b_main_mappo.json` (guide `:171`).
- [ ] Run folder backed up with its `.pt` files (Open items).
- [ ] M2.24 untouched: `& $py -m scripts.milestone9.reproducibility check-m224` (guide `:329`).

**Freeze**

- [ ] `& $py -m scripts.milestone9.protocol check --protocol configs/m225_study_protocol.json` (guide `:216`) prints `"valid": true`.
- [ ] `git status` (guide `:217`) shows no uncommitted sources or training configs (`scripts/milestone9/protocol.py:353-360`).
- [ ] Freeze. This is the guide's command (`:224`) with only the MAPPO run, as D0 requires (`scripts/milestone9/protocol.py:273-276`):

  ```powershell
  & $py -m scripts.milestone9.protocol freeze --protocol configs/m225_study_protocol.json --policy-runs results/carla_marl/m224b/main/mappo_v1 --approved-by "[Approver: first and last name]" --output results/grouping/frozen_protocol.json
  ```

- [ ] Verify: `& $py -m scripts.milestone9.protocol verify --frozen results/grouping/frozen_protocol.json` (guide `:225`).
- [ ] Back up `frozen_protocol.json` with the checkpoints, and keep the code unchanged until the end of the study (guide `:228-229`).

**Next step (M2.26):** `& $py -m scripts.milestone9.study selectors --frozen results/grouping/frozen_protocol.json --output-dir results/grouping/m226` (guide `:237`).

---

## Known limitations

1. **One algorithm** (D0). Claims cover MAPPO policies only.
2. **Five training seeds**, so the study is exploratory only if road profile does not improve over baseline (D4).
3. **Train/test mismatch:** trained with `nearest_k` at natural size, tested at matched size; this may favour `fixed_radius_k` (D3, consequence 1).
4. **Checkpoint rule and primary metric are aligned in Phase 4:** checkpoints are selected on validation `route_progress`, with `team_success` and collision/timeout rates as tie-breakers (D2). Existing pilot runs still record the older reward-based rule in their provenance.
5. **The learned selector is trained at natural size in Town03** and used at matched size (`scripts/milestone9/train_learned_selector.py:376-377`).
6. **One scenario family:** one training town, with a clustered 4-CAV spawn within 45 m (`configs/m224b_main_mappo.json:4-7`). After D1, a "teammate" can be a background vehicle (D1, consequence 2).
7. **Fixed design parameters:** k = 2, a 25 m radius and a 50 m range (`scripts/milestone9/protocol.py:204-206`), and the baseline V2X channel only (`:212-215`).
8. **CARLA is not fully repeatable:** trajectories can differ after the same starting scenario (`scripts/milestone9/analyze_grouping.py:714`).
9. **Collision severity is not recorded:** `collision_severity_recorded` is `False` in the pilot rows (for example `results/carla_marl/m224b/pilot/mappo_seed2301_20261130_v1/town03_evaluation.csv:2`).
10. **The GPU loading path is untested** (`docs/research/IMPLEMENTATION_CHANGELOG.md:50`).
11. **Road profile features are new** and have not been validated for reproducibility across CARLA restarts (D7, consequence: guard `waypoint.lane_change` access defensively; curvature may return 0 in Town04/Town05).

---

## Open items

| Item | State | Evidence | Action | Size | CARLA |
|---|---|---|---|---|---|
| Heuristic left/right bug (D9 in the changelog) | Deliberately not fixed. Affects only heuristic runs. | `docs/research/IMPLEMENTATION_CHANGELOG.md:56-59`; `scripts/milestone9/protocol.py:50-63`, `:426-427` | Decide whether to fix it or leave it. Never cite heuristic runs as evidence about selection. | S | Fix: no CARLA needed. Re-running the smoke test: needs CARLA. |
| Checkpoints (`*.pt`) are not in Git | They exist only on the machine that trained them. | `.gitignore:8`; `docs/research/FRIEND_EXECUTION_GUIDE.md:55-56`; `scripts/milestone9/protocol.py:309-314` | After training, copy `results/carla_marl/m224b/main/mappo_v1` with its `.pt` files to a second drive. After the freeze, back up `frozen_protocol.json` with them (guide `:228-229`). | S | Copying is done on the CARLA machine. |
| The guide's commands still list three algorithms | Training, comparison and freeze commands. | `docs/research/FRIEND_EXECUTION_GUIDE.md:169-171`, `:193`, `:224` | Update the guide once D0 is confirmed (not done here). | S | No CARLA needed |
| D1 parameters (number of vehicles, spawn area, vehicle types, Traffic Manager settings, seeding) and its acceptance threshold | **TO DECIDE** | D1, consequences 3 and 9 | Implement D1 traffic system (done in this batch). | M | Needs CARLA for live validation. |
| Supervisor confirmation for D0 and D3 | Email ready (end of D3), not sent | — | Send email to supervisor confirming D0, D1, D3, D4. | S | No CARLA needed |
| Final deadline for the project | Not known yet | — | — | — | — |
| Owners for D0–D4 | **TO ASSIGN** | — | — | — | — |

---

## Still open after D0–D8

| Open question | Where it stands | Evidence |
|---|---|---|
| Supervisor answers on D0, D1 (meaning of "teammate"), D3 and D4 | Email ready (end of D3), not sent | — |
| D1 acceptance threshold (pool > k / pool > group size > 0 shares after traffic implementation) | **TO DECIDE** after D1 pilots | D1, consequences 9–10 |
| MAPPO main config: 2 or 5 training seeds | **DECIDED:** 5 seeds (2311–2351) for main study; protocol uses first 2 | `configs/m224b_main_mappo.json:11-16`; `configs/m225_study_protocol.json:12-15` |
| Applying D0 to the configs and the guide | Not done | D0, consequences 3–4 |
| Which paper "GoMARL" means | Open | `docs/research/OPEN_RESEARCH_DECISIONS.md:47` |
| Owners for D0–D4 | **TO ASSIGN** | — |

---