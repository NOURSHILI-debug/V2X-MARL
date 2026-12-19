# M2.24b status — strengthened baseline evidence

**Status (corrected 2026-12-13): pilots COMPLETED; main benchmark NOT RUN.** On 2026-11-30, CARLA was not responsive on `localhost:2000` during the one-second readiness check, and nothing was produced that day. The three Town03 pilots (VDN, QMIX and MAPPO, training seed 2301) were then run on 2026-12-01 and finished with status `training_validation_evaluation_complete` (`pilot/vdn_seed2301_20261130_v1/run_state.json:62`, `:2051`; `pilot/qmix_seed2301_20261130_v1/run_state.json:66`, `:2006`; `pilot/mappo_seed2301_20261130_v1/run_state.json:65`, `:2152`). They ran no held-out evaluation (`heldout_evaluation` is empty: `vdn …:911`, `qmix …:886`, `mappo …:972`). No main-benchmark run exists (there is no `main/` folder here). The pilots are reviewed in `docs/DECISIONS.md` (D0, D1).

## M2.24 — original bounded reproduction results

The original M2.24 artifacts remain under `results/carla_marl/m224/`. They were not rewritten, moved, or regenerated. The reported two-episode Town03 diagnostic values remain:

| Algorithm | Team success | Mean route completion | Mean return |
|---|---:|---:|---:|
| VDN | 0% | 0.25 | -7.365 |
| QMIX | 0% | 0.00 | -7.890 |
| MAPPO | 50% | 0.875 | 13.284 |

These remain preliminary two-episode results, not benchmark conclusions. Existing saved group-size counts are preserved, but their interpretation is limited by the protocol/code defects below.

## M2.24b — strengthened scientific evaluation

### Stage 1 findings and corrections

1. The M2.24 configs describe `clustered_4cav_v2x50_seeded_v1`, but `scripts/train_carla_marl.py` constructed `CarlaMultiAgentEnv` without `spawn_mode` or `spawn_cluster_max_distance`. The environment default is `spawn_mode="default"`. Thus the declared clustered scenario was not applied by the M2.24 trainer. This is a demonstrated mismatch and a plausible cause of low V2X candidate availability. M2.24 episode files do not contain candidate-pool-size histograms, so they cannot establish how much this mismatch explains the missing two-teammate selections.
2. The environment retained `_last_selection` for an agent after that agent finished. The evaluator counts this mapping before each action, so a finished agent could be counted repeatedly as if it still had an active teammate-selection decision. The finished-agent observation path now removes the stale entry. This may have inflated historical group-size decision counts; the original counts remain untouched and must not be silently relabeled as corrected.
3. The paired runner already captured selection metadata from the observation used for the current action, but it read V2X inbox metadata from `info` returned after the action, which describes the refreshed observation. The runner now snapshots inbox metadata before `step()` so those fields align in future per-decision records.
4. The CARLA-free trace `results/milestone9/m223_tm_town03_v2/episodes/m223_tm_town03_v2__seed9325__ep0__nearest_k_steps.csv` includes steps with a candidate pool of 3 and `selected_count=2` under the clustered M9 setup. This confirms the selector and padding contract can realize two selections when two or more eligible candidates are present. It does not establish what happened in the M2.24 default-spawn episodes.

Future MARL training now passes the configured clustered spawn mode and 45 m cluster bound to the environment. Evaluation rows now retain candidate-pool bins 0, 1, 2, and 3+, realized selected counts, cross-run route signatures, off-road/stuck episode flags, and an explicit marker that collision severity is unavailable. Checkpoint provenance also hashes the grouping, observation, and V2X implementation files.

### Pilot protocol draft

The three pilot configs in `configs/m224b_pilot_{vdn,qmix,mappo}.json` specify one 6,000-decision training pilot per algorithm, a shared validation set `[2401, 2402, 2403]`, Town03 diagnostic seeds `[2501, 2502]`, and two pilot seeds per held-out town `[2601, 2602]`. All output paths are unique under `results/carla_marl/m224b/pilot/`. The pilot budget is a proposal only; it is not frozen until the live pilot is completed and reviewed.

The intended main evaluation uses the same evaluation seeds across algorithms and Towns 03, 04, and 05, with 20 scenarios per town and at least three independent training seeds (target five). The training budget, seed partition, and checkpoint rule must be frozen after the pilot and before any main evaluation. Pilot and final evaluation seeds will remain disjoint.

### Validation performed

- Pilot config dry-run: VDN, QMIX, and MAPPO all passed; no CARLA or learner was instantiated.
- Focused CARLA-free suite: 69 passed, covering selector pool sizes, radius boundary and tie-breaking, environment candidate wiring, M2.24b config rules, M9 decision trace alignment, and lifecycle regressions.
- CARLA-free source compilation passed for changed Python files.
- Historical M2.24 run directories were only read during this milestone.

### Remaining blockers and next action

- *(Resolved; corrected 2026-12-13.)* The live CARLA pilot was blocked on 2026-11-30 because the server was not ready at `localhost:2000`. The pilots completed on 2026-12-01 (see Status).
- Protocol is not frozen; the 6,000-step pilot budget requires live evidence and may need adjustment.
- The 3–5 seed training repetitions, 20 matched scenarios per town and checkpoint, held-out Town04/Town05 analysis, confidence intervals, paired differences, and eight publication figures have not been produced.
- Collision severity is not recorded by the current environment and must be reported as unavailable unless a future protocol adds a valid existing measurement without changing reward or driving contracts.

After starting CARLA 0.9.16 manually, run the three dry-run-validated pilot configs in order using `python -m scripts.train_carla_marl --config <config>`. Inspect each run's provenance, cleanup, route signature, candidate-pool histogram, selected group-size distribution, and validation results before freezing the main protocol. Do not start the main batch until that review passes.

*(Corrected 2026-12-13.)* The three pilots were run on 2026-12-01 (see Status). Their review is in `docs/DECISIONS.md`. If D1 (background traffic) is implemented, these pilots become historical and new Town03 pilots are needed before the main batch (`docs/DECISIONS.md`, D1, consequence 1).
