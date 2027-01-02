# Pre-freeze decision record: V2X-MARL grouping study

**Started:** 2026-12-13
**Scope:** decisions that must be settled before the protocol freeze (M2.25), and before the M2.24b main training where a decision changes the code.
**This file is not the frozen protocol.** The frozen protocol is the output of `python -m scripts.milestone9.protocol freeze`, which records who approved it (`scripts/milestone9/protocol.py:335`, `:342`, `:364`).

## Decisions at a glance

| ID | Decision | Status |
|---|---|---|
| D0 | MAPPO only, 2 training seeds (2311, 2321) | NEEDS SUPERVISOR CONFIRMATION; **superseded by D8** on the number of training seeds |
| D1 | Add modest background traffic | NEEDS SUPERVISOR CONFIRMATION; parameters **superseded by D6** |
| D2 | Primary metric `team_success`, with a pre-freeze fallback to `route_progress`; keep the checkpoint rule | DECIDED; the threshold is a PROPOSAL; one stated reason NEEDS CONFIRMATION; **superseded by the incoming Phase 4 D2 entry** below |
| D3 | "2 seeds per variant" = 2 frozen MAPPO policies, each tested with every selector | NEEDS SUPERVISOR CONFIRMATION; seed count partly **superseded by D8** (see contradictions) |
| D4 | Exploratory wording only | NEEDS SUPERVISOR CONFIRMATION; **superseded by D8** on seed count (see contradictions) |
| D5 | The partner who did not run the training approves the freeze | DECIDED |
| D6 | Phase 2: background traffic density 10, exclusion radius 15 m, obs_profile baseline\|road | DECIDED (incoming) |
| D7 | Phase 2: road profile R=4 features, baseline default, byte-identical | DECIDED (incoming) |
| D8 | Phase 2: training budget 60k decisions, 5 seeds | DECIDED (incoming) |
| D9 | CARLA build provenance | DECIDED (incoming) |
| D10 | Normalise comfort by the documented clipping limits (8 m/s^2, 20 m/s^3) | PROPOSED |

The email to the supervisor, covering D0, D1, D3 and D4, is at the end of D3.

**Incoming Phase 2 entry (D2, replaces the D2 row above):** Phase 4 applies the fallback: primary metric `route_progress`, secondary `team_success`; checkpoints use route progress on complete validation episodes with team success and safety rates as tie-breakers — APPLIED FROM TOWN03 PILOTS. The original D2 text is retained below, marked where superseded.

## Merge reconciliation note

This file keeps the full pre-freeze D0–D5 decision record (local version `1557aee`) and both appendices, and adds D6–D9 from the incoming version (`MERGE_HEAD`). Where Phases 2–4 supersede D0–D5, the old text is marked **superseded by Dx** rather than deleted. "Incoming" below means the `MERGE_HEAD` version of `docs/DECISIONS.md`. Code and config checks cite `git show MERGE_HEAD:<path>`. No new decision, rationale or supervisor approval is invented; unresolved items are collected under "Contradictions not settled from the code".

## Rules for this file

- Every number cites a file and line. Counts computed from a results file cite the file and its columns, and Appendices A and B give the commands that reproduce them. Anything else is marked **TO VERIFY**.
- IDs D0, D1, … number the decisions in this file only. They are **not** the fix IDs D1–D21 in `docs/research/IMPLEMENTATION_CHANGELOG.md` (for example `:35`, `:54`), and not the entries D-001–D-024 in `docs/research/OPEN_RESEARCH_DECISIONS.md`.
- Writing this file changed no code, config or result. Carrying out a decision is a separate change.

## Why timing matters for any decision that touches code

`BEHAVIOUR_SOURCES` is every runtime file under `envs/`, `grouping/` or `marl/` (`scripts/milestone9/protocol.py:50-63`, `:66-67`). At freeze time, `collect_replicates` refuses any trained policy whose recorded hashes for these files differ from the current ones (`scripts/milestone9/protocol.py:293-301`). So a change to those files must be made **before** the M2.24b main training, and every policy trained earlier can no longer be used in the study.

---

## D0. Scope: MAPPO only, 2 training seeds

> **[superseded by D8]** on the number of training seeds: the main MAPPO config and the draft protocol at `MERGE_HEAD` use 5 training seeds (`2311, 2321, 2331, 2341, 2351`). The MAPPO-only scope remains as recorded here, and the supervisor confirmation status is unchanged (no approval is recorded in the code or configs).

### Decision

Train and evaluate **MAPPO only**, with **2 training seeds: 2311 and 2321**. VDN and QMIX stay in the state-of-the-art table as literature. Their M2.24b pilot results (1 training seed each) are reported as **pilots, not reproductions**.

### Rationale

1. **MAPPO is the only algorithm with any team success in the M2.24b pilots.** Each pilot used 1 training seed (2301) and 6000 steps (`configs/m224b_pilot_mappo.json:11`, `:26`; `configs/m224b_pilot_vdn.json:11`, `:24`; `configs/m224b_pilot_qmix.json:11`, `:26`).

   | Algorithm | Team success, Town03 evaluation | Team success, validation | Source (under `results/carla_marl/m224b/pilot/`) |
   |---|---|---|---|
   | MAPPO | 1 of 2 (seed 2501) | 1 of 3 (seed 2403) | `mappo_seed2301_20261130_v1/town03_evaluation.csv:2-3`, `…/validation_metrics.csv:2-4` |
   | QMIX | 0 of 2 | 0 of 3 | `qmix_seed2301_20261130_v1/town03_evaluation.csv:2-3`, `…/validation_metrics.csv:2-4` |
   | VDN | 0 of 2 | 0 of 3 | `vdn_seed2301_20261130_v1/town03_evaluation.csv:2-3`, `…/validation_metrics.csv:2-4` |

   A policy that never succeeds gives a paired `team_success` difference of 0 in every block. VDN and QMIX would cost CARLA time without adding information on the primary metric (D2).

2. **Compute is limited.** CARLA is available on one machine only (`docs/research/OPEN_RESEARCH_DECISIONS.md:42`). After training, the work grows with the number of frozen policies:
   - **Paired runs.** Each policy has (10 Town03 seeds + 2 held-out towns × 20 seeds) × 2 group-size controls × 1 episode = 100 blocks. Each block runs 3 strategies, so a policy needs 300 episodes.
     - Inputs: `configs/m225_study_protocol.json:24-28`, `:32-35`, `:68-79`, `:80-105`, `:106`.
     - Planned blocks: `scripts/milestone9/analyze_grouping.py:158-173`; three strategies per block: `:186-189`.
     - 3 algorithms × 2 seeds = 6 policies → **1800 episodes**. MAPPO × 2 seeds → **600 episodes**. These are minimums, before any retries.
   - **Selector training.** One learned selector is trained per frozen policy (`docs/research/FRIEND_EXECUTION_GUIDE.md:233-237`; `scripts/milestone9/protocol.py:507-522`). Episodes per selector: **TO VERIFY** with the dry-run after the freeze.
   - **Main training.** Each main config trains 3 seeds × 20 000 steps (`configs/m224b_main_mappo.json:11-16`, `:71`; `configs/m224b_main_vdn.json:11-16`, `:69`). MAPPO only removes two of the three training runs.
3. **The repo already allows it.**
   - `check_protocol` accepts any non-empty subset of the algorithms (`scripts/milestone9/protocol.py:158-161`).
   - A MAPPO-only copy of the draft passes the check. This was tested on 2026-12-13 on a copy outside the repository (Appendix B).
   - The analysis runs with a single algorithm. The end-to-end pipeline test freezes and analyses a one-algorithm study with 2 seeds (`tests/study_helpers.py:20-24`; `tests/test_study_pipeline.py:232`, `:291-299`). It passed on 2026-12-13.
4. **The seeds are already fixed.** 2311 and 2321 are the draft's training seeds (`configs/m225_study_protocol.json:12-15`). They are also the first two seeds of the MAPPO main config, as the protocol check requires (`configs/m224b_main_mappo.json:11-15`; `scripts/milestone9/protocol.py:178-180`).

### Alternatives rejected

| Alternative | Why rejected |
|---|---|
| Keep the draft: VDN, QMIX and MAPPO with 2 seeds each (`configs/m225_study_protocol.json:6-10`) | Three times the policy training and paired runs (1800 instead of 600 paired episodes), for two algorithms that succeeded in 0 of 5 pilot episodes each. |
| MAPPO plus one value-based method (VDN or QMIX), to meet "2–3 methods" | Doubles the CARLA work, for a method that succeeded in 0 of 5 pilot episodes. This is the first question in the email to the supervisor (D3). |
| MAPPO with 5 or more seeds | The only way to a confirmatory verdict (`scripts/milestone9/analyze_grouping.py:471-472`, `:509`). It needs 2.5 times the paired runs (1500 instead of 600 episodes) and 5 training runs. Not affordable. |

### Consequences / cost

1. **One method short of the brief.** The brief asks for 2–3 methods reproduced on CARLA. Under this decision only MAPPO is reproduced. **NEEDS SUPERVISOR CONFIRMATION.**
2. **Claims cover MAPPO policies only.** Nothing can be said about VDN or QMIX on CARLA beyond their pilots.
3. **Config changes are needed before the freeze.** This file does not make them. The seed-count part is **[superseded by D8]**: at `MERGE_HEAD`, `configs/m224b_main_mappo.json` has `training_seeds: [2311, 2321, 2331, 2341, 2351]` and `minimum_training_seeds: 2`, and `configs/m225_study_protocol.json` has `algorithms: ["mappo"]` and `training_seeds: [2311, 2321, 2331, 2341, 2351]`. Original text retained:
   - `configs/m225_study_protocol.json`:
     - `policies.algorithms` (`:6-10`) becomes `["mappo"]`;
     - `policies.training_configs` (`:17-21`) keeps only the `mappo` entry (`:20`).
   - `configs/m224b_main_mappo.json` trains 3 seeds and requires 3 (`:11-16`). Two options:
     - keep it: seed 2331 is trained, but the protocol uses only the first two;
     - reduce it to 2 seeds and set `minimum_training_seeds` to 2 (`scripts/train_carla_marl.py:62-64`).

     **TO DECIDE.** The third seed costs 20 000 more training steps.
4. **Freeze and guide commands change.**
   - The freeze needs exactly one run folder per algorithm in the protocol (`scripts/milestone9/protocol.py:273-276`), so only the MAPPO folder is passed.
   - The guide's training, comparison and freeze commands list all three algorithms (`docs/research/FRIEND_EXECUTION_GUIDE.md:169-171`, `:193`, `:224`).
5. **How VDN and QMIX are reported.** As pilots: 1 seed, 6000 steps, 2 Town03 evaluation episodes each (`configs/m224b_pilot_vdn.json:11`, `:14`, `:24`; `configs/m224b_pilot_qmix.json:11`, `:14`, `:26`), run on code that D1 will change.

### Evidence (file:line)

- Pilot outcomes: the six pilot CSVs in the table above (column `team_success`).
- Pilot budgets: `configs/m224b_pilot_{mappo,vdn,qmix}.json` (lines above).
- Algorithm subset allowed: `scripts/milestone9/protocol.py:158-161`. One run per algorithm at the freeze: `:273-276`. First seeds rule: `:178-180`.
- Single-algorithm analysis tested: `tests/study_helpers.py:20-24`, `tests/test_study_pipeline.py:291-299`.
- Paired-run size: `configs/m225_study_protocol.json:24-35`, `:68-106`; `scripts/milestone9/analyze_grouping.py:158-173`, `:186-189`.
- One CARLA machine: `docs/research/OPEN_RESEARCH_DECISIONS.md:42`.

### Status

**NEEDS SUPERVISOR CONFIRMATION.** No supervisor answer is recorded at `MERGE_HEAD`; the seed count is **[superseded by D8]** without changing this status.

### Owner

**TO ASSIGN.** The team decides. Proposed: partner B makes the config changes (no CARLA needed).

### Date

Recorded 2026-12-13. Date of the team decision: **TO CONFIRM**.

---

## D1. Background traffic

> **[superseded by D6]** on the traffic parameters (10 vehicles, 15 m exclusion radius, `vehicle.audi.a2`, seeded spawns). The direction (add modest background traffic, non-learning TM vehicles, selectable as V2X neighbours) is retained here, and the supervisor sign-off on consequence 2 ("teammate" definition) is still not recorded at `MERGE_HEAD`.

### Decision

Add a **modest** number of background vehicles to every episode in every town, before the M2.24b main training. Background vehicles are non-learning vehicles driven by CARLA's Traffic Manager. Their number, placement and behaviour are chosen in Town03 only, then frozen with the protocol and reused unchanged in Town04/Town05.

This entry does **not** choose the number of vehicles or any other parameter. They are listed under Consequences, item 3. **[superseded by D6]**

### Rationale

1. **Today the simulation contains only the 4 CAVs.**
   - `reset()` spawns one `vehicle.tesla.model3` per controlled agent and nothing else (`envs/carla_env.py:908-1071`; blueprint `:963`; spawn loop `:969-1004`).
   - There are 4 agents (`configs/m224b_main_vdn.json:63`; agent list `envs/carla_env.py:98`).
   - The reset snapshot of the live smoke run lists 4 vehicles, all `"managed": true`, i.e. all CAVs (`results/smoke/smoke_grouping_v1/episodes/smoke_grouping_v1__seed9401__ep0__fixed_radius_k.json:1903-1999`). That run used git `5ad7e86` and Python 3.12.10 (`results/smoke/smoke_grouping_v1/metadata/manifest.json:4`, `:6`).

2. **So the selector rarely has a choice.**
   - A car's candidate pool is at most the 3 other CAVs.
   - With k = 2 (`configs/m225_study_protocol.json:29`), natural-size selection has a choice only when the pool is 3.
   - In the smoke run's `fixed_radius_k` arm there were 974 active decisions. Pool sizes 0 / 1 / 2 / 3 occurred 143 / 302 / 469 / 60 times, so the pool was larger than k on **60 of 974 (6.2 %)**.
   - In the matched condition, a real choice (pool > group size > 0) existed on **346 of 974 (35.5 %)**.
   - Source: `results/smoke/smoke_grouping_v1/episodes/smoke_grouping_v1__seed9401__ep0__fixed_radius_k_steps.csv`, columns `candidate_pool_size` and `selected_count`; Appendix A.

3. **Where a choice exists, it goes with failure.** In the M2.24b pilots, a pool of 3 is frequent when the team barely moves and rare when it drives. The column is `candidate_pool_size_3_plus`; with 4 CAVs, "3 plus" means exactly 3. In the table, "pool = 3" counts the team's decisions where the pool was 3.

   | Episode | Pool = 3 | Route progress | Outcome | Source |
   |---|---|---|---|---|
   | VDN, validation seed 2402 | 1196 of 1200 decisions | 0.074 | timeout | `results/carla_marl/m224b/pilot/vdn_seed2301_20261130_v1/validation_metrics.csv:3` |
   | QMIX, Town03 evaluation seed 2501 | 1196 of 1200 | 0.130 | timeout | `results/carla_marl/m224b/pilot/qmix_seed2301_20261130_v1/town03_evaluation.csv:2` |
   | MAPPO, Town03 evaluation seed 2501 | 53 of 454 | 1.0 | success | `results/carla_marl/m224b/pilot/mappo_seed2301_20261130_v1/town03_evaluation.csv:2` |
   | MAPPO, validation seed 2403 | 58 of 443 | 1.0 | success | `results/carla_marl/m224b/pilot/mappo_seed2301_20261130_v1/validation_metrics.csv:4` |

   Over each algorithm's 5 pilot episodes (3 validation and 2 evaluation), the share with a pool of 3 was:
   - VDN: 1692 of 2588 (65.4 %)
   - QMIX: 2087 of 4357 (47.9 %)
   - MAPPO: 656 of 3683 (17.8 %)

   Source: the same CSVs, Appendix A. Without background traffic, a comparison of selectors is measured mostly in episodes where the cars are stuck together, and a better driving policy leaves less room for selection. Background traffic gives candidate pools that do not depend on the CAVs staying together.

4. **The study is already configured as if background vehicles existed.**
   - `v2x_broadcasters: "cavs_and_background"` appears in every M2.24b config (`configs/m224b_main_vdn.json:9`, `configs/m224b_main_qmix.json:9`, `configs/m224b_main_mappo.json:9`) and in the draft protocol (`configs/m225_study_protocol.json:42`).
   - The protocol check requires it (`scripts/milestone9/protocol.py:212-215`), and so does the paired-run config (`scripts/milestone9/config.py:154-155`).
   - The environment already sends a V2X message for every non-CAV vehicle (`envs/carla_env.py:1538-1559`).

   That code path has never run with a real background vehicle, because there are none.

5. **Why "modest" and not dense.**
   - The primary metric is `team_success` (`configs/m225_study_protocol.json:109`).
   - In every pilot evaluation episode, VDN and QMIX already score 0 on it (`vdn_seed2301_20261130_v1/town03_evaluation.csv:2-3`, `qmix_seed2301_20261130_v1/town03_evaluation.csv:2-3`).
   - Dense traffic risks pushing every arm to 0, where paired differences carry no information.
   - More actors also cost simulation time. How much is **TO VERIFY** by measurement.

### Alternatives rejected

| Alternative | Why rejected |
|---|---|
| Keep 4 CAVs and report pool ≤ 3 as a limitation | Rationale 2–3: in natural mode the question would be tested on about 6 % of decisions (smoke run), mostly in failing episodes. |
| More CAVs (`n_agents` > 4) | Changes the central state (`state_dim` 224 = 4 × 56, `configs/m224b_main_mappo.json:65-67`), every learner and the 4-CAV setup. More learning agents also cost more training. |
| k = 1 | The protocol requires `selection_k` = 2 (`scripts/milestone9/protocol.py:204-206`), and k = 1 changes what the policy sees. |
| Larger candidate range | Fixed at 50 m by the protocol (`scripts/milestone9/protocol.py:204-206`) and the run config (`scripts/milestone9/config.py:146-147`). The 4 CAVs already spawn within 45 m (`configs/m224b_main_vdn.json:7`), so a larger range adds no vehicles. |
| Background vehicles that do not broadcast (`cavs_only`) | Adds congestion but no candidates, so the pool problem stays. The protocol check and run config also reject it (`scripts/milestone9/protocol.py:212-215`, `scripts/milestone9/config.py:154-155`). |
| Dense traffic | Floor and runtime risk (rationale 5). |

### Consequences / cost

1. **It changes a frozen-behaviour file.** The change goes in `envs/carla_env.py`, which is in `BEHAVIOUR_SOURCES` (`scripts/milestone9/protocol.py:52`, `:66-67`). This file does not make that change.
   - The three M2.24b pilots were trained with `envs/carla_env.py` content hash `2c64090081c0…` (`vdn_seed2301_20261130_v1/provenance.json:937`, `qmix_seed2301_20261130_v1/provenance.json:912`, `mappo_seed2301_20261130_v1/provenance.json:998`).
   - That hash equals the current file when hashed the way the protocol hashes, with line endings normalised (`scripts/milestone9/protocol.py:85-95`).
   - After the change, the pilots become historical, like M2.24. A new Town03 pilot round is needed (**needs CARLA**).
   - Order: implement → new pilots → M2.24b main → freeze.
2. **It changes what "teammate" means.**
   - Broadcasters must be `cavs_and_background`, so background vehicles become V2X candidates and can be selected.
   - Selection decides which received records fill the observation's candidate slots (`envs/carla_env.py:1803-1812`; 6 slots of 6 features, `envs/obs_builder.py:12-16`).
   - A selected background vehicle is a neighbour whose state the ego reads, not a cooperating learner. Its intent field is a fixed placeholder 0 (`envs/carla_env.py:1547-1548`).
   - Either the report defines "teammate" this way, or the protocol is changed so that background vehicles cannot be selected. **NEEDS SUPERVISOR CONFIRMATION.**
3. **Parameters still to fix** (none chosen here) — **[superseded by D6]**:
   - number of vehicles;
   - spawn area: to enter a pool they must come within the 50 m candidate range (`envs/obs_builder.py:25`; `configs/m225_study_protocol.json:31`);
   - vehicle types;
   - Traffic Manager settings: speed, lane changes, traffic lights;
   - seeding.
4. **No traffic setting exists yet in the run plumbing.**
   - The trainer's environment arguments have no traffic setting (`scripts/train_carla_marl.py:331-347`).
   - The paired-run config would need one as well (`scripts/milestone9/config.py`).
   - The scenario label `clustered_4cav_v2x50_seeded_v2` (`configs/m224b_main_vdn.json:5`) describes the scenario without traffic. Runs with traffic need a new label, so the two kinds cannot be mixed.
   - These edits are outside this file.
5. **Fairness inside a pair.**
   - Background vehicles must be identical in both arms of a pair. `reset()` already seeds the Traffic Manager and a Python RNG from the episode seed (`envs/carla_env.py:959-960`); background spawns must draw from that seed.
   - The pair validator does not compare the background snapshot (`scripts/milestone9/validate_pair.py:453-455`).
   - Whether the Traffic Manager gives identical background trajectories in two fresh environments is **TO VERIFY live**.
6. **Cleanup.**
   - The environment destroys only actors registered through `_track_actor` (`envs/carla_env.py:268-274`, `:485-524`).
   - It refuses to start an episode when cleanup is not verified (`envs/carla_env.py:946-954`).
   - Background vehicles must be registered the same way.
7. **Metrics change meaning.**
   - TTC is measured against every vehicle in the world (`envs/carla_env.py:1630`, `:1692`).
   - The CAVs' collision monitor is attached to the CAVs (`envs/carla_env.py:1058-1060`); whether it reports contact with background vehicles is **TO VERIFY** in `envs/safety.py`, which this record did not read.
   - Pilot metrics without traffic cannot be compared with runs that have traffic.
8. **Floor risk.** Traffic may lower `team_success` further (rationale 5). Check this on the new pilots before the freeze. It is linked to the choice of primary metric, which is not yet recorded.
9. **Acceptance check before the freeze** (proposed). On the new Town03 pilots, report the share of active decisions where:
   - pool > k (natural condition);
   - pool > group size > 0 (matched condition).

   Compare both with the no-traffic numbers in rationale 2–3. The threshold that counts as "enough choice" is **TO DECIDE**.
10. **Compute.** The pilot provenance records no runtime figure. The cost of extra actors is **TO VERIFY** with a timed pilot on the CARLA machine.
11. **Held-out towns stay unseen.** Tune in Town03 only: development town `configs/m225_study_protocol.json:67`, held-out towns `:80-83`.

### Evidence (file:line)

- No background spawn: `envs/carla_env.py:908-1071` (reset), `:963` (single blueprint), `:969-1004` (agent-only spawning).
- 4 agents: `configs/m224b_main_vdn.json:63`, `envs/carla_env.py:98`.
- Live world contained only the 4 CAVs: `results/smoke/smoke_grouping_v1/episodes/smoke_grouping_v1__seed9401__ep0__fixed_radius_k.json:1903-1999`.
- Pool counts (smoke): `…_fixed_radius_k_steps.csv`, columns `candidate_pool_size` and `selected_count` (Appendix A).
- Pool counts (pilots): `results/carla_marl/m224b/pilot/{vdn,qmix,mappo}_seed2301_20261130_v1/{validation_metrics,town03_evaluation}.csv`, column `candidate_pool_size_3_plus`.
- Pilot code version: git `5ad7e866…` with `working_tree_dirty: true` (`vdn …/provenance.json:931-932`, `qmix …:906-907`, `mappo …:992-993`).
- Pilot completion times (UTC): VDN 2026-12-01 12:57 (`vdn …/provenance.json:2051`), QMIX 13:07 (`qmix …:2006`), MAPPO 13:20 (`mappo …:2152`).
- Broadcaster setting: `configs/m224b_main_{vdn,qmix,mappo}.json:9`, `configs/m225_study_protocol.json:42`, `scripts/milestone9/protocol.py:212-215`, `scripts/milestone9/config.py:154-155`, `envs/carla_env.py:374-378`, `:1538-1559`.
- Selection feeds the observation: `envs/carla_env.py:1803-1812`, `envs/obs_builder.py:12-16`.
- Freeze rule: `scripts/milestone9/protocol.py:50-67`, `:293-301`.

### Status

**NEEDS SUPERVISOR CONFIRMATION.** The team has chosen the direction (add modest traffic). Two points need sign-off before implementation: the vehicle count, and consequence 2 (background vehicles can be selected as teammates). The vehicle count is **[superseded by D6]** (`10`, exclusion `15 m`), but no supervisor approval of either point is recorded at `MERGE_HEAD`.

### Owner

**TO ASSIGN.** Proposed split:
- Partner B writes the change and the offline tests (no CARLA needed).
- Partner A validates it live in Town03 (needs CARLA).

### Date

Recorded 2026-12-13. Date of the team decision: **TO CONFIRM**.

### Additions (2026-12-13)

These items add to D1. They do not change its decision or its status.

1. **Background vehicles are non-learning agents.**
   - They follow the CARLA Traffic Manager, are never trained, and are never part of the policy's training data.
   - Their broadcast state makes them selectable V2X neighbours for the ego cars. The environment already builds a V2X message for every vehicle that is not a CAV, with intent fixed at 0 (`envs/carla_env.py:1538-1559`).
   - So "teammate" means "a neighbour whose state the car reads", not "a fellow learner" (consequence 2).
2. **Paired-run isolation.**
   - Every arm of a pair must start from identical traffic: same spawn points, same Traffic Manager seed, synchronous mode and a fixed time step.
   - `reset()` already sets synchronous mode with a fixed step of `SIM_DT` = 0.05 s and seeds the Traffic Manager from the episode seed (`envs/carla_env.py:62`, `:225-229`, `:955-959`).
   - Once the arms drive differently, the background cars react differently. Pairing therefore holds at the scenario level (same start), not trajectory by trajectory. The analysis report already says this (`scripts/milestone9/analyze_grouping.py:714`).
3. **Reproducibility check before the pilots count.** Run the same seed twice and compare the traces. Result: **TO FILL IN**.
4. **Measurements required before choosing the density.**
   - Decisions per second and seconds per episode at 0, 5, 10 and 20 background vehicles.
   - Candidate-pool size distribution.
   - Collisions with background cars.
   - Spawn and cleanup failures.

   Owner: CARLA partner. Results: **TO FILL IN**.

---

## D2. Primary metric and checkpoint rule

> **[superseded by the incoming Phase 4 D2 entry]** below: `configs/m225_study_protocol.json` at `MERGE_HEAD` sets `analysis.primary_metric = "route_progress"` and `analysis.secondary_metric = "team_success"`; `configs/m224b_main_mappo.json` sets `checkpoint_selection_rule = "highest_mean_route_progress_then_team_success_on_complete_validation_episodes"` (also in the VDN/QMIX configs), enforced in `scripts/train_carla_marl.py` via `CHECKPOINT_SELECTION_RULES` with tie-breakers `validation_team_success`, `-validation_collision_rate`, `-validation_timeout_rate`, then `-total_steps`. The original text is retained; only code-checkable facts are marked.

### Decision

1. **Primary metric: `team_success`** (`configs/m225_study_protocol.json:109`). **[superseded by the incoming Phase 4 D2 entry]**
2. **Fallback: `route_progress`.** It replaces `team_success` only if pre-freeze Town03 data show `team_success` stuck near 0 % or 100 %. The data come from the re-run MAPPO pilot (after D1). The choice is written into `analysis.primary_metric` before the freeze, never after any held-out result.
3. **PROPOSAL (not yet agreed) for "stuck":** a `team_success` rate of **≤ 10 % or ≥ 90 %** over all pre-freeze Town03 MAPPO episodes.
   - Episodes counted: the re-run pilot's 3 validation and 2 Town03 evaluation episodes (`configs/m224b_pilot_mappo.json:13-14`).
   - Also proposed: the Town03 evaluation of the M2.24b main MAPPO run, 10 episodes per training seed (`configs/m224b_main_mappo.json:24-35`). It also comes before the freeze and stays in Town03.
   - Agree the threshold **before** looking at the re-run pilot for this purpose.
4. **Keep the checkpoint rule:** the highest mean team reward over complete validation episodes, with 5 validation episodes (`configs/m224b_main_mappo.json:17-23`, `:83`, `:90`). **[superseded by the incoming Phase 4 D2 entry]** (code at `MERGE_HEAD` still declares `TEAM_REWARD_CHECKPOINT_RULE` as an accepted rule, but the main configs use `ROUTE_PROGRESS_CHECKPOINT_RULE`).
5. **Document the mismatch as a limitation.** Checkpoints are selected on reward, but the study is judged on `team_success`. **[superseded by the incoming Phase 4 D2 entry]**

### Rationale

**Primary metric**

1. `team_success` is the draft's primary metric (`configs/m225_study_protocol.json:109`).
2. **A 0/1 metric near the floor carries little information.** In a paired comparison of a 0/1 metric, only blocks where the two strategies differ tell you anything.
   - If each strategy succeeds in at most 10 % of episodes, at most 20 % of blocks can differ. That is at most 16 of the 80 held-out blocks per comparison and control (2 policies × 2 towns × 20 seeds × 1 episode; `configs/m225_study_protocol.json:80-106`). The same holds at 90 % and above.
   - The floor is real: VDN and QMIX succeeded in 0 of 5 pilot episodes each (D0).
3. **`route_progress` is an accepted fallback.**
   - The protocol accepts it as a primary metric (`scripts/milestone9/protocol.py:40-47`, `:228-229`).
   - The analysis computes it for every episode (`scripts/milestone9/analyze_grouping.py:101-102`).
   - It varies within the range: pilot values run from 0.009 (`…/vdn_seed2301_20261130_v1/town03_evaluation.csv:3`) to 1.0 (`…/mappo_seed2301_20261130_v1/town03_evaluation.csv:2`).
4. **The choice must come before the freeze.**
   - The guide already says to choose the metric before seeing Town04 or Town05 (`docs/research/FRIEND_EXECUTION_GUIDE.md:201-203`).
   - After the freeze the protocol cannot change. The frozen file contains the protocol, any edit is detected (`scripts/milestone9/protocol.py:361-373`, `:398-399`), and the file is never overwritten (`:344-345`).
5. **The pilot alone is small.** It has 5 episodes (`configs/m224b_pilot_mappo.json:13-14`), so its rate can only be 0, 20, 40, 60, 80 or 100 %. ≤ 10 % means 0 of 5, and ≥ 90 % means 5 of 5. Hence the proposal to also count the main run's Town03 evaluation.

**Checkpoint rule**

1. **Team reward is dense; a success rule is too coarse.**
   - Team reward differs from one episode to the next: −33.95, −61.05 and +7.15 in the MAPPO pilot validation (`…/mappo_seed2301_20261130_v1/validation_metrics.csv:2-4`).
   - A success rate over 5 validation episodes takes only 6 values (0, 0.2, …, 1).
   - Ties go to the earlier checkpoint (`scripts/train_carla_marl.py:428-429`, `:436-437`). Under a success rule, many checkpoints would tie and the earliest would win by default.
2. **The rule was fixed in advance, as the brief asks.** It is declared in every M2.24b main config before any main run (`configs/m224b_main_mappo.json:83`), and the trainer accepts only this rule (`scripts/train_carla_marl.py:102-103`).
3. **The repo disagrees with one stated reason (NEEDS CONFIRMATION).** The reason given was that changing the rule "edits hashed trainer code".
   - The rule is enforced in `scripts/train_carla_marl.py:102-103`.
   - That file is hashed into each training run's own provenance (`scripts/train_carla_marl.py:391-399`), and `--resume` refuses code changes (`docs/research/FRIEND_EXECUTION_GUIDE.md:183-184`).
   - But it is **not** among the files the freeze hashes (`scripts/milestone9/protocol.py:50-63`, `:66-68`). Changing it before the main runs would not block the freeze; the real cost is a code change and its tests.
   - Reasons 1 and 2 hold on their own.

### Alternatives rejected

| Alternative | Why rejected |
|---|---|
| Validation `team_success` as the checkpoint rule | Too coarse with 5 episodes (6 possible values), and ties fall back to the earliest checkpoint. Needs a trainer change. |
| Validation `route_progress` as the checkpoint rule | Continuous, but needs a trainer change, and would match the fallback rather than the primary metric. |
| More validation episodes | Validation runs 5 episodes at every checkpoint, every 5000 of 20 000 steps (`configs/m224b_main_mappo.json:71`, `:89`). More episodes add CARLA time at every checkpoint. |
| Choosing the metric after seeing held-out results | Not allowed (`docs/research/FRIEND_EXECUTION_GUIDE.md:201-203`). |
| A composite metric | Can hide trade-offs (`docs/research/OPEN_RESEARCH_DECISIONS.md:39`). |

### Consequences / cost

1. **If the fallback triggers:** set `analysis.primary_metric` (`configs/m225_study_protocol.json:109`) to `route_progress` and commit, before the freeze. `team_success` stays in every table as a secondary metric, because the analysis computes every metric (`scripts/milestone9/analyze_grouping.py:360`).
2. **Limitation:** the selected checkpoint maximises validation reward, not `team_success`, so it may not be the best checkpoint on the primary metric (Known limitations).
3. **The threshold must be agreed before the data are looked at.** Otherwise the switch is no longer a pre-registered rule.

### Evidence (file:line)

- Primary metric and allowed metrics: `configs/m225_study_protocol.json:109`; `scripts/milestone9/protocol.py:40-47`, `:228-229`.
- Checkpoint rule: `configs/m224b_main_mappo.json:83`, `:90`; `scripts/train_carla_marl.py:102-103`, `:424-439`.
- Hashed files: `scripts/train_carla_marl.py:391-399` (training provenance); `scripts/milestone9/protocol.py:50-68` (freeze).
- Pre-freeze timing: `docs/research/FRIEND_EXECUTION_GUIDE.md:201-203`; `scripts/milestone9/protocol.py:344-345`, `:361-373`, `:398-399`.

### Status

**DECIDED** by the team for points 1, 2, 4 and 5. Point 3 (the threshold) is a **PROPOSAL**. **NEEDS CONFIRMATION:** one stated reason for keeping the checkpoint rule does not match the repo (checkpoint rule, reason 3). **[superseded by the incoming Phase 4 D2 entry]** for points 1, 2, 4 and 5; no record at `MERGE_HEAD` shows the ≤ 10 % / ≥ 90 % threshold was agreed before looking at the re-run pilots.

### Owner

**TO ASSIGN.**

### Date

Recorded 2026-12-13. Date of the team decision: **TO CONFIRM**.

---

## D3. Meaning of "2 seeds per variant"

> **[superseded by D8]** on the number of frozen policies: `configs/m225_study_protocol.json` at `MERGE_HEAD` lists five `policies.training_seeds` (`2311, 2321, 2331, 2341, 2351`) and `scripts/milestone9/protocol.py` requires a selected checkpoint for each seed in `policies.training_seeds`. Whether the selector-evaluation design remains "each policy tested with every selector" is unchanged; see "Contradictions not settled from the code".

### Decision

"2 seeds per variant" means **2 frozen MAPPO policies** (training seeds 2311 and 2321). **Each policy is tested with all three selectors**: `learned_k`, `fixed_radius_k` and `random_k`.

Each selector runs under both group-size conditions (`configs/m225_study_protocol.json:24-28`, `:32-36`):
- `natural`;
- `matched_fixed_radius`, the size-matched control, which is the primary condition.

The size-matched control is a **condition applied to all three selectors, not a fourth selector**. `learned_k` is trained separately for each frozen policy (`docs/research/FRIEND_EXECUTION_GUIDE.md:233-237`).

### Rationale

1. **It isolates the selector.**
   - Every comparison is paired on the same policy, town, scenario seed and control (`scripts/milestone9/analyze_grouping.py:8`, `:153-155`).
   - The strategies in a pair share the V2X seed (`docs/research/IMPLEMENTATION_CHANGELOG.md:42`).
2. **It is the design the repo supports.**
   - The trainer trains only with `nearest_k`. Its error message says: "training one policy per selector is a separate study and needs grouping_study=true" (`scripts/train_carla_marl.py:79-83`).
   - The freeze records one policy per algorithm and training seed (`scripts/milestone9/protocol.py:302-322`).
   - The decision register recommends this option (D-009, option A; `docs/research/OPEN_RESEARCH_DECISIONS.md:28`).
3. **One policy per selector is worse.** There are 3 selectors (`scripts/milestone9/protocol.py:33`), so policy training would cost about 3 times as much. Every difference would also mix the selector with the quality of a separately trained policy.

### Alternatives rejected

| Alternative | Why rejected |
|---|---|
| One policy trained per selector (`grouping_study=true`, `scripts/train_carla_marl.py:79-83`) | About 3 times the policy training, and differences mix selector and policy quality. `learned_k` would also need a trained selector before its policy could be trained (`scripts/train_carla_marl.py:84-85`). |
| Joint training of policy and selector (D-009, option C) | Not implemented, and has the same confound (`docs/research/OPEN_RESEARCH_DECISIONS.md:28`). |
| Natural group size only | Group size could not be separated from selection (`scripts/milestone9/analyze_grouping.py:521-524`). |

### Consequences / cost

1. **Train/test mismatch.**
   - **Training:** `nearest_k` (`configs/m224b_main_mappo.json:69`; `configs/m225_study_protocol.json:16`) at natural group size. The trainer passes no `group_size_control` (`scripts/train_carla_marl.py:331-347`), so the environment default, `natural`, applies (`envs/carla_env.py:95`).
   - **Primary test:** `matched_fixed_radius` (`configs/m225_study_protocol.json:36`) with `learned_k`, `fixed_radius_k` and `random_k`. `nearest_k` itself is never tested (`scripts/milestone9/protocol.py:33`).
   - **Groups at test are never larger.** The matched control removes teammates and never adds any (`docs/research/IMPLEMENTATION_CHANGELOG.md:66-68`), so groups are never larger than at natural size from the same pool.
   - **This may favour `fixed_radius_k`.** It takes the nearest candidates within 25 m (`grouping/radius.py:105-111`, `:142-145`), which are the same records `nearest_k` puts first (`grouping/radius.py:78-81`). It is the closest to what the policy saw in training. The analysis report already warns about this (`scripts/milestone9/analyze_grouping.py:715-716`).
   - **The learned selector is also trained at natural group size,** in Town03 (`scripts/milestone9/train_learned_selector.py:376-377`).
2. **Results hold for these two policies only.** The sign-flip p-value is conditional on the trained policies (`scripts/milestone9/analyze_grouping.py:297-302`). **[superseded by D8]** on the policy count (five seeds at `MERGE_HEAD`).
3. **Cost:** 2 learned selectors (one per policy), and at least 600 paired episodes (D0). **[superseded by D8]** on the policy count.

### Evidence (file:line)

- Design: `configs/m225_study_protocol.json:24-36`; `scripts/milestone9/protocol.py:33`, `:302-322`; `scripts/train_carla_marl.py:79-85`.
- Pairing: `scripts/milestone9/analyze_grouping.py:8`, `:153-155`; `docs/research/IMPLEMENTATION_CHANGELOG.md:42`.
- Mismatch: `scripts/train_carla_marl.py:331-347`; `envs/carla_env.py:95`; `grouping/radius.py:78-81`, `:105-111`, `:142-145`; `scripts/milestone9/train_learned_selector.py:376-377`; `scripts/milestone9/analyze_grouping.py:715-716`.

### Status

**NEEDS SUPERVISOR CONFIRMATION.** The exact wording of the brief was not available when this was written.

### Owner

**TO ASSIGN.**

### Date

Recorded 2026-12-13. Date of the team decision: **TO CONFIRM**.

### Email to the supervisor (French, ready to send)

The figures in this email are cited in D0, D1 and D4.

```text
Objet : Projet V2X-MARL – quatre points à valider avant le gel du protocole

Bonjour [Nom],

Avant de figer le protocole expérimental et de lancer les entraînements principaux sous CARLA, nous aurions besoin de votre avis sur quatre points.

1. Périmètre : MAPPO uniquement. Nous proposons d'entraîner et d'évaluer uniquement MAPPO, avec 2 graines d'entraînement. Lors des essais pilotes sous CARLA (1 graine, 6 000 pas d'entraînement par algorithme), MAPPO est le seul algorithme à avoir réussi un épisode en équipe (1 épisode d'évaluation sur 2) ; VDN et QMIX n'en ont réussi aucun. VDN et QMIX resteraient dans le tableau de l'état de l'art comme références bibliographiques, et leurs résultats pilotes seraient présentés comme des pilotes, pas comme des reproductions. Le cahier des charges demande de reproduire 2 à 3 méthodes : avec ce choix, il en manquerait une. Ce périmètre vous convient-il, ou souhaitez-vous que nous reproduisions une deuxième méthode ?

2. Lecture de « 2 graines par variante ». Nous la comprenons ainsi : 2 politiques MAPPO entraînées puis figées (une par graine), chacune testée avec les trois méthodes de sélection des coéquipiers (sélection apprise, rayon fixe de 25 m, sélection aléatoire), avec et sans contrôle de la taille de groupe. Nous n'entraînerions pas une politique par méthode de sélection : cela coûterait environ trois fois plus de calcul et mêlerait l'effet de la sélection à la qualité de chaque politique. Limite connue : les politiques sont entraînées avec la sélection des plus proches voisins et une taille de groupe non contrôlée, alors que le test principal se fait à taille de groupe contrôlée. Cette lecture correspond-elle à ce que vous attendez ?

3. Formulation des conclusions. Avec 2 graines, notre analyse ne peut aboutir qu'à une conclusion exploratoire : elle exige au moins 5 graines d'entraînement et 20 scénarios par ville pour une conclusion confirmatoire. Nous parlerions donc d'« étude exploratoire » et de « différences observées », sans aucune affirmation de significativité, et nous éviterions les termes « améliore », « significatif » et « aucun effet ». Cette formulation vous convient-elle ?

4. Trafic de fond. Aujourd'hui, seuls nos 4 véhicules autonomes circulent dans la simulation : chaque véhicule a au plus 3 candidats, ce qui laisse très peu de choix au sélecteur. Nous proposons d'ajouter un trafic de fond modéré. Conséquence : ces véhicules diffuseront des messages V2X et pourront donc être sélectionnés comme « coéquipiers ». Un coéquipier serait alors un voisin dont l'état est lu par le véhicule, et pas forcément un autre agent qui apprend. Êtes-vous d'accord avec cette définition, ou faut-il exclure les véhicules de fond de la sélection ?

Le détail de chaque point, avec les références au code et aux résultats, se trouve dans le fichier docs/DECISIONS.md du dépôt. Nous pouvons aussi en parler lors de notre prochaine réunion.

Cordialement,

[Prenom Nom] et [Prenom Nom du binome]
```

---

## D4. Wording of the conclusion

> **[superseded by D8]** on the seed-count premise: with 5 training seeds and 20 scenarios per town, `scripts/milestone9/analyze_grouping.py` `evidence_level` returns `"confirmatory"` (the threshold is `>= 5` and `>= 20`). The incoming "Known limitations" #2 instead claims five seeds are still exploratory unless road improves; see "Contradictions not settled from the code". No supervisor approval of the wording is recorded at `MERGE_HEAD`.

### Decision

| Allowed | Forbidden |
|---|---|
| "exploratory study" | "improves" |
| "observed differences" | "significant" |
| "no significance claims" | "no effect" |

Holm p-values are **not** reported as evidence of significance, even though the analysis writes them (Consequences, item 2).

### Rationale

1. **The confirmatory rule, quoted exactly** (`scripts/milestone9/analyze_grouping.py:471-472`):

   ```python
   enough = (seeds >= analysis["minimum_replicates_confirmatory"]
             and scenarios >= analysis["minimum_scenarios_confirmatory"])
   ```

   - The values are 5 training seeds and 20 scenarios per town (`configs/m225_study_protocol.json:115-116`). The protocol check refuses anything lower (`scripts/milestone9/protocol.py:237-238`).
   - Seeds are counted within each algorithm (`scripts/milestone9/analyze_grouping.py:458-459`, `:469`). Under D0 that count is 2. **[superseded by D8]**: the configs at `MERGE_HEAD` use 5 training seeds.
   - The held-out set has 20 scenarios per town (`configs/m225_study_protocol.json:84-105`). So the scenario minimum is met, and the seed minimum is not.
2. **The verdict string, quoted exactly** (`scripts/milestone9/analyze_grouping.py:512-517`):

   ```python
   return {"status": "exploratory_only",
           "reason": f"there are only {evidence['training_seeds_per_algorithm']} training seeds "
                     f"per algorithm and {evidence['scenarios_per_town']} scenarios per town, "
                     "which is too few for a confirmatory conclusion. Observed improvement of "
                     f"learned_k in {analysis['primary_metric']} (not a significance claim): "
                     f"{directions}."}
   ```

   The code's own sentence says "observed improvement" for a signed difference. In our text we write **"observed difference"** and keep the sign, so that "improves" never appears.
3. **With 2 seeds, only two verdicts are reachable.** The exploratory check (`:509`) comes before `supported`, `not_separable_from_group_size` and `not_supported` (`:518-527`). The only possible verdicts are `not_answerable` (`:498-508`) and `exploratory_only`. This was confirmed on synthetic MAPPO-only data (Appendix B).
4. **The analysis says the same.**
   - Module docstring: "With few training seeds or scenarios the result is labelled exploratory, and no significance is claimed" (`scripts/milestone9/analyze_grouping.py:17-18`).
   - Report text: "While the evidence level is exploratory, no result shows significance" (`:712-713`).
   - Even `not_supported` says: "This does not prove that there is no effect" (`:526-527`). Hence "no effect" is forbidden.

### Alternatives rejected

| Alternative | Why rejected |
|---|---|
| Report Holm p-values below 0.05 as significant | The analysis forbids it while the evidence is exploratory (`scripts/milestone9/analyze_grouping.py:710-713`). In the changelog simulation with no true effect and 2 seeds, p < 0.05 alone occurred in 37 % of studies (`docs/research/IMPLEMENTATION_CHANGELOG.md:106`, `:111-113`). |
| Write "selection has no effect" when the difference is near 0 | Absence of evidence is not evidence of absence (`scripts/milestone9/analyze_grouping.py:526-527`). |
| Use Town03 development results to answer | Only held-out results can answer (`scripts/milestone9/analyze_grouping.py:10-11`). |

### Consequences / cost

1. **The study can only describe.** It cannot conclude that selection helps or does not help.
2. **p-values still appear in the outputs.**
   - The analysis computes p-values for the primary comparisons whatever the evidence level (`scripts/milestone9/analyze_grouping.py:366-378`, `:389-393`).
   - They are printed in the report table (`:694-701`).
   - On synthetic data with 2 MAPPO policies, Holm p was 0.002 while the verdict was `exploratory_only` (Appendix B).
   - If the table is reproduced, keep the report's note (`:710-713`).

### Template answers to "Does teammate selection bring anything beyond group size?"

Fill the brackets from `report.md` ("Paired effects" table, `scripts/milestone9/analyze_grouping.py:691-705`).

**If the verdict is `exploratory_only`:**

> This is an exploratory study, and it cannot answer the question confirmatorily. In the held-out towns, Town04 and Town05 (20 scenarios each), group size was matched to the 25 m rule and realized group sizes were shown equal within ±0.1 teammates. Under that condition, the observed difference in [primary metric] between learned selection and fixed-radius selection was [+x.xxx] ([a] of 2 policies showed a positive difference). Between learned and random selection it was [+y.yyy] ([b] of 2 policies). These are observed differences over 2 MAPPO policies, not significance claims. The pre-registered analysis requires at least 5 training seeds per algorithm for a confirmatory conclusion, and its intervals are unreliable with 2. The study neither shows nor rules out a benefit of selection beyond group size. The results apply only to these two policies, to Town04 and Town05, to this scenario family and to the baseline V2X channel (50 m range, no packet loss, no delay).

The tolerance of 0.1 is in `configs/m225_study_protocol.json:114`. The channel settings are in `scripts/milestone9/protocol.py:212-213`.

**If the verdict is `not_answerable`:**

> This study could not answer the question. [Paste the reason from report.md, for example: "realized group sizes were not shown to be equal in the matched condition, so group size cannot be ruled out".] Differences observed without group-size control mix the effect of which teammates are selected with the effect of how many are selected, so they are not evidence about selection beyond group size.

The reason strings are in `scripts/milestone9/analyze_grouping.py:498-508`.

### Evidence (file:line)

`scripts/milestone9/analyze_grouping.py:10-11`, `:17-18`, `:366-378`, `:458-472`, `:498-527`, `:694-713`; `configs/m225_study_protocol.json:114-116`; `scripts/milestone9/protocol.py:237-238`; `docs/research/IMPLEMENTATION_CHANGELOG.md:106`, `:111-113`.

### Status

**NEEDS SUPERVISOR CONFIRMATION.** Asked in the email (D3, point 3).

### Owner

**TO ASSIGN.**

### Date

Recorded 2026-12-13. Date of the team decision: **TO CONFIRM**.

---

## D5. Freeze approver

### Decision

The freeze is approved by **the partner who did not run the training**. Training runs on partner A's CARLA machine, so partner B approves. Confirm the roles at freeze time.

- Approver, the value of `--approved-by`: **[Approver: first and last name]**
- Partner who ran the training: **[Partner who ran the training: first and last name]**
- Freeze date: **[Freeze date: YYYY-MM-DD]**

### Rationale

1. **A second person checks the runs.** The partner who runs the training sees the validation and evaluation outcomes and handles interrupted runs (`docs/research/FRIEND_EXECUTION_GUIDE.md:174-184`). A second person checks the protocol against those runs.
2. **The name is recorded for good.** The code requires a non-empty approver (`scripts/milestone9/protocol.py:342-343`). The name goes into the frozen file (`:364`) and into the final manifest (`scripts/milestone9/reproducibility.py:97`).
3. **The guide asks for a team review** before the freeze (`docs/research/FRIEND_EXECUTION_GUIDE.md:198`).

### Alternatives rejected

| Alternative | Why rejected |
|---|---|
| The partner who ran the training approves | Nobody checks that person's runs. |
| The supervisor is the approver | Not chosen. The supervisor confirms D0, D1, D3 and D4 by email before the freeze, and the register mentions supervisor sign-off for the definition of done (`docs/research/OPEN_RESEARCH_DECISIONS.md:43`). This can change if the supervisor asks. |

### Consequences / cost

1. **The approval cannot be changed.** The frozen file is never overwritten (`scripts/milestone9/protocol.py:344-345`), and edits are detected (`:398-399`). A different approver means a new protocol file.
2. **Whoever runs the freeze needs the checkpoint files.** They need the MAPPO run folder with its selected `.pt` files (`scripts/milestone9/protocol.py:309-314`), and `.pt` files are not in Git (`.gitignore:8`). Either the approver signs on partner A's machine, or the folder is copied to partner B.
3. **The freeze has preconditions.**
   - Git must be clean for the sources and training configs (`scripts/milestone9/protocol.py:353-360`).
   - The policies must have been trained on the current `envs/`, `grouping/` and `marl/` code (`:293-301`).

### Evidence (file:line)

`scripts/milestone9/protocol.py:293-301`, `:309-314`, `:342-345`, `:353-364`, `:398-399`; `scripts/milestone9/reproducibility.py:97`; `docs/research/FRIEND_EXECUTION_GUIDE.md:174-184`, `:198`; `.gitignore:8`.

### Status

**DECIDED.**

### Owner

[Approver: first and last name]

### Date

[Freeze date: YYYY-MM-DD]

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

## D10. Comfort normalisation

### Decision

Change `RewardCalculator._comfort_term` in `envs/reward.py` from `-0.05*(|a_long|+|jerk|)` to `-0.05*(|a_long|/8 + |jerk|/20)`, using `MAX_LONGITUDINAL_ACCELERATION = 8.0` and `MAX_LONGITUDINAL_JERK = 20.0` from `envs/metrics.py:9-10` (the same limits that `envs/reward_integration.py` already clamps inputs to). With the unchanged `comfort` weight `-0.05` (`envs/reward.py:28`), the per-agent comfort term is bounded to `[-0.1, 0]` instead of `[-1.4, 0]`.

**Comparability:** rewards produced under D10 are **no longer comparable with earlier runs**, including all Phase 1–4 results, `results/check_reward.txt`, and every `training_metrics.csv`, `validation_metrics.csv`, `town03_evaluation.csv` and `results_summary.json` recorded before this change. Earlier returns, checkpoint-selection scores and comfort shares must not be compared with D10 policies; paired runs under the new reward are required.

### Evidence (file:line)

- `envs/reward.py:69-80` (old `_comfort_term`); `envs/reward.py:23-32` (`DEFAULT_WEIGHTS`, `comfort: -0.05`); `envs/metrics.py:9-10` (clip constants); `envs/reward_integration.py:49-57` (input clamping to `8.0` and `20.0`).
- MEASURED baseline (`results/check_reward.txt:1-11`, `git_sha=e044753321beabac79e8078c2050e8fa4d4ce8cc`, `seeds=0..9`, `CARLA=live-server`): KEEP mean team return `3.016209`; per-term `comfort` sum `-533.5031704040299` over 20 agent-episodes; `keep comfort share of total |reward|: 57.3%`; `keep mean |a_long| per agent-step: 0.675158 m/s^2`; `keep mean |jerk| per agent-step: 1.886067 m/s^3`. Crash mean team return `-17.500046`; `comfort` sum `-73.37675981887229`.
- MEASURED prior runs: M2.24b MAPPO eval `mean_route_progress=0.8611909920798688`, `mean_team_reward_total=-12.780892854962335` (`results/carla_marl/m224b/pilot/mappo_seed2301_20261130_v1/results_summary.json`); Phase 3 P1 stalled `mean_team_reward_total=-5.1008921241801914`, progress `0.0` (`results/carla_marl/p3_pilots/pilot1_baseline/results_summary.json`); aggregated 6 runs with `route_progress`, `prog>=0.8` mean reward `-73.09` vs `prog<0.1` `-29.26`.
- Route bound: 144 route signatures in `town03_evaluation.csv`, route length mean `148.69 m`, goal arc mean `133.69 m`; max progress reward to goal `22.28` plus goal `10` ⇒ `≤32.3` per agent, while 300 steps of pre-D10 comfort at measured `-0.128061`/agent-step reaches `-38.4`.
- ESTIMATED recomputation from `results/check_reward.txt` (uniform scaling by the measured mean ratio `(0.675158/8 + 1.886067/20)/(0.675158 + 1.886067) = 0.06977056`; agent-term sums divided by `2 agents × 10 episodes` to compare with mean team return):
  - KEEP `comfort` sum `-533.5031704040299` → `-37.22281443261579`; mean team return `3.016209` → `27.830227` (+`24.814018` per episode).
  - Crash `comfort` sum `-73.37675981887229` → `-5.119537550894132`; mean team return `-17.500046` → `-14.087185` (+`3.412861` per episode).
  - Current-code 51-step stall (`51×(-0.1) - 10 = -15.1`, ESTIMATED; `envs/carla_env.py` `STUCK_STEPS=50`, `STUCK_GRACE_STEPS=25`, `envs/reward_integration.py` `TERMINAL_FAILURE_PENALTY=-10.0`) is beaten by KEEP (`27.830227`, ESTIMATED) and no longer dominates driving.
- Tests: `tests/test_reward.py` asserts the normalised formula, the bounded maximum `-0.1`, and `drive > stall`; `tests/data/highway_no_scenario_baseline.json` was regenerated for the new reward.

### Status

**PROPOSED.**

### Date

Recorded 2027-01-01 (Step 2 proposal; not a frozen protocol decision).

---

## Code check against MERGE_HEAD

Checked with `git show MERGE_HEAD:<path>` for the five quantities named in the merge instructions.

| Quantity | D0–D5 (local) | D6–D9 / incoming | MERGE_HEAD code and configs | Settled? |
|---|---|---|---|---|
| Training seeds | D0: 2 (`2311, 2321`); D3: 2 frozen policies | D8: 5 (`2311, 2321, 2331, 2341, 2351`) | `configs/m224b_main_mappo.json` `training_seeds: [2311, 2321, 2331, 2341, 2351]`; `configs/m225_study_protocol.json` `policies.training_seeds: [2311, 2321, 2331, 2341, 2351]`; VDN/QMIX main configs also 5 seeds | Config matches D8, contradicts D0/D3; supervisor status not settled |
| Minimum training seeds | D0 consequence 3: 3 seeds and `minimum_training_seeds` 3 (or 2) | D8: reduced from 3 to 2 | `configs/m224b_main_mappo.json` `minimum_training_seeds: 2`; VDN/QMIX also `2`; `scripts/train_carla_marl.py` defaults `minimum_training_seeds` to 2; `scripts/milestone9/protocol.py:178-180` requires the protocol seeds to be the first seeds of the config | Matches D8 |
| Step budget | D0 rationale 2 / D2: 20 000 steps | D8: 60 000 decision steps per training seed | `configs/m224b_main_mappo.json` `total_steps: 60000`; `configs/m224b_main_vdn.json` and `configs/m224b_main_qmix.json` `total_steps: 20000`; `scripts/train_carla_marl.py` accepts any positive integer `total_steps` | Matches D8 for MAPPO only; VDN/QMIX differ |
| Primary metric and checkpoint rule | D2: `team_success` primary, `route_progress` fallback proposal, reward-based checkpoint rule | Incoming D2: `route_progress` primary, `team_success` secondary, route-progress checkpoint with team-success and safety-rate tie-breakers | `configs/m225_study_protocol.json` `analysis.primary_metric: "route_progress"`, `secondary_metric: "team_success"`; all three main configs `checkpoint_selection_rule: "highest_mean_route_progress_then_team_success_on_complete_validation_episodes"`; `scripts/train_carla_marl.py` `CHECKPOINT_SELECTION_RULES` tie-breakers `validation_team_success`, `-validation_collision_rate`, `-validation_timeout_rate`, `-total_steps` | Matches incoming D2; pre-registration of the ≤ 10 %/≥ 90 % threshold is not documented |
| Traffic | D1: modest background traffic, parameters undecided | D6: 10 background vehicles, 15 m exclusion radius, `vehicle.audi.a2`, `v2x_broadcasters="cavs_and_background"` | `envs/carla_env.py` defaults `traffic_density=0`, `traffic_exclusion_radius_m=15.0`, `background_vehicle_bp="vehicle.audi.a2"`; `scripts/milestone9/config.py` `EnvironmentConfig` defaults `traffic_density=0`, `traffic_exclusion_radius_m=15.0`; `scripts/train_carla_marl.py` `_environment_kwargs` passes `config.get("traffic_density", 0)`; `configs/m224b_main_mappo.json` and `configs/m225_study_protocol.json` set **no** traffic density; `configs/p3_pilot2_traffic.json` and `p3_pilot3_traffic_road.json` set `traffic_density: 10`, `traffic_exclusion_radius_m: 15.0` | D6 parameters exist as code knobs and are used in Phase 3 pilots, but are **not** enabled in the main config or protocol |

Other code checks on D7/D9 (details in contradictions):
- `envs/obs_builder.py` defines `OBS_DIM_BASELINE=56`, `OBS_DIM_ROAD=60`, and `build_observation(..., include_road=False)` returns 56-D byte-identical baseline; `configs/m225_study_protocol.json` `environment.obs_profile="baseline"`, `configs/m224b_main_mappo.json` `obs_profile="baseline"`, `obs_dim: 56`, `state_dim: 224`. Matches D7's default; road feature layout and junction distance do not match D7's prose.
- `scripts/milestone9/config.py` `Milestone9Config.carla_version` is still `"0.9.16"`, not `"f06817e84"`, and `scripts/train_carla_marl.py` `_code_provenance`/`_new_record` have no `carla_build` field. `scripts/milestone9/run_paired.py` records `"carla_version": cfg.carla_version`. `scripts/milestone9/preflight.py:REQUIRED_CARLA="0.9.16"` still reports `ok: false` (and `main()` returns exit code 1) on the live build; neither the trainer nor the freeze calls preflight.

## Contradictions not settled from the code

These cannot be resolved by reading `MERGE_HEAD`; no rationale or supervisor approval has been invented.

1. **Supervisor confirmation for D0, D1 ("teammate" meaning), D3 and D4.** The local D0–D4 entries are `NEEDS SUPERVISOR CONFIRMATION`, the French email at the end of D3 is marked "not sent" in the incoming open items, and D5's approver/date placeholders are unfilled. D6–D9 are marked `DECIDED` without a recorded supervisor answer. Nothing in code or configs records an approval.
2. **2 seeds (D0/D3/D4) vs 5 seeds (D8 and all main/protocol configs).** D0 "MAPPO only, 2 training seeds", D3 "2 frozen MAPPO policies", and D4's exploratory-wording rationale all assume 2 seeds. D8 and the configs use 5 seeds; `scripts/milestone9/analyze_grouping.py:471-472` needs `>= 5` seeds for `confirmatory`. It is not recorded whether D8 replaces D0/D3/D4's seed premise or whether the study remains exploratory for another reason. The incoming "Known limitations" #2 says "Five training seeds, so the study is exploratory only if road profile does not improve over baseline (D4)", which does not follow from `evidence_level` (confirmatory with 5 seeds and 20 scenarios regardless of the road result).
3. **"2 seeds per variant" under a 5-seed protocol (D3 vs D8).** D8 says `minimum_training_seeds` 2 "matching the protocol's 2 seeds-per-variant design", while it also changes `configs/m225_study_protocol.json` `policies.training_seeds` to all 5 seeds, and `scripts/milestone9/protocol.py` requires a selected checkpoint for every protocol seed. Which reading of the brief applies to the frozen study is not settled.
4. **D8's own protocol-seed contradiction.** D8's decision says the protocol uses all five seeds `[2311, 2321, 2331, 2341, 2351]`; D8's rationale 3 says the protocol's `training_seeds` `[2311, 2321]` are the first two of the five and the check "passes unchanged". The config supports the decision (five seeds), not rationale 3; the reason for the discrepancy is not recorded.
5. **Traffic density 10 (D6) vs no traffic in the main config/protocol.** D6 decides 10 background vehicles "to every episode in Town03", and D1 says parameters are reused unchanged in Town04/Town05, but `configs/m224b_main_mappo.json` and `configs/m225_study_protocol.json` do not set `traffic_density`, so `MERGE_HEAD` code defaults to `0`. Only the Phase 3 pilot configs set `10`. Whether the main/held-out study should run with traffic 10 or 0 is not settled by code.
6. **D1/D6 acceptance threshold for "enough choice".** D1 consequence 9 and the incoming open items still mark the pool-share threshold `TO DECIDE`/`TO DECIDE after D1 pilots`; no numeric threshold is in code or configs.
7. **D2 fallback pre-registration.** The incoming D2 says "APPLIED FROM TOWN03 PILOTS", and `PHASE4_REPORT.md` cites 0 % `team_success` in the Phase 3 pilots, but the local D2's ≤ 10 % / ≥ 90 % threshold and the agreement to fix it before looking at the re-run pilots are not documented as agreed. Whether the fallback followed a pre-agreed rule cannot be settled from code.
8. **60k step budget applies to MAPPO only.** D8 says "60,000 decision steps per training seed"; `configs/m224b_main_mappo.json` has `60000`, while VDN and QMIX main configs keep `20000`. `PHASE4_REPORT.md` notes this explicitly. Under D0 (MAPPO only) this may be moot, but no code or config resolves whether D8 intended to change the other two configs.
9. **D9 config/provenance not implemented as written.** D9 says `Milestone9Config.carla_version` is `"f06817e84"` and every training run's provenance includes `carla_build = "f06817e84"`; neither exists at `MERGE_HEAD` (`config.py` has `"0.9.16"`; `_code_provenance`/`_new_record` have no `carla_build`). D9's claim of "advisory only, does not block runs" is true for trainer/freeze (which do not call preflight), but `scripts/milestone9/preflight.py main()` returns exit code 1 on the live build mismatch, so preflight is not a pure warning.
10. **D7 road-feature specification vs implementation.** D7 places the 4 road features "after the candidate block and before the action mask" (`ego+route+candidates+road+mask=60`), whereas `envs/obs_builder.py` concatenates `road_arr` after the already-assembled `mask`, i.e. `ego+route+candidates+mask+road=60`. D7 also defines feature 2 as "distance in metres to the next waypoint where `waypoint.is_junction == True`; 0.0 if no junction ahead within the route", whereas `_road_features` checks only `waypoint.next(2.0)` and returns the constant `2.0` if any of those waypoints is a junction, else `0.0`. Both yield 60-D, but the exact feature semantics/layout do not match D7's prose.
11. **D0's "one method short of the brief" (2–3 methods) and D5's freeze approver/date.** No code or config records supervisor sign-off on the MAPPO-only scope or a named approver/freeze date; it is not settled whether those conditions are satisfied.

---

## Freeze checklist

`$py` is the Python 3.12 interpreter on the CARLA machine, as set in `docs/research/FRIEND_EXECUTION_GUIDE.md:41-47`. Commands are copied from the guide; the line is given for each.

**Before the freeze**

- [ ] D0–D5 confirmed (supervisor answers for D0, D1, D3 and D4). Incoming adds D6–D9 to the record; no supervisor answer is recorded.
- [ ] D1 implemented and the Town03 pilots re-run (**needs CARLA**). Traffic parameters are **[superseded by D6]**.
- [ ] D2 primary metric settled from Town03 data; `configs/m225_study_protocol.json:109` set accordingly. **[superseded by the incoming Phase 4 D2 entry]**: `- [x] D2 primary metric settled from Town03 data; configs/m225_study_protocol.json uses route_progress with team_success secondary.`
- [ ] D0 config changes made and committed: `configs/m225_study_protocol.json:6-10` and `:17-21`, and, if decided, `configs/m224b_main_mappo.json:11-16`. Seed counts are **[superseded by D8]**.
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
2. **Two training seeds,** so the study is exploratory only (D4). **[superseded by D8 / incoming #2]:** incoming reads "**Five training seeds**, so the study is exploratory only if road profile does not improve over baseline (D4)." See contradiction 2: `evidence_level` is confirmatory with 5 seeds and 20 scenarios. Original text retained:
   - With 2 policies, the bootstrap resamples policies within the algorithm (`scripts/milestone9/analyze_grouping.py:230-238`), which gives only three possible policy weightings.
   - The report itself calls such intervals "unreliable and usually too narrow" (`:708-709`).
   - The changelog's simulation found 88 % coverage for nominal 95 % intervals with 2 seeds, but with three algorithms (`docs/research/IMPLEMENTATION_CHANGELOG.md:99-106`, `:112-113`). Coverage with one algorithm is **TO VERIFY**.
3. **Train/test mismatch:** trained with `nearest_k` at natural size, tested at matched size; this may favour `fixed_radius_k` (D3, consequence 1).
4. **Checkpoint rule and primary metric differ:** checkpoints are selected on reward, the study is judged on `team_success` (D2). **[superseded by the incoming Phase 4 D2 entry / incoming #4]:** "Checkpoint rule and primary metric are aligned in Phase 4: checkpoints are selected on validation `route_progress`, with `team_success` and collision/timeout rates as tie-breakers (D2). Existing pilot runs still record the older reward-based rule in their provenance."
5. **The learned selector is trained at natural size in Town03** and used at matched size (`scripts/milestone9/train_learned_selector.py:376-377`).
6. **One scenario family:** one training town, with a clustered 4-CAV spawn within 45 m (`configs/m224b_main_mappo.json:4-7`). There is no background traffic until D1 is implemented. After D1, a "teammate" can be a background vehicle (D1, consequence 2). **[superseded in part by D6 / incoming #6]:** incoming removes "There is no background traffic until D1 is implemented", retaining "After D1, a 'teammate' can be a background vehicle"; however the main config still has no `traffic_density` (see contradiction 5).
7. **Fixed design parameters:** k = 2, a 25 m radius and a 50 m range (`scripts/milestone9/protocol.py:204-206`), and the baseline V2X channel only (`:212-215`).
8. **CARLA is not fully repeatable:** trajectories can differ after the same starting scenario (`scripts/milestone9/analyze_grouping.py:714`).
9. **Collision severity is not recorded:** `collision_severity_recorded` is `False` in the pilot rows (for example `results/carla_marl/m224b/pilot/mappo_seed2301_20261130_v1/town03_evaluation.csv:2`).
10. **The GPU loading path is untested** (`docs/research/IMPLEMENTATION_CHANGELOG.md:50`).
11. **Background traffic reacts to the ego cars,** so paired arms share the starting scenario but not the traffic's later behaviour (D1, additions, item 2).
12. **[Incoming #11] Road profile features are new** and have not been validated for reproducibility across CARLA restarts (D7, consequence: guard `waypoint.lane_change` access defensively; curvature may return 0 in Town04/Town05).

---

## Open items

| Item | State | Evidence | Action | Size | CARLA |
|---|---|---|---|---|---|
| Heuristic left/right bug (D9 in the changelog) | Deliberately not fixed. Affects only heuristic runs, such as the smoke run and the milestone 9 infrastructure pilots. Study runs refuse the heuristic controller. `controllers/observation_heuristic.py` is not a frozen source, so a fix would not affect the freeze. | `docs/research/IMPLEMENTATION_CHANGELOG.md:56-59`; `scripts/milestone9/protocol.py:50-63`, `:426-427` | Decide whether to fix it or leave it. Never cite heuristic runs as evidence about selection. | S | Fix: no CARLA needed. Re-running the smoke test: needs CARLA. |
| Checkpoints (`*.pt`) are not in Git | They exist only on the machine that trained them, and the freeze needs them in the run folder. | `.gitignore:8`; `docs/research/FRIEND_EXECUTION_GUIDE.md:55-56`; `scripts/milestone9/protocol.py:309-314` | After training, copy `results/carla_marl/m224b/main/mappo_v1` with its `.pt` files to a second drive. After the freeze, back up `frozen_protocol.json` with them (guide `:228-229`). | S | Copying is done on the CARLA machine. |
| The guide's commands still list three algorithms | Training, comparison and freeze commands. | `docs/research/FRIEND_EXECUTION_GUIDE.md:169-171`, `:193`, `:224` | Update the guide once D0 is confirmed (not done here). | S | No CARLA needed |
| Seed count (2 or 3) | Open until the runtime is measured and the supervisor answers. `configs/m224b_main_mappo.json` currently trains 3 seeds. **[superseded by D8 / incoming open items]** | `configs/m224b_main_mappo.json:11-16`; D0, consequence 3 | Decide once the D1 runtime measurements (D1, additions, item 4) and the supervisor's answer on D0 are in. | S | Measuring the runtime needs CARLA; the decision does not. |
| **[Incoming addition]** Checkpoints (`*.pt`) are not in Git | They exist only on the machine that trained them. | `.gitignore:8`; `docs/research/FRIEND_EXECUTION_GUIDE.md:55-56`; `scripts/milestone9/protocol.py:309-314` | After training, copy `results/carla_marl/m224b/main/mappo_v1` with its `.pt` files to a second drive. After the freeze, back up `frozen_protocol.json` with them (guide `:228-229`). | S | Copying is done on the CARLA machine. |
| **[Incoming addition]** D1 parameters (number of vehicles, spawn area, vehicle types, Traffic Manager settings, seeding) and its acceptance threshold | **TO DECIDE** (incoming's wording; parameters decided in D6, acceptance threshold still open) | D1, consequences 3 and 9 | Implement D1 traffic system (done in this batch). | M | Needs CARLA for live validation. |
| **[Incoming addition]** Supervisor confirmation for D0 and D3 | Email ready (end of D3), not sent | — | Send email to supervisor confirming D0, D1, D3, D4. | S | No CARLA needed |
| **[Incoming addition]** Final deadline for the project | Not known yet | — | — | — | — |

---

## Still open after D0–D5

| Open question | Where it stands | Evidence |
|---|---|---|
| Supervisor answers on D0, D1 (meaning of "teammate"), D3 and D4 | Email ready (end of D3), not sent | — |
| D1 parameters (number of vehicles, spawn area, vehicle types, Traffic Manager settings, seeding) and its acceptance threshold | **TO DECIDE** **[superseded for parameters by D6; incoming open items still read "**TO DECIDE** after D1 pilots" for the acceptance threshold]** | D1, consequences 3 and 9 |
| D2 "stuck" threshold (10 % / 90 %) and which episodes count | **PROPOSAL.** Agree it before looking at the re-run pilot **[superseded by the incoming Phase 4 D2 entry; pre-registration not documented]** | D2, decision 3 |
| MAPPO main config: 2 or 3 training seeds | **TO DECIDE** **[superseded by D8: 5 seeds (2311–2351); protocol uses first 2 per D8 prose, all 5 in config]** | `configs/m224b_main_mappo.json:11-16` |
| Applying D0 to the configs and the guide | Not done **[configs at `MERGE_HEAD` now have `algorithms: ["mappo"]`; guide update status unchanged]** | D0, consequences 3–4 |
| Which paper "GoMARL" means | Open | `docs/research/OPEN_RESEARCH_DECISIONS.md:47` |
| Episodes per learned selector, and time per episode with traffic | **TO VERIFY** | `docs/research/FRIEND_EXECUTION_GUIDE.md:209`; D0, rationale 2 |
| Owners for D0–D4 | **TO ASSIGN** | — |
| **[Incoming addition]** D1 acceptance threshold (pool > k / pool > group size > 0 shares after traffic implementation) | **TO DECIDE** after D1 pilots | D1, consequences 9–10 |
| **[Incoming addition]** MAPPO main config: 2 or 5 training seeds | **DECIDED:** 5 seeds (2311–2351) for main study; protocol uses first 2 | `configs/m224b_main_mappo.json:11-16`; `configs/m225_study_protocol.json:12-15` |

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

# [Incoming addition] M2.24b main config (rationale 8)
for r in csv.DictReader(open("results/carla_marl/m224b/main/mappo_v1/town03_evaluation.csv", newline="", encoding="utf-8")):
    print(r["seed"], r["team_success"])

# [Incoming addition] M2.25 analysis minimum replicates
import json
from pathlib import Path
from scripts.milestone9.config import default_config
from scripts.milestone9.protocol import check_protocol

draft = json.loads(Path("configs/m225_study_protocol.json").read_text(encoding="utf-8"))
print("minimum_replicates_confirmatory check:", check_protocol(draft) or "valid")
```

Expected output, as recorded in this file:
- Smoke run: 974 rows; pool 0 / 1 / 2 / 3 = 143 / 302 / 469 / 60; pool > 2 = 60; pool > selected > 0 = 346.
- Pilots: VDN 1692 of 2588; QMIX 2087 of 4357; MAPPO 656 of 3683.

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
