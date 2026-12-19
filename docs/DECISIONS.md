# Pre-freeze decision record: V2X-MARL grouping study

**Started:** 2026-12-13
**Scope:** decisions that must be settled before the protocol freeze (M2.25), and before the M2.24b main training where a decision changes the code.
**This file is not the frozen protocol.** The frozen protocol is the output of `python -m scripts.milestone9.protocol freeze`, which records who approved it (`scripts/milestone9/protocol.py:335`, `:342`, `:364`).

## Decisions at a glance

| ID | Decision | Status |
|---|---|---|
| D0 | MAPPO only, 2 training seeds (2311, 2321) | NEEDS SUPERVISOR CONFIRMATION |
| D1 | Add modest background traffic | NEEDS SUPERVISOR CONFIRMATION |
| D2 | Primary metric `team_success`, with a pre-freeze fallback to `route_progress`; keep the checkpoint rule | DECIDED; the threshold is a PROPOSAL; one stated reason NEEDS CONFIRMATION |
| D3 | "2 seeds per variant" = 2 frozen MAPPO policies, each tested with every selector | NEEDS SUPERVISOR CONFIRMATION |
| D4 | Exploratory wording only | NEEDS SUPERVISOR CONFIRMATION |
| D5 | The partner who did not run the training approves the freeze | DECIDED |

The email to the supervisor, covering D0, D1, D3 and D4, is at the end of D3.

## Rules for this file

- Every number cites a file and line. Counts computed from a results file cite the file and its columns, and Appendices A and B give the commands that reproduce them. Anything else is marked **TO VERIFY**.
- IDs D0, D1, … number the decisions in this file only. They are **not** the fix IDs D1–D21 in `docs/research/IMPLEMENTATION_CHANGELOG.md` (for example `:35`, `:54`), and not the entries D-001–D-024 in `docs/research/OPEN_RESEARCH_DECISIONS.md`.
- Writing this file changed no code, config or result. Carrying out a decision is a separate change.

## Why timing matters for any decision that touches code

`BEHAVIOUR_SOURCES` is every runtime file under `envs/`, `grouping/` or `marl/` (`scripts/milestone9/protocol.py:50-63`, `:66-67`). At freeze time, `collect_replicates` refuses any trained policy whose recorded hashes for these files differ from the current ones (`scripts/milestone9/protocol.py:293-301`). So a change to those files must be made **before** the M2.24b main training, and every policy trained earlier can no longer be used in the study.

---

## D0. Scope: MAPPO only, 2 training seeds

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
3. **Config changes are needed before the freeze.** This file does not make them.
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

**NEEDS SUPERVISOR CONFIRMATION.**

### Owner

**TO ASSIGN.** The team decides. Proposed: partner B makes the config changes (no CARLA needed).

### Date

Recorded 2026-12-13. Date of the team decision: **TO CONFIRM**.

---

## D1. Background traffic

### Decision

Add a **modest** number of background vehicles to every episode in every town, before the M2.24b main training. Background vehicles are non-learning vehicles driven by CARLA's Traffic Manager. Their number, placement and behaviour are chosen in Town03 only, then frozen with the protocol and reused unchanged in Town04/Town05.

This entry does **not** choose the number of vehicles or any other parameter. They are listed under Consequences, item 3.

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
3. **Parameters still to fix** (none chosen here):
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

**NEEDS SUPERVISOR CONFIRMATION.** The team has chosen the direction (add modest traffic). Two points need sign-off before implementation: the vehicle count, and consequence 2 (background vehicles can be selected as teammates).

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

### Decision

1. **Primary metric: `team_success`** (`configs/m225_study_protocol.json:109`).
2. **Fallback: `route_progress`.** It replaces `team_success` only if pre-freeze Town03 data show `team_success` stuck near 0 % or 100 %. The data come from the re-run MAPPO pilot (after D1). The choice is written into `analysis.primary_metric` before the freeze, never after any held-out result.
3. **PROPOSAL (not yet agreed) for "stuck":** a `team_success` rate of **≤ 10 % or ≥ 90 %** over all pre-freeze Town03 MAPPO episodes.
   - Episodes counted: the re-run pilot's 3 validation and 2 Town03 evaluation episodes (`configs/m224b_pilot_mappo.json:13-14`).
   - Also proposed: the Town03 evaluation of the M2.24b main MAPPO run, 10 episodes per training seed (`configs/m224b_main_mappo.json:24-35`). It also comes before the freeze and stays in Town03.
   - Agree the threshold **before** looking at the re-run pilot for this purpose.
4. **Keep the checkpoint rule:** the highest mean team reward over complete validation episodes, with 5 validation episodes (`configs/m224b_main_mappo.json:17-23`, `:83`, `:90`).
5. **Document the mismatch as a limitation.** Checkpoints are selected on reward, but the study is judged on `team_success`.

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

**DECIDED** by the team for points 1, 2, 4 and 5. Point 3 (the threshold) is a **PROPOSAL**. **NEEDS CONFIRMATION:** one stated reason for keeping the checkpoint rule does not match the repo (checkpoint rule, reason 3).

### Owner

**TO ASSIGN.**

### Date

Recorded 2026-12-13. Date of the team decision: **TO CONFIRM**.

---

## D3. Meaning of "2 seeds per variant"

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
2. **Results hold for these two policies only.** The sign-flip p-value is conditional on the trained policies (`scripts/milestone9/analyze_grouping.py:297-302`).
3. **Cost:** 2 learned selectors (one per policy), and at least 600 paired episodes (D0).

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
   - Seeds are counted within each algorithm (`scripts/milestone9/analyze_grouping.py:458-459`, `:469`). Under D0 that count is 2.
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

## Freeze checklist

`$py` is the Python 3.12 interpreter on the CARLA machine, as set in `docs/research/FRIEND_EXECUTION_GUIDE.md:41-47`. Commands are copied from the guide; the line is given for each.

**Before the freeze**

- [ ] D0–D5 confirmed (supervisor answers for D0, D1, D3 and D4).
- [ ] D1 implemented and the Town03 pilots re-run (**needs CARLA**).
- [ ] D2 primary metric settled from Town03 data; `configs/m225_study_protocol.json:109` set accordingly.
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
2. **Two training seeds,** so the study is exploratory only (D4).
   - With 2 policies, the bootstrap resamples policies within the algorithm (`scripts/milestone9/analyze_grouping.py:230-238`), which gives only three possible policy weightings.
   - The report itself calls such intervals "unreliable and usually too narrow" (`:708-709`).
   - The changelog's simulation found 88 % coverage for nominal 95 % intervals with 2 seeds, but with three algorithms (`docs/research/IMPLEMENTATION_CHANGELOG.md:99-106`, `:112-113`). Coverage with one algorithm is **TO VERIFY**.
3. **Train/test mismatch:** trained with `nearest_k` at natural size, tested at matched size; this may favour `fixed_radius_k` (D3, consequence 1).
4. **Checkpoint rule and primary metric differ:** checkpoints are selected on reward, the study is judged on `team_success` (D2).
5. **The learned selector is trained at natural size in Town03** and used at matched size (`scripts/milestone9/train_learned_selector.py:376-377`).
6. **One scenario family:** one training town, with a clustered 4-CAV spawn within 45 m (`configs/m224b_main_mappo.json:4-7`). There is no background traffic until D1 is implemented. After D1, a "teammate" can be a background vehicle (D1, consequence 2).
7. **Fixed design parameters:** k = 2, a 25 m radius and a 50 m range (`scripts/milestone9/protocol.py:204-206`), and the baseline V2X channel only (`:212-215`).
8. **CARLA is not fully repeatable:** trajectories can differ after the same starting scenario (`scripts/milestone9/analyze_grouping.py:714`).
9. **Collision severity is not recorded:** `collision_severity_recorded` is `False` in the pilot rows (for example `results/carla_marl/m224b/pilot/mappo_seed2301_20261130_v1/town03_evaluation.csv:2`).
10. **The GPU loading path is untested** (`docs/research/IMPLEMENTATION_CHANGELOG.md:50`).
11. **Background traffic reacts to the ego cars,** so paired arms share the starting scenario but not the traffic's later behaviour (D1, additions, item 2).

---

## Open items

| Item | State | Evidence | Action | Size | CARLA |
|---|---|---|---|---|---|
| Heuristic left/right bug (D9 in the changelog) | Deliberately not fixed. Affects only heuristic runs, such as the smoke run and the milestone 9 infrastructure pilots. Study runs refuse the heuristic controller. `controllers/observation_heuristic.py` is not a frozen source, so a fix would not affect the freeze. | `docs/research/IMPLEMENTATION_CHANGELOG.md:56-59`; `scripts/milestone9/protocol.py:50-63`, `:426-427` | Decide whether to fix it or leave it. Never cite heuristic runs as evidence about selection. | S | Fix: no CARLA needed. Re-running the smoke test: needs CARLA. |
| Checkpoints (`*.pt`) are not in Git | They exist only on the machine that trained them, and the freeze needs them in the run folder. | `.gitignore:8`; `docs/research/FRIEND_EXECUTION_GUIDE.md:55-56`; `scripts/milestone9/protocol.py:309-314` | After training, copy `results/carla_marl/m224b/main/mappo_v1` with its `.pt` files to a second drive. After the freeze, back up `frozen_protocol.json` with them (guide `:228-229`). | S | Copying is done on the CARLA machine. |
| The guide's commands still list three algorithms | Training, comparison and freeze commands. | `docs/research/FRIEND_EXECUTION_GUIDE.md:169-171`, `:193`, `:224` | Update the guide once D0 is confirmed (not done here). | S | No CARLA needed |
| Seed count (2 or 3) | Open until the runtime is measured and the supervisor answers. `configs/m224b_main_mappo.json` currently trains 3 seeds. | `configs/m224b_main_mappo.json:11-16`; D0, consequence 3 | Decide once the D1 runtime measurements (D1, additions, item 4) and the supervisor's answer on D0 are in. | S | Measuring the runtime needs CARLA; the decision does not. |

---

## Still open after D0–D5

| Open question | Where it stands | Evidence |
|---|---|---|
| Supervisor answers on D0, D1 (meaning of "teammate"), D3 and D4 | Email ready (end of D3), not sent | — |
| D1 parameters (number of vehicles, spawn area, vehicle types, Traffic Manager settings, seeding) and its acceptance threshold | **TO DECIDE** | D1, consequences 3 and 9 |
| D2 "stuck" threshold (10 % / 90 %) and which episodes count | **PROPOSAL.** Agree it before looking at the re-run pilot | D2, decision 3 |
| MAPPO main config: 2 or 3 training seeds | **TO DECIDE** | `configs/m224b_main_mappo.json:11-16` |
| Applying D0 to the configs and the guide | Not done | D0, consequences 3–4 |
| Which paper "GoMARL" means | Open | `docs/research/OPEN_RESEARCH_DECISIONS.md:47` |
| Episodes per learned selector, and time per episode with traffic | **TO VERIFY** | `docs/research/FRIEND_EXECUTION_GUIDE.md:209`; D0, rationale 2 |
| Owners for D0–D4 | **TO ASSIGN** | — |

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
