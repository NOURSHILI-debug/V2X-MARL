# Results traceability

This file lists the source of every number and important technical claim in
`V2X_MARL_Project_Progress.pptx`. Everything was checked on 1 December 2026 at
Git revision `5ad7e86`.

| Status | Meaning |
|---|---|
| **Recalculated** | Calculated again from the raw data or config files |
| **Rerun** | The test or command was run again for this presentation |
| **Checked** | Read directly in the code, a config or a saved run record |
| **Reported** | Taken from project documents and not confirmed independently |

## 1. Read this first

These points correct a common statement about the project, or could be misunderstood.

| # | Finding | Evidence | Slides |
|---:|---|---|---|
| 1 | **The remaining audit issue is D9, not the GPU item.** 20 of the 21 issues were addressed. The GPU item, D17, is one of those 20, but its change has not been tested. D9, a left/right error in the test driver, was deliberately left unchanged. | `IMPLEMENTATION_CHANGELOG.md`, section 2; no change to `controllers/observation_heuristic.py` since `efec6a0` | 9, 13 |
| 2 | **"Route completion" does not mean distance.** In M2.24, `route_completion_fraction` is the share of vehicles that reached their goal. The slides call it "vehicles at goal". | Audit issue D14; comment in `scripts/train_carla_marl.py` | 11 |
| 3 | **Some of the exact M2.24 code is not in Git. This is a new finding that the audit does not mention.** The runs used uncommitted code (`working_tree_dirty: true`). The recorded hashes of `scripts/train_carla_marl.py` and `envs/carla_env.py` match none of their committed versions (3 and 12 different versions, checked with both LF and CRLF line endings). The other 6 recorded files do match committed versions. Only this copy of the repository was searched, so the computer that ran M2.24 may still have the files. | `provenance.json` in each M2.24 run; all 220 commits in this copy, including the reflog | 13 |
| 4 | **More saved routes are empty than the audit reports.** The audit checked 6 episodes. We checked all 10 episodes from M2.7.2 (2) and M2.23 (8), and every one had an empty route with a recorded length of 31 points. Their pair checks could not confirm matching routes. | `initial_scenario.initial_state.*.route` and `route_length_points` in the episode JSON files | 13 |
| 5 | **M2.24 has no held-out results.** Its configs list Town04 and Town05, but there are no stored evaluations there. | M2.24 result folders and `provenance.json` files | 11 |
| 6 | **"Off-road or stuck" is inferred.** Four evaluation episodes have the outcome `other`. Committed trainer versions use this label when an episode is not a success, collision or timeout. The matching `termination.py` then leaves only off-road and stuck. The exact M2.24 trainer is not in Git, so we cannot confirm its label rule directly. | `town03_evaluation.csv`; `envs/termination.py` at `483832c`; `scripts/train_carla_marl.py` at `efec6a0` | 11 |
| 7 | **The draft study would use 6 of the 9 planned policies.** The main configs train seeds 2311, 2321 and 2331 for each algorithm. The draft protocol uses only 2311 and 2321. | `configs/m224b_main_*.json`; `configs/m225_study_protocol.json` | 10 |

## 2. Types of evidence

| Evidence | What exists | What it does **not** show |
|---|---|---|
| Offline software tests | Upgraded code, with a simulated CARLA interface | That the code works in live CARLA or improves driving |
| Early live V2X check (M7) | Earlier code in Town03, with 30 decisions per setting | Driving performance, or a comparison of selection strategies |
| Live technical checks (M2.23) | Earlier code in Town03, Town04 and Town05, using the test driver | MARL performance, matching routes, or that the upgraded code works live |
| M2.24 training and validation | Earlier code in Town03 only | Performance in new towns |
| M2.24 evaluation | Earlier code in Town03, with two separate seeds per algorithm | Results in the held-out towns, an algorithm ranking, or any effect of selection |
| M2.24b to M2.30 | Code, configs and plans only | **No experiment results exist** |

## 3. M2.24 results (slides 11 and 12)

**Files.** For each algorithm, the folder is
`results/carla_marl/m224/<algorithm>_town03_bounded_20261130_v1/`. It contains
`config.json`, `training_metrics.csv`, `validation_metrics.csv`,
`town03_evaluation.csv` and `provenance.json`. The combined summary is
`results/carla_marl/m224/comparison_town03_20261130_v1/results_summary.json`.

**Integrity.** `python -m scripts.milestone9.reproducibility check-m224` confirmed that
all 59 committed M2.24 files are unchanged (**Rerun**). Git does not include the trained
checkpoints (`*.pt`).

**Configuration (Checked).** Town03; 4 vehicles; training seeds 307 and 317; 1,200
training decisions per seed; validation scenarios 357 and 367; evaluation scenarios 377
and 387; `nearest_k` with k = 2. For each algorithm, only the training seed with the
highest mean validation reward was evaluated: 307 for VDN, and 317 for QMIX and MAPPO.

### Evaluation results

| Metric | VDN | QMIX | MAPPO | Source in `town03_evaluation.csv` | Status |
|---|---:|---:|---:|---|---|
| Team success | 0 of 2 (0%) | 0 of 2 (0%) | 1 of 2 (50%) | `team_success` | Recalculated |
| Vehicles at goal, scenario 377 | 0 of 4 | 0 of 4 | 3 of 4 | `route_completion_fraction` × 4 | Recalculated |
| Vehicles at goal, scenario 387 | 2 of 4 | 0 of 4 | 4 of 4 | `route_completion_fraction` × 4 | Recalculated |
| Mean vehicles at goal | 25% | 0% | 87.5% | Mean of `route_completion_fraction` | Recalculated |
| Mean team reward | −7.365 | −7.890 | 13.284 | Mean of `team_reward_total` | Recalculated |
| Outcomes | 2 other | 2 other | 1 success, 1 timeout | `outcome` | Recalculated |
| Collisions | 0 | 0 | 0 | `collision` | Recalculated |

Slide 11 rounds the rewards to two decimal places. It also says that one outcome changes
the success rate by 50 percentage points: with two episodes, each episode is 50% of the
result. **These numbers do not support a statistical test or an algorithm ranking.**

### Team successes in each type of episode

| Type | Result | Source | Status |
|---|---:|---|---|
| Training | 0 of 30 | `training_metrics.csv`: 13 VDN, 9 QMIX and 8 MAPPO rows | Recalculated |
| Validation | 0 of 12 | `validation_metrics.csv`: 4 rows per algorithm | Recalculated |
| Town03 evaluation | 1 of 6 | `town03_evaluation.csv`: 2 rows per algorithm | Recalculated |
| Town04 and Town05 | Not run | No stored evaluation | Checked |

Three training rows, two for VDN and one for QMIX, are marked
`incomplete_budget_end`. Training includes exploration, so do not compare its success
rate directly with the evaluation success rate.

### Number of teammates used

| Algorithm | Logged decisions | 0 | 1 | 2 | Share with 0 / 1 / 2 | Status |
|---|---:|---:|---:|---:|---|---|
| VDN | 720 | 580 | 140 | 0 | 80.6% / 19.4% / 0% | Recalculated |
| QMIX | 484 | 484 | 0 | 0 | 100% / 0% / 0% | Recalculated |
| MAPPO | 1,800 | 1,448 | 352 | 0 | 80.4% / 19.6% / 0% | Recalculated |
| **Total** | **3,004** | **2,512** | **492** | **0** | | Recalculated |

Source: `group_size_0`, `group_size_1` and `group_size_2` in each
`town03_evaluation.csv`. The totals also match `results_summary.json`. One vehicle
making one decision counts as one logged decision. **These counts may include vehicles
that had already finished**, as explained in
`results/carla_marl/m224b/MILESTONE_2_24B_STATUS.md`.

| Claim on slide 12 | Source | Status |
|---|---|---|
| M2.24 used only `nearest_k` | `config.json` in each run | Checked |
| The trainer did not apply the clustered starts named in its config | `MILESTONE_2_24B_STATUS.md`. The committed trainer at `5bc4b4e` also has no `spawn_mode` setting, but it is not the exact M2.24 file. | Reported, supported by a code check |
| This is a plausible cause of small groups, but is not proven | `MILESTONE_2_24B_STATUS.md` | Reported |
| The M2.23 check used two teammates in 46 of 1,200 logged decisions (3.8%) with each method | `selected_count` in the two `_steps.csv` files in `results/milestone9/m223_tm_town03_v2/episodes/` | Recalculated |
| M2.23 used clustered starts, the test driver, scenario seed 9325, `nearest_k` and `random_k` | That run's `metadata/config.json` and episode files | Checked |
| Stop if groups of two almost never occur in the pilot | `FRIEND_EXECUTION_GUIDE.md`, step 4 | Checked |

The M2.23 count also includes vehicles that had already finished. **Do not compare it
with M2.24 as a performance result.** It only shows that groups of two can occur.

## 4. Audit and offline tests (slide 9)

| Claim | Source | Status |
|---|---|---|
| 21 issues: 6 critical, 9 major and 6 minor | `REPOSITORY_AUDIT.md`, section 4 | Recalculated |
| 20 issues addressed (all except D9) | `IMPLEMENTATION_CHANGELOG.md`, section 2, and the code listed below | Recalculated and checked |
| 19 of these are covered by offline tests, and D17 is not | `IMPLEMENTATION_CHANGELOG.md`, section 2 | Recalculated |
| Before the upgrade (`efec6a0`): **429 passed**, 1 failed, 22 skipped, 3 errors | `python -m pytest tests -q --continue-on-collection-errors` | Rerun |
| After the upgrade (`5ad7e86`): **632 passed**, 1 failed, 22 skipped, 2 errors | Same command | Rerun |
| After the upgrade, the failure and both errors are in out-of-scope modules that need PyYAML, and all three were also present before | Output of both test runs | Rerun |
| Guide's offline command after the upgrade: 627 passed, 1 deselected (not shown on the slide) | `FRIEND_EXECUTION_GUIDE.md`, step 2 | Rerun |
| D9 is not used in the main study | `scripts/milestone9/protocol.py` rejects the heuristic controller in frozen study runs | Checked |

**Test computer:** Windows, Python 3.13.5, PyTorch 2.15.0 on the CPU, without CARLA or
a GPU. The tests were **not** run on Python 3.12, which the experiments need.

### Evidence for each issue

"Fixed" means that the change was found in the code and the changelog lists a test for
it. It does not mean that the change has run in live CARLA. Most test files are in
`tests/` and start with `test_`.

| ID | Severity | Status | Main code | Main test files |
|---|---|---|---|---|
| D1 | Minor | Fixed | `marl/mappo.py` | `marl_episode_boundaries` |
| D2 | Major | Fixed | `marl/mappo.py`, `scripts/train_carla_marl.py` | `marl_episode_boundaries`, `carla_marl_training_run` |
| D3 | Critical | Fixed | `grouping/learned_sel.py` | `selection_validity` |
| D4 | Critical | Fixed | `scripts/milestone9/train_learned_selector.py` | `study_tools`, `paired_runner_recovery` |
| D5 | Major | Fixed | `scripts/milestone9/project_readiness.py` | `study_tools` |
| D6 | Critical | Fixed | `envs/carla_env.py`, `marl/carla_adapter.py` | `carla_episode_contract`, `carla_marl_training_run` |
| D7 | Major | Fixed | `envs/carla_env.py` | `carla_episode_contract` |
| D8 | Minor | Fixed | `scripts/milestone9/config.py` | `study_pipeline` |
| **D9** | Major | **Left unchanged for a team decision** | `controllers/observation_heuristic.py` | None |
| D10 | Minor | Fixed | `marl/carla_adapter.py` | `marl_episode_boundaries` |
| D11 | Major | Fixed | `scripts/train_carla_marl.py` | `carla_marl_training_run` |
| D12 | Critical | Fixed | `scripts/train_carla_marl.py` | `carla_marl_training_run` |
| D13 | Critical | Fixed | `scripts/train_carla_marl.py`, `scripts/milestone9/protocol.py` | `study_pipeline` |
| D14 | Major | Fixed | `envs/carla_env.py`, `scripts/train_carla_marl.py` | `carla_episode_contract`, `carla_marl_training_run` |
| D15 | Minor | Fixed | `scripts/train_carla_marl.py` | `carla_marl_training_run` |
| D16 | Major | Fixed | `scripts/milestone9/run_paired.py` | `paired_runner_recovery` |
| **D17** | Minor | **Changed, but not tested (needs a GPU)** | `marl/mappo.py` | None |
| D18 | Minor | Replaced by a read-only check; the old script is unchanged | `scripts/milestone9/preflight.py` | `study_tools` |
| D19 | Major | Fixed | `scripts/milestone9/run_paired.py` | `paired_runner_recovery` |
| D20 | Critical | Fixed for new runs; older files are unchanged | `scripts/milestone9/run_paired.py`, `scripts/milestone9/validate_pair.py` | `paired_runner_recovery`, `study_pipeline` |
| D21 | Major | Fixed | `scripts/milestone9/train_learned_selector.py` | `study_tools` |

### Main improvements

| Area on slide 9 | Issues or source |
|---|---|
| Learning | D2, D6 and D10 |
| Selection | D3 and `grouping/size_matched.py` |
| Fair tests | D8, D13 and D20 |
| Reproducibility | D12; changelog, section 3; `scripts/milestone9/reproducibility.py` |

"A tested policy for each training seed" describes what the upgraded trainer will
produce. **No such policies have been trained in CARLA yet.**

## 5. System and methods (slides 2 to 8)

| Claim | Source | Status |
|---|---|---|
| Messages contain position, velocity, heading and intent. Here, intent is the vehicle's latest action; background vehicles send 0 (Keep). | `envs/v2x_channel.py`; `_last_action` and the V2X sender code in `envs/carla_env.py` | Checked |
| The car and building drawing on slide 2 | Concept only, not project data | Illustration |
| Research question, strategies and main test (matched group sizes) | `configs/m225_study_protocol.json` | Checked |
| A strategy can affect both who is chosen and how many are chosen | `REPOSITORY_AUDIT.md`, section 5 | Reported, supported by the selector code |
| The matched limit is the number the 25 m rule would choose from the same pool. It never adds a teammate. | `grouping/size_matched.py` | Checked |
| Vehicles can still follow different paths, so the analysis checks their actual group sizes | `grouping/size_matched.py`; `scripts/milestone9/analyze_grouping.py` | Checked |
| Planned sequence of experiments | Changelog, section 1; `configs/m225_study_protocol.json` | Checked |
| 4 vehicles, 20 simulator updates and 5 decisions per second, and at most 300 decisions (60 s) | `envs/carla_env.py` | Checked |
| CARLA 0.9.16; 50 m V2X range; no loss or delay | `configs/smoke_grouping_town03.json`; `configs/m225_study_protocol.json` | Checked |
| Only the selected teammates enter the observation | `selection.selected_records()` is passed to `build_observation` in `envs/carla_env.py` | Checked |
| The Traffic Manager carries out the policies' high-level actions | `_apply_action` in `envs/carla_env.py` | Checked |
| Observation: 8 + 6 + 36 + 6 = 56 values | `envs/obs_builder.py` | Recalculated |
| Central state: 4 × 56 = 224 values | `marl/carla_adapter.py` | Recalculated |
| Six actions; only lane changes can be blocked by the environment | `make_action_mask` in `envs/obs_builder.py` | Checked |
| Learners may only choose Keep for finished vehicles | `pack` in `marl/carla_adapter.py` | Checked |
| Reward encourages progress and reaching the goal. It penalises collisions, short time to collision, harsh motion and idling (except at red lights). | `envs/reward.py`; `envs/reward_integration.py`; `envs/carla_env.py` | Checked |
| Reasons an episode can end | `envs/termination.py` | Checked |
| How VDN, QMIX and MAPPO work; shared networks with a vehicle ID and no memory | `marl/vdn.py`, `marl/qmix.py`, `marl/mappo.py`, `marl/networks.py` | Checked |
| VDN, QMIX and MAPPO papers | Full references in `docs/sota_B.md`, items 7 to 9 | Reported |
| Learned selection: linear, with 7 features relative to the vehicle | `FEATURE_NAMES` in `grouping/learned_sel.py` | Recalculated |
| Fixed-radius and random selection rules | `grouping/radius.py`; `grouping/random_sel.py` | Checked |
| The example scene and choices on slide 8 | Concept only; the learned and random choices are examples | Illustration |
| Policies use `nearest_k`, which may favour fixed radius | `configs/m225_study_protocol.json`; `REPOSITORY_AUDIT.md`, section 5 | Config checked; possible bias reported |
| The learned selector has not been trained in CARLA | Changelog, section 9; no trained selector is stored | Reported, supported by a file check |

## 6. Protocol and planned work (slides 10 and 14)

| Claim | Source | Status |
|---|---|---|
| Seeds for M2.24b | `configs/m224b_main_*.json`; the same seeds are used for all three algorithms | Checked |
| Seeds for M2.26 to M2.28 | `configs/m225_study_protocol.json` | Checked |
| Seed lists on slide 10 do not overlap. The draft study reuses the M2.24b policies trained with seeds 2311 and 2321, as planned. | Compared all the lists | Recalculated |
| The protocol is a draft and passes its own check | `status` in the protocol; `python -m scripts.milestone9.protocol check --protocol configs/m225_study_protocol.json` | Rerun |
| All pilot and main training configs pass a dry run | `--dry-run` for all 6 `configs/m224b_*.json` files | Rerun |
| The freeze needs a named approver | `scripts/milestone9/protocol.py` | Checked |
| Normal study runs and trained policies are blocked in Town04 and Town05 before the freeze | `scripts/milestone9/protocol.py`; `scripts/train_carla_marl.py` | Checked |
| No training, tuning or trained-policy evaluation was found in Town04 or Town05. The team must confirm this. | `REPOSITORY_AUDIT.md`, section 5. All stored paired runs use the test driver. | Reported, supported by a file check |
| Strategies share the policy, starting scenario, V2X seed and candidate rules, and their order changes | `scripts/milestone9/study.py`, `config.py` and `run_paired.py`; `configs/m225_study_protocol.json` | Checked |
| Exploratory with 2 training seeds. A confirmatory result needs at least 5 per algorithm and 20 scenarios per town. | `analysis` in the protocol; `scripts/milestone9/analyze_grouping.py` | Checked |
| CARLA is not fully deterministic | `REPOSITORY_AUDIT.md`, section 5 | Reported |
| Pilots: 3 runs × 6,000 decisions | `configs/m224b_pilot_*.json` | Checked |
| Main runs: 3 algorithms × 3 seeds = 9 policies, with 20,000 decisions each | `configs/m224b_main_*.json` | Recalculated |
| M2.26: 6 policies × (5 × 4 × 4 training + 6 × 4 validation) = **624 episodes** | `configs/m225_study_protocol.json`; `train_learned_selector.py` | Recalculated |
| M2.27: 10 scenarios × 6 policies × 3 strategies × 2 size conditions = **360 episodes** | `configs/m225_study_protocol.json` | Recalculated |
| M2.28: 2 towns × 20 scenarios × 6 policies × 3 strategies × 2 size conditions = **1,440 episodes** | `configs/m225_study_protocol.json` | Recalculated |
| Milestone order and current status | Changelog, section 10; `MILESTONE_2_24B_STATUS.md` | Reported, supported by the stored results |

In the M2.26 calculation, the 6 validation sets are the 5 trained versions plus 1
untrained reference. The planned amounts are draft values and do not include retries.

## 7. What has been validated (slide 13)

Except for D17, every component passed its offline tests in the rerun described in
section 4. No upgraded code has run in live CARLA (changelog, introduction and
section 7).

| Component | Offline tests (`tests/test_*.py`) | Live CARLA evidence |
|---|---|---|
| Environment and cleanup | `carla_episode_contract`, `carla_isolation_cleanup`, `traffic_manager_ownership` | **Earlier version (M2.23):** `live_carla_isolation_verified` is true for both episodes in `m223_tm_town03_v2`, `m223_tm_town04_v1` and `m223_tm_town05_v1`. It is false in the earlier `m223_tm_town03_v1` attempt, whose files are still stored. |
| V2X range, loss and delay | `v2x_channel`, `v2x_env_integration` | **Earlier version (M7):** see the table below. |
| VDN, QMIX and MAPPO training | `vdn`, `qmix_correctness`, `mappo`, `marl_episode_boundaries`, `carla_marl_training_run` | **Earlier version (M2.24):** `carla_reproduced` is true in all three `provenance.json` files. |
| Frozen policies and matched sizes | `selection_validity`, `study_pipeline` | Not run |
| Learned selector training | `learned_selector_training`, `study_tools` | Not run |
| Route check between pairs (D20) | `paired_runner_recovery`, `study_pipeline` | Not run |
| Statistical analysis | `analyze_grouping` (data with known answers) | No study data yet |
| Loading MAPPO on a GPU (D17) | Not tested | Not run |

### M7 V2X check

Source: `results/milestone7/*.json`. This live check was run in Town03 with clustered
starts. Each setting had 30 decisions and 360 messages sent between the four vehicles.
The counts come from each file's `totals` and `summary` (**Checked**). Project documents
describe these as live CARLA runs (**Reported**). These counts are not shown on the
slides.

| Setting | Delivered | Out of range | Lost | Message age (decisions) |
|---|---:|---:|---:|---:|
| 30 m range | 152 | 208 | 0 | 0 |
| 50 m range (baseline) | 280 | 80 | 0 | 0 |
| 100 m range | 360 | 0 | 0 | 0 |
| 50 m, 10% loss | 251 | 80 | 29 | 0 |
| 50 m, 30% loss | 198 | 80 | 82 | 0 |
| 50 m, 1-decision delay | 274 | 80 | 0 | 1 |
| 50 m, 2-decision delay | 268 | 80 | 0 | 2 |

With a delay, the missing messages (6 and 12) had not arrived when the run ended. The
50 m baseline gave the same counts with `nearest_k` and `random_k`. These runs show that
the settings affected message delivery. They **do not** measure driving performance.

### Other unresolved issues on slide 13

| Claim | Source | Status |
|---|---|---|
| D9 needs a team decision | Changelog, section 2; `REPOSITORY_AUDIT.md`, section 7 | Checked |
| The exact M2.24 trainer, environment and checkpoints are not in Git | Section 1, finding 3; `.gitignore` excludes `*.pt` | Recalculated and checked |
| All 10 saved episodes checked had empty routes | Section 1, finding 4 | Recalculated |
| Perfect V2X and few training seeds | `configs/m225_study_protocol.json` | Checked |
| Groups of two may be too rare | Section 3 | Recalculated |

## 8. Conclusion (slide 15)

| Claim | Source |
|---|---|
| A connected process has been built and tested offline | Changelog, sections 1 and 3; section 4 above |
| M2.24 cannot rank the algorithms or compare selection methods | Section 3 above |
| The controlled comparison is an expected contribution, **not a result** | Research question and main test in `configs/m225_study_protocol.json` |
| A negative result would apply only to this small linear selector | Changelog, section 8 |
| M2.24b is next, starting with offline and live checks | Changelog, section 10; `FRIEND_EXECUTION_GUIDE.md`, steps 2 to 4 |

## 9. Results not used as evidence

| Item | Reason |
|---|---|
| Results from simulators other than CARLA | Outside the scope of this study. They do not support any CARLA claim. |
| M8 and M8A smoke tests | Technical checks with a heuristic driver and at most 30 decisions per run. They are too short to show driving performance. |
| Performance in the Town04 and Town05 technical checks | These checks used the test driver. Their outcomes are not reported or used for decisions, to protect the held-out towns. |
| Undo-one-fix check (22 of 22 caught) | **Reported** in the changelog, but its script is not in the repository, so we could not rerun it. |
| Simulation of the statistical rules (300 simulated studies per setting) | **Reported** in the changelog as a one-time check. Its script is not in the repository, so we could not rerun it. |
| Significance tests or confidence intervals for M2.24 | Not calculated. Two episodes per algorithm are too few. |

## 10. How these checks were done

- **Tests:** both full test suites and the guide's offline tests ran in temporary
  copies of the repository. The dry runs and the protocol check did too.
- **M2.24 integrity:** this read-only check ran in the project folder.
- **Numbers:** a temporary script compared the main numbers on slides 9 to 12 and 14,
  including both charts, with the source files above. All of its checks passed. Other
  claims were checked separately, as shown by their status.
- **CARLA:** it was not started, and no training or new experiment was run.
- **Project files:** the only additions are the three files in `presentation/`. No
  existing project file was changed.
