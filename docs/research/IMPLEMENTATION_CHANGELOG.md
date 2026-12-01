# Implementation changelog: integrated teammate-selection study

**Date:** 2026-12-01. **Starting revision:** `efec6a0`. Defect IDs refer to
[REPOSITORY_AUDIT.md](REPOSITORY_AUDIT.md). To run the experiments, use
[FRIEND_EXECUTION_GUIDE.md](FRIEND_EXECUTION_GUIDE.md).

> **No CARLA experiment was run for this upgrade, and it contains no new
> experimental results.** "Tested" below means automated tests with a fake
> simulator or a fake CARLA API. The live checks in section 7 are still needed.

## 1. What changed

Training, selector training and paired evaluation used to be separate. They now
form one pipeline:

```text
M2.24b train VDN/QMIX/MAPPO in Town03 -> one validated policy per training seed
M2.25  freeze policies, code, seeds and analysis rules (needs a named approver)
M2.26  train one learned selector for each frozen policy (Town03)
M2.27  learned / fixed-radius / random with the SAME policy (Town03)
M2.28  the same comparison in Town04 and Town05
       both stages use natural AND matched group sizes
M2.29  paired statistics -> a conclusion limited by the evidence
M2.30  check that M2.24 is unchanged, then hash all final results
```

**Unchanged:** the 56-value observation, 224-value central state, six actions,
reward, termination rules, k=2, 50 m communication range, 25 m selection radius,
V2X channel model, CARLA version, technologies and configured paths.

## 2. Defects fixed

| ID | Fix | Main test |
|---|---|---|
| D1 | MAPPO now uses the scaled rewards. | `test_marl_episode_boundaries` |
| D2 | A step error closes the rollout segment, so GAE cannot cross into the next episode. Learner errors now stop the run instead of being recorded as simulator failures. | `test_marl_episode_boundaries`, `test_carla_marl_training_run` |
| D3 | Learned features are in the ego frame and include distance. Old world-frame selector files are rejected. | `test_selection_validity` |
| D4 | The untrained starting weights are only a reference. They can never be selected, and all-zero selector files are refused. | `test_study_tools`, `test_paired_runner_recovery` |
| D5 | The readiness check reads each run's `provenance.json`, so GO is possible but changing a flag is not enough. | `test_study_tools` |
| D6 | On a timeout, the environment also reports the real last observation in `info`. All three learners bootstrap from it, and a missing value is an error. The returned observation is unchanged. | `test_carla_episode_contract`, `test_carla_marl_training_run` |
| D7 | `reset()` accepts selection and V2X seeds for each episode. The trainer always sets them. | `test_carla_episode_contract` |
| D8 | Strategies in the same pair share a V2X seed. | `test_study_pipeline` |
| D10 | Learners may only choose KEEP for finished agents, so these agents no longer affect value targets or the PPO policy loss. The environment's masks are unchanged. | `test_marl_episode_boundaries` |
| D11 | By default, a checkpoint must complete **every** validation episode to be selected. | `test_carla_marl_training_run` |
| D12 | Each training seed gets its own selected checkpoint and Town03 evaluation. | `test_carla_marl_training_run` |
| D13 | Training never opens Town04 or Town05. Before the freeze, the paired runner allows only single heuristic pilots there, and never a MARL policy. | `test_study_pipeline` |
| D14 | Added `route_progress` (distance) and `agent_goal_fraction`. The old column keeps its name and meaning, and figures label it correctly. | `test_carla_episode_contract`, `test_carla_marl_training_run` |
| D15 | The exclusion-limit status is no longer overwritten. | `test_carla_marl_training_run` |
| D16 | Slot identities use the ego position at decision time. | `test_paired_runner_recovery` |
| D17 | MAPPO random-generator state is moved to the CPU before loading. | **Not tested:** needs a GPU |
| D18 | Added a read-only `preflight`. `smoke_connect.py` is unchanged but is not used in the guide. | `test_study_tools` |
| D19 | Strategies cycle through every order. The order for two strategies is unchanged. | `test_paired_runner_recovery` |
| D20 | Real waypoint positions are saved. A pair is invalid if any route point is missing. | `test_paired_runner_recovery`, `test_study_pipeline` |
| D21 | Repeated simulator failures stop selector training. The unfinished generation is discarded and repeated on resume. | `test_study_tools` |

**Not changed: D9**, the left/right error in the heuristic controller. Stored
pilots used that behaviour, and frozen-study runs must use a frozen MARL policy.
The team should decide whether to fix it, but should not use this controller for
conclusions about selection.

## 3. New capabilities

- **Frozen MARL policies in paired runs** (`controllers/marl_team.py`). Each
  policy's hash is checked, its actions are deterministic, and each agent uses
  only its own observation and mask. The existing runner and configuration are used.
- **Group-size control** (`grouping/size_matched.py`). `natural` leaves every
  strategy unchanged. `matched_fixed_radius` limits each decision to the number
  the 25 m rule would select from the **same pool**. It never adds a teammate.
  Decision logs record the pool size, realized size, cap, and whether the agent
  was active or making its first decision.
- **Checkpoints during training, and resume.** Training keeps finished seeds and
  restarts an unfinished one. A crash during validation does not repeat training.
- **Paired experiments.** `--run-all --resume` keeps finished pairs. Only pairs
  that **could not run** are tried again, up to three attempts in total. Old
  attempts are kept. Two consecutive failed pairs stop an unfinished experiment.
- **Frozen protocol** (`protocol.py`, `study.py`). The freeze needs an approver,
  committed code and verified policies that were trained with the same code and
  never evaluated in the held-out towns. It generates all later runs, including
  their hashes and a PowerShell script that can be run again.
- **Statistical analysis** (`analyze_grouping.py`). Paired effects,
  group-size-conditioned and size-adjusted results, figures and a report.
- **Policies trained per selector (secondary).** The trainer also accepts
  `fixed_radius_k`, `random_k` and `learned_k` if the config sets
  `grouping_study: true`. The frozen study does not use these policies.
- **Integrity tools** (`preflight.py`, `reproducibility.py`).

## 4. How the analysis limits its conclusion

- It gives an answer only from held-out results, and only if **every** planned
  block was run. Town03 and held-out results are never combined.
- If any strategy in a block is invalid, the whole block is excluded and listed.
- The main test uses matched group sizes. Equal sizes must be **shown**: the
  interval for the size difference must be inside the tolerance.
- `supported` requires `learned_k` to beat **both** baselines. For each one, the
  interval must be above zero **and** the Holm-adjusted p-value must be below alpha.
- It also requires at least 5 training seeds **per algorithm** and 20 scenarios
  per town. The draft has 2 seeds, so its result **can only be exploratory**.

**Simulation check.** 300 simulated studies per setting (VDN, QMIX and MAPPO, 20
scenarios in each of two towns), with no average effect but real differences
between policies. This checks the interval and p-value rules only, **not** the
other requirements above, including the minimum-evidence rule:

| Data | Seeds per algorithm | Both comparisons passed | Interval contained the true value | p < 0.05 alone |
|---|---|---|---|---|
| Continuous | 2 | 1.3% | 88.0% | 37.0% |
| Continuous | 5 | 0.0% | 94.2% | 34.8% |
| Binary | 2 | 0.3% | 98.0% | 8.5% |
| Binary | 5 | 0.0% | 98.7% | 13.2% |

**A p-value alone is not enough**, because it ignores differences between trained
policies. With two seeds, the nominal 95% intervals for continuous data contained
the true value only 88% of the time. These numbers describe this simulation, not
CARLA. The simulation was a one-time check and is not part of the test suite.

## 5. Files

**No files were removed.** Nothing under `results/` or `scenario_results/` changed.

### Modified

| File | Reason |
|---|---|
| `envs/carla_env.py` | D6, D7, D14; group-size control |
| `grouping/__init__.py`, `grouping/base.py` | Group-size control |
| `grouping/learned_sel.py` | D3 |
| `marl/mappo.py` | D1, D2, D17 |
| `marl/carla_adapter.py` | D6, D10 |
| `scripts/train_carla_marl.py` | D2, D6, D7, D10-D15; checkpoints, resume and selector modes. The long run function was split into smaller, testable ones; the entry point and config format are the same. |
| `scripts/carla_marl_results.py` | D14; results for each training seed |
| `scripts/milestone9/config.py` | D8; MARL controller, size control, protocol link |
| `scripts/milestone9/logging.py` | Resume and set-aside attempts |
| `scripts/milestone9/run_paired.py` | D16, D19, D20; MARL policies, `--run-all`, resume, protocol checks, grouping summary |
| `scripts/milestone9/train_learned_selector.py` | D4, D21; `--execute`, resume, protocol checks |
| `scripts/milestone9/validate_pair.py` | D20; compares the size control |
| `scripts/milestone9/project_readiness.py` | D5 |
| `tests/test_v2x_env_integration.py` | Its existing tests now run without CARLA |

### Created

| File | Purpose |
|---|---|
| `controllers/marl_team.py` | Frozen MARL policy controller |
| `grouping/size_matched.py` | Group-size control |
| `marl/checkpoints.py` | One checkpoint loader for training and evaluation |
| `scripts/milestone9/protocol.py` | M2.25: check, freeze and verify; held-out protection |
| `scripts/milestone9/study.py` | M2.26-M2.28: generate the runs |
| `scripts/milestone9/analyze_grouping.py` | M2.29: statistics, figures and report |
| `scripts/milestone9/reproducibility.py` | M2.24 check and M2.30 manifest |
| `scripts/milestone9/preflight.py` | Read-only computer and CARLA check |
| `configs/m224b_main_{vdn,qmix,mappo}.json` | M2.24b main runs: 3 seeds x 20,000 decisions each (**proposal**) |
| `configs/m225_study_protocol.json` | **Draft** protocol for team review |
| `configs/smoke_grouping_town03.json` | Short live check with matched fixed-radius and random baselines |
| `docs/research/M224_BASELINE_SHA256.json` | Hashes of the 59 committed M2.24 files |
| `docs/research/{REPOSITORY_AUDIT,IMPLEMENTATION_CHANGELOG,FRIEND_EXECUTION_GUIDE}.md` | Audit, changelog and guide |
| `tests/test_carla_episode_contract.py` | Real environment reset and step on a fake CARLA API |
| `tests/test_selection_validity.py` | Size control and learned features |
| `tests/test_marl_episode_boundaries.py` | VDN, QMIX, MAPPO and frozen policies |
| `tests/test_carla_marl_training_run.py` | Complete training, selection, evaluation and resume |
| `tests/test_paired_runner_recovery.py` | Paired-run recovery, order and logs |
| `tests/test_study_pipeline.py` | Protocol rules, and M2.25-M2.30 from start to finish |
| `tests/test_analyze_grouping.py` | Statistics on data with known answers |
| `tests/test_study_tools.py` | Selector training, preflight, M2.24 integrity, readiness |
| `tests/test_execution_guide.py` | The guide's commands and paths |
| `tests/{carla_stub,fake_study_env,study_helpers}.py` | Shared test helpers |

### Changes that existing users will notice

- The trainer no longer evaluates Town04 or Town05, or writes
  `heldout_evaluation.csv` and `evaluation_metrics.csv`. `run_heldout_evaluation:
  true` is an error.
- The older `configs/carla_marl_*.json` have no Town03 evaluation seeds, so they
  cannot reach `carla_reproduced: true`. Use the `m224b_*` configs.
- Evaluation now covers every training seed's selected checkpoint. The single
  best checkpoint is still copied to `selected_<algorithm>.pt` for existing tools.
- Training from M2.24 is **not** comparable with new training, because the
  learning fixes change the updates. Do not combine their results.
- The paired runner's exit code is 0 only if every pair was processed. Invalid
  pairs do not fail the command; they are reported and excluded from analysis.
- A pair with incomplete routes is now invalid. Older live pairs have this
  problem (D20). Their files were not changed.

## 6. Tests executed

Run on the development computer (Windows, Python 3.13.5, PyTorch 2.15.0 on the
CPU, no CARLA, no GPU):

| Check | Result |
|---|---|
| Full suite **before** (`--continue-on-collection-errors`) | 429 passed, 1 failed, 22 skipped, 3 collection errors |
| Full suite **after** (same options) | **1 failed, 632 passed, 22 skipped, 2 errors** |
| Offline command from the guide | **627 passed, 1 deselected** |
| Undo one fix or safeguard at a time (22 cases) | **22 of 22 caught** by a test, after the unmodified copy passed |
| Dry runs: 3 pilot and 3 main training configs, smoke config, protocol draft | Passed |
| Generated scripts and guide commands | Valid PowerShell |
| Python 3.12 | All repository Python files parse with the 3.12 grammar. **They were not run on 3.12.** |
| M2.24 | All 59 files byte-identical before and after |

- **Failed:** `test_qmix.py::test_highway_environment_interaction`. The two
  remaining collection errors have the same cause: out-of-scope modules that need
  `PyYAML`, which is not installed here. All three were there before and were not
  changed.
- **Skipped (22):** 12 optional strict checks, 5 checks of an out-of-scope module
  and 5 `[carla]` contract checks.
- **Not executed:** anything that needs a real CARLA server, Traffic Manager or
  GPU, and every test on Python 3.12.

The first version of the undo-one-fix check missed D16, because its test ignored
slot order. It also counted D5 as caught for the wrong reason. The D16 test was
improved, and the check now requires the unmodified copy to pass first. It was
run before the final safeguard below, which has its own test: the freeze rejects
policies trained with different environment or learning code.

## 7. Still to validate with real CARLA

| # | Check | Guide step |
|---|---|---|
| 1 | Offline tests and preflight on Python 3.12 | 2 |
| 2 | Live `[carla]` contract checks | 3 |
| 3 | A valid live pair with **non-empty, matching routes** (D20), verified cleanup, and equal matched sizes in its decisions | 3 |
| 4 | Real timeouts include `final_observation`, and training accepts it (D6) | 4 |
| 5 | Per-episode seeds, V2X messages and resume work over long runs | 4-5 |
| 6 | Groups of two occur often enough in Town03 | 4 |
| 7 | Time per run, GPU and memory use, and simulator stability | 4 |
| 8 | Spawns, routes and stability in Town04 and Town05 under the frozen study | 9 |
| 9 | `--device cuda`, only if you plan to use it (D17) | 5 |

## 8. Known limitations

1. **Matching equalizes sizes for the same pool, not the pools themselves.** Each
   strategy then follows its own trajectory. The analysis checks realized sizes
   and gives no answer if they are not shown to be equal.
2. **The policies are trained with `nearest_k`,** which is closest to
   `fixed_radius_k` and may favour that baseline.
3. **The learned selector is a small linear model** (7 features) with a small
   search budget (5 generations of 4 candidates). A negative result would apply
   to this selector, not to learned selection in general.
4. **Two training seeds support only exploratory results.**
5. **CARLA is not fully deterministic.** Seeds match the starting scenario only.
6. Training seeds resume from the start of an interrupted seed, and selector
   training from the last finished generation.
7. VDN and QMIX use feed-forward agent networks without memory, as before.
8. The baseline V2X channel has no delay or loss. Tests cover both settings, but
   the study does not (D-022).
9. Collision severity is still not measured.
10. Git ignores `.pt` files, so the checkpoints need a separate backup.
11. Older documents were kept as history, including outdated statements. If they
    disagree, follow this changelog and the guide.

## 9. Component status

| Component | Previous state | New state | Evidence |
|---|---|---|---|
| Environment | Zero state on timeouts, continuing random stream, unclear route metric | Fixed; contracts unchanged | Fake-API tests; **live check needed** |
| V2X | Integrated, but its environment tests needed CARLA and seeds differed between arms | Tested without CARLA, including delay and loss; shared seed | Fake-API tests; **live check needed** |
| VDN | Wrong timeout target; finished agents affected learning | Fixed | Target tests; full fake run |
| QMIX | Same as VDN | Fixed; monotonic and state-dependent mixing tested | Target and mixer tests; full fake run |
| MAPPO | Same, plus episode leakage and ignored reward scale | Fixed; CUDA loading changed but not tested | GAE and loss tests; full fake run |
| Learned selector | World-frame, could be untrained, no training command | Ego-frame, always trained, linked to a frozen policy, can resume | Feature, training and pipeline tests; **not trained in CARLA** |
| Fixed-radius selector | Worked; group size not controlled | Unchanged; reference for matching | Selection and pipeline tests |
| Random selector | Choices depended on earlier training episodes | Reproducible for each episode; separate stream for each policy | Environment and pipeline tests |
| Training | Best seed only, no resume, `nearest_k` only | Checkpoint selected for every seed, resume, every selector mode | Full fake runs of all 3 algorithms; **no CARLA run** |
| Evaluation | No MARL policies, full runs, size control or held-out protection; routes not checked | All added; routes required | M2.25-M2.30 fake pipeline; **no CARLA run** |
| Statistical analysis | Missing | Paired, size-controlled, limited by the evidence | Known-answer tests and simulation; **no real data yet** |
| Documentation | Out of date, with no complete guide | Audit, changelog and guide | Guide commands checked by tests |

## 10. Milestone readiness

| Milestone | Status |
|---|---|
| **M2.24b** | **Next.** Code is ready, but **pass guide steps 2 and 3 first**. Run the pilots, review them, then start the main runs. |
| M2.25 | Tool ready. Needs M2.24b results, team decisions and a named approver. |
| M2.26-M2.28 | Code ready, but **blocked until M2.25 is frozen**. Run them in order. |
| M2.29 | Code ready. Needs all planned M2.28 runs for an answer. |
| M2.30 | Manifest tool ready. The final report needs the M2.29 results. |
