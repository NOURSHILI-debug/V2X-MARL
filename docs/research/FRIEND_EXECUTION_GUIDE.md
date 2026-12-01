# Windows execution guide: M2.24b to M2.30

This guide is for the computer that runs CARLA. Follow the steps **in order**.
Every Python command here is checked by `tests/test_execution_guide.py`: the
script must exist and accept the options shown.

Three rules protect the study:

1. **Do not look at Town04 or Town05 before step 9.** The scripts block normal
   study runs there until the protocol is frozen. Do not work around the block.
2. **Do not change or pull code from the start of step 5 to the end of step 9.**
   The policies must be trained and tested with the same code. A code change can
   stop resumes, the freeze and the remaining runs.
3. **Never delete or rename a results folder to get past an error.** To continue
   interrupted work, use the resume commands.

## Overview

| Step | Milestone | CARLA? | Work with the draft settings |
|---|---|---|---|
| 1-2 | Setup and offline checks | No | A few minutes |
| 3 | Live checks | **Yes** | Contract checks and one pair (2 episodes) |
| 4 | M2.24b pilot | **Yes** | 3 runs x 6,000 decisions |
| 5 | M2.24b main runs | **Yes, long** | 9 policies x 20,000 decisions, plus validation and evaluation |
| 6 | M2.25 freeze | No | Team review |
| 7 | M2.26 selectors | **Yes, long** | 624 episodes |
| 8 | M2.27 comparison in Town03 | **Yes** | 360 episodes |
| 9 | M2.28 Town04 and Town05 | **Yes, long** | 1,440 episodes |
| 10 | M2.29 statistics | No | Minutes |
| 11 | M2.30 final package | No | Minutes |

Episode counts do not include retries. One decision is 0.2 s of simulated time,
and an episode lasts at most 60 simulated seconds. Real time depends on your
computer, so **measure it in step 4** and multiply before you approve the budgets.
Step 5 alone is 180,000 training decisions, or 10 hours of *simulated* time.

## 1. Open the project

Open PowerShell. Run this block **in every new PowerShell window**:

```powershell
Set-Location "C:\Users\souro\Desktop\V2X-MARL"
$py = "C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe"
& $py --version
```

It must print Python 3.12. The guide always uses `$py`, so activating the
environment is optional. To activate it in this window only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
& "C:\Users\souro\venvs\v2x-carla312\Scripts\Activate.ps1"
```

**Before getting the new code, copy `results\carla_marl\m224` to another drive.**
Its checkpoints (`*.pt`) are not stored in Git, so your copy may be the only one.
Then update the project. If Git reports local changes, stop and ask before
discarding anything:

```powershell
git status
git pull
```

## 2. Offline checks (no CARLA)

Check Python, the packages, disk space and the M2.24 results. This changes nothing:

```powershell
& $py -m scripts.milestone9.preflight
```

Continue only if it says `"ready": true`. Then run the tests that do not need
CARLA. `test_contract.py` is left out because it would wait for a server:

```powershell
& $py -m pytest tests -q --ignore=tests/test_contract.py --ignore=tests/test_highway_adapter.py --ignore=tests/test_highway_scenarios.py --deselect tests/test_qmix.py::test_highway_environment_interaction
```

Everything must pass. Then check the configurations without starting CARLA:

```powershell
& $py -m scripts.train_carla_marl --config configs/m224b_pilot_vdn.json --dry-run
& $py -m scripts.train_carla_marl --config configs/m224b_pilot_qmix.json --dry-run
& $py -m scripts.train_carla_marl --config configs/m224b_pilot_mappo.json --dry-run
& $py -m scripts.milestone9.run_paired --config-json configs/smoke_grouping_town03.json --dry-run-config
& $py -m scripts.milestone9.protocol check --protocol configs/m225_study_protocol.json
```

## 3. Start CARLA and run the live checks

Start the simulator and wait until the map is visible:

```powershell
Start-Process "C:\Users\souro\Downloads\CARLA_Latest\CarlaUE4.exe"
```

Check the connection. `TcpTestSucceeded` must be `True`:

```powershell
Test-NetConnection localhost -Port 2000
```

Now check the versions and simulator state. This only reads information:

```powershell
& $py -m scripts.milestone9.preflight --carla
```

Continue only if it says `"ready": true`. Both CARLA versions must be 0.9.16.
**Do not use `scripts/smoke_connect.py`:** it overwrites a saved manifest and
uses the shared Traffic Manager port.

Keep the same CARLA start options for the whole study, and **close every other
program connected to CARLA**. The scripts need sole use of Traffic Manager port
18000 and stop if another program is connected.

Run the live contract checks, then one matched pair with the fixed-radius and
random baselines. This pair uses the simple test driver, not a trained policy:

```powershell
& $py -m pytest tests/test_contract.py -k carla -v
& $py -m scripts.milestone9.run_paired --config-json configs/smoke_grouping_town03.json --pilot --scenario-seed 9401 --experiment-id smoke_grouping_v1 --results-root results/smoke
```

The core `[carla]` tests must pass, not be skipped. Tests marked
`set CONTRACT_STRICT=1` are skipped normally. For the pair, check that:

- it prints `"pairs_valid_for_analysis": 1` and `"pairs_failed_to_run": 0`;
- `results\smoke\smoke_grouping_v1\episodes` has two `_steps.csv` files;
- whenever `decision_active` is `True`, `selected_group_size` equals `size_cap`
  and is never larger than `candidate_pool_size`.

**This is the first live run of the upgraded code.** If anything fails, stop and
send the message, the episode JSON files and
`results\smoke\smoke_grouping_v1\summaries`. To try again, use a new
`--experiment-id` such as `smoke_grouping_v2`.

## 4. M2.24b pilot (Town03)

The pilots check learning and measure speed. Their results are not final.
`Measure-Command` prints the total time after each run:

```powershell
Measure-Command { & $py -m scripts.train_carla_marl --config configs/m224b_pilot_vdn.json | Out-Host }
Measure-Command { & $py -m scripts.train_carla_marl --config configs/m224b_pilot_qmix.json | Out-Host }
Measure-Command { & $py -m scripts.train_carla_marl --config configs/m224b_pilot_mappo.json | Out-Host }
```

A good run ends with `"carla_reproduced": true`. Compare the three pilots (no CARLA):

```powershell
& $py -m scripts.carla_marl_results --experiments results/carla_marl/m224b/pilot/vdn_seed2301_20261130_v1 results/carla_marl/m224b/pilot/qmix_seed2301_20261130_v1 results/carla_marl/m224b/pilot/mappo_seed2301_20261130_v1 --output-dir results/carla_marl/m224b/pilot/comparison_v1
```

Together, check the failed episodes, pool and group sizes, learning curves and
time per run. **If groups of two almost never occur in Town03, stop:** the study
could not compare selection strategies well. If you change a budget or setting,
change it in **all three** `configs/m224b_main_*.json` files **before** step 5,
then commit.

## 5. M2.24b main runs (Town03, long)

Each command trains three independent policies, saves checkpoints during
training, picks one checkpoint for each training seed using validation only, and
evaluates all three in Town03. It never opens Town04 or Town05.

```powershell
& $py -m scripts.train_carla_marl --config configs/m224b_main_vdn.json
& $py -m scripts.train_carla_marl --config configs/m224b_main_qmix.json
& $py -m scripts.train_carla_marl --config configs/m224b_main_mappo.json
```

**If a run stops**, restart CARLA and repeat its command with `--resume`:

```powershell
& $py -m scripts.train_carla_marl --config configs/m224b_main_vdn.json --resume
```

Finished training seeds are kept, and the interrupted seed starts again. Its
partial checkpoints and a copy of the progress files move to `interrupted\`.
Resume also repeats validation or evaluation episodes that **could not run**, but
never an episode because of its result. It refuses to continue if the code or
configuration changed.

The command uses the CPU by default, which leaves the GPU to CARLA and suits
these small networks. `--device cuda` is available but was not tested on a GPU.
If you use it, use it for every run.

Compare the finished runs (no CARLA), then back up `results\carla_marl\m224b`:

```powershell
& $py -m scripts.carla_marl_results --experiments results/carla_marl/m224b/main/vdn_v1 results/carla_marl/m224b/main/qmix_v1 results/carla_marl/m224b/main/mappo_v1 --output-dir results/carla_marl/m224b/main/comparison_v1
```

## 6. M2.25: review and freeze (no CARLA)

Review `configs/m225_study_protocol.json` **as a team**, using only Town03
results. Decide in particular:

- **Primary metric.** The draft uses `team_success`. If success is almost always
  0% or 100% in Town03, it cannot separate the strategies. Choose another metric
  now, never after seeing Town04 or Town05.
- **Training seeds.** The draft uses 2 per algorithm. That meets the minimum for
  a first comparison, but its result **can only be exploratory**. A confirmatory
  result needs at least 5 seeds per algorithm. To use more, add them to all three
  `configs/m224b_main_*.json` files **before** step 5. If step 5 is already done,
  create new main configs with new `output_dir` and `experiment_id` values.
- **Budgets.** Multiply the episode counts above by your measured time per episode.
- **Town04 and Town05.** Confirm that nobody used them to train or tune anything.

Check the final protocol. If you edited the protocol or a training config, commit
those files first. The freeze refuses uncommitted code or training configs:

```powershell
& $py -m scripts.milestone9.protocol check --protocol configs/m225_study_protocol.json
git status
```

Freeze it. Replace the name with the person who approved it. **The frozen file
cannot be overwritten:**

```powershell
& $py -m scripts.milestone9.protocol freeze --protocol configs/m225_study_protocol.json --policy-runs results/carla_marl/m224b/main/vdn_v1 results/carla_marl/m224b/main/qmix_v1 results/carla_marl/m224b/main/mappo_v1 --approved-by "APPROVER NAME" --output results/grouping/frozen_protocol.json
& $py -m scripts.milestone9.protocol verify --frozen results/grouping/frozen_protocol.json
```

Back up `frozen_protocol.json` with the checkpoints. Keep the code unchanged until
the end of step 9.

## 7. M2.26: train the learned selectors (Town03, long)

Create one training run for each frozen policy (no CARLA). The script fills in
every seed and hash:

```powershell
& $py -m scripts.milestone9.study selectors --frozen results/grouping/frozen_protocol.json --output-dir results/grouping/m226
```

Check one run without starting CARLA:

```powershell
& $py -m scripts.milestone9.train_learned_selector --config-json results/grouping/m226/mappo_s2311/selector_training.json --environment-json results/grouping/m226/mappo_s2311/selector_environment.json --dry-run
```

With CARLA running, train every selector. **If it stops, restart CARLA and run
the same command again:** finished selectors are skipped, and the current one
continues from its last finished generation.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\results\grouping\m226\run_all.ps1
```

To train just one selector, use this command. Use the same command to resume it:

```powershell
& $py -m scripts.milestone9.train_learned_selector --config-json results/grouping/m226/mappo_s2311/selector_training.json --environment-json results/grouping/m226/mappo_s2311/selector_environment.json --execute --resume
```

Then look at `beats_untrained_reference` in each `provenance.json`. `false` means
training did not help on validation. **Keep that selector and report it.**
Training again until it looks better would bias the study.

## 8. M2.27: compare the strategies in Town03

Every block runs `learned_k`, `fixed_radius_k` and `random_k` with the **same**
frozen policy and starting scenario. Each comparison is made twice: with natural
group sizes and with **matched** sizes. Matching never adds a teammate.

```powershell
& $py -m scripts.milestone9.study evaluation --frozen results/grouping/frozen_protocol.json --selectors-dir results/grouping/m226 --stage development --output-dir results/grouping/m227_configs --results-root results/grouping/m227
powershell -NoProfile -ExecutionPolicy Bypass -File .\results\grouping\m227_configs\run_all.ps1
```

If it stops, restart CARLA and run the **second** command again. Finished pairs
are kept. A pair that **could not run** gets up to three attempts in total, and
failed attempts are saved in `interrupted\`. A pair that ran but is invalid is
never repeated: the analysis excludes and lists it.

To run or resume one experiment:

```powershell
& $py -m scripts.milestone9.run_paired --config-json results/grouping/m227_configs/m227_mappo_s2311_T03_matched.json --experiment-id m227_mappo_s2311_T03_matched --results-root results/grouping/m227 --run-all --resume
```

Use these results to find technical problems only. The protocol is frozen, so do
not tune anything.

## 9. M2.28: Town04 and Town05 (long)

```powershell
& $py -m scripts.milestone9.study evaluation --frozen results/grouping/frozen_protocol.json --selectors-dir results/grouping/m226 --stage heldout --output-dir results/grouping/m228_configs --results-root results/grouping/m228
powershell -NoProfile -ExecutionPolicy Bypass -File .\results\grouping\m228_configs\run_all.ps1
```

It resumes in the same way as step 8. Let **every** run finish before you look at
the outcomes. The analysis gives no answer while planned runs are missing.

## 10. M2.29: statistics and figures (no CARLA)

```powershell
& $py -m scripts.milestone9.analyze_grouping --frozen results/grouping/frozen_protocol.json --results-roots results/grouping/m227 results/grouping/m228 --output-dir results/grouping/m229_v1
```

Start with `results\grouping\m229_v1\report.md`. Its result is one of these:

| Result | Meaning |
|---|---|
| `not_answerable` | Runs are missing, no valid matched results exist, or equal group sizes were not shown. |
| `exploratory_only` | Too few training seeds or scenarios. Report the direction, **never** significance. |
| `supported` | `learned_k` beat **both** baselines at equal group size, with enough evidence. |
| `not_separable_from_group_size` | `learned_k` won only without size control, so group size may explain it. |
| `not_supported` | No improvement over both baselines was shown. This does **not** prove there is no effect. |

With the draft's 2 training seeds, the result cannot be `supported`. **Never use
a p-value on its own.** In simulations with no real average effect, p < 0.05 alone
occurred in up to 37% of comparisons, because it ignores differences between
trained policies. The report also requires an interval that covers them.

The same folder has the figures and these tables: `episodes.csv`,
`paired_effects.csv`, `strategy_summary.csv`, `group_size_distribution.csv`,
`size_conditioned.csv` and `excluded_blocks.csv`.

## 11. M2.30: final report and package (no CARLA)

Check that M2.24 is unchanged, then hash all the final results:

```powershell
& $py -m scripts.milestone9.reproducibility check-m224
& $py -m scripts.milestone9.reproducibility manifest --frozen results/grouping/frozen_protocol.json --folders results/grouping results/carla_marl/m224b --output results/m230_manifest_v1.json
```

Write the final report from `report.md`. Include excluded blocks, any
`Deviation` line, selectors that did not beat their untrained reference, and the
limitations in [REPOSITORY_AUDIT.md](REPOSITORY_AUDIT.md). Share the manifest,
the results **and the `.pt` checkpoints**, because Git does not contain them.

## Where things are stored

| Content | Location |
|---|---|
| M2.24 (historical: **never change**) | `results\carla_marl\m224\` |
| Live smoke checks | `results\smoke\` |
| M2.24b pilots and main runs | `results\carla_marl\m224b\pilot\`, `...\main\` |
| A training seed's selected policy | `...\main\<algorithm>_v1\selected_<algorithm>_seed<seed>.pt` |
| Training and evaluation tables | `training_metrics.csv`, `validation_metrics.csv`, `town03_evaluation.csv` |
| Full training record and resume state | `provenance.json`, `run_state.json` |
| Frozen protocol | `results\grouping\frozen_protocol.json` |
| Learned selectors | `results\grouping\m226\<policy>\learned_selector.npz` |
| M2.27 and M2.28 results | `results\grouping\m227\`, `results\grouping\m228\` |
| Every decision (pool, group size, teammates) | `<experiment>\episodes\*_steps.csv` |
| Analysis and final manifest | `results\grouping\m229_v1\`, `results\m230_manifest_v1.json` |

## Troubleshooting

| Problem | What to do |
|---|---|
| Preflight: `no answer from localhost:2000` | Start CARLA and wait for the map. If it still fails, close CARLA in Task Manager and start it again. |
| Preflight: versions differ | Use the CARLA 0.9.16 server and the 0.9.16 Python package from `v2x-carla312`. |
| Preflight: `synchronous mode` was left on | Restart CARLA. |
| `TM port 18000 is already occupied` | Another experiment is running, or one did not close properly. Close it. If it remains, restart CARLA and open a new PowerShell window. Do not change the port. |
| `CARLA RPC is shared with unrelated clients` | Close every other script, notebook or viewer connected to CARLA. |
| `refusing to start a new episode because owned actor cleanup...` | Vehicles from an earlier episode could not be removed safely. Restart CARLA and resume. |
| CARLA freezes, crashes or runs out of GPU memory | Close other GPU programs, restart CARLA and resume. Only before step 4, you may also start it with CARLA's `-quality-level=Low` option; then use it for every run. |
| Python runs out of memory | Close other programs and resume. Do not change `replay_capacity` in the middle of the study. |
| `... pairs in a row failed to run` or `... CARLA may have stopped` | Restart CARLA and use the resume command for that step. |
| `output_dir must not already exist` | Add `--resume` to continue that run. For a separate run, create a new config with a new `output_dir` and `experiment_id`. |
| `Experiment directory already exists` | To continue a full paired experiment, use `--run-all --resume`. For a new pilot, use a new `--experiment-id`. |
| `refusing to overwrite ...; choose a new output directory` | If the configs already exist, run their `run_all.ps1`. For a new analysis, choose a new name such as `m229_v2`. |
| `cannot resume: code changed` | Return to the Git revision in that run's `provenance.json`. |
| `was trained with different environment or learning code` | Return to the Git revision in that run's `provenance.json`, then freeze. If the new code is needed, train the policies again with new output folders. |
| `code changed since the freeze` | Return to the Git revision shown in the message. If the change is needed, tell the team: it needs a new, documented protocol. |
| `... is a held-out town` | This is the protection working. Follow steps 6 to 9. |
| `Policy checkpoint not found` or a SHA-256 mismatch | Restore the original file from your backup. Never edit a saved hash. |
| `No module named ...` | Check that `$py` is the `v2x-carla312` Python, and that PowerShell is in the project folder. |
| PowerShell blocks a script | Use the full `powershell -NoProfile -ExecutionPolicy Bypass -File ...` command shown above. |

If it still does not work, send the full command, the complete error message, the
output of `git rev-parse HEAD`, and the run's `provenance.json` or `summaries` folder.
