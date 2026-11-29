# Milestone 2.15: offline episodic selector training harness

## Implementation

Added `scripts/milestone9/train_learned_selector.py`, a CARLA-free evolution
strategy (ES) core plus an opt-in adapter to the existing M9 `run_episode`
runner. ES perturbs and updates the existing seven `LearnedSelector` weights;
the existing feature transform, score ordering/ties, fixed `k=2`, and padding
remain intact. Bias remains zero because adding a common score offset cannot
change the ranking.

Each vector is evaluated on every configured training seed and repeat. Fitness
is the mean of complete episode `team_reward_total` values. The optimizer uses
rank-weighted population updates, and does not create candidate-level labels.
Each attempt records vector/weights, optimizer step, split, scenario seed,
repeat, retry, status, completeness, return, and fixed `k`. Retries are bounded;
the final retry outcome represents that requested episode for aggregation, while
all attempts remain in the trace. Summaries report mean, sample standard
deviation, valid count, attempt/requested counts, and exhausted exclusions.

Only training returns update ES. After optimization, validation returns select
the highest-mean eligible saved generation center using the fixed rule
`highest_mean_complete_episode_team_reward_total_among_generation_centers`.
Evaluation seeds are not passed to the training evaluator and are recorded as
reserved unused. Provenance includes the M9 environment config, partitions,
optimizer settings, all generation vectors/statistics, validation candidates,
checkpoint SHA-256, and `evaluation_data_used: false`. Resume state binds the
configuration/environment digest and has its own integrity hash. Existing
checkpoint/provenance outputs are never overwritten.

`make_m9_episode_evaluator()` uses the unchanged reward and episode lifecycle,
constructing an in-memory scorer per requested vector. Creating the adapter is
inert; only calling `train(config, evaluator)` executes episodes. The module CLI
requires `--dry-run` and never calls an evaluator.

## Protocol configuration and dry run

The checked-in starter configuration is
`configs/milestone9_selector_training.json`:

- training seeds: 107, 117
- validation seeds: 57, 67
- held-out evaluation seeds: 7, 17, 27, 37, 47
- repeats: 2; generations: 5; population: 4; `k=2`
- retry limit: 1; minimum valid episode fraction: 0.75
- optimizer seed: 21415

The nominal budget is 80 training episodes (20 vectors × 4 runs) plus 24
validation episodes (6 saved centers × 4 runs), before retries. The dry-run
validation command passed:

```powershell
python -m scripts.milestone9.train_learned_selector --config-json configs/milestone9_selector_training.json --dry-run
```

## Verification and limits

- Focused CARLA-free tests: **56 passed** across the training harness, selector,
  selection pipeline, and M9 config.
- `py_compile` passed for the training module, runner, and new tests.
- No evaluator was called, CARLA was not launched, and no checkpoint or episode
  data was produced.
- Reusing a seed does not guarantee identical CARLA/Traffic Manager randomness.
  ES optimizes observed episode return under the configured simulator protocol;
  it does not estimate counterfactual marginal teammate utility. Repeats report
  variability but do not eliminate simulator randomness or training overfit.
- Validation uses only two seeds in the starter config and is a small initial
  checkpoint-selection set; increase it only through a predeclared protocol
  revision. Evaluation remains untouched until a frozen checkpoint is assessed.

## Future user-started CARLA training command

First start CARLA 0.9.16 manually and confirm its RPC server is ready. After
reviewing the dry-run config and accepting its seed/budget choices, the explicit
Python API invocation is:

```powershell
python -c "import json; from pathlib import Path; from scripts.milestone9.train_learned_selector import SelectorTrainingConfig, make_m9_episode_evaluator, train; cfg=SelectorTrainingConfig.from_dict(json.loads(Path('configs/milestone9_selector_training.json').read_text())); train(cfg, make_m9_episode_evaluator())"
```

That command calls the evaluator and runs CARLA training episodes; it was not
run for this milestone. It does not use evaluation seeds. After training, inspect
the episode trace and provenance, verify checkpoint/provenance hashes, and only
then prepare a separate held-out evaluation config/run. No performance claim is
made here.
