# Milestone 2.7.1: invalid paired-pilot diagnosis

## Experiment and evidence

- Experiment ID: `milestone27_repair_validation_seed7`
- Command used: `python -m scripts.milestone9.run_paired --pilot --scenario-seed 7 --episode-index 0 --experiment-id milestone27_repair_validation_seed7`
- Result: two persisted failed episode records; `pairs_valid_for_analysis: 0`.

The artifacts show live CARLA reset success for both strategies: Town03,
four controlled vehicles, cluster spawning, synchronous world settings, V2X
reset metadata, complete world/controlled-agent/background snapshots, and
`route_applied: true` for every controlled agent. Both episode cleanups
completed successfully.

## Exact rejection reason

Both episodes fail at the same first-policy-action call:

```text
TypeError: ObservationHeuristicController.act() got an unexpected keyword argument 'mask'
```

`run_episode()` called `controller.act(a_obs, mask=mask)`, but the configured
`ObservationHeuristicController` interface is
`act(obs, action_mask=None)`. This is an episode lifecycle/controller-interface
defect, not CARLA responsiveness, candidate selection, artifact persistence,
or a validator defect.

The pair validator reports exactly two issues, both infrastructure failures:

1. `execution.a.status`: `nearest_k` did not complete successfully.
2. `execution.b.status`: `random_k` did not complete successfully.

It found no configuration or initial-scenario mismatch. Required snapshots,
route application, and pair identity checks passed before the status failures
invalidated the pair.

## Episode outcomes

| Strategy | Reset | First policy decision | Step rows | Selection evidence | Cleanup |
| --- | --- | --- | ---: | --- | --- |
| `nearest_k` | Complete | Not reached | 0 | Reset-only: empty V2X inbox, `pool_size=0`, `selected_count=0`, `missing_slots=2`, null IDs/scores | Success |
| `random_k` | Complete | Not reached | 0 | Reset-only: empty V2X inbox, `pool_size=0`, `selected_count=0`, `missing_slots=2`, null IDs/scores | Success |

The empty reset candidate slots are expected because reset observations do not
advance the V2X channel. No `env.step()` executed. Therefore there is no
decision-step candidate pool, selected teammate ID, ego-exclusion result,
selected score, candidate-block observation summary, reward, termination, or
action evidence in this experiment.

## Minimal repair

`scripts/milestone9/run_paired.py` now calls:

```python
controller.act(a_obs, action_mask=mask)
```

This matches the configured controller and the existing M8A/heuristic caller
convention. A focused regression test drives `run_episode()` through a fake
environment and verifies that its action mask reaches a controller accepting
only the `action_mask` keyword.

The same review found that selected scores were summarized but omitted from
step rows. The runner now writes `selected_scores` into each step row and CSV;
the mocked lifecycle test verifies the serialized value.

## Verification

```text
pytest tests/test_milestone9_lifecycle.py tests/test_milestone9_logging.py \
       tests/test_milestone9_integration.py tests/test_milestone9_snapshot_policy.py -q \
       --basetemp C:\Users\souro\Desktop\V2X-MARL\.pytest-m26-tmp
25 passed in 1.46s
```

`py_compile` passed for `scripts/milestone9/run_paired.py` and
`scripts/milestone9/logging.py`. Pytest issued only the existing inaccessible
`.pytest_cache` warning.

## Another CARLA run

One new matched pilot is justified after user approval because the exact cause
is repaired and the prior experiment directory remains immutable. Use a new
experiment ID; do not reuse `milestone27_repair_validation_seed7`. Before that
run, confirm manually that CARLA RPC port 2000 is responsive. No new pilot was
launched during this diagnosis.

## Inspected artifact paths

- `results/milestone9/milestone27_repair_validation_seed7/raw/milestone27_repair_validation_seed7__seed7__ep0__nearest_k_raw.json`
- `results/milestone9/milestone27_repair_validation_seed7/raw/milestone27_repair_validation_seed7__seed7__ep0__random_k_raw.json`
- `results/milestone9/milestone27_repair_validation_seed7/episodes/milestone27_repair_validation_seed7__seed7__ep0__nearest_k.json`
- `results/milestone9/milestone27_repair_validation_seed7/episodes/milestone27_repair_validation_seed7__seed7__ep0__nearest_k_steps.csv`
- `results/milestone9/milestone27_repair_validation_seed7/episodes/milestone27_repair_validation_seed7__seed7__ep0__random_k.json`
- `results/milestone9/milestone27_repair_validation_seed7/episodes/milestone27_repair_validation_seed7__seed7__ep0__random_k_steps.csv`
- `results/milestone9/milestone27_repair_validation_seed7/summaries/experiment_summary.json`
- `results/milestone9/milestone27_repair_validation_seed7/summaries/milestone27_repair_validation_seed7__seed7__ep0.json`
- `results/milestone9/milestone27_repair_validation_seed7/metadata/manifest.json`
- `results/milestone9/milestone27_repair_validation_seed7/metadata/config.json`
