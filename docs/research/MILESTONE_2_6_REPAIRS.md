# Milestone 2.6 pilot-blocker repairs

## Modified files

- `scripts/milestone9/run_paired.py`
- `scripts/milestone9/logging.py`
- `envs/carla_env.py`
- `tests/test_milestone9_lifecycle.py`
- `tests/test_milestone9_logging.py`
- `tests/test_v2x_env_integration.py`

## Repairs

### Goal serialization

`collect_initial_scenario()` assumed every goal was transform-like and read
`goal.location` and `goal.rotation`. The CARLA environment actually stores
each goal as a `carla.Location`, which has `x`, `y`, and `z` directly and no
`.location` or orientation. The new helper serializes location-like goals
directly and sets `destination_orientation` to `null` when no rotation exists.
It retains transform-like goal support, including rotation, for compatibility.

### Selection-score logging

The environment writes `selection.selected_scores`; the M9 log adapter read
`selection.scores`. The adapter now reads `selected_scores`, while retaining a
fallback for legacy `scores` records. Populated and empty score lists are both
covered by regression tests.

### CARLA timeout diagnosis

Environment construction creates a CARLA client, sets its existing 30-second
timeout, and immediately calls `get_world()` before any map reload, sync-mode
change, spawn, or V2X work. There is no code-side retry or avoidable map load
before the failed call from the pilot. The server responsiveness/root cause
cannot be established from repository code alone.

The timeout duration is unchanged and failures are not suppressed. `_load_town`
now identifies whether `get_world()` or `load_world()` failed, names the
requested/current town, reports the configured timeout, and preserves the
original CARLA error as exception context.

## Verification

Executed without launching CARLA or running an experiment:

```text
pytest <five repair-specific tests> -q
5 passed in 0.34s

pytest tests/test_milestone9_logging.py tests/test_milestone9_lifecycle.py \
       tests/test_milestone9_integration.py tests/test_milestone9_snapshot_policy.py \
       tests/test_milestone9_reproducibility.py tests/test_milestone9_config.py \
       tests/test_v2x_env_integration.py -q --basetemp .pytest-m26-tmp
78 passed in 3.00s
```

The first combined invocation could not create pytest's default user-temp
directory (`WinError 5`). Supplying a workspace-local `--basetemp` allowed the
same CARLA-free suite to complete. Pytest still warned that `.pytest_cache`
was inaccessible; it did not affect test outcomes. `py_compile` also passed
for the three modified source modules.

`git diff --check` reported no whitespace errors. The working tree already had
unrelated Milestone 2 selection changes in `envs/carla_env.py`; this repair
only added the timeout diagnostics there. No CARLA server was launched, no
experiment ran, and the existing
`results/milestone9/milestone26_carla_validation_seed7/` artifacts were not
modified.
