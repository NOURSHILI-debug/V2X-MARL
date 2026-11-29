# Milestone 2.7: matched CARLA pilot

## Status

**Blocked before pilot execution.** No CARLA process was present and localhost
RPC port 2000 had no listening socket during the readiness check. Per the
milestone instruction, the runner was not started and CARLA was not launched
automatically.

The requested experiment ID,
`milestone27_repair_validation_seed7`, does not exist under
`results/milestone9/`, so it remains available for the one permitted pilot
after CARLA is launched and responsive.

## Intended command

```powershell
& 'C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe' -m scripts.milestone9.run_paired --pilot --scenario-seed 7 --episode-index 0 --experiment-id milestone27_repair_validation_seed7
```

This is a single matched pair: `nearest_k` and `random_k`, Town03, four CAVs,
cluster spawning within 45 m, V2X candidates, communication/candidate range
50 m, no packet loss or delay, `k=2`, 56-D observations, and the existing
six-action heuristic controller. A dry configuration run completed and
confirmed these constraints. It did not contact CARLA.

## Repair verification

Focused CARLA-free checks passed:

```text
pytest goal-serialization, selected-score, and timeout-diagnostic regressions -q
7 passed in 0.21s
```

They establish that:

- a `carla.Location`-like goal serializes `x`, `y`, and `z` directly and has
  no invented destination orientation;
- transform-like legacy goals retain their orientation;
- `selected_scores`, including `[null, null]`, reaches the runner's selection
  summary, with legacy `scores` compatibility retained;
- CARLA `get_world()` and `load_world()` failures preserve their original
  exception and identify the failed operation, requested/current town, and
  configured 30-second timeout.

`py_compile` passed for `run_paired.py`, `logging.py`, and `carla_env.py`.

## CARLA runtime evidence

None for this milestone: no process named `CarlaUE4` or
`CarlaUE4-Win64-Shipping` was running, and no local listener existed on port
2000. Therefore there are no new episode results, selection records,
observation records, pair-validation output, or output artifacts to audit.

## Required next action

Launch CARLA separately:

```powershell
& 'C:\Users\souro\Downloads\CARLA_Latest\CarlaUE4.exe'
```

Wait until port 2000 is accepting RPC connections, then run the intended command
once. Do not reuse or alter
`results/milestone9/milestone26_carla_validation_seed7/`; it remains the failed
Milestone 2.6 record.

## Next milestone recommendation

After one valid pair produces completed episode JSON, raw JSON, step CSVs, pair
summary, and manifest, audit those artifacts for the selection-to-observation
evidence before proceeding to any experiment beyond this pilot. The research
hypothesis remains untested.
