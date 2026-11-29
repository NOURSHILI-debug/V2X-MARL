# Milestone 2.6: CARLA integration validation

## Result

**Blocked before a CARLA pilot.** At validation time, `CarlaUE4.exe` was absent
from the process list and nothing was listening on localhost port 2000. The
simulator was not launched because this milestone requires it to be launched
separately by the user.

## Supported pilot command

The runner help and a successful dry configuration run establish the smallest
supported matched pilot command as:

```powershell
& 'C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe' -m scripts.milestone9.run_paired --pilot --scenario-seed 7 --episode-index 0 --experiment-id milestone26_carla_validation_seed7
```

Use module invocation exactly as shown. Invoking the file path directly places
`scripts/milestone9` first on `sys.path` and can shadow Python's standard
`logging` module with the repository's `logging.py` helper.

The separately launched CARLA command is:

```powershell
& 'C:\Users\souro\Downloads\CARLA_Latest\CarlaUE4.exe'
```

No launch flags are needed. Wait until the simulator is ready before running
the pilot command.

## Pilot configuration established by dry run

- CARLA version declared by runner config: `0.9.16` (server version not
  validated because no server was running).
- Scenario: Town03, four CAVs, cluster spawning within 45 m, with background
  vehicles enabled as V2X broadcasters.
- Strategies: `nearest_k`, `random_k`; one episode each in a matched pair for
  scenario seed 7 and episode index 0.
- Candidate source: V2X, 50 m channel range and candidate radius, packet loss
  0, delay 0, and `selection_k=2`.
- Policy contract: 56 observation values, six actions, and the existing
  `ObservationHeuristicController`.

The dry run completed successfully and confirmed that the baseline config
accepts only the two stated strategies under identical environment/V2X settings.
It did not connect to CARLA or create episode artifacts.

## Evidence collected

| Check | Status | Evidence |
| --- | --- | --- |
| CARLA process and RPC listener | Blocked | No `CarlaUE4` process and no listener on port 2000. |
| Matched nearest/random configuration | Successful preflight | Runner help and `--dry-run-config` output. |
| Candidate pools, ego exclusion, selected IDs, k/padding, scores | Not run in CARLA | Requires live episode logs. |
| 56-D finite observations and candidate-to-selection correspondence | Not run in CARLA | Requires live episode logs. |
| Termination and episode logging | Not run in CARLA | Requires live episode completion. |

## Runner/logging inspection

The runner creates the environment with the configured selection strategy,
`k=2`, selection seed, V2X seed, and V2X source. Its per-step logs include
candidate-pool size, selected IDs, selected scores, selected/missing counts,
received V2X IDs/ages, observation summaries, reward, and termination fields.
This is the appropriate evidence source for the requested pilot checks.

There is also a pre-existing blocker to address before a live pair can complete:
`collect_initial_scenario()` treats `env.goal[agent_id]` as if it had `.location`
and `.rotation`, while the environment stores a `carla.Location`. This code path
will raise after reset when the runner collects its initial scenario snapshot.
No code was changed in this milestone. A direct environment-level pilot could
validate the pipeline, but it would not validate the requested M9 paired-runner
logging path.

## Episodes and output artifacts

- Successful CARLA episodes: **0**.
- CARLA output artifacts created by this milestone: **none**.
- Intended output location after a successful command:
  `results/milestone9/milestone26_carla_validation_seed7/`.

## Limitation and required next action

Start CARLA with the separate command above, then repair the documented runner
snapshot defect before executing the one-pair pilot. Only then can the requested
candidate, selection, observation, termination, and logging evidence be
reported as CARLA validation.
