# Milestone 2.19: shared team episode termination

## Root cause and fix

`CarlaMultiAgentEnv.step()` uses `evaluate_termination()` to determine the
shared episode boundary. It returns per-agent `terminated[a] =
result.terminated or reached[a]`, so a CAV reaching its own goal sets only that
agent's termination flag. A shared terminal condition (team goal, collision,
off-road threshold, or team-stuck) sets `result.terminated` and therefore all
agent flags. A shared horizon sets all `truncated` flags.

`run_paired.py::_episode_ended()` incorrectly used `any()` over those maps. It
stopped at the first individual goal. It also treated `info["off_road"]` as a
possible fallback; the environment reports transient single-agent off-road
state there before its shared consecutive-step threshold, so that is not a
safe team-boundary signal either.

The runner now stops only when all values in `terminated` or all values in
`truncated` are true. If its step loop reaches the configured horizon without
either shared boundary, it records an execution failure rather than claiming
an ended episode. Existing `finally` cleanup and persistence paths remain in
place. Episode records now include `team_terminated` and `team_truncated`.
Per-agent goal events and arrival steps continue to be logged individually.

## Regression checks

Added coverage for an individual goal with three active teammates, staggered
goal arrivals, shared team termination, shared truncation/timeout, cleanup
after terminal and truncated episodes, persistence of individual completion
metrics, and failure plus cleanup if no shared boundary occurs by the runner
horizon. A transient `info.off_road` does not trigger a team boundary.

Commands run:

```powershell
pytest -q -o cache_dir=.pytest-work/cache --basetemp=.pytest-work/tmp tests/test_milestone9_lifecycle.py tests/test_milestone9_integration.py tests/test_milestone9_validation.py tests/test_termination_logic.py tests/test_milestone9_reproducibility.py tests/test_milestone9_logging.py
python -m py_compile scripts/milestone9/run_paired.py tests/test_milestone9_lifecycle.py
python -m scripts.milestone9.run_paired --dry-run-config
python -m scripts.milestone9.run_paired --config-json configs/m217_smoke_town04.json --dry-run-config
python -m scripts.milestone9.run_paired --config-json configs/m217_smoke_town05.json --dry-run-config
```

Result: **58 focused tests passed**; compilation and all three config dry-runs
passed. No training ran.

## Fresh live pilots

CARLA 0.9.16 was started manually by the user. All runs used the Python 3.12
`v2x-carla312` environment and fresh output directories. The Town04/05 runs
were started only after inspecting the preceding town's pair evidence.

```powershell
& 'C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe' -m scripts.milestone9.run_paired --pilot --scenario-seed 8903 --experiment-id m219_teamterm_town03_s8903 --results-root results/milestone9
& 'C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe' -m scripts.milestone9.run_paired --config-json configs/m217_smoke_town04.json --pilot --scenario-seed 8904 --experiment-id m219_teamterm_town04_s8904 --results-root results/milestone9
& 'C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe' -m scripts.milestone9.run_paired --config-json configs/m217_smoke_town05.json --pilot --scenario-seed 8905 --experiment-id m219_teamterm_town05_s8905 --results-root results/milestone9
```

| Town / experiment | Strategy | Steps | Shared end | Agents reaching goal | Candidate active agent-steps / total | Selected counts 0 / 1 / 2 | V2X delivered | Pair; artifacts; cleanup |
|---|---|---:|---|---:|---:|---:|---:|---|
| Town03 `m219_teamterm_town03_s8903` | nearest_k | 300 | team truncation: timeout | 3/4 | 888/1200 | 312 / 509 / 379 | 866 | valid; hashes pass; success |
| Town03 `m219_teamterm_town03_s8903` | random_k | 300 | team truncation: timeout | 3/4 | 888/1200 | 312 / 509 / 379 | 866 | valid; hashes pass; success |
| Town04 `m219_teamterm_town04_s8904` | nearest_k | 82 | shared termination: goal | 4/4 | 316/328 | 12 / 209 / 107 | 490 | valid; hashes pass; success |
| Town04 `m219_teamterm_town04_s8904` | random_k | 85 | shared termination: goal | 4/4 | 322/340 | 18 / 215 / 107 | 490 | valid; hashes pass; success |
| Town05 `m219_teamterm_town05_s8905` | nearest_k | 300 | team truncation: timeout | 2/4 | 669/1200 | 531 / 339 / 330 | 994 | valid; hashes pass; success |
| Town05 `m219_teamterm_town05_s8905` | random_k | 300 | team truncation: timeout | 2/4 | 668/1200 | 532 / 339 / 329 | 992 | valid; hashes pass; success |

In every new run, the first agent goal occurred before the final shared
boundary and the runner continued afterwards. The earliest first-goal steps
were 78 (Town03), 75 (Town04), and 80 (Town05); recorded subsequent agent-step
rows confirm continued execution. `route_applied` was true for all four agents
in each episode. Both strategies executed and persisted. Candidate-pool sizes,
selected counts and missing slots were consistent with k=2 and padding. Pair
validation passed 1/1 in every town. All registered manifest files existed and
matched their SHA-256 values.

The step CSVs contain no transient off-road or collision rows. Thus removing
the unsafe `info.off_road` fallback during final code review does not change
these pilot boundaries; the records end on the same all-agent truncation or
termination flags.

Town03 and Town05 timed out at the shared 300-step horizon without all agents
reaching their destinations. Town04 completed a shared team-goal termination
with all four agents reaching their goals. This is smoke-test evidence, not a
comparison of strategy performance.

Evidence roots:

- `results/milestone9/m219_teamterm_town03_s8903/`
- `results/milestone9/m219_teamterm_town04_s8904/`
- `results/milestone9/m219_teamterm_town05_s8905/`

## Isolation assessment

`live_carla_isolation_verified` remains false because the runner initializes it
as false and does not perform a server-state isolation audit. `close()` destroys
the collision monitor, submits destroy commands for the environment's controlled
vehicles, disables synchronous mode in the world and Traffic Manager, and
ticks the world. The `apply_batch()` responses are not checked and controlled
actor absence is not queried afterward. A successful `close()` therefore means
cleanup returned without raising; it does not prove every actor was removed.

The runner creates a new Python environment per episode, but CARLA is a shared
server. For repeated episodes in the same town, the existing world may be
reused; unmanaged/background actors and other simulator state are not shown to
be restored. The manifests explicitly retain
`live_carla_isolation_verified=false`. Verification would require checking
destroy responses and actor absence, restoring/reading back world and Traffic
Manager settings, and defining a baseline/reset or world-reload procedure for
unmanaged actors and other persistent state. The fresh pilot initial snapshots
show exactly four vehicle actors, all managed CAVs, per town; this is useful
partial evidence that no extra vehicle was present at those reset points, but
it is not a post-close actor-absence check or proof about all persistent world
state. No flag was changed to true.

## Decision

**GO for the next implementation/evidence milestone on shared termination.**
The runner now respects the environment's shared termination/truncation
contract, all focused regressions pass, and fresh paired pilots in all three
towns continued past individual goals and ended on documented shared
conditions. Town03/Town05 driving episodes timed out with incomplete team goal
completion; Town04 reached the team goal. This does **not** clear the separate
live isolation verification gap, does not establish learned-selector value,
and does not authorize MARL training by itself. Preserve the isolation flag as
false until the additional server-state checks and protocol are implemented
and evidenced.
