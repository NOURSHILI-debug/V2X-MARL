# Milestone 2.18: multi-town CARLA smoke validation

## Scope and audit

Inspected the Town04/Town05 M9 configs, `run_paired.py`, `validate_pair.py`,
and completed Town03 artifacts. Both configs specify their intended town,
`nearest_k` and `random_k`, four agents, clustered spawns, V2X candidates, k=2,
and the unchanged 56-D/six-action contracts. Town04 uses scenario seed 8804;
Town05 uses 8805. The Town03 reference uses 8803. Each requested experiment ID
has its own output folder.

Before execution, `results/milestone9/m217_town04_smoke_v1` already existed.
Its manifest and summary showed that the exact seed/ID/config pilot had already
completed. It was audited and not rerun or overwritten. The Town05 target folder
did not exist and was run once. CARLA was not launched by this process.

## Commands

Town04 evidence was already present before this turn. Its matching invocation
was:

```powershell
python -m scripts.milestone9.run_paired --config-json configs/m217_smoke_town04.json --pilot --scenario-seed 8804 --experiment-id m217_town04_smoke_v1 --results-root results/milestone9
```

Town05 was executed in the stated Python 3.12 CARLA environment:

```powershell
& 'C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe' -m scripts.milestone9.run_paired --config-json configs/m217_smoke_town05.json --pilot --scenario-seed 8805 --experiment-id m217_town05_smoke_v1 --results-root results/milestone9
```

It exited 0 and reported one valid pair and two episode records. CARLA logged
that Town05 navigation-map cache files were absent and that local map setup
would be used; it completed successfully after that setup message.

## Results

Candidate-pool and selected-count figures below count agent-step rows in the
saved CSVs. `pool active` counts rows with at least one V2X candidate. V2X
deliveries are the episode-level aggregate from the channel metrics.

| Town / experiment | Strategy | Execution | Pair validation | Steps | Routes applied | Pool active / rows (max pool) | selected_count 0 / 1 / 2 | V2X delivered | Cleanup / persistence |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Town03 `m217_town03_smoke_v2` | nearest_k | success | valid | 74 | 4/4 | 253/296 (3) | 43 / 151 / 102 | 430 | success / success |
| Town03 `m217_town03_smoke_v2` | random_k | success | valid | 74 | 4/4 | 251/296 (3) | 45 / 147 / 104 | 430 | success / success |
| Town04 `m217_town04_smoke_v1` | nearest_k | success | valid | 55 | 4/4 | 188/220 (3) | 32 / 17 / 171 | 436 | success / success |
| Town04 `m217_town04_smoke_v1` | random_k | success | valid | 55 | 4/4 | 188/220 (3) | 32 / 17 / 171 | 436 | success / success |
| Town05 `m217_town05_smoke_v1` | nearest_k | success | valid | 296 | 4/4 | 647/1184 (3) | 537 / 564 / 83 | 778 | success / success |
| Town05 `m217_town05_smoke_v1` | random_k | success | valid | 296 | 4/4 | 647/1184 (3) | 537 / 564 / 83 | 778 | success / success |

Across all episode CSV rows, selected counts were at most k=2, never exceeded
candidate-pool size, and `missing_slots == 2 - selected_count`. All three
manifests list nine registered artifacts; every registered file exists and
matches its recorded SHA-256. Episode JSON and step CSV artifacts are present
for both strategies in all three runs.

Driving completion is distinct from execution success. In every episode,
`termination.success` is false, the ending reason is null, and only one of four
agents has `goal_reached=true`. No collision, off-road, stuck, or timeout flag
was recorded. These artifacts therefore do not establish that all four agents
completed their routes.

## Blocker found

The environment emits a per-agent `terminated=true` when that agent reaches its
own goal, while the shared episode terminates only for a team-level condition
(such as all agents reaching their goals, collision, or another shared stopping
condition). `scripts/milestone9/run_paired.py::_episode_ended` currently stops
when **any** per-agent terminated/truncated flag is true. The pilot therefore
stops at the first agent goal. The pair validator checks matched initial state,
configuration, routes, persistence, and cleanup, but it does not reject this
premature team-episode boundary; its `valid=true` must not be interpreted as
complete team episodes.

Per-run cleanup was attempted and reported success, but every record explicitly
has `live_carla_isolation_verified=false`. Do not claim cross-run/world
isolation verification from these artifacts.

Evidence:

- Town03: `results/milestone9/m217_town03_smoke_v2/`
- Town04: `results/milestone9/m217_town04_smoke_v1/`
- Town05: `results/milestone9/m217_town05_smoke_v1/`

## Decision

**NO-GO for MARL training and for calling the paired pipeline team-episode
validated.** Multi-town map loading, route application, V2X candidate flow,
selection bookkeeping, artifact persistence, and per-run cleanup all produced
evidence in Town04/Town05. However, the paired runner's first-agent termination
behavior invalidates complete-team episode interpretation in every town.

Next action: correct and unit-test the runner's episode-boundary check so it
ends on the environment's shared team termination/truncation rather than an
individual agent goal. Preserve these smoke artifacts, then rerun one fresh,
unique paired smoke in each town and verify that it ends on a documented shared
condition. Recheck live isolation separately. No training was started and no
strategy-performance comparison is made in this milestone.
