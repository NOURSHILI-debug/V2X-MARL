# Milestone 2.8: V2X selection-to-observation validation

## Result

The CARLA runtime V2X-selection-to-observation path was already correct.  The
critical issue in the 2.7.3 audit was a runner **logging defect**: the compact
observation summary sliced the 56-value vector at `[12:48]`, instead of the
frozen candidate block `[14:50]`.  Consequently, it interpreted two route
features as the beginning of candidate data and omitted the last two candidate
features.  This produced a false near-empty candidate-block result in the
existing pilot audit.

The repair changes only the runner's audit logging.  It does not modify CARLA
environment behavior, V2X delivery, candidate eligibility, selector behavior,
reward, scenario, action space, or the 56-D contract.  Previous experiment
artifacts, including `milestone272_first_valid_pair_seed7`, were not modified.
CARLA was not run.

## Traced data flow

1. `CarlaMultiAgentEnv._build_v2x_senders()` broadcasts world-frame
   `[x, y, vx, vy, heading, intent]` records.
2. `V2XChannel.step()` applies configured range/loss/delay and returns received
   messages per receiver.
3. `CarlaMultiAgentEnv._v2x_candidates()` calls
   `received_to_candidates()`, excludes ego and finished actors, deduplicates
   by freshest message, and applies the 50 m candidate radius.
4. `_extract_observation_inputs()` supplies that full eligible pool to the
   configured selector.  It stores the returned `Selection` in
   `_last_selection` and passes `selection.selected_records()` to the
   observation builder.
5. `build_observation()` encodes those selected world-frame records into the
   policy vector.  `_get_obs()` returns that vector; `run_episode()` passes it
   to `ObservationHeuristicController.act()` and records its summary.

No loss, incompatible record representation, or incorrect runtime candidate
input was found along this route.  The pre-existing CARLA-free integration
tests exercise this environment path with real channel, adapter, selectors,
and builder and pass after the logging correction.

## Frozen observation contract

The 56-D policy observation is:

| Slice | Dimensions | Meaning |
| --- | ---: | --- |
| `[0:8]` | 8 | ego features |
| `[8:14]` | 6 | route features |
| `[14:50]` | 36 | six candidate slots x six features |
| `[50:56]` | 6 | action mask |

Each candidate slot is
`[rel_x/50, rel_y/50, rel_vx/30, rel_vy/30, rel_heading/pi, valid]` in ego
coordinates.  There are six slots; the selection policy requests two real
teammates (`k=2`) and the remaining slots are zero padded with `valid=0`.
The builder accepts selected candidate records, then applies the existing
deterministic distance/actor-ID ordering before encoding.  Thus identity/set
selection is preserved, while slot order follows the existing observation
contract rather than raw selector-list order.  This behavior was not changed.

## Repair

Changed [scripts/milestone9/run_paired.py](../../scripts/milestone9/run_paired.py):

- imports the canonical layout/scaling constants from `envs.obs_builder`;
- derives the candidate slice from `EGO + ROUTE` and `CAND` (`[14:50]`), not
  a hard-coded `[12:48]`;
- records `obs_dim`, a finite-value flag, the exact normalized `(6, 6)`
  candidate block, and the candidate slice boundaries in future CSV summary
  JSON; and
- retains the prior concise position/count fields for compatibility.

Changed [tests/test_milestone9_lifecycle.py](../../tests/test_milestone9_lifecycle.py):

- adds a regression test with two selected, known teammate states;
- checks the exact logged 36-D block against the actual builder output;
- verifies 56-D shape, finite values, both selected slots, deterministic
  builder ordering, and four zero-padded slots.

## Deterministic verification

The focused test fixture uses ego state `(x=0, y=0, vx=1, vy=-2, yaw=0)` and
two selected teammates:

- actor 101 at `(10, 5)` with velocity `(4, 1)` and heading `0.5`;
- actor 102 at `(-5, 0)` with velocity `(1, -2)` and heading `-0.25`.

The builder's contract order puts actor 102 first (5 m away), then actor 101.
The exact non-padding normalized rows are therefore:

```text
[-0.10, 0.00, 0.00, 0.00, -0.25/pi, 1.0]
[ 0.20, 0.10, 0.10, 0.10,  0.50/pi, 1.0]
```

Rows 2-5 are all zeros.  The new logger regression verifies this complete
matrix byte-for-byte up to float comparison tolerance.  Existing deterministic
tests additionally verify that ego is removed from selector eligibility,
empty and short pools pad correctly, nearest and random selection can choose
different selected sets and produce different candidate blocks, and all
observations stay 56-D and finite.

Commands executed (no CARLA server interaction):

```text
C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe -m pytest tests\test_milestone9_lifecycle.py tests\test_milestone9_logging.py tests\test_selection_pipeline.py tests\test_grouping_integration.py tests\test_v2x_env_integration.py -q --basetemp .pytest-m28-tmp
# 62 passed

C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe -m pytest tests\test_obs_builder.py tests\test_v2x_integration.py tests\test_grouping.py tests\test_grouping_integration.py tests\test_selection_pipeline.py tests\test_v2x_env_integration.py tests\test_milestone9_lifecycle.py tests\test_milestone9_logging.py -q --basetemp .pytest-m28-full-tmp
# 114 passed

C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe -m py_compile scripts\milestone9\run_paired.py tests\test_milestone9_lifecycle.py
# passed
```

Pytest emitted one non-failing warning because the repository's pre-existing
`.pytest_cache` directory is access restricted.

## Evidence and limitations

The repair provides auditable future pilot logs: the full candidate block,
its fixed `[14:50]` boundary, expected shape, and finite status are persisted
with each decision row.  Deterministic integration evidence shows selected
teammate records reach those slots and selection-set changes change the block.

The prior CARLA pilot cannot be retroactively reinterpreted from the compact
summaries because its full 56-D vectors were not stored; its artifacts remain
immutable.  The existing M2.7.3 report should therefore remain an audit of
the old logging evidence, not be edited in place.  The runtime path was not
re-executed in CARLA during this task.

## Recommendation

A new, single matched CARLA pilot is justified to validate the corrected
artifact evidence in the actual simulator.  It should use a new experiment ID
and the existing frozen nearest_k/random_k configuration.  That pilot can
verify live candidate-block logging; it still would not answer the learned
selector research question or authorize the main three-way experiment.
