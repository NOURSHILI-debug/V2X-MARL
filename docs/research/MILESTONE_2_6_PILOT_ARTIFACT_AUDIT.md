# Milestone 2.6 pilot artifact audit

## Actual execution status

The experiment directory contains two persisted episode attempts, so
`episodes_count: 2` means two runner invocations were recorded. It does **not**
mean two completed CARLA episodes.

| Strategy | Execution status | Decision steps | Termination / success / collision | Cleanup |
| --- | --- | ---: | --- | --- |
| `nearest_k` | Failed | 0 | No termination; success and collision unavailable | Skipped because environment construction failed |
| `random_k` | Failed after reset | 0 | No termination; success and collision unavailable | Successful |

The experiment manifest is `failed`, has `pairs_valid_for_analysis: 0`, and
records `reason: one_or_more_pairs_invalid_or_episodes_failed`.

## Evidence that CARLA was used

There is direct artifact evidence that the `random_k` attempt connected to a
live CARLA world and completed `env.reset(seed=7)`:

- Reset town: `Town03`; spawn mode: `cluster`; cluster distance: 45 m.
- All four controlled agents have `route_applied: true`.
- CARLA V2X reset metadata is present (`step_index: 0`, no messages sent yet).
- The runner then failed while serializing the CARLA goal object.

This is evidence of a real CARLA reset, not evidence of a completed episode or
of selection affecting a policy action. The runner configuration declares
CARLA `0.9.16`; no runtime client/server version string was stored in these
artifacts.

## Episode-by-episode evidence

### `nearest_k`

- Raw artifact status: `failed`.
- Failure: `RuntimeError: time-out of 30000ms while waiting for the simulator`
  at `CarlaMultiAgentEnv._load_town()` while calling `client.get_world()`.
- No environment was constructed, no reset metadata exists, `step_log_count`
  is 0, and its steps CSV contains only the header.
- Consequently there is no candidate pool, selected-ID, selected-score,
  observation, reward, or termination evidence for this attempt.

### `random_k`

- Raw artifact status: `failed`.
- `env.reset(seed=7)` succeeded. All agents reported `route_applied: true`.
- Reset selection metadata for each of `cav_0` through `cav_3` is
  `pool_size=0`, `selected_count=0`, `missing_slots=2`, selected IDs
  `[null, null]`, and selected scores `[null, null]`. This is the expected
  empty V2X inbox at reset (`step_index=0`); it does not show unavailable
  vehicles or a selector fault.
- Failure: `AttributeError: 'Location' object has no attribute 'location'` in
  `collect_initial_scenario()` before the first policy action.
- `step_log_count` is 0, its steps CSV contains only the header, and no reward,
  final candidate count, selected teammate, finite-observation summary, or
  termination field was recorded.

## Nearest versus random comparison

The persisted configuration is matched on town, agent count, spawn mode,
cluster distance, candidate source, candidate radius, V2X settings, controller,
observation/action contract, max horizon, scenario seed (7), and reset seed
(7). The strategy and strategy-specific selection/V2X seeds differ as designed.

Actual initial state cannot be compared: `nearest_k` never reset, and
`random_k` failed before `initial_scenario` was stored. There are no step rows
for either strategy, so the artifacts cannot establish that a nonempty candidate
pool was selected from, that selected IDs belonged to a pool, that ego was
excluded in live operation, or that selected teammate information changed the
policy observation. They also cannot establish any reward, success, collision,
or normal episode termination outcome.

## Why the pair is invalid

`validate_pair()` marks a pair invalid whenever either episode status is not
`success`/`completed`. It found nine infrastructure failures:

1. `execution.a.status`: `nearest_k` failed with the CARLA 30-second timeout.
2. `execution.b.status`: `random_k` failed with the `Location.location`
   attribute error.
3. `route_applied.a` is missing because `nearest_k` never reset.
4. The required `world`, `controlled_agents`, and
   `background_and_traffic_lights` snapshots are missing for `nearest_k`.
5. The same three required snapshots are missing for `random_k` because the
   exception interrupted `collect_initial_scenario()` before it returned.

The pair validator checked 31 fields. Its failure reasons are infrastructure
and missing required snapshot data; it did not find a mismatch between two
completed scenarios.

## Confirmed issues and hypotheses

### Confirmed

- The M9 runner has a real goal-serialization bug:
  `env.goal[agent_id]` is a `carla.Location`, but
  `collect_initial_scenario()` accesses `.location` and `.rotation` on it.
- The first attempt encountered a live-CARLA responsiveness/world-access
  timeout at the runner's fixed 30-second client timeout.
- Per-step score logging has a schema mismatch: environment info supplies
  `selected_scores`, while `selection_summary_from_info()` looks for `scores`.
  It did not cause this pair failure because no steps ran, but it would omit
  baseline scores from the step CSV unless corrected.

### Not established by this pilot

- Any live nonempty candidate pool or non-padding selection.
- Ego exclusion, candidate identity membership, selected-score values, or
  finite 56-D observation evidence after a V2X channel step.
- Any policy-action difference caused by nearest versus random selection.
- Episode termination, reward, collision, or success behavior.

## Scientific interpretation

The pilot cannot be scientifically interpreted. It provides a real CARLA reset
and artifact-persistence signal, but no completed paired episodes and no
selection-to-observation-to-policy evidence from a CARLA decision step. It does
not validate the scientific hypothesis.

## Exact next step for a valid paired pilot

Repair the runner's goal serialization in `collect_initial_scenario()` so a
stored `carla.Location` is serialized directly and destination orientation is
handled separately or recorded as unavailable. Ensure CARLA/Town03 is fully
responsive before creating the environment, then run one pair with a **new**
experiment ID; the nonempty directory
`milestone26_carla_validation_seed7` must remain untouched. Also align the
selection-log reader with the environment's `selected_scores` field so the
requested score evidence reaches the step CSV.

## Evidence inspected

- `results/milestone9/milestone26_carla_validation_seed7/raw/milestone26_carla_validation_seed7__seed7__ep0__nearest_k_raw.json`
- `results/milestone9/milestone26_carla_validation_seed7/raw/milestone26_carla_validation_seed7__seed7__ep0__random_k_raw.json`
- `results/milestone9/milestone26_carla_validation_seed7/episodes/milestone26_carla_validation_seed7__seed7__ep0__nearest_k.json`
- `results/milestone9/milestone26_carla_validation_seed7/episodes/milestone26_carla_validation_seed7__seed7__ep0__nearest_k_steps.csv`
- `results/milestone9/milestone26_carla_validation_seed7/episodes/milestone26_carla_validation_seed7__seed7__ep0__random_k.json`
- `results/milestone9/milestone26_carla_validation_seed7/episodes/milestone26_carla_validation_seed7__seed7__ep0__random_k_steps.csv`
- `results/milestone9/milestone26_carla_validation_seed7/summaries/milestone26_carla_validation_seed7__seed7__ep0.json`
- `results/milestone9/milestone26_carla_validation_seed7/summaries/experiment_summary.json`
- `results/milestone9/milestone26_carla_validation_seed7/metadata/manifest.json`
- `results/milestone9/milestone26_carla_validation_seed7/metadata/config.json`
- `scripts/milestone9/run_paired.py`
- `scripts/milestone9/validate_pair.py`
- `scripts/milestone9/logging.py`
