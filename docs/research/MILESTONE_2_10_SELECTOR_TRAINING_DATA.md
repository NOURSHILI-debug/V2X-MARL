# Milestone 2.10: learned-selector training-data pipeline

## Result

Implemented a CARLA-free, deterministic dataset/schema layer for candidate-level
selector utility labels. It records scenario and seed, episode/state/timestep,
ego and candidate identities/features, both paired team returns, target,
target definition, source episode, split, frozen controller identity, matched
randomness identity, and evaluation-data flag. JSONL records have a provenance
sidecar containing seed partitions and dataset SHA-256. Evaluation/test/
validation splits and evaluation seeds are rejected.

No training data was collected and no checkpoint was fitted. The existing
environment API cannot restore a complete CARLA/Traffic Manager state and replay
it under two candidate observations with matched randomness. Rewards are only
computed after simulator advancement, and the existing observation is already
selection-conditioned. Consequently the pipeline accepts paired returns only
from a future collector capable of valid matched rollouts; it does not fabricate
them from reward terms or evaluation artifacts.

## Target definition

The defined candidate utility is

`marginal_team_return = team_return(with candidate) - team_return(without candidate)`.

Each pair must use the same saved training state, frozen
`ObservationHeuristicController`, scenario seed, and controlled randomness
protocol. This is a target definition, not a claim that those counterfactual
returns have been produced. The existing `RewardCalculator.team_reward` and
reward terms remain unchanged.

## Implementation and verification

- Added `scripts/milestone9/selector_training_data.py` with validated target
  calculation, typed row schema, deterministic candidate ordering, strict
  train/evaluation seed separation, JSONL and hash-pinned provenance output.
- Added CARLA-free tests for target sign/finite checks, row schema and hashing,
  deterministic collection order, seed leakage, missing pairs, and provenance
  validation.
- Focused tests: **36 passed** (`test_selector_training_data`, selection
  pipeline, grouping).
- `py_compile` passed for the new module/tests and the reward/selector modules.
- No CARLA launch, training, reward change, or observation/action/V2X change.

## Exact next action

Implement or provide a training-only simulator collector with save/restore (or
deterministic replay) of the full simulator, Traffic Manager, controller, and
V2X/channel state. For each frozen training state, execute matched rollout
pairs under the same controller and randomness stream, with one candidate
included versus masked, accumulating the unchanged `team_reward` to a fixed
horizon. Feed those returns to `collect_training_state`, write and freeze the
dataset and provenance sidecar, then fit `LearnedSelector` on training splits
only and freeze its checkpoint plus hash-linked training manifest. Evaluation
seeds remain disjoint. Only after that checkpoint passes CARLA-free load/hash
checks and the existing readiness gate should a matched three-strategy pilot be
considered.
