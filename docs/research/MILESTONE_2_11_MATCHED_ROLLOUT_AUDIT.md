# Milestone 2.11: matched-rollout collector feasibility

## Finding

**A defensible CARLA counterfactual collector is not supported by the current
environment API.** No CARLA process was launched for this audit. No training
returns, labels, checkpoint, or performance result were produced.

`CarlaMultiAgentEnv.reset(seed)` tears down/recreates actors, sets the Traffic
Manager seed, and reruns seeded spawn/route setup. It does not serialize or
restore a saved world state. CARLA `WorldSnapshot` is an observation of actor
state and frame, not an API to restore physics, actor/controller internals,
Traffic Manager queues, traffic lights, or engine random streams. Repeating a
seed therefore reproduces setup inputs, not a verified identical counterfactual
initial state.

The controller is deterministic for identical observations. The V2X channel
owns a resettable NumPy generator and clears pending messages/counters on reset.
Traffic Manager receives `set_random_device_seed(seed)`. These controls do not
cover all CARLA/physics/Traffic Manager state, actor IDs/spawn rejection effects,
or hidden random streams. The environment advances simulation before computing
`team_reward`; it has no snapshot branch, rollback, or paired rollout API. Also,
the current observation is already selection-conditioned. Hiding one candidate
for one decision and comparing subsequent returns would create trajectories that
diverge and would not be a same-state, same-randomness counterfactual without a
supported replay backend.

## Implemented

- Added `validate_pair_receipt` and strict paired-return requirements to
  `scripts/milestone9/selector_training_data.py`.
- Each record now requires distinct with/without run IDs, scenario/initial-state
  digests, frozen-controller and controlled-randomness digests, exact completed
  fixed-horizon lengths, unchanged `env_step_info.team_reward` as the source,
  and an explicit evaluation-data exclusion.
- The checks validate collector declarations and row integrity. They do not
  establish that a CARLA backend truly restored the declared state or controlled
  hidden random streams.
- Tests cover interface requirements, pair integrity, fixed horizon, provenance,
  deterministic row order, seed separation, and evaluation exclusion.

## Verification

- Focused CARLA-free tests: **56 passed** (`selector_training_data`, selection,
  grouping, M9 config).
- `py_compile` passed for the collector, environment/reward/V2X/controller and
  selector modules, and the new tests.
- No CARLA launch, checkpoint training, reward change, or previous-artifact
  modification.

## Smallest defensible next design

The strongest target remains the stated marginal team return, but producing it
requires a simulator backend that can checkpoint and restore the *complete*
CARLA world and Traffic Manager/controller/V2X random state, or a separately
validated deterministic replay mechanism with equivalent guarantees. The next
step is a CARLA 0.9.16 feasibility prototype that records a short training-only
state, restores/replays it twice, and compares initial actor transforms, route
and traffic-light state, TM configuration, V2X inbox/step state, and controlled
random stream digests before either branch advances. If that cannot be achieved,
the research protocol must choose a weaker, explicitly named estimand (for
example one-step fixed-state reward under candidate-included/omitted observations)
and accept that it is not marginal team return over a trajectory. Do not collect
or fit selector labels until that target choice and collector validation are
complete.
