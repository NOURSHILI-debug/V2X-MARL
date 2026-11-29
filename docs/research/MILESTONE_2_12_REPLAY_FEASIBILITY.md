# Milestone 2.12: CARLA replay feasibility prototype

## Result

Implemented a CARLA-independent capture/comparison prototype in
`scripts/milestone9/replay_feasibility.py`. It separates observed metadata from
serialized state, records mismatches and missing subsystems, and permanently
reports `proves_restorability: false`: equal snapshots/observations do not
prove the simulator can restore that state. The prototype has no restore method
and no CARLA process was launched.

## State audit

| Subsystem | Available now | Replay status |
|---|---|---|
| Actor IDs, transforms, velocities | CARLA actor getters | Metadata only; no state restore |
| Vehicle controls | `get_control()` where supported | Metadata only; reapplying controls does not restore physics/controller internals |
| Routes/goals | Environment waypoint list and goal | Route points can be recorded; TM route queue/state has no capture/restore API here |
| Traffic lights | Current light states can be queried | State can be observed; phase/timer/controller state is not serialized or restored |
| Traffic Manager | Synchronous mode, seed and per-vehicle settings are issued | Full TM internal state/queues and all random streams cannot be read back/restored |
| Controller | `ObservationHeuristicController` is deterministic for the same observation; it stores last action/reason | No simulator state restore; current controller instance fields are not a full episode checkpoint |
| V2X | Channel step/counters/in-flight count are available; reset clears them and recreates seeded NumPy RNG | RNG bit-generator state and pending message contents are not exposed by capture; reset is a stream restart, not arbitrary state restore |
| Other random streams | Python spawn RNG is local to reset; selection RNG is NumPy; TM seed is set | Current code does not serialize generator states; CARLA physics/engine streams are not controlled by these seeds |
| World snapshot | Frame and actor observations | Metadata only, never treated as restorable |

The environment reset destroys/recreates actors and re-runs seeded spawn and
route setup. Reusing the seed does not establish identical actor IDs, accepted
spawn/route outcome, complete initial world state, or identical hidden
randomness. Reward is computed after the world advances; there is no branch or
rollback API for with-candidate/without-candidate trajectories.

## Implementation and verification

- Added validated `ReplayStateCapture`, `compare_captures`, and a metadata
  capture adapter. Each subsystem is explicitly `observed_metadata_only`,
  `serialized_state`, or `unavailable`; a field cannot be called restorable
  without an actual serialized value.
- Added CARLA-free tests for schema, invalid/missing fields, mismatch reporting,
  equal-observation limits, and unknown comparison fields.
- Focused tests: **57 passed** (replay schema, training-data interface,
  grouping, M9 config).
- `py_compile` passed for replay/data modules, tests, and relevant environment,
  V2X, and controller modules.
- No CARLA launch, RPC probe, label collection, training, or experiment artifact
  modification.

## Manual live-CARLA feasibility procedure

Only perform this after the user has started CARLA 0.9.16 and confirmed the
expected RPC host/port. The prototype does not start CARLA or probe RPC itself.

1. Run one small **training-only** Town03 setup with a new training seed and the
   frozen heuristic controller. Capture the prototype record immediately after
   reset/settling and before any decision step.
2. Save the record and independently save every item claimed as restorable;
   a WorldSnapshot alone is insufficient. Record exact CARLA/TM versions and
   configuration, actor attributes, route plan, traffic-light phase state,
   controller state, V2X queue/RNG state, and all controlled random-generator
   states. Mark any unavailable field as unavailable.
3. Close the environment, recreate or restore the purported state, and capture
   again before stepping. Compare actor IDs/transforms/velocities/controls,
   routes/lights, controller, TM, V2X, and random-stream state. Report every
   missing field and mismatch; matching transforms alone is a failure.
4. Repeat the reset/restore check several times. Only call replay feasible if
   every required subsystem has an actual restoration mechanism and its state
   matches before advancing. This procedure does not itself authorize data
   collection or training.

## Stop condition and next design

With current controls, full matched replay is **not proven and should not be
used for marginal-return labels**. Do not proceed to collect selector data or
train a checkpoint. First run the manual feasibility procedure and implement a
genuine complete checkpoint/restore backend if CARLA/TM APIs support it.

If full replay remains infeasible, the smallest alternative to evaluate for
protocol approval is a **one-step fixed-state team-reward response**: hold the
observed state fixed, apply the frozen controller to candidate-included versus
candidate-omitted observations, and compare the existing team reward after one
action under a clearly specified simulator protocol. This is *not* marginal
team return over a trajectory and does not establish causal long-term teammate
utility. Do not use that target until its scientific meaning and simulator
measurement method are explicitly approved.
