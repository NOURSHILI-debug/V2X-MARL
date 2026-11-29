# Milestone 2.9: learned selector integration and provenance gate

## Result

The paired runner and selector interface now support an explicitly loaded,
frozen `learned_k` checkpoint. Checkpoint and provenance file SHA-256 values are
verified before CARLA setup; the provenance must state `status: trained` and
`evaluation_data_used: false`. Experiment metadata records strategy, absolute
paths, both hashes, feature dimension, regularization, and the provenance
record. The three-strategy runner validates every learned/baseline pair against
the first configured strategy.

This milestone does **not** produce a trained checkpoint or authorize a pilot.
The existing repository has no eligible pre-evaluation candidate-utility
labels or selector checkpoint. The Milestone 2.8.1 CARLA traces contain
evaluation candidate observations and episode outcome/reward terms, but not
counterfactual per-candidate utility labels, and are evaluation data. Existing
Highway policy checkpoints are not teammate-selector checkpoints. No arbitrary
label rule or evaluation trace was used for training.

## Implementation

- `LearnedSelector` remains the existing deterministic ridge scorer with the
  shared fixed-k `Selection` semantics, including filtering invalid/ego
  candidates and padding missing slots.
- `make_selector("learned_k")` now requires an explicitly supplied fitted
  selector. The CARLA environment accepts that frozen selector; nearest and
  random constructors remain unchanged.
- M9 config accepts `learned_k` only with explicit checkpoint/provenance paths
  and expected SHA-256 values. The runner verifies both files and training
  declarations before creating the output or touching CARLA, then logs the
  selector identity in experiment and episode metadata.
- No reward, V2X, scenario, observation, or action behavior was changed.

## Verification

- CARLA-free selection/config/reproducibility tests: **57 passed**.
- M9 lifecycle/logging/pair-validation tests: **30 passed**.
- `py_compile` passed for modified Python modules and tests.
- `tests/test_v2x_env_integration.py` could not be collected in this environment
  because the optional `carla` Python package is unavailable. No CARLA server or
  experiment was launched.

## Gate before a matched three-strategy pilot

The research team must establish and freeze an eligible training dataset and
target definition independently of all evaluation episodes, then fit and
freeze a checkpoint and publish its provenance (including data sources,
collection/split rules, target construction, training command, and hashes).
Supply those explicit paths and digests in the M9 config, run CARLA-free
checkpoint/load and dry-run checks, and complete the existing CARLA readiness
gate. Until then, learned selection has no trained artifact and no performance
claim is supported.
