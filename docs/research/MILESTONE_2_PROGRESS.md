# Milestone 2: V2X-to-policy selection pipeline

## Implemented

- Candidate discovery has two sources in `CarlaMultiAgentEnv`:
  `get_candidates()` reads nearby CARLA vehicles, while `_v2x_candidates()`
  rebuilds the same eligible population from received V2X messages.
- Eligibility excludes ego, completed controlled vehicles, and vehicles beyond
  the 50 m candidate radius. V2X additionally applies its configured channel
  range, packet loss, and decision-step delay before candidate reconstruction.
  Duplicate received senders are defensively reduced to the freshest message.
- A candidate record is a world-frame mapping containing `actor_id`, `x`, `y`,
  `vx`, `vy`, and `yaw`; V2X records also retain `age` and `intent` metadata.
  Empty, delayed, dropped, out-of-range, invalid, and finished-actor cases
  produce no eligible record and therefore zero-padded candidate slots.
- `nearest_k` and `random_k` share the validated eligible pool and fixed-k
  `Selection` result. Invalid records and an explicitly identified ego actor
  are excluded by the shared selector validation. Fewer than `k` records are
  padded with `None`/`-1`; selected records alone are given to the observation
  builder.
- The environment now passes ego actor id, position, velocity, and yaw to every
  selector. This enforces ego exclusion consistently and supplies the learned
  scorer with its relative-state inputs.
- `learned_k` is implemented as a deterministic, trainable ridge-regression
  scorer over relative position, velocity, and heading features. It supports
  fixed-k top-score selection, validity/ego masking, score logging through
  `Selection.scores`, deterministic fitting/evaluation, and a compact NumPy
  checkpoint (`save`/`load`). An unfitted selector raises an error rather than
  being treated as a learned condition.

## Tested without CARLA

Executed with `C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe`:

```text
pytest tests/test_grouping.py tests/test_grouping_integration.py \
       tests/test_selection_pipeline.py tests/test_v2x_channel.py \
       tests/test_v2x_integration.py tests/test_obs_builder.py \
       tests/test_v2x_env_integration.py \
       tests/test_milestone9_reproducibility.py tests/test_milestone9_config.py -q
158 passed in 1.18s
```

Both pytest invocations emitted only a Windows permission warning when trying
to update `.pytest_cache`; the test results were unaffected.

`tests/test_selection_pipeline.py` proves the required information path with
actual `ReceivedMessage` inputs: the same V2X-derived candidate pool gives
`nearest_k` identities `(101, 102)` and seeded `random_k` identities
`(101, 103)`. Their 56-value observations are finite and preserve ego, route,
and six-action-mask fields, while their 36-value candidate blocks differ.

## Validated in CARLA

None in this milestone. The task explicitly excluded repeating the general
CARLA smoke test, and no CARLA server or experiment was started.

## Not yet implemented

*Review 2026-12-13: the three items below were corrected where the current code
contradicts them; corrections are marked [corrected 2026-12-13].*

- *[corrected 2026-12-13]* A training objective now exists.
  `scripts/milestone9/train_learned_selector.py` trains `learned_k` by evolution
  strategies, with the team return of whole Town03 episodes driven by a frozen
  policy as the training signal (`:1-4`).
- There is no learned checkpoint trained from a declared development-town split;
  no learned-selector file is in `results/`. *[corrected 2026-12-13]* M9 now
  also accepts `learned_k` and `fixed_radius_k`
  (`scripts/milestone9/config.py:29`, `:297-301`); its default is still
  `nearest_k` and `random_k` (`:28`).
- A three-way paired CARLA experiment and CARLA validation of a fitted learned
  selector remain pending. *[corrected 2026-12-13]* The selector trainer now
  writes a provenance file (`scripts/milestone9/train_learned_selector.py:61`,
  `:324-326`); none has been produced yet.

## CARLA validation requirements

1. Freeze a target definition and train only on designated development towns.
2. Save the fitted checkpoint with target definition, train split, seed, and
   source-data hashes; load that checkpoint for evaluation.
3. Extend the paired runner configuration only after the checkpoint provenance
   is available, then run a small matched three-strategy CARLA pilot.
4. Confirm `selected_ids`, `selected_scores`, candidate validity slots, and
   56-D observations in CARLA logs for each strategy before any main run.

## Changed files and diff summary

- `envs/carla_env.py`
- `grouping/__init__.py`
- `grouping/base.py`
- `grouping/learned_sel.py`
- `grouping/radius.py`
- `grouping/random_sel.py`
- `tests/test_grouping.py`
- `tests/test_selection_pipeline.py` (new)
- `docs/research/MILESTONE_2_PROGRESS.md` (new)

The tracked-file diff is 285 insertions and 27 deletions across seven existing
files. The two new files are untracked until a future commit; no commit or push
was made. Pre-existing untracked audit/results artifacts were left untouched.
