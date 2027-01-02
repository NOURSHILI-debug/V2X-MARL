# Step 1 Report - Reward-Term Logging

## Action
- Added logging-only reward diagnostics; no reward, dynamics or termination behaviour changed.
- `envs/carla_env.py` now emits `speed` and `team_collision_weight` in step `info` (in addition to the existing `reward_terms`, `a_long`, `jerk`, `stuck`, `off_road`).
- `scripts/train_carla_marl.py` now saves per-agent per-step rows in `training_steps.csv`, `validation_steps.csv` and `town03_evaluation_steps.csv`, including phase/checkpoint identifiers, `team_reward`, JSON `reward_terms`, `a_long`, `jerk`, `speed`, `stuck` and `off_road`.
- The same episode CSVs (`training_metrics.csv`, `validation_metrics.csv`, `town03_evaluation.csv`) now include per-term sums (`reward_term_*`) and a compact JSON `reward_terms_sum`.
- `tests/fake_study_env.py` emits matching diagnostic fields so the end-to-end trainer tests exercise the new logging.

## Files
- `envs/carla_env.py`
- `scripts/train_carla_marl.py`
- `tests/fake_study_env.py`
- `tests/test_carla_marl_training_run.py`

## Tests
- `python -m pytest -q tests/test_carla_marl_training_run.py tests/test_carla_marl_training_config.py` -> 35 passed.
- `python -m pytest -q tests` -> 686 passed, 17 skipped.
- `python -m pytest -q` (repo root) has 3 pre-existing collection errors unrelated to this change (`research/phase1_carla/_report_fixture_test.py` `KeyError: 'source_hashes'`, `scripts/test_env.py` and `scripts/test_termination.py` `ModuleNotFoundError: No module named 'carla'`).

## Result
- Committed on branch `feat/reward-term-logging`.
