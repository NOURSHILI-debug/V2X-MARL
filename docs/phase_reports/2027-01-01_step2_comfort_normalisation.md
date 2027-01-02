# Step 2 Report - Comfort Normalisation

## Action
- Changed `RewardCalculator._comfort_term` in `envs/reward.py` to `-0.05*(|a_long|/8 + |jerk|/20)` using `MAX_LONGITUDINAL_ACCELERATION` and `MAX_LONGITUDINAL_JERK` from `envs.metrics`.
- Updated the reward contract tests in `tests/test_reward.py` and added an explicit normalisation/`drive > stall` test.
- Regenerated `tests/data/highway_no_scenario_baseline.json` for the new reward (same 4-step structure per seed).
- Recorded `D10` in `docs/DECISIONS.md` with status `PROPOSED`, MEASURED evidence, ESTIMATED recomputation, and the explicit warning that rewards are no longer comparable with earlier runs.

## Files
- `envs/reward.py`
- `tests/test_reward.py`
- `tests/data/highway_no_scenario_baseline.json`
- `docs/DECISIONS.md`
- `docs/phase_reports/2027-01-01_step2_comfort_normalisation.md`

## ESTIMATED recomputation from `results/check_reward.txt`
- Scale `(0.675158/8 + 1.886067/20)/(0.675158 + 1.886067) = 0.06977056`.
- KEEP (MEASURED baseline `3.016209`, `comfort` sum `-533.5031704040299`): ESTIMATED new `comfort` sum `-37.22281443261579`, ESTIMATED mean team return `27.830227`.
- Crash (MEASURED baseline `-17.500046`, `comfort` sum `-73.37675981887229`): ESTIMATED new `comfort` sum `-5.119537550894132`, ESTIMATED mean team return `-14.087185`.
- Current-code 51-step stall (`51×(-0.1) - 10`): ESTIMATED `-15.1`; KEEP beats stall under D10.

## Tests
- `python -m pytest -q tests` -> 687 passed, 17 skipped.

## Result
- Committed on branch `fix/comfort-normalisation`.
