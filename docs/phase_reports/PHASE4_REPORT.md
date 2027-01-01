# Phase 4 Report — Evaluation Metrics and Stalling

## 1. Phase objective
Finalize D2 metric handling and address the Phase 3 stalling/reward-hacking signal without changing the research question or running CARLA locally. Keep `route_progress` primary, `team_success` secondary, preserve safety constraints, and keep 56-D baseline / optional 60-D road-profile compatibility.

## 2. Initial state
- Worktree: isolated `C:\Users\SINORFI\Desktop\V2X-MARL-phase4` on `phase4/metric-and-stalling` from partner commit `716397622c96a24f59f7d52746bb21b7463e7837`; original worktree not modified.
- Phase 3 evidence (existing artifacts, not rerun): Town03 validation/eval `team_success` was 0.0% for all three pilots; `town03_eval_mean_route_progress` was ~0.000/0.010/0.009.
- Stalling evidence (`results/carla_marl/p3_pilots/pilot1_baseline/training_metrics.csv`): early episodes reached route progress 0.8149/0.8582/0.7393 with large negative returns; late complete episodes collapsed to ~0.019–0.057 with outcomes labeled `other`/timeout and small negative returns.
- Town03 eval rows showed `status=complete, outcome=other, timeout=False, collision=False, off_road=False, stuck=True, route_progress=0.0` (example seed 2511). This means stuck terminations existed but were not labeled distinctly in training CSV outcome summaries.
- Config inconsistency before fix: `configs/m225_study_protocol.json` primary metric was `team_success` and training seeds `[2311,2321,2331]`; `configs/m224b_main_mappo.json` had 5 seeds and 60k budget; VDN/QMIX main configs had 3 seeds / 20k / min 3. All main configs selected checkpoints by `highest_mean_team_reward_on_complete_validation_episodes`.

## 3. Work completed
- Reconciled protocol/config metric + seed policy for D2:
  - Protocol primary metric set to `route_progress`, secondary to `team_success`.
  - Protocol training seeds set to all five main seeds `[2311,2321,2331,2341,2351]` (matches MAPPO main config and D8 60k/5-seed decision); minimum seeds remain 2 for resumability but freeze still requires selected policies per protocol.
  - VDN/QMIX main configs aligned to 5 seeds and `minimum_training_seeds=2` (kept their existing 20k `total_steps`; no budget increase).
- Replaced reward-only checkpoint selection with D2-aligned rule:
  - New rule `highest_mean_route_progress_then_team_success_on_complete_validation_episodes`.
  - Validation computes mean route progress, team success, collision rate, timeout rate over complete validation episodes.
  - Selection requires complete-episode quota, picks highest route progress, then team success, then lower collision/timeout rates, then earlier checkpoint.
  - `selected_*` checkpoint provenance now records these validation metrics.
- Improved stalling diagnosis visibility and terminal-failure credit assignment:
  - Training/eval outcome labeling now distinguishes `success/collision/off_road/stuck/timeout/other`.
  - Added explicit terminal failure penalties for off-road/stuck episode terminations (`off_road_terminal`, `stuck_terminal`) in reward integration; collision handling unchanged.
  - CARLA env passes terminal-failure flags only for the episode-ending reason/agent(s) (stuck agents on stuck termination; off-road agents on off-road termination).
- Updated analysis/reporting consistency:
  - Protocol check requires a valid secondary metric different from primary.
  - Analysis report states primary/secondary metric plan.
  - CARLA MARL result figure description/validation panel now shows route progress (primary) and team success (secondary) instead of reward-heavy panel.
  - `docs/DECISIONS.md` D2/D8/checklist/known-limitations updated to reflect applied Phase 4 state.

## 4. Technical implementation details
- `scripts/milestone9/protocol.py`: added secondary-metric validation (`analysis.secondary_metric` must exist, be known, and differ from primary). Existing paired-analysis metric machinery already supported route progress.
- `scripts/train_carla_marl.py`:
  - added `ROUTE_PROGRESS_CHECKPOINT_RULE` and rule validation;
  - added `_mean_finite` and `_checkpoint_score`;
  - `select_checkpoints` now rule-aware and returns no candidate when primary metric is missing/insufficient complete episodes;
  - `_validate()` stores `validation_route_progress/team_success/collision_rate/timeout_rate`;
  - checkpoint records include those fields and selection candidates include them;
  - `_team_outcome()` now reports `off_road`/`stuck` outcomes from final info/per-agent flags.
- `envs/reward_integration.py`:
  - added `TERMINAL_FAILURE_PENALTY = -10.0`;
  - added `off_road_terminal`/`stuck_terminal` reward terms (default -10, configurable via calculator weights);
  - preserves existing finished-agent zeroing and existing reward terms.
- `envs/carla_env.py`: computes terminal off-road/stuck flags from `TerminationResult` and passes them into reward integration.
- `scripts/carla_marl_results.py`: validation figure now emphasizes route progress/team success/goal fraction.
- `scripts/milestone9/analyze_grouping.py`: report includes declared primary/secondary metrics.

## 5. Important decisions and justifications
- **D2 applied**: route progress is primary because Town03 pilots showed 0% team success but non-zero early route progress; this is the pre-registered fallback condition.
- **Checkpoint rule aligned to D2**: previous reward-only selection could prefer low-movement/early-terminated episodes (observed in pilot traces), conflicting with the research metric. New rule selects the policy that actually moved along route on complete validation episodes.
- **Stalling fix is conservative**: added explicit off-road/stuck terminal penalties (same magnitude as collision penalty) to remove the "stalling is cheaper than failing" incentive, while keeping collision penalty, TTC/comfort/idle terms, and termination logic intact. No safety constraints removed.
- **Not claimed solved**: this is an offline, code-level correction. The stalling hypothesis is supported by code+CSV evidence, but CARLA training/eval is required to confirm the behavioral effect.
- **Seed reconciliation**: kept 60k budget for MAPPO (D8). Used 5 seeds across main configs for consistency; did not inflate VDN/QMIX step budgets beyond their existing config values.

## 6. Files created or modified
Modified:
- `configs/m224b_main_mappo.json`
- `configs/m224b_main_qmix.json`
- `configs/m224b_main_vdn.json`
- `configs/m225_study_protocol.json`
- `docs/DECISIONS.md`
- `envs/carla_env.py`
- `envs/reward_integration.py`
- `scripts/carla_marl_results.py`
- `scripts/milestone9/analyze_grouping.py`
- `scripts/milestone9/protocol.py`
- `scripts/train_carla_marl.py`
- `tests/test_carla_marl_training_config.py`
- `tests/test_carla_marl_training_run.py`
- `tests/test_reward.py`
- `tests/test_study_pipeline.py`

Created:
- `docs/phase_reports/PHASE4_REPORT.md` (this report)

## 7. Tests and validation commands
Run from `C:\Users\SINORFI\Desktop\V2X-MARL-phase4`:

```powershell
python -m pytest tests/test_reward.py tests/test_termination_logic.py tests/test_carla_reward_state.py tests/test_script_termination_reasons.py -q
python -m scripts.milestone9.protocol check --protocol configs/m225_study_protocol.json
python -m scripts.train_carla_marl --config configs/m224b_main_mappo.json --dry-run
python -m pytest tests/test_carla_marl_training_config.py tests/test_carla_marl_training_run.py tests/test_study_pipeline.py tests/test_analyze_grouping.py tests/test_carla_marl_results.py -q
python -m pytest tests -q --ignore=tests/test_contract.py --ignore=tests/test_highway_adapter.py --ignore=tests/test_highway_scenarios.py --deselect tests/test_qmix.py::test_highway_environment_interaction
```

## 8. Exact test results
- `tests/test_reward.py ... test_script_termination_reasons.py`: `38 passed in 0.49s`
- `protocol check`: `{"valid": true, "issues": []}`
- MAPPO dry-run: valid; reported `training_seeds [2311,2321,2331,2341,2351]`, `total_steps_per_training_seed 60000`, `checkpoint_selection_rule highest_mean_route_progress_then_team_success_on_complete_validation_episodes`.
- Targeted Phase 4 regression suite: `77 passed in 43.19s` (after config/test alignment)
- Full offline suite (documented command): `638 passed, 1 deselected in 98.82s (0:01:38)`

## 9. Experimental evidence, if available
No new CARLA experiments run (constraint). Existing evidence used:
- `PHASE3_FULL_REPORT.md` / `phase3_pilot_results.json`: all pilots 0% team success; D2 fallback to route progress.
- `results/carla_marl/p3_pilots/pilot1_baseline/training_metrics.csv`: early route progress high then collapse; late complete rows often `outcome=other`.
- `results/carla_marl/p3_pilots/pilot1_baseline/town03_evaluation.csv`: complete rows with `outcome=other`, `stuck=True`, zero route progress.

## 10. Issues, limitations and unresolved questions
- **Needs CARLA validation (partner):** confirm the new terminal penalties + D2 checkpoint rule reduce stalling and improve validation/Town03 route progress versus Phase 3 pilots.
- **No CARLA run in this phase:** cannot prove behavioral improvement, only code-level alignment.
- VDN/QMIX main configs remain 20k total steps (existing) while MAPPO is 60k; this preserves budget but means cross-algorithm training budgets are not identical.
- `collision_severity_recorded` remains false in existing pilot artifacts (known limitation).
- Old pilot result artifacts still contain legacy outcome labels/selection rule in their own provenance; new runs will use the updated logic.

## 11. Reproduction instructions
1. Use worktree `C:\Users\SINORFI\Desktop\V2X-MARL-phase4` (branch `phase4/metric-and-stalling`).
2. Run the commands in section 7 from repo root.
3. For CARLA-side confirmation (partner machine only), run a bounded pilot first using the updated MAPPO config/rule and compare training/eval `route_progress`, `outcome` counts, and selected checkpoint validation metrics against Phase 3 pilot artifacts.

## 12. Partner execution instructions, whenever relevant
Partner-only (CARLA machine), no local CARLA run performed here:
- Pull/sync this worktree branch state and run the offline checks in section 7 first.
- Run a short MAPPO pilot (same structure as Phase 3 pilots) with updated code/config and confirm:
  - training CSV `outcome` includes `stuck/off_road` when applicable;
  - validation/checkpoint selection uses route-progress rule in run state/provenance;
  - selected checkpoint is not a near-zero-route-progress stalled policy when better route-progress checkpoints exist.
- Return new run folder (`config.json`, `run_state.json`, `provenance.json`, `training_metrics.csv`, `validation_metrics.csv`, `town03_evaluation.csv`, figures/results summary).

## 13. Next phase and its prerequisites
Phase 5 (experimental protocol finalization) can start after this offline Phase 4 pass. Prerequisites before freezing/running final study:
- Partner CARLA pilot confirms D2+reward fix behavior is not worse and addresses stalling signal.
- Confirm D0-D5 supervisor decisions still intended (D2 metric now applied in configs/docs).
- Ensure final MAPPO-only/main-study config set and seed/budget choices are explicitly frozen.
