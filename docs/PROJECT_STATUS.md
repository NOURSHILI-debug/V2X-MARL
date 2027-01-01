# Project Status

## Snapshot
- Date: 2026-03-20
- Active worktree: `C:\Users\SINORFI\Desktop\V2X-MARL-phase4` (`phase4/metric-and-stalling`, base `7163976`)
- Original worktree: untouched
- Constraint: no local CARLA/training/heavy simulation; partner executes CARLA runs

## Phase status
| Phase | Title | Status | Implementation | Tests/validation | Experiments | Outstanding / partner action |
|---|---|---|---|---|---|---|
| 4 | Finalize evaluation metrics and resolve stalling | Completed (offline) | D2 applied (`route_progress` primary, `team_success` secondary); checkpoint selection aligned to route progress; stuck/off-road outcome labeling + terminal failure penalties added; seed/config reconciliation applied | Offline passed: `protocol check` valid; MAPPO dry-run valid; `pytest` targeted 77 passed; full offline suite `638 passed, 1 deselected` | No new CARLA runs (prepared/diagnosed only) | Partner must run bounded CARLA pilot to confirm stalling fix and checkpoint behavior |
| 5 | Experimental protocol finalization | Not started | Not started | Not started | Not started | Depends on Phase 4 CARLA pilot evidence + supervisor confirmations (D0,D1,D3,D4) |
| 6 | Main experiment preparation and execution handover | Not started | Not started | Not started | Not started | Partner will run heavy CARLA training/evaluation |
| 7 | Experimental analysis | Not started | Analysis infra partially exists from prior phases | Not rerun in this phase | No real new results to analyze | Needs partner-returned run artifacts |
| 8 | Final project deliverables | Not started | Not started | Not started | Not started | Blocked by Phases 5-7 outputs |

## Next concrete action
- Await approval, then start Phase 5: validate strategy/config/protocol consistency (learned/fixed/random, natural/matched, seed/town separation) without CARLA.

## Partner actions required (current)
- On CARLA machine, run offline checks from `docs/phase_reports/PHASE4_REPORT.md`, then run a bounded MAPPO pilot with updated code/config.
- Return run folder artifacts (`config.json`, `run_state.json`, `provenance.json`, `training_metrics.csv`, `validation_metrics.csv`, `town03_evaluation.csv`, result figures/summary).
- Confirm whether selected checkpoints are no longer near-zero route-progress stalled policies when better route-progress checkpoints exist.
