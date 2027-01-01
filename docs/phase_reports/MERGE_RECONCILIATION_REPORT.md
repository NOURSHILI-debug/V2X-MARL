# DECISIONS.md merge reconciliation report

Scope: resolved the in-progress merge of `docs/DECISIONS.md` between local commit `1557aee` (D0–D5, both appendices) and `MERGE_HEAD` (Phase 2–4 record, D6–D9). Only `docs/DECISIONS.md` and this report were edited. No commit was made. No code, config or result was changed.

## What changed and why

- **Retained all local D0–D5 text and both appendices verbatim.** Every original line is preserved; where Phases 2–4 supersede it, an inline **`[superseded by Dx]`** (or `superseded by the incoming Phase 4 D2 entry`) marker was added next to the old text instead of deleting it. A "Merge reconciliation note" at the top explains the convention.
- **Added the incoming D6–D9 sections** (Background traffic configuration, Road-awareness observation profile, Training budget and seeds, CARLA build provenance) after D5, plus the incoming D2 at-a-glance row, the incoming `[x]` D2 checklist item, incoming known limitation #11, incoming-only open items and "Still open" rows, and the two extra Appendix A commands.
- **Added "Code check against MERGE_HEAD"** checking seeds, minimum seeds, step budget, primary metric and traffic (plus D7/D9 details) via `git show MERGE_HEAD:<path>`.
- **Added "Contradictions not settled from the code"** listing every conflict that code/config cannot resolve, with no invented rationale or supervisor approval.
- Updated the at-a-glance table with D6–D9 and `superseded by Dx` notes on D0–D5.

## Code check results (`git show MERGE_HEAD:<path>`)

| Quantity | Finding |
|---|---|
| Training seeds | `configs/m224b_main_mappo.json`, VDN/QMIX main configs, and `configs/m225_study_protocol.json` all use `[2311, 2321, 2331, 2341, 2351]` (D8: 5 seeds; contradicts D0/D3/D4's 2 seeds). |
| Minimum training seeds | `configs/m224b_main_mappo.json`, VDN/QMIX: `2`; `scripts/train_carla_marl.py` defaults to `2`; `scripts/milestone9/protocol.py:178-180` requires protocol seeds to be the first seeds of the training config. Matches D8. |
| Step budget | `configs/m224b_main_mappo.json` `total_steps: 60000` (matches D8); `configs/m224b_main_vdn.json` and `configs/m224b_main_qmix.json` remain `20000`. `scripts/train_carla_marl.py` accepts any positive integer. |
| Primary metric / checkpoint rule | `configs/m225_study_protocol.json` `analysis.primary_metric: "route_progress"`, `secondary_metric: "team_success"`. All three main configs use `checkpoint_selection_rule: "highest_mean_route_progress_then_team_success_on_complete_validation_episodes"`; `scripts/train_carla_marl.py` `CHECKPOINT_SELECTION_RULES` tie-breakers are `validation_team_success`, `-validation_collision_rate`, `-validation_timeout_rate`, `-total_steps`. Matches incoming D2. |
| Traffic | `envs/carla_env.py`, `scripts/milestone9/config.py` and `scripts/train_carla_marl.py` expose `traffic_density` (default `0`), `traffic_exclusion_radius_m` (default `15.0`) and `background_vehicle_bp = "vehicle.audi.a2"`. `configs/p3_pilot2_traffic.json` and `p3_pilot3_traffic_road.json` set `traffic_density: 10`; `configs/m224b_main_mappo.json` and `configs/m225_study_protocol.json` set none, so the main study defaults to `0`, contradicting D6 ("10 background vehicles to every episode in Town03"). |
| D7 / D9 extras | `envs/obs_builder.py` gives 56-D baseline / 60-D road and `obs_profile="baseline"` in main/protocol configs (matches D7 default), but road features are appended **after** the action mask and junction distance is a constant `2.0` within a 2 m lookahead, not metres to next junction. `scripts/milestone9/config.py` `carla_version` is still `"0.9.16"` and training provenance has no `carla_build`, contradicting D9. `scripts/milestone9/preflight.py` still returns exit code 1 on the live build mismatch. |

## Contradictions not settled from the code

1. **Supervisor confirmation (D0, D1 "teammate", D3, D4).** Local D0–D4 are `NEEDS SUPERVISOR CONFIRMATION`, the email at the end of D3 is "not sent", and D5's approver/date placeholders are unfilled. D6–D9 say `DECIDED` with no recorded supervisor answer. No approval was invented.
2. **2 seeds (D0/D3/D4) vs 5 seeds (D8 and configs).** `evidence_level` in `scripts/milestone9/analyze_grouping.py:471-472` is confirmatory at `>= 5` seeds and `>= 20` scenarios, yet incoming Known limitation #2 says "Five training seeds, so the study is exploratory only if road profile does not improve over baseline (D4)". Whether D8 replaces D0/D3/D4's seed premise is not recorded.
3. **Meaning of "2 seeds per variant" under a 5-seed protocol (D3 vs D8).** D8 says `minimum_training_seeds: 2` matches "the protocol's 2 seeds-per-variant design", while its protocol update lists all 5 seeds and `protocol.py` requires a selected checkpoint per protocol seed.
4. **D8's internal protocol-seed contradiction.** Decision says protocol uses all five seeds `[2311, 2321, 2331, 2341, 2351]`; rationale 3 says protocol `training_seeds` `[2311, 2321]` are the first two and the check "passes unchanged". Config supports the decision, not rationale 3.
5. **D6 traffic 10 vs main config traffic 0.** D6 decides 10 vehicles for every Town03 episode (and D1 says reuse unchanged in Town04/Town05), but the main config and protocol omit `traffic_density` (default 0); only Phase 3 pilot configs set 10.
6. **D1/D6 "enough choice" acceptance threshold.** Still `TO DECIDE`/`TO DECIDE after D1 pilots`; no numeric threshold in code or configs.
7. **D2 fallback pre-registration.** Incoming D2 says "APPLIED FROM TOWN03 PILOTS" and `PHASE4_REPORT.md` cites 0 % team success, but the local D2's ≤ 10 % / ≥ 90 % threshold being agreed before looking at the re-run pilots is not documented.
8. **60k budget scope.** D8 says "60,000 decision steps per training seed", but only MAPPO's config has 60000; VDN/QMIX remain 20000 (noted in `PHASE4_REPORT.md`). Under D0 MAPPO-only this may be moot; not settled by code.
9. **D9 implementation gap.** `config.py` `carla_version` is `"0.9.16"` (not `"f06817e84"`) and no provenance field `carla_build` exists. The "advisory only" claim holds for trainer/freeze (they do not call preflight), but `preflight.py main()` returns exit code 1 on mismatch.
10. **D7 road-feature spec vs implementation.** D7 places road(4) between candidates(36) and mask(6); `envs/obs_builder.py` appends road after mask. D7 defines feature 2 as metres to the next junction waypoint; `_road_features` returns constant `2.0` if `waypoint.next(2.0)` contains a junction, else `0.0`.
11. **D0 "one method short of the brief" (2–3 methods) and D5 freeze approver/date.** No code/config records supervisor sign-off or a named approver/date.

No lint/typecheck command applies to Markdown-only changes; `git diff -- docs/DECISIONS.md` was reviewed to confirm every original line is retained with a superseded marker rather than removed.
