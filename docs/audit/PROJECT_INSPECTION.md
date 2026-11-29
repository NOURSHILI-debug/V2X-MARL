# PROJECT INSPECTION  V2X-MARL

Factual, read-only inspection. Branch `main`, HEAD `c3c98f09aed448673910f24afbd9e25ca54e6792` (`Merge pull request #8 from NOURSHILI-debug/feat/scenario-h1-dense-highway`, 2026-11-22). Source commit identities verified with `git`. No CARLA server launched, no training, no experiments; CARLA-free `pytest tests -q` was run (exact result in section 7). No source/config/doc/result modified; only this file was created.

Every item is labeled with environment: `CARLA` (produced by the CARLA simulator), `HIGHWAY` (produced by highway-env / a HighwayV2XEnv), or `CARLA-FREE` (no simulator; pure NumPy / unit test / docs / source inspection). Every item is labeled with evidence type: `SOURCE CODE`, `UNIT TEST`, `SMOKE RUN`, `EXPERIMENT RESULT`, `TRAINING ARTIFACT`, `DOCUMENTATION`. Numbers are copied verbatim with source path; missing values are "not available". Environment/artifact facts are as recorded in files; no rounding is applied by this inspection.

---

## 1. Git timeline

**[CARLA-FREE / SOURCE CODE]** Verified with `git`. 84 commits on `main`, 2026-10-26  2026-11-22. `main` == `origin/main`. Count source: `git rev-list main | Measure-Object` = 84.

### 1.1 Every commit on main

| hash | date | message (one-line) | files changed |
|---|---|---|---|
| c3c98f0 | 2026-11-22 | Merge pull request #8 from NOURSHILI-debug/feat/scenario-h1-dense-highway | 15 |
| 906c8f2 | 2026-11-21 | Merge pull request #7 from NOURSHILI-debug/feat/teammate-selection | 89 |
| 80ec255 | 2026-11-21 | docs: preserve CARLA validation evidence and branch handoff | 7 |
| f56d02b | 2026-11-20 | docs: finalize scenario progress | 1 |
| 34ea173 | 2026-11-20 | docs: add H1 evaluation report | 1 |
| 280c96f | 2026-11-20 | docs: add H1 test report | 1 |
| 3136295 | 2026-11-20 | docs: add H1 implementation log | 1 |
| 4829d98 | 2026-11-20 | docs: add H1 scenario design | 1 |
| 6265e11 | 2026-11-20 | docs: record stage E measurement results | 1 |
| 665b6b4 | 2026-11-20 | feat: measure scripted policies on H1 profiles | 4 |
| 5d17e37 | 2026-11-20 | docs: record stage D test results | 1 |
| faf8ef6 | 2026-11-20 | test: verify H1 profiles and scenario contract | 1 |
| a23bc23 | 2026-11-20 | docs: record stage C profile commits | 1 |
| 6677776 | 2026-11-20 | feat: add h1_mixed_speed highway profile | 1 |
| e35b21f | 2026-11-20 | feat: add h1_dense highway profile | 1 |
| e6a149f | 2026-11-20 | feat: add h1_moderate highway profile | 1 |
| 6c483ae | 2026-11-20 | docs: record scenario stage A and B progress | 1 |
| a2102e1 | 2026-11-20 | feat: add configurable highway scenario spawn hook | 6 |
| 5f781fb | 2026-11-20 | test teamate selection k-near and random upgrading it fixing errors and having diffrent seeds | 77 |
| a82dc6d | 2026-11-16 | feat: add candidate selection interface and baselines | 6 |
| f1156fa | 2026-11-15 | Merge branch 'main' of https://github.com/NOURSHILI-debug/V2X-MARL into feat/marl-audit-mappo | 3 |
| ad7fe91 | 2026-11-15 | feat: add evaluator for held-out comparison of QMIX, VDN, and MAPPO runs | 1 |
| c7321b4 | 2026-11-15 | docs: three-way results | 5 |
| c7883ce | 2026-11-15 | feat: comparison plots | 1 |
| d4b5674 | 2026-11-15 | docs: V2X channel | 1 |
| 90ebded | 2026-11-15 | test: V2X channel | 1 |
| 7272ff3 | 2026-11-15 | feat: V2X channel | 1 |
| f0c14d7 | 2026-11-15 | docs: MAPPO run results | 1 |
| 24ae44f | 2026-11-15 | feat: MAPPO trainer | 2 |
| 80bf389 | 2026-11-15 | feat: MAPPO | 3 |
| 93740d0 | 2026-11-09 | Merge branch 'main' of https://github.com/NOURSHILI-debug/V2X-MARL into feat/marl-audit-mappo | 22 |
| 1e79ab3 | 2026-11-09 | docs: progress stage C plots | 1 |
| 8b1e817 | 2026-11-09 | feat(plots): partial-data QMIX vs VDN curves | 1 |
| 38f2492 | 2026-11-09 | docs: progress stage B training | 1 |
| 0e94ae6 | 2026-11-09 | feat(trainer): step-based budget and eval cadence | 1 |
| 31e3ab0 | 2026-11-09 | docs: progress stage A survivability | 1 |
| a55d771 | 2026-11-09 | fix(env): contract56 car-following safety speed | 1 |
| 64ce2c0 | 2026-11-09 | docs: progress stage 5 timing | 1 |
| df2c64b | 2026-11-09 | docs: progress stage 4 | 1 |
| 8ad131d | 2026-11-09 | feat: qmix/vdn comparison trainer | 1 |
| e1850e6 | 2026-11-09 | docs: progress stage 3 | 1 |
| 47996e3 | 2026-11-09 | test: QMIX/VDN correctness | 1 |
| acf44c1 | 2026-11-09 | docs: progress stage 2 | 1 |
| d179014 | 2026-11-09 | fix(qmix,vdn): audit fixes, mse loss, double_q, masks | 7 |
| c39a4b3 | 2026-11-09 | docs: progress stage 1 | 1 |
| 6a2dc26 | 2026-11-09 | docs: QMIX/VDN audit | 1 |
| 79b9e3c | 2026-11-09 | Merge pull request #6 from NOURSHILI-debug/feat/phase1-core | 22 |
| e044753 | 2026-11-08 | fix(carla): reward integration init, comfort terms from shared helper | 14 |
| 9226050 | 2026-11-08 | Merge remote-tracking branch 'origin/main' into feat/phase1-core | 20 |
| 6cbbfd7 | 2026-11-08 | Merge pull request #5 from NOURSHILI-debug/feat/highway-adapter-56d | 4 |
| 815175c | 2026-11-08 | docs(highway): document contract adapter layout | 1 |
| 7d80ccb | 2026-11-08 | chore(training): select highway env and derive obs dimension | 1 |
| 6813ec3 | 2026-11-08 | test(highway): cover contract 56-D adapter layout | 1 |
| 499c370 | 2026-11-08 | feat(highway): add opt-in contract 56-D observation layout | 1 |
| c18a4d3 | 2026-11-08 | Merge pull request #4 from NOURSHILI-debug/feat/highway-contract | 4 |
| 1ac9985 | 2026-11-08 | feat(reward): align calculator with contract v1 defaults | 3 |
| ceec322 | 2026-11-08 | feat(highway): satisfy contract v1 adapter API | 2 |
| 0640753 | 2026-11-08 | Merge pull request #3 from NOURSHILI-debug/Qmix | 13 |
| ed667a0 | 2026-11-08 | feat(carla): spec-aligned termination, metrics, goal/route and finished-agent fixes | 16 |
| 04e3a04 | 2026-11-08 | Merge pull request #2 from NOURSHILI-debug/feat/phase1-core | 26 |
| d1497b1 | 2026-11-08 | feat: implement control and observation builders | 6 |
| fbdff63 | 2026-11-05 | Implement CARLA multi-agent environment enhancements and add observation validation scripts | 4 |
| 3d8a8e2 | 2026-11-05 | T1.1 validated on server | 1 |
| 5c4a9f5 | 2026-11-05 | T1.1: route_applied, off-road, termination helpers, try/finally, test_termination.py | 10 |
| 8132f06 | 2026-11-05 | test_env: use info['steps'] | 1 |
| 93bf9f0 | 2026-11-03 | Spec section 12: contract v1 | 2 |
| ca587fd | 2026-11-03 | gitignore: ignore checkpoints | 1 |
| 61513d3 | 2026-11-03 | T1.1 collision/termination, contract test, pytest.ini | 4 |
| d703462 | 2026-11-03 | T1.1 collision/termination, contract test, spec section 12 | 1 |
| 7d9cc01 | 2026-11-01 | Merge remote-tracking branch 'origin/main' into feat/env-and-vdn | 4 |
| 624077c | 2026-11-01 | A: contract base.py + test, T1.1 collision/termination, VDN v2, scripts | 3 |
| 42889f7 | 2026-10-30 | add QMIX training, Highway demo, and CARLA integration guide | 13 |
| 1c8dc44 | 2026-10-30 | feat(envs): implement highway environment and improve toy env | 3 |
| d0c99b7 | 2026-10-29 | Merge remote-tracking branch 'origin/feat/env-and-vdn' | 13 |
| ccaa230 | 2026-10-28 | HF: adjusted the toy-env | 2 |
| 40ce44c | 2026-10-28 | Merge remote-tracking branch 'origin/main' into feat/env-and-vdn | 5 |
| cea5f8a | 2026-10-28 | A: VDN v2, API check, demo script | 13 |
| 296b80c | 2026-10-26 | feat: add collision monitoring and driving rewards | 5 |
| baf2195 | 2026-10-26 | A: CARLA env skeleton, VDN, toy training, SOTA rows | 1 |
| 94ce9a8 | 2026-10-26 | Merge pull request #1 from NOURSHILI-debug/feat/env-and-vdn | 7 |
| 6bcd7de | 2026-10-26 | A: CARLA env skeleton, VDN, toy training script, SOTA rows | 7 |
| b417608 | 2026-10-26 | intializing toy environment | 3 |
| 39e467b | 2026-10-26 | repo skeleton | 31 |
| 6e2763a | 2026-10-26 | Initial commit | 1 |

Files-changed counts: for non-merge commits, `git show --name-only`; for merge commits, `git diff --name-only <hash>^1 <hash>`. Per-commit shortstat (insertions/deletions) is additionally available in `C:\Users\souro\AppData\Local\Temp\opencode\git_main_shortstat.txt` (scratch outside repo); merge commits have no shortstat line in `git log --shortstat` output.

### 1.2 Milestone grouping (main)

Grouping is factual bucketing by commit message/date; labels are `CARLA-FREE / SOURCE CODE`.

| Milestone | Commits (hashes on main) | Dates | Notes |
|---|---|---|---|
| Initial skeleton / contract v1 | 6e2763a, 39e467b, b417608, 6bcd7de, 94ce9a8, baf2195, 296b80c, d703462, 61513d3, ca587fd, 93bf9f0 | 2026-10-26, 2026-11-03 | `contract v1`, collision/termination, `pytest.ini`, gitignore checkpoints |
| envs & VDN (feat/env-and-vdn) | ccaa230, 40ce44c, cea5f8a, 7d9cc01, 624077c, 42889f7, 1c8dc44, d0c99b7 | 2026-10-28–2026-11-01 | QMIX training + Highway demo + CARLA integration guide; VDN v2; highway env |
| Highway contract 56-D | 499c370, 6813ec3, 7d80ccb, 815175c, 6cbbfd7, c18a4d3, ceec322, 1ac9985 | 2026-11-08 | opt-in contract56 adapter; reward contract v1 defaults |
| Phase 1 core (feat/phase1-core) | 5c4a9f5, 8132f06, 3d8a8e2, fbdff63, 04e3a04, 9226050, d1497b1, e044753, 79b9e3c | 2026-11-05–2026-11-09 | route_applied, off-road, termination, control/obs builders, reward integration |
| V2X channel | 7272ff3, 90ebded, d4b5674 | 2026-11-15 | `envs/v2x_channel.py`, tests, docs |
| MARL audit / QMIX-VDN / MAPPO | 6a2dc26, d179014, c39a4b3, 47996e3, acf44c1, e1850e6, 8ad131d, df2c64b, 64ce2c0, a55d771, 31e3ab0, 0e94ae6, 38f2492, 8b1e817, 1e79ab3, 93740d0, 80bf389, 24ae44f, f0c14d7, c7883ce, c7321b4, ad7fe91, f1156fa, 0640753 | 2026-11-08–2026-11-15 | QMIX/VDN audit + correctness, MAPPO, comparison plots, three-way results |
| Teammate selection M9 (feat/teammate-selection → PR #7) | a82dc6d, 5f781fb, 80ec255, 906c8f2 | 2026-11-16–2026-11-21 | candidate selection interface + baselines; 77-file integration; CARLA validation evidence + branch handoff; M9/M9A/M9B infra |
| H1 scenario suite (scenario-h1-dense → PR #8) | a2102e1, 6c483ae, e6a149f, e35b21f, 6677776, a23bc23, faf8ef6, 5d17e37, 665b6b4, 6265e11, 4829d98, 3136295, 280c96f, 34ea173, f56d02b, c3c98f0 | 2026-11-20–2026-11-22 | configurable scenario spawn; h1_moderate/h1_dense/h1_mixed_speed; H1 scripted-policy measurement; H1 docs |

### 1.3 Branches

**[CARLA-FREE / SOURCE CODE]** `git for-each-ref`. Local/remote branches (non-main shown). Commits-not-on-main computed with `git rev-list --count <b> --not main`.

| branch | head hash | date | subject |
|---|---|---|---|
| main | c3c98f09aed448673910f24afbd9e25ca54e6792 | 2026-11-22 | Merge pull request #8 from NOURSHILI-debug/feat/scenario-h1-dense-highway |
| Qmix | 42889f733dcc047021e0a0a9c82c8cc9c33860d0 | 2026-10-30 | add QMIX training, Highway demo, and CARLA integration guide |
| backup/pre-kickoff-20261129 | c3c98f09aed448673910f24afbd9e25ca54e6792 | 2026-11-22 | (same as main) |
| feat/env-and-vdn | 8132f06ae689cf248e3f9d1271eea1761e92fe39 | 2026-11-05 | test_env: use info['steps'] |
| feat/phase1-core | e044753321beabac79e8078c2050e8fa4d4ce8cc | 2026-11-08 | fix(carla): reward integration init, comfort terms from shared helper |
| feat/teammate-selection | 80ec25569b0803a7d2c8348f6dc9c3ea0c3d0c47 | 2026-11-21 | docs: preserve CARLA validation evidence and branch handoff |
| test/qmix-on-carla | d7d14b6d3115b61a343c3374dedbada15448b66d | 2026-11-08 | test: QMIX CARLA interface check (56-D obs, 24-D state, masks) - interface only, no learning claimed |
| origin (remote root) | c3c98f09aed448673910f24afbd9e25ca54e6792 | 2026-11-22 | (same as main) |
| origin/main | c3c98f09aed448673910f24afbd9e25ca54e6792 | 2026-11-22 | Merge pull request #8 from NOURSHILI-debug/feat/scenario-h1-dense-highway |
| origin/Qmix | 42889f733dcc047021e0a0a9c82c8cc9c33860d0 | 2026-10-30 | add QMIX training, Highway demo, and CARLA integration guide |
| origin/feat/env-and-vdn | 8132f06ae689cf248e3f9d1271eea1761e92fe39 | 2026-11-05 | test_env: use info['steps'] |
| origin/feat/phase1-core | e044753321beabac79e8078c2050e8fa4d4ce8cc | 2026-11-08 | fix(carla): reward integration init, comfort terms from shared helper |
| origin/feat/teammate-selection | 80ec25569b0803a7d2c8348f6dc9c3ea0c3d0c47 | 2026-11-21 | docs: preserve CARLA validation evidence and branch handoff |
| origin/feat/scenario-h1-dense-highway | c3c98f09aed448673910f24afbd9e25ca54e6792 | 2026-11-22 | Merge pull request #8 from NOURSHILI-debug/feat/scenario-h1-dense-highway |
| origin/feat/scenario-suite | cc67970a672108fb257b92f3bc7b993c792235f4 | 2026-11-22 | feat: scenario Stage 2 oracle fix, generic controller, density changes |
| origin/test/qmix-on-carla | d7d14b6d3115b61a343c3374dedbada15448b66d | 2026-11-08 | test: QMIX CARLA interface check (56-D obs, 24-D state, masks) - interface only, no learning claimed |

**Branches with commits NOT on main** (via `git log <b> --not main`; read with `git show`, no checkout):

- `test/qmix-on-carla` (1): d7d14b6|2026-11-08|test: QMIX CARLA interface check (56-D obs, 24-D state, masks) - interface only, no learning claimed
- `origin/test/qmix-on-carla` (1): d7d14b6|2026-11-08|test: QMIX CARLA interface check (56-D obs, 24-D state, masks) - interface only, no learning claimed
- `origin/feat/scenario-suite` (11), merge-base `f56d02b`, latest cc67970|2026-11-22|feat: scenario Stage 2 oracle fix, generic controller, density changes:
  - cc67970|2026-11-22|feat: scenario Stage 2 oracle fix, generic controller, density changes
  - fefdf4a|2026-11-22|docs: record Stage 2 commit hash
  - 88540c0|2026-11-22|feat: fix oracle ranking and extend scenario controller
  - 9d87117|2026-11-22|docs: record Stage 1 diagnosis commit hash
  - 90f6d50|2026-11-22|docs: add Stage 1 scenario diagnosis
  - 41580dd|2026-11-20|docs: finalize batch 1 commit hashes
  - 6446fe1|2026-11-20|docs: report scenario suite batch 1
  - b2ac9d3|2026-11-20|docs: record scenario suite regression results
  - b13019f|2026-11-20|feat: add H2 lane-change scenario
  - 99c6eb7|2026-11-20|feat: add revised H1 forcing scenario
  - 37b92a3|2026-11-20|feat: add shared forcing layer and scenario gates
- All other branches have 0 commits not on main (ancestors/merged).

Changed files vs main for `origin/feat/scenario-suite` (`git diff --name-status main...origin/feat/scenario-suite`, NOT merged): M configs/scenarios.yaml; M docs/SCENARIO_DESIGN.md; M docs/SCENARIO_IMPLEMENTATION_LOG.md; M docs/SCENARIO_PROGRESS.md; M docs/SCENARIO_TEST_REPORT.md; M envs/scenarios/__init__.py; M envs/scenarios/highway_scenarios.py; M tests/test_highway_scenarios.py; A docs/SCENARIO_ARCHITECTURE_AUDIT.md; A docs/SCENARIO_GATE_REPORT.md; A docs/SCENARIO_IMPLEMENTATION_PLAN.md; A docs/SCENARIO_SPEC_FOR_CARLA.md; A docs/g6_diagnosis.md; A scripts/evaluate_scenario_gate.py; A scripts/scripted_policies.py; A tests/test_scenario_suite.py.

---

## 2. results/ and scenario_results/ inventory

**[CARLA / EXPERIMENT RESULT | SMOKE RUN | TRAINING ARTIFACT | HIGHWAY / EXPERIMENT RESULT]** Every folder under `results/` and `scenario_results/`. 96 files under `results`, 3 under `scenario_results`. Numbers copied verbatim; "not available" where a field is absent (e.g. `null`/`NA` in source, or no summary exists). Steps/s not logged anywhere → not available. "steps/s" column omitted where no value exists.

### 2.0 Folder tree (all subfolders)

results (root files + figures): `results/`, `results/figures` (docs only; see §10). Experiment folders:

- `results/milestone7/` (CARLA, 8 JSON)
- `results/milestone8/` + `results/milestone8/figures/` (CARLA, smoke)
- `results/milestone8a/smoke/` + `results/milestone8a/smoke/figures/` (CARLA, smoke)
- `results/milestone8a/validation/` (CARLA, validation)
- `results/milestone9/preflight/m9b_preflight_20261121T093409Z/` (CARLA, preflight; see §3)
- `results/milestone9/readiness_pilot_seed7/`, `results/milestone9/readiness_pilot_seed7_mod/`, `results/milestone9/readiness_pilot_seed7_warm/` (CARLA, M9 paired pilot; failed; untracked on disk)
- `results/qmix_highway/` (HIGHWAY, training artifacts)
- `results/vdn_toy_check/` (empty directory; no files)
- `results/validation/` (CARLA; untracked `environment_manifest.json`)
- `scenario_results/` (HIGHWAY, 3 JSON; see §4)

### 2.1 Milestone 7 — `results/milestone7/`

**[CARLA / EXPERIMENT RESULT]** Purpose per `docs/audit/V2X_INTEGRATION_DECISIONS.md` + file names: V2X range/loss/delay sensitivity on Town03 cluster, selection plumbing validation. Common config (all 8): town=Town03; n_agents=4; spawn_mode=cluster; spawn_cluster_max_distance=45.0; candidate_source=v2x; v2x_broadcasters=cavs_and_background; candidate_observation_range_m=50.0; selection_k=2; selection_seed=42; v2x_seed=7; env_seed=7; decision_steps=30; k=2. Runs=1 episode each (no episode list; `steps` list of 30). Controller used: not recorded in M7 JSON ("not available"). No success/collision/reward/TTC/jerk fields → not available. V2X metrics from `totals`,`summary`. Steps/s not logged.

| file | purpose | comm range_m | packet loss | delay | selection | sent | delivered | dropped_by_range | dropped_by_loss | steps_with_any_delivery | steps_run | per_agent_total_received | per_agent_mean_eligible_candidates | message_age min/max/mean | all_observations_valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `results/milestone7/baseline_nearest_k.json` | baseline | 50.0 | 0.0 | 0 | nearest_k | 360 | 280 | 80 | 0 | 30 | 30 | cav_0=82,cav_1=61,cav_2=79,cav_3=58 | cav_0=2.7333..,cav_1=2.0333..,cav_2=2.6333..,cav_3=1.9333.. | 0/0/0.0 | true |
| `results/milestone7/baseline_random_k.json` | baseline | 50.0 | 0.0 | 0 | random_k | 360 | 280 | 80 | 0 | 30 | 30 | cav_0=82,cav_1=61,cav_2=79,cav_3=58 | cav_0=2.7333..,cav_1=2.0333..,cav_2=2.6333..,cav_3=1.9333.. | 0/0/0.0 | true |
| `results/milestone7/A_range_30m.json` | range=30m | 30.0 | 0.0 | 0 | nearest_k | 360 | 152 | 208 | 0 | 27 | 30 | cav_0=45,cav_1=32,cav_2=49,cav_3=26 | cav_0=1.5,cav_1=1.0666..,cav_2=1.6333..,cav_3=0.8666.. | 0/0/0.0 | true |
| `results/milestone7/B_range_100m.json` | range=100m | 100.0 | 0.0 | 0 | nearest_k | 360 | 360 | 0 | 0 | 30 | 30 | cav_0=90,cav_1=90,cav_2=90,cav_3=90 | cav_0=2.7333..,cav_1=2.0333..,cav_2=2.6333..,cav_3=1.9333.. | 0/0/0.0 | true |
| `results/milestone7/C_loss_10pct.json` | loss=10% | 50.0 | 0.1 | 0 | nearest_k | 360 | 251 | 80 | 29 | 30 | 30 | cav_0=75,cav_1=54,cav_2=69,cav_3=53 | cav_0=2.5,cav_1=1.8,cav_2=2.3,cav_3=1.7666.. | 0/0/0.0 | true |
| `results/milestone7/D_loss_30pct.json` | loss=30% | 50.0 | 0.3 | 0 | nearest_k | 360 | 198 | 80 | 82 | 30 | 30 | cav_0=56,cav_1=46,cav_2=54,cav_3=42 | cav_0=1.8666..,cav_1=1.5333..,cav_2=1.8,cav_3=1.4 | 0/0/0.0 | true |
| `results/milestone7/E_delay_1.json` | delay=1 | 50.0 | 0.0 | 1 | nearest_k | 360 | 274 | 80 | 0 | 29 | 30 | cav_0=80,cav_1=60,cav_2=77,cav_3=57 | cav_0=2.6666..,cav_1=2.0,cav_2=2.5666..,cav_3=1.9 | 1/1/1.0 | true |
| `results/milestone7/F_delay_2.json` | delay=2 | 50.0 | 0.0 | 2 | nearest_k | 360 | 268 | 80 | 0 | 28 | 30 | cav_0=78,cav_1=59,cav_2=75,cav_3=56 | cav_0=2.5666..,cav_1=1.9,cav_2=2.4666..,cav_3=1.8 | 2/2/2.0 | true |

Per-step selection (M7 `steps[].agents`): `eligible_candidate_count`, `selected_count`=2, `missing_slots`=0, `selection_strategy`, `received_ages`. Per-step channel `sent/delivered/dropped_*`. Missing_slots per step not in summary; see per-step arrays. selected ids not aggregated → not available.

### 2.2 Milestone 8 — `results/milestone8/` (CARLA smoke)

**[CARLA / SMOKE RUN]** config `results/milestone8/config.json`: town=Town03; n_agents=4; spawn_mode=cluster; spawn_cluster_max_distance=45.0; candidate_source=v2x; v2x range_m=50.0,delay_steps=0,loss_prob=0.0; selection_k=2; obs_dim=56; steps=20; seed=7; host=localhost;port=2000;tm_port=8000; controller=marl.heuristic_controller.HeuristicController; timestamp_utc=2026-11-20T15:40:03.637743Z. Runs=2 (nearest_k, random_k); `results/milestone8/config.json` lists no selection_modes; runs in `smoke_summary.json`.

| selection_mode | reset_seed | steps_executed | ended | ending_reason | success | collision | off_road | stuck | timeout | team_reward_total | min_ttc | jerk | V2X sent | delivered | dropped_by_range | dropped_by_loss | dropped | mean_age | in_flight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nearest_k | 7 | 20 | false | null | false | false | false | false | false | 0.005268476797080708 | null | null | 240 | 214 | 26 | 0 | 26 | 0.0 | 0 |
| random_k | 7 | 10 | false | null | false | false | false | false | false | -0.1066016699289793 | null | null | 120 | 118 | 2 | 0 | 2 | 0.0 | 0 |

(path `results/milestone8/smoke_summary.json`.) Reset cold-start selection (all 4 agents, both runs): pool_size=0, selected_count=0, missing_slots=2, selected_ids=[null,null], selected_scores=[null,null]; reset V2X sent=0,delivered=0,dropped=0,mean_age=0.0. evidence `results/milestone8/evidence.json`: nearest_k steps_executed=20 vs random_k steps_executed=10 (note inconsistency with smoke_summary nearest_k=20; see §12), all_obs_shape_56/float32/finite/actions_valid/masks_respected/v2x_metadata_populated=true, ending_reason=null. per-step `results/milestone8/per_step_log.csv` (22,390 bytes). min_ttc/jerk null → not available. pool size/selected_count/missing_slots per step in `per_step_log.csv`. steps/s not logged.

### 2.3 Milestone 8A smoke — `results/milestone8a/smoke/` (CARLA smoke)

**[CARLA / SMOKE RUN]** config `.../smoke/config.json`: selection_modes=[nearest_k,random_k]; seeds=[7]; episodes_per_seed=1; max_steps=20; town=Town03;n_agents=4;cluster;45.0;candidate_source=v2x;communication_range_m=50.0;candidate_observation_range_m=50.0;packet_loss=0.0;delay_steps=0;selection_k=2;controller=ObservationHeuristicController;timestamp=2026-11-20T15:25:13.942124Z. Runs=2 (n_episodes=1 each).

Aggregates `results/milestone8a/smoke/aggregate_results.json` — **identical for nearest_k and random_k**:

| metric | nearest_k | random_k |
|---|---|---|
| n_episodes | 1 | 1 |
| success_rate | 0.0 | 0.0 |
| collision_rate | 0.0 | 0.0 |
| goal_reached_rate | 0.0 | 0.0 |
| off_road_rate | 0.0 | 0.0 |
| stuck_rate | 0.0 | 0.0 |
| timeout_rate | 0.0 | 0.0 |
| mean_episode_length | 20.0 | 20.0 |
| mean_team_reward_total | -6.651484704897936 | -6.651484704897936 |
| mean_team_reward_per_step | -0.3325742352448968 | -0.3325742352448968 |
| mean_arrival_step | null | null |
| mean_min_ttc | null | null |
| mean_jerk | null | null |
| mean_v2x_delivery_ratio | 0.8916666666666667 | 0.8916666666666667 |
| mean_pool_size | 2.675 | 2.675 |
| mean_missing_slots | 0.025 | 0.025 |
| all_observations_valid | true | true |

Paired `results/milestone8a/smoke/paired_comparison.json`: base_seed=7,episode_index=0; nearest steps=20 reward=-6.651484704897936; random steps=20 reward=-6.651484704897936; delta_nearest_minus_random steps=0,team_reward_total=0.0,success=0,collision=0. Per-episode `episode_summary.json`,`episode_results.json`,`episode_summary.csv` (`results/milestone8a/smoke/`). steps/s not logged.

### 2.4 Milestone 8A validation — `results/milestone8a/validation/` (CARLA)

**[CARLA / SMOKE RUN]** config `.../validation/config.json`: town=Town03;n_agents=4;cluster;45.0;candidate_source=v2x;range50/loss0/delay0;selection_k=2;selection_modes=[nearest_k,random_k];controller=controllers.observation_heuristic.ObservationHeuristicController;controller_params_identical=true;seed=7;max_steps=30;timestamp=2026-11-20T15:52:03.280036Z. notes (`summary.json`): "Small live validation only; not a safety proof and not a performance comparison." Runs=2.

| selection_mode | seed | max_steps | steps | ended | ending_reason | success | collision | off_road | stuck | timeout | team_reward_total | team_reward_info | min_ttc | jerk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nearest_k | 7 | 30 | 30 | false | null | false | false | false | false | false | -8.729181778628035 | -0.2196745735874285 | null | null |
| random_k | 7 | 30 | 30 | false | null | false | false | false | false | false | -8.729181778628035 | -0.2196745735874285 | null | null |

(`results/milestone8a/validation/summary.json`.) **nearest_k == random_k exactly.** `arrival_steps` per agent goal_reached=false,arrival_step=null. per-step `per_step_log.csv` (74,114 bytes); `episodes.json`. steps/s not logged.

### 2.5 Milestone 9 — `results/milestone9/` (CARLA)

- `results/milestone9/preflight/m9b_preflight_20261121T093409Z/` (CARLA preflight; see §3): no driving metrics; steps=2; max_steps=5. purpose per `meta.scope="bounded_operational_smoke_check_only"`,`not_pilot=true`,`not_m9c=true`,`not_scientific_experiment=true`. Runs/episodes: 2 reset cycles. V2X per-step in `records`. No reward/success/collision metrics → not available. `checksums.json` (sha256 of 5 files), snapshots. steps/s not logged.
- No M9C paired results on disk. `results/milestone9/` otherwise contains readiness pilots below. SCENARIO_SEEDS_DEFAULT in `scripts/milestone9/config.py`=(7,17,27,37,47); `selection_seed_base`=10000; `v2x_seed_base`=20000; controller controllers.observation_heuristic.ObservationHeuristicController; k=2; max_steps=300; 20/5Hz; Town03; cluster45; v2x50/0/0;cavs_and_background; carla_version=0.9.16.

**M9 readiness pilots (untracked on disk; all FAILED, no driving metrics; step_log_count=0; pairs valid_for_analysis=false; no-overwrite layout):**

| experiment | created_utc | strategy_order | selection_seed/v2x_seed (realized) | execution_status | failure_reason (verbatim) | steps executed | pair validation |
|---|---|---|---|---|---|---|---|
| `results/milestone9/readiness_pilot_seed7` | 2026-11-29T11:12:35.137750+00:00 | nearest_k,random_k | selection=443385214, v2x=1735994119, reset=7 (scenario=7) | failed/failed | "AttributeError: module 'logging' has no attribute 'getLogger'" | 0 | valid=false; manifest status=failed; `*_steps.csv` header-only; no metrics |
| `results/milestone9/readiness_pilot_seed7_mod` | 2026-11-29T11:14:47.814997+00:00 | nearest_k,random_k | not available | failed/failed | "RuntimeError: time-out of 30000ms while waiting for the simulator, make sure the simulator is ready and connected to localhost:2000" | 0 | valid=false; no metrics |
| `results/milestone9/readiness_pilot_seed7_warm` | 2026-11-29T11:17:14.665918+00:00 | nearest_k,random_k | not available | failed/failed | nearest_k:"AttributeError: 'Location' object has no attribute 'location'"; random_k:"RuntimeError: time-out of 30000ms while waiting for the simulator, make sure the simulator is ready and connected to localhost:2000" | 0 | valid=false; no metrics |

(config in `results/milestone9/readiness_pilot_seed7/metadata/config.json`: Town03,4,cluster,45.0,v2x,k=2,max_steps=300,20/5,56/6/6,v2x50/0/0,cavs_and_background,scenario_seeds[7,17,27,37,47],selection_seed_base=10000,v2x_seed_base=20000,carla 0.9.16; `pairs_requested`=[{scenario_seed:7,episode_index:0}].) These artifacts are not created by this inspection; preserved unmodified. Not in `git ls-files` (untracked).

### 2.6 `results/validation/` (untracked, pre-existing)

**[CARLA / SMOKE RUN / DOCUMENTATION]** `results/validation/environment_manifest.json` (632 bytes, untracked): timestamp_utc=2026-11-29T10:18:02.222359Z; python=C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe; python_version=3.12.10; carla_module=...v2x-carla312\Lib\site-packages\carla\__init__.py; carla_client_version=f06817e84; carla_server_version=f06817e84; map=Carla/Maps/Town10HD_Opt; rpc_port=2000; tm_port=8000; carla_exe=C:\Users\souro\Downloads\CARLA_Latest\CarlaUE4.exe; git_commit=c3c98f09aed448673910f24afbd9e25ca54e6792; git_branch=main; git_dirty=true; smoke_actor_leak=false. Not created by this inspection.

### 2.7 `results/qmix_highway/` (HIGHWAY training artifacts)

**[HIGHWAY / TRAINING ARTIFACT]** See §5. Files: `highway_learning_curves.png`, `highway_training_metrics.csv`, `qmix_highway.pt`, `qmix_parameter_evolution.csv`, `qmix_parameter_evolution.png`, `training_stability.png`, `vdn_highway.pt`. No separate config JSON; setup in `docs/three_way_results.md`. No MAPPO checkpoint in this folder (raw MAPPO under `results/raw/`, which is not present/gitignored; see §12).

`highway_training_metrics.csv` (61 lines = 1 header + 60 rows; NOTE: this is the committed `42889f7` 30-episode-per-algorithm demo, not the 15,000-step three-way training; see §5/§12): columns `algorithm,episode,seed,epsilon,episode_return,mean_step_reward,collision_steps,collision_rate,mean_speed_mps,episode_steps,episode_duration_s,td_loss,success_rate,min_ttc_s,mean_jerk,v2x_messages_received,v2x_messages_dropped,selected_teammate_ids,unavailable_metrics`. qmix rows=30, vdn rows=30; `success_rate,min_ttc_s,mean_jerk,v2x_messages_received,v2x_messages_dropped,selected_teammate_ids` are `NA` with matching `unavailable_metrics` string; `collision_steps`,`collision_rate`=0.0/1.0. Computed from file (not rounding added): qmix episode_return min=4.079520078212784,max=226.76975692236223,mean=37.33365081752906; vdn min=4.069252600962913,max=260.9914543360139,mean=48.7460309883919; episode_steps min=5,max=300. `qmix_parameter_evolution.csv`: episodes 0–29, columns agent_first_layer_norm,mixer_hyper_w1_norm,mixer_hyper_w2_norm; episodes 0–17 constant 6.497851848602295/6.481924533843994/3.2185440063476562. `qmix_highway.pt` size=603367 bytes; `vdn_highway.pt` size=87685 bytes. (`docs/three_way_results.md` values are a separate, not-committed comparison; see §5.)

### 2.8 `scenario_results/` (HIGHWAY) — see §4

3 files; `h1_h1_moderate_20261120T211123Z.json`, `h1_h1_dense_20261120T211450Z.json`, `h1_h1_mixed_speed_20261120T211926Z.json`. `results/raw/` (gitignored) is NOT present.

### 2.9 Root `results/` non-experiment files (context; not part of runs)

`results/api_carla.txt`, `results/api_toy.txt`, `results/branch_audit_phase1.md`, `results/check_obs.txt`, `results/check_policies.txt`, `results/check_reward.txt`, `results/checkpoint_A.md`, `results/diagnose_stop.txt`, `results/keep_speed.png`, `results/main_audit_for_presentation.md`, `results/qmix_run_guide.md`, `results/repo_audit.md`, `results/test_env.txt`, `results/test_termination.txt`, `results/train_log.txt`, `results/train_log2.txt`, `results/train_log3.txt`, `results/vdn_toy_curve.png`, `results/vdn_toy_log.csv`, plus `results/vdn_toy_check/` (empty). These are logs/docs/artifacts, not summarized numeric experiments; metric content not extracted. `results/vdn_toy_log.csv`=71,413 bytes from `scripts/train_toy.py` (says outputs `results/vdn_toy_log.csv`,`vdn_toy_curve.png`; see `results/vdn_toy_curve.png` §10; `results/vdn_toy_check/` empty).

---

## 3. M9B preflight

**[CARLA / SMOKE RUN]** File `results/milestone9/preflight/m9b_preflight_20261121T093409Z/preflight_report.json`. meta: timestamp_utc=2026-11-21T09:34:10.264379+00:00; script=m9b_preflight_smoke.py; scope="bounded_operational_smoke_check_only"; not_pilot=true; not_m9c=true; not_scientific_experiment=true; args host=localhost port=2000 tm_port=8000 town=Town03 seed=7 steps=2 max_steps=5; completed_utc=2026-11-21T09:34:27.075073+00:00. **errors=[]**. No driving metrics. Evidence type SMOKE RUN, environment CARLA. `checksums.json` sha256 in `results/milestone9/preflight/m9b_preflight_20261121T093409Z/checksums.json`. Script source `scripts/` — note: `scripts/m9b_preflight_smoke.py` referenced by meta.script is **not present in `scripts/`** on main (not available). (Docs `docs/audit/milestone9a_fix.md`, `docs/audit/milestone9a_implementation.md` record M9A/M9B context.)

### Checks A–G (exact status; reset-1 and reset-2 variants where present)

| Check | name | status | key details (verbatim fields) |
|---|---|---|---|
| A | A_connectivity_version_map | **PARTIAL** | server_version=f06817e84; server_version_is_semver=false; client_version_dist=0.9.16; client_version_effective=0.9.16; client_is_0_9_16=true; provenance_note="Client version read from installed dist-info; server reports a build hash (not a semver), so server semver cannot be independently API-verified."; town_requested=Town03; map_name=Carla/Maps/Town03; world synchronous_mode=false,fixed_delta_seconds=null,no_rendering_mode=false,substepping=true,max_substep_delta_time=0.01,max_substeps=10; tm_port=8000; tm_ok=true; tm note="TM settings read-back limited; recorded where API permits"; TM not exposed: synchronous_mode,random_device_seed,global_distance_to_leading_vehicle ("Traffic Manager synchronous mode / random seed have setters but no getters in CARLA 0.9.16; restoration cannot be read back through the Python API."); actor_counts_pre total=85,vehicles=0,traffic_lights=38,sensors=0,walkers=0; partial_reason="connection/map/TM/client 0.9.16 OK; server semver only hash-evidenced" |
| A2 | A2_town_preload_gate | **PASS** | town_requested=Town03; map_name_before_env=Carla/Maps/Town03; requirement="map must already be the target town before CarlaMultiAgentEnv is constructed"; note="target town already loaded; env will skip its own load_world call" |
| B | B_route_spawn_reset1 / reset2 | **PASS** / **PASS** | overall_route_applied=true; per_agent_ok=true; n_agents=4; n_vehicles=4 (both resets) |
| C | C_snapshot_fidelity_reset1 / reset2 | **PASS** / **PASS** | errors_or_gaps=[]; vehicles_sample_len=4; traffic_lights_sample_len=20; note="Empty lists may mean none observed; *_error fields indicate API/capture issues." (both resets) |
| D | D_bounded_stepping | **PASS** | steps_executed=2; records step_index=1,2 steps_env=1,2 terminated_any=false truncated_any=false has_v2x=true has_team_reward=true |
| E | E_cleanup_reset1 / reset2 | **PARTIAL** / **PARTIAL** | close_error=null; residual_project_actor_ids=[]; post world settings unchanged; tm read-back not exposed; TM restoration cannot be read back |
| F | F_sequential_isolation_probe_observational | **PARTIAL** | notes="Observational comparison only; not proof of simulator isolation."; map both Carla/Maps/Town03; world_settings_equal_core=true; weather_equal=true; actor_counts equal (total=89,vehicles=4,traffic_lights=38,sensors=0,walkers=0); traffic_light_states_equal=true; vehicle_ids_1=[141,142,143,144], vehicle_ids_2=[152,151,150,149], vehicle_ids_equal=false; controlled_spawn_positions_equal=true; controlled_agents abs_delta_m dx=0.0,dy=0.0,dz=0.0; route_len 31/31; route_applied 1&2=true; destinations equal; tm_readback_available=false; conclusion="observational_only_not_proof_of_isolation" |
| G | G_persistence_reporting | **PASS** | out_dir=...m9b_preflight_20261121T093409Z; note="artifacts written to new unique output dir; no existing milestone results targeted"; earlier_check_failures_present=false |

### Stated limitations (verbatim quotes from preflight_report.json)

- A: "...server reports a build hash (not a semver), so server semver cannot be independently API-verified."
- TM: "TM settings read-back limited; recorded where API permits" / "Traffic Manager synchronous mode / random seed have setters but no getters in CARLA 0.9.16; restoration cannot be read back through the Python API."
- C: "Empty lists may mean none observed; *_error fields indicate API/capture issues."
- F: "Observational comparison only; not proof of simulator isolation." / conclusion "observational_only_not_proof_of_isolation". vehicle_ids_equal=false; only `vehicle_ids_1`/`vehicle_ids_2` differ; controlled agents equal.
- meta scope flags: not_pilot, not_m9c, not_scientific_experiment.
- errors=[] (no errors).

---

## 4. Scenarios

**[HIGHWAY]** Main-branch scenario suite is highway-env only. `configs/scenarios.yaml`, `envs/scenarios/highway_scenarios.py`, `envs/scenarios/__init__.py`, `docs/SCENARIO_*.md`, `docs/H1_SCENARIO_EVALUATION_REPORT.md`, `scenario_results/*.json`, `scripts/evaluate_h1_scenarios.py`. CARLA scenario work is only on unmerged `origin/feat/scenario-suite` (see §4.6, read via `git show`, not checked out) which adds `docs/SCENARIO_SPEC_FOR_CARLA.md`. No CARLA scenario results in repo.

### 4.1 `configs/scenarios.yaml` (all profiles; version=1)

**[HIGHWAY / SOURCE CODE / DOCUMENTATION]** On main, `configs/scenarios.yaml` (1,211 bytes) has `version: 1` and `profiles:`. Three profiles; all `scenario_id`, `lanes_count=4`, `duration_s=60.0`, `cav.lanes=[0,1,2,3]`, start `cav.speed_mps`, `speeds_mps`; native road `highway-v0`, four lanes, 10000 m straight lanes; 5 Hz; 60 s/300-step; `scenario` requires `obs_layout="contract56"` (`envs/scenarios/highway_scenarios.py`, `docs/SCENARIO_DESIGN.md`).

| profile | background_vehicles | vehicles_density | spacing_m | spacing_jitter_m | speeds_mps | cav start_x_m | cav speed_mps |
|---|---|---|---|---|---|---|---|
| `h1_moderate` | 12 | 3.0 | 24.0 | 0.75 | mode=uniform min=20.0 max=25.0 | [80.0,80.0,80.0,80.0] | 22.0 |
| `h1_dense` | 20 | 4.0 | 15.0 | 0.5 | mode=uniform min=18.0 max=25.0 | [100.0,100.0,100.0,100.0] | 22.0 |
| `h1_mixed_speed` | 17 | 3.5 | 19.0 | 0.5 | mode=groups [15-18,21-23,26-28] (groups min/max 15.0/18.0,21.0/23.0,26.0/28.0) | [90.0,90.0,90.0,90.0] | 21.5 |

`h1_mixed_speed` speed groups assigned by `index*len(groups)/count`. `MIN_BACKGROUND_VEHICLES=12`,`AGENT_COUNT=4`,`HIGHWAY_LANES=4`,`MIN_SAFE_CLEARANCE_M=8.0`,`SCENARIO_CONFIG_PATH`. `vehicles_density` set in native config; scenario spawn, not native spawner, determines actual counts/gaps. `spacing_m - 2*jitter >= 8m` validation. Background x offsets alternate (1,-1,2,-2,...); speeds sorted with x. RNG `road.np_random`. Pre-change no-scenario baseline `tests/data/highway_no_scenario_baseline.json` (excludes `per_agent.*.native_info.action`; unseeded `action_space.sample()`). `configs/env.yaml`,`configs/eval.yaml`,`configs/train.yaml` empty; `envs/scenarios/__init__.py` exports profiles.

### 4.2 `envs/scenarios/*`

**[HIGHWAY / SOURCE CODE]** `envs/scenarios/highway_scenarios.py` (11,154 bytes; `ScenarioProfile`,`SpeedDistribution`, `parse_profile`, `load_profile`,`load_scenario`, `apply_profile`,`install`, native `_create_vehicles` hook, `scenario_id` in info; `envs/scenarios/__init__.py` exports). `envs/scenarios/__pycache__/highway_scenarios.cpython-312.pyc` (15,568 bytes, generated). `envs/highway_env.py` optional `scenario` arg. No CARLA scenario provider on main.

### 4.3 docs/SCENARIO_*.md + H1 report (main) — verbatim facts

**[HIGHWAY / DOCUMENTATION]** Four main scenario docs + H1 report + scenario results; dates 2026-11-23 mtimes. `docs/SCENARIO_DESIGN.md`, `docs/SCENARIO_IMPLEMENTATION_LOG.md`, `docs/SCENARIO_TEST_REPORT.md`, `docs/SCENARIO_PROGRESS.md`, `docs/H1_SCENARIO_EVALUATION_REPORT.md`.

**Design.** "A profile counts as useful only if keep-speed fails; current scripted measurements show that all three implemented H1 profiles still let keep-speed survive, so none is yet a cooperation benchmark." Four CAVs `cav_0..cav_3`. (`docs/SCENARIO_DESIGN.md`.)

**Gates (main H1).** H1 has **no formal G1–G6** on main. `docs/H1_SCENARIO_EVALUATION_REPORT.md` **Keep-speed gate**: "A profile counts as useful only if keep-speed fails"; each of `h1_moderate`,`h1_dense`,`h1_mixed_speed`: "keep-speed survived: 10/10 episodes reached 300 steps, 0 collision episodes ... **Fails the usefulness gate.**" "None of the implemented profiles forces cooperation. They must not be described as cooperation or teammate-selection benchmarks." **Relevance check** (evaluation-only, unapproved): "nearest valid candidate by Euclidean distance versus candidate with lowest TTC, where TTC = longitudinal gap / positive closing speed for candidates in the ego lane or target lane, capped at 10 s; nearest is the fallback when no candidate closes. **'Most relevant = lowest TTC' needs approval.**" Goal completion "N/A (highway-env has no goal)". "No VDN/QMIX/MAPPO runs were performed; no learner performance or research hypothesis is validated here." Readiness: "technically ready as a contract/spawn harness, but not ready as the benchmark baseline for H2". "Smallest proposed change (not implemented, needs approval)".

**Per-scenario numbers (main H1; exact).** Seeds 100–109 (development-only); policies `keep_speed`,`random`,`accelerate`; 10 episodes per policy per profile=90 total; max_steps=300; 5 Hz; 60 s; 4 CAVs; contract56; candidate block (6,6); 50 m candidate range; six actions 0-5; masks (6,); hardware "CPU-only i3 laptop; Windows 11; Python 3.13.5; Intel64 Family 6 Model 126 Stepping 5; single process; OMP_NUM_THREADS=1; MKL_NUM_THREADS=1". Code commit recorded `docs/H1...`="665b6b4" but raw JSON `metadata.git_sha`="5d17e37c9d960690444732bf23811a56c75cdee0" (see §12).

Measured initial density (n=10; from `docs/H1_SCENARIO_EVALUATION_REPORT.md`): h1_moderate bg=12.0 gap 23.941m min 23.105 speed-spread 4.235m/s; h1_dense bg=20.0 gap 15.005m min 14.310 spread 6.507; h1_mixed_speed bg=17.0 gap 18.992m min 18.337 spread 12.044.

Per-seed tables (keep steps=300,col=0 for all keep seeds; random/accel col=1) are in `docs/H1_SCENARIO_EVALUATION_REPORT.md`. Aggregate (n=10; mean,std; verbatim from `scenario_results/*.json` `summary`; `docs` renders rounded but raw JSON has full precision):

### 4.4 scenario_results/*.json exact summary (HIGHWAY / EXPERIMENT RESULT)

| profile | policy | episodes | exceptions | init_failures | collision_episodes | terminated | truncated | padding_ok | masks_ok | invalid_actions | steps_mean | steps_std | return_team_mean | return_team_std | min_ttc_mean | min_ttc_std | near_collision_steps_mean | near_collision_steps_std | mean_cav_speed_mps_mean | candidate_occupancy_mean_mean | valid_candidates_mean_mean | relevance_differ_fraction_mean | relevance_differ_fraction_std | max_crashed_agents_mean | collision_steps_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| h1_moderate | keep_speed | 10 | 0 | 0 | 0 | 0 | 10 | 10 | 10 | 0 | 300.0 | 0.0 | 197.69822560876796 | 0.5314754696373326 | 6.400359737785995 | 0.6525949819025354 | 0.0 | 0.0 | 19.922158383757754 | 5.037916666666666 | 6.09525 | 0.11641666666666668 | 0.025938094036035534 | 0.0 | 0.0 |
| h1_moderate | random | 10 | 0 | 0 | 10 | 10 | 0 | 10 | 10 | 0 | 2.3 | 0.7810249675906654 | -16.042789706477187 | 1.7291482534455866 | 7.6162152310325455 | 2.3068295231268325 | 0.0 | 0.0 | 20.630044080127824 | 6.0 | 14.35625 | 0.5979166666666667 | 0.13045393503711059 | 2.3 | 1.0 |
| h1_moderate | accelerate | 10 | 0 | 0 | 10 | 10 | 0 | 10 | 10 | 0 | 11.1 | 0.3 | -9.503040444096301 | 1.2995762902212769 | 0.055407351455665235 | 0.05004062014772337 | 9.3 | 0.45825756949558394 | 27.794580627768898 | 6.0 | 14.966477272727271 | 0.9954545454545455 | 0.009090909090909084 | 1.4 | 1.0 |
| h1_dense | keep_speed | 10 | 0 | 0 | 0 | 0 | 10 | 10 | 10 | 0 | 300.0 | 0.0 | 181.96489468027812 | 3.0717728652731995 | 8.9201023565068 | 1.7821762168944126 | 0.0 | 0.0 | 18.864109927144973 | 5.650916666666666 | 7.772166666666668 | 0.3140833333333334 | 0.09974443036525342 | 0.0 | 0.0 |
| h1_dense | random | 10 | 0 | 0 | 10 | 10 | 0 | 10 | 10 | 0 | 2.3 | 0.7810249675906654 | -17.12071825335726 | 2.948315206176812 | 4.85172335546058 | 2.605135655846888 | 0.6 | 1.0198039027185568 | 19.748939960522442 | 6.0 | 22.91875 | 0.6020833333333334 | 0.27988868074845596 | 2.5 | 1.0 |
| h1_dense | accelerate | 10 | 0 | 0 | 10 | 10 | 0 | 10 | 10 | 0 | 6.2 | 0.39999999999999997 | -13.785625574265856 | 2.021327704532413 | 0.02923557905351834 | 0.030224465757803708 | 6.0 | 0.0 | 26.43383676524771 | 6.0 | 23.0 | 0.9916666666666668 | 0.016666666666666653 | 1.7 | 1.0 |
| h1_mixed_speed | keep_speed | 10 | 0 | 0 | 0 | 0 | 10 | 10 | 10 | 0 | 300.0 | 0.0 | 195.66944951642432 | 0.24051327913387022 | 6.519893893716507 | 0.5643279420603644 | 0.0 | 0.0 | 19.806309177763197 | 4.88475 | 6.008666666666667 | 0.026250000000000002 | 0.004318082136010539 | 0.0 | 0.0 |
| h1_mixed_speed | random | 10 | 0 | 0 | 10 | 10 | 0 | 10 | 10 | 0 | 2.3 | 0.7810249675906654 | -16.120574033471918 | 1.7373792186396808 | 7.800438535746162 | 1.5624784497157038 | 0.0 | 0.0 | 20.128546375525843 | 6.0 | 19.0 | 0.6208333333333333 | 0.18205043562461232 | 2.3 | 1.0 |
| h1_mixed_speed | accelerate | 10 | 0 | 0 | 10 | 10 | 0 | 10 | 10 | 0 | 8.8 | 0.4 | -10.580794909403341 | 0.0822650963355832 | 0.05866467453141934 | 0.06415718018811567 | 7.8 | 0.39999999999999997 | 27.15051338776226 | 6.0 | 17.11354166666667 | 1.0 | 0.0 | 1.0 | 1.0 |

(File names + metadata: `scenario_results/h1_h1_moderate_20261120T211123Z.json`, `h1_h1_dense_20261120T211450Z.json`, `h1_h1_mixed_speed_20261120T211926Z.json`; metadata profile,policies=[keep_speed,random,accelerate],seeds 100-109,max_steps=300,git_sha=5d17e37c9d960690444732bf23811a56c75cdee0,timestamps 2026-11-20T21:11:23/21:14:50/21:19:26Z,platform=Windows-11-10.0.22631-SP0,processor="Intel64 Family 6 Model 126 Stepping 5, GenuineIntel",python=3.13.5,hardware_note="CPU-only i3 laptop; single process, single thread".) `return_mean_agent_sum_*` equals `return_team_*` in this case. Per-episode arrays in `per_policy`. `goal_completion`=N/A; no V2X teammate-selection runs here; `results/raw/scenarios` (gitignored) not present.

### 4.5 scripts/evaluate_h1_scenarios.py

**[HIGHWAY / SOURCE CODE]** (13,844 bytes) Builds three scripted policies `keep_speed`,`random`,`accelerate`; `--profile`; `--seeds` default 100-109; `--max-steps` default 300; writes `scenario_results/h1_<profile>_<ts>.json`; `OMP_NUM_THREADS`,`MKL_NUM_THREADS`; records `relevance_differ_fraction`; reverse-maps `env._vehicle_ids`. (No CARLA; no learner.) Relevance vs lowest-TTC unapproved. `scripts/scripted_policies.py` exists only on `origin/feat/scenario-suite`, not main.

### 4.6 origin/feat/scenario-suite (NOT merged; read via git show; no checkout)

**[HIGHWAY / SOURCE CODE / DOCUMENTATION]** 11 commits not on main (merge-base f56d02b); adds H2 + revised H1 forcing + gates. No results JSON committed (`results/raw/scenarios` gitignored; not present). HIGHWAY only; `docs/SCENARIO_SPEC_FOR_CARLA.md` is a spec, no CARLA results. `h1_dense` unchanged reference.

Changed config `configs/scenarios.yaml` on branch adds profiles. **h1_forcing**: `background_vehicles`... iteration-1=28/14m; iteration-2=48 vehicles/10m (branch progress); `h2_lane_change` iteration-1=32/13m; iteration-2=54 vehicles/9m. Gate `G5_HEADROOM_THRESHOLD=0.05`.

**Gates defined (branch `scripts/evaluate_scenario_gate.py`, `docs/SCENARIO_GATE_REPORT.md`, `docs/g6_diagnosis.md`):** seeds 100-109 (10/condition); horizon 300/60s@5Hz; conditions `keep_speed:all6`,`random:all6`,`accelerate:all6`,`competent:all6`,`competent+none`,`+nearest2`,`+random2`,`+oracle2`. Fixed numbering G1–G6 (note Stage-1 renumbering: earlier G3→G4, earlier G4 folded→G2, earlier G5→G5, earlier G6 VOI→**G3 Information value**, added **G6 Repeatability**):

- **G1** keep-speed collision rate >= 0.50
- **G2** competent collision-free 300-step rate >= 0.80
- **G3** (Information value; renumbered) oracle k=2 >= 15 pp below nearest k=2; 95% bootstrap (2000-sample) paired diff excludes zero; k=0 worse than k=6
- **G4** no unavoidable reset collisions / fair start (random median survival >= 5 steps)
- **G5** top-2 miss on hazard agent-steps > 0.05
- **G6** repeatability 20/20 doubled seeds hash-equal (also earlier wording "oracle_collision < nearest_collision and none_collision > all6_collision"; fixed numbering uses G3 for VOI)

**Branch batch-1 results (`docs/SCENARIO_GATE_REPORT.md` on branch; raw gitignored not present):**

| gate | threshold | h1_forcing verdict | h1_forcing | h2_lane_change verdict | h2_lane_change |
|---|---|---|---|---|---|
| G1 | keep-speed collision rate >=0.50 | PASS | 1.00 | PASS | 1.00 |
| G2 | competent collision-free 300-step >=0.80 | PASS | 0.90 (seed101 failed) | PASS | 1.00 |
| G3 | VOI oracle | **FAIL** | none 1.00,nearest2 1.00,random2 1.00,oracle2 1.00,all6 0.10 | **FAIL** | none 1.00,nearest2 1.00,random2 1.00,oracle2 1.00,all6 0.00 |
| G4 | fair start random median survival>=5 | PASS | 8.0 | PASS | 7.5 |
| G5 | top-2 miss >0.05 | PASS | 0.777 (1333 hazard agent-steps; fallback 0.503) | PASS | 0.697 (895 hazard agent-steps; fallback 0.491) |
| G6 (repeatability) / G6-old | repeatability / oracle<nearest & none>all6 | n/a | PASS 20/20 (Stage1) | n/a | PASS 20/20 |

h1_forcing G1 collisions `[1,1,1,1,1,1,1,1,1,1]`; G2 `[1,0,1,1,1,1,1,1,1,1]`; G3 random survival `[4,7,8,7,8,18,9,6,8,20]`; G4 init 0. h2 G1 all1; G2 all1; G3 `[4,7,8,6,10,2,9,6,8,16]`. "No further tuning was applied after the measured G6 failures." Branch final: "H1 and H2 pass G1-G5 and fail G6; neither is a fully validated V2O selection benchmark."

**Stage-1 diagnosis (`docs/g6_diagnosis.md`, branch, design seeds 100-109):** pool means 4.22–4.83 vehicles, <6 candidates on 65.2–75.6% of CAV-steps; per-CAV table (h1_forcing cav_0 pool4.497 lt6 0.731 visible3.977; cav_1 4.828/0.652/4.205; cav_2 4.620/0.733/4.165; cav_3 4.732/0.663/3.919; h2 cav_0 4.268/0.756/4.039; cav_1 4.336/0.729/4.175; cav_2 4.663/0.728/4.354; cav_3 4.220/0.722/3.909); headroom miss share 0.777/0.697; brake lead 2.111s (slow_blocker) 19.254–23.147s (scheduled_hazard); "all visible margins exceed the 0.4 s decision-plus-latency allowance"; determinism 20/20; "53-55% of the steps where oracle differs from nearest have a top-1 candidate more than 5.25 m from the ego lane". **Stage-2 note (branch):** `_oracle_ranks` fixed to rank only approved ego-lane+target-lane TTC; new test `test_oracle_selects_target_lane_hazard_outside_two_nearest` first failed `assert 1 == 2` then passed; Stage-1 oracle2 numbers "must not be read as valid Stage 2 G3 results". **Stage-2 status (branch):** iteration1 pool83.9%/77.9% h1/h2; iteration2 pool83.9%/87.8%; "Full G3/G5 and full validation gates were not completed... exceeded one-process under-five-minute budget. No Stage 3 confirmation run was started; both scenarios remain unvalidated." `scripts/scripted_policies.py` thresholds TTC_WARNING_S=3,TTC_BRAKE_S=1.5,SAFE_LANE_GAP_M=12,CLEAR_AHEAD_M=35,MAX_TTC_S=10,MIN_LANE_CHANGE_VALID_ROWS=3. Regression on branch reported `207 passed, 4 skipped, 33 deselected`, `34 passed`,`36 passed`,`36 passed`. (Branch claims; not re-run here.)

### 4.7 Scenario test report (main) verbatim results

**[HIGHWAY / UNIT TEST / DOCUMENTATION]** `docs/SCENARIO_TEST_REPORT.md`: `tests/test_highway_scenarios.py` "19 passed" (`python -m pytest tests/test_highway_scenarios.py -q` → `19 passed in 32.23s`); `test_contract -k highway` → `5 passed, 4 skipped, 18 deselected`; `CONTRACT_STRICT=1` → `9 passed, 18 deselected`; `test_reward` → `20 passed`; `test_highway_adapter` → `16 passed`; `pytest tests -k "not carla and not toy" -q` → `192 passed, 4 skipped, 33 deselected in 89.43s`; "Failures: none. Skips are expected strict-mode or unavailable-environment skips." Env "Windows, Python 3.13.5, pytest 9.2.0, highway-env 1.12.1, CPU-only i3 laptop. No CARLA server was used." Current test file `tests/test_highway_scenarios.py` has 11 `def test_` + 4 `@pytest.mark.parametrize`; **not collected in this inspection env (gymnasium absent; §7)**. Unresolved: "keep-speed gate still passes on all H1 profiles; relevance definition needs approval; no learner validation was run." No-scenario bitwise baseline + reward equality (excludes unseeded reset action field).

### 4.8 Limitations verbatim (scenarios)

- `docs/SCENARIO_DESIGN.md`: "Keep-speed currently survives every H1 profile; H1 is not a selection benchmark as implemented." / "V2X channel, grouping/Top-K=2, reward changes, H2, merge, intersection and roundabout scenarios are not implemented here." / "No learner performance is validated." / "Planned next step (not started): evaluate the smallest blocking-lead change that would make keep-speed fail, after approval."
- `docs/H1_SCENARIO_EVALUATION_REPORT.md`: "None of the implemented profiles forces cooperation... not ready as the benchmark baseline for H2... H2 work should wait for approval." / "No evidence here that denser traffic improves cooperative learning." / "Random and accelerate policies crashed quickly... not that cooperation is required." / "**'Most relevant = lowest TTC' needs approval.**"
- `docs/SCENARIO_IMPLEMENTATION_LOG.md`: "Keep-speed was not forced to fail; this is reported as an unresolved gate... Lowest-TTC relevance is evaluation-only and remains unapproved." / "`vehicles_density` is set in native config but the scenario spawn... determines actual counts and gaps."

---

## 5. Highway MARL

**[HIGHWAY / TRAINING ARTIFACT / EXPERIMENT RESULT / DOCUMENTATION]** `results/qmix_highway/*` + `docs/three_way_results.md`. NOT CARLA. Distinct from §4 H1 scenarios and from CARLA teammate-selection. Two artifacts in this repo:

### 5.A `results/qmix_highway/` committed demo (commit `42889f7`, no separate config JSON; no raw logs)

Files + sizes (bytes): `highway_learning_curves.png`=227059; `highway_training_metrics.csv`=13692; `qmix_highway.pt`=603367; `qmix_parameter_evolution.csv`=1826; `qmix_parameter_evolution.png`=39362; `training_stability.png`=48239; `vdn_highway.pt`=87685. Metrics table in §2.7. 61-line CSV; 30 qmix + 30 vdn episodes; NA metrics. No MAPPO checkpoint. Trained demo defaults from `scripts/train_qmix_highway.py` (15_000 total-steps, seeds (0,1,2), eval-interval 3000, replay 5000, warmup 1000, batch128, hidden128, mixing32, hypernet64, lr3e-4, gamma0.99, tau0.01, reward-scale0.1, epsilon-end0.05, epsilon-fraction0.7, contract56, duration60, background-vehicles **0** default, torch-threads **1** default; NOTE these 30-row artifacts are not evidence the 15k-step comparison config; see §12). `scripts/demo_qmix_highway.py` loads `results/qmix_highway/qmix_highway.pt`, seed42 default, steps300, background-vehicles0, `QMIX.from_checkpoint`, agent `cav_0..cav_3`, obs_dim/state_dim checks (state_dim=20 for 4×5 highway). `scripts/train_qmix_highway.py` writes `metrics.csv`,`resume.pt`, `results/qmix_highway` outputs; `scripts/train_mappo_highway.py` analogous. `scripts/train_toy.py` → `results/vdn_toy_log.csv`,`vdn_toy_curve.png`. No `results/raw/`.

### 5.B `docs/three_way_results.md` — NOTE: tables reference NOT-committed raw `results/raw/`; raw metrics/checkpoints/held-out rows "are ignored by git under results/raw/" and are **not present** in repo; `results/raw/...` files not available here.

Title: "Three-way comparison: QMIX vs VDN vs MAPPO (preliminary)". Generation date 2026-11-15. "Everything here is preliminary... single highway scenario, not CARLA, and the held-out data are greedy deterministic evaluations of the final checkpoints on seeds 9001-9030." Figures `docs/figures/heldout_summary.png`,`action_histogram.png`,`cost.png`,`results/raw/plots/*` (not committed); figure titles carry PRELIMINARY, layout, seeds, budget, date. Reproduction `python scripts/plot_comparison.py --input results/raw/comparison --eval results/raw/eval/heldout_episodes.csv --output results/raw/plots`. Source tables `results/raw/eval/{summary,paired_differences,reference_comparison,collapse_check,heldout_episodes}.csv` (420 held-out episodes; not present). Training metadata `results/raw/comparison/run_metadata.json`,`run_metadata_mappo.json` (not present).

**Setup / exact config (from `docs/three_way_results.md`, verbatim):**

| item | value |
|---|---|
| Observation layout | `contract56`, `obs_dim=56`, `state_dim=20` |
| Actions | 6 discrete (`a0`..`a5`) |
| Scenario | Highway, duration 60 s (300 steps max per episode), density 3.0, **12 background vehicles** |
| Training budget | 15,000 env steps per seed |
| Evaluation during training | every 3,000 steps on fixed seeds 7001-7003 |
| Held-out test seeds | 9001-9030 (30 episodes per checkpoint) |
| QMIX/VDN train seeds | 0,1,2 |
| MAPPO train seeds | 0,1,2,3,4 |
| Device | CPU, 2 PyTorch threads |
| QMIX/VDN learner | replay 5000, batch 128, hidden 128, mixing 32, hypernet 64 |
| QMIX/VDN optimisation | lr 3e-4, gamma 0.99, tau 0.01, epsilon end 0.05, `double_q=False`, `state_norm=False`, `reward_scale=0.1` |
| MAPPO learner | rollout 1024, 4 PPO epochs, minibatch 256, clip 0.2, gamma 0.99, GAE lambda 0.95, lr 3e-4, entropy 0.01, grad clip 0.5, hidden 128, `reward_scale=0.1`, `state_norm=False` |
| Logged return | Unscaled team return (comparable across QMIX/VDN/MAPPO) |

**Code defaults** (`scripts/train_qmix_highway.py`, `scripts/train_mappo_highway.py`, read-only; note inconsistencies §12): `--total-steps 15000`, `--seeds (0,1,2)`, `--eval-interval 3000`, `--replay-capacity 5000`, `--warmup 1000`, `--batch-size 128`, `--hidden-dim 128`, `--mixing-dim 32`, `--hypernet-dim 64`, `--learning-rate 3e-4`, `--gamma 0.99`, `--tau 0.01`, `--reward-scale 0.1`, `--epsilon-end 0.05`, `--epsilon-fraction 0.7`, `--background-vehicles 0`(doc says 12), `--torch-threads 1`(doc says 2), MAPPO `--rollout-steps 1024`,`--ppo-epochs 4`,`--minibatch-size 256`,`--clip-ratio 0.2`,`--gae-lambda 0.95`,`--entropy-coef 0.01`,`--value-coef 0.5`,`--max-grad-norm 0.5`. No fixed `--test-seeds` default; doc states 9001-9030.

**Metrics (means over held-out test episodes; 95% interval = seed-level bootstrap over training seeds; references single deterministic rollouts, no interval):**

| Group | Seeds | Episodes | Return | Collision | Length | Mean speed | Min TTC | Jerk |
|---|---|---|---:|---:|---:|---:|---:|---:|
| QMIX | 0-2 | 90 | -63.32 [-95.35, -33.62] | 0.956 [0.867, 1.000] | 47.2 [19.9, 71.5] | 16.76 [16.11, 17.55] | 1.42 [1.31, 1.57] | 18.02 [17.57, 18.38] |
| VDN | 0-2 | 90 | -118.95 [-153.16, -75.18] | 0.556 [0.367, 0.700] | 159.0 [123.5, 210.0] | 16.79 [16.12, 17.77] | 1.26 [1.12, 1.39] | 14.76 [12.23, 17.15] |
| MAPPO (paired 0-2) | 0-2 | 90 | 59.20 [-12.17, 199.74] | 0.678 [0.033, 1.000] | 100.1 [3.7, 290.3] | 24.02 [21.26, 27.23] | 1.35 [0.076, 3.887] | 2.94 [0.223, 4.897] |
| MAPPO (all 0-4, supplementary) | 0-4 | 150 | 73.21 [-11.29, 157.80] | 0.613 [0.227, 1.000] | 119.2 [4.9, 233.5] | 23.85 [21.73, 25.98] | 1.60 [0.075, 3.126] | 2.744 [0.919, 4.570] |
| Random | - | 30 | -21.40 | 1.000 | 9.5 | 19.45 | 1.358 | 16.44 |
| Keep-speed | - | 30 | 199.74 | 0.033 | 290.3 | 21.26 | 3.887 | 0.223 |
| Accelerate | - | 30 | -12.17 | 1.000 | 3.7 | 27.23 | 0.076 | 4.897 |

**Action shares a0..a5:**

| Group | a0 | a1 | a2 | a3 | a4 | a5 |
|---|---|---|---|---|---|---|
| QMIX | 0.227 | 0.199 | 0.189 | 0.233 | 0.073 | 0.079 |
| VDN | 0.238 | 0.220 | 0.314 | 0.168 | 0.031 | 0.030 |
| MAPPO (0-2) | 0.966 | 0.018 | 0.015 | 0.000 | 0.000 | 0.000 |
| MAPPO (0-4) | 0.976 | 0.016 | 0.008 | 0.000 | 0.000 | 0.000 |
| Random | 0.180 | 0.186 | 0.184 | 0.186 | 0.132 | 0.133 |
| Keep-speed | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Accelerate | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |

**MAPPO per-seed:** seed0 Return -12.17 Coll1.000 Len3.7 Speed27.23 TTC0.076 Jerk4.897 a0=0.000; seed1 199.74 0.033 290.3 21.26 3.887 0.223 a0=1.000; seed2 -9.97 1.000 6.4 23.58 0.083 3.701 a0=0.000; seed3 -11.29 1.000 5.4 25.92 0.067 4.678 a0=0.244; seed4 199.74 0.033 290.3 21.26 3.887 0.223 a0=1.000. `docs/three_way_results.md`.

**Paired differences over seeds 0-2 (left minus right; 95% bootstrap CI over 3 paired seed means):**

| Metric | QMIX - VDN | MAPPO - VDN | MAPPO - QMIX |
|---|---|---|---|
| Return | +55.63 [14.19, 119.54] | +178.15 [65.21, 328.26] | +122.52 [21.45, 295.09] |
| Collision | +0.400 [0.300, 0.500] | +0.122 [-0.333, 0.400] | -0.278 [-0.833, 0.000] |
| Length | -111.87 [-138.50, -93.53] | -58.92 [-137.17, 80.23] | +52.94 [-43.63, 218.73] |
| Mean speed | -0.026 [-1.156, 1.432] | +7.236 [3.491, 11.111] | +7.262 [4.647, 9.679] |
| Min TTC | +0.163 [-0.075, 0.304] | +0.090 [-1.183, 2.501] | -0.073 [-1.487, 2.576] |
| Jerk | +3.263 [1.231, 5.894] | -11.818 [-14.680, -8.524] | -15.081 [-17.344, -13.481] |

**Reference differences (paired MAPPO 0-2 + 30 test seeds):** QMIX vs random -41.92 [-58.84,-27.14] return / collision -0.044[-0.089,-0.011]; VDN vs random -97.55[-119.25,-76.72]/-0.444[-0.533,-0.356]; MAPPO vs random +80.60[74.01,85.77]/-0.322[-0.333,-0.300]; QMIX vs keep-speed -263.06[-288.41,-235.60]/+0.922[0.844,0.978]; VDN vs keep-speed -318.69[-342.75,-294.17]/+0.522[0.389,0.633]; MAPPO vs keep-speed -140.54[-149.18,-127.98]/+0.644[0.600,0.667].

**Collapse flags (`results/raw/eval/collapse_check.csv`, not present; quoted):** MAPPO seed1 & seed4 `collapsed_to_keep_speed=1`, a0=1.000, return 199.7367, collision 0.0333, length 290.267, mean speed 21.263, min TTC 3.887, jerk 0.223; MAPPO seeds0/2/3 not collapsed; no QMIX/VDN seed collapsed (largest a0=0.410 VDN seed2); QMIX a0 max0.410; MAPPO all-5 a0=0.976.

**Honest reading / Limitations (verbatim `docs/three_way_results.md`):** see §11. "No goal or success metric... trivial survival optimum... only MAPPO beats the random reference on return. No learner beats keep-speed on return or collision. We do not declare a winner." QMIX vs VDN "not a safety win."

---

## 6. Architecture facts

**[CARLA-FREE / SOURCE CODE]** Line counts = `count('\n')+1`; module docstrings + key classes/functions + uppercase constants; paired test file with `def test_` count. (Actual collected counts in this env unavailable; see §7.) `grouping/*`, `controllers/*`, `marl/*` are CARLA-free; `envs/carla_env.py` imports `carla` (CARLA); `envs/obs_builder.py`,`reward`,`termination`,`safety`,`metrics`,`v2x_channel`,`v2x_adapter` are simulator-independent.

### envs/carla_env.py — **CARLA / SOURCE CODE**

- **Purpose:** "CARLA multi-agent env (env spec v1, contract in envs/base.py)." 1,529 lines. Single class `CarlaMultiAgentEnv(MultiAgentEnv)`. No module-level functions.
- **Constants:** N_AGENTS=4; M_CANDIDATES=6; OBS_DIM=OBSERVATION_DIM(56); N_ACTIONS=6; SIM_DT=0.05; TICKS_PER_STEP=int(DECISION_DT_SECONDS/SIM_DT)(4); MAX_STEPS=300; ROUTE_STEP_M=5.0; ROUTE_LENGTH_M=150.0; GOAL_RADIUS=8.0; GOAL_MARGIN=15.0; GOAL_RADIUS_M=GOAL_RADIUS; ROUTE_START_TOLERANCE_M=3.0; STUCK_SPEED_MS=0.5; STUCK_STEPS=50; STUCK_GRACE_STEPS=25; CRUISE_SPEED_MPS=9.0; SPEED_STEP_MPS=2.0. Actions `KEEP=0,ACCEL=1,DECEL=2,BRAKE=3,LANE_LEFT=4,LANE_RIGHT=5`. DECISION_DT_SECONDS=0.2 (`envs/metrics.py`). candidate_source `ground_truth|v2x`; `v2x_seed`; `reset()` replays channel seed, `advance_v2x=False` cold-start empty inbox; `reset()` fails hard on unapplied routes; team reward `mean(r_i)+team_collision`; `state()`=n_agents×6=24-D.
- **Paired tests (carla_env):** `tests/test_env_info.py`(4), `test_action_dispatch.py`(4 +2 parametrize), `test_route_light_reset.py`(3), `test_contract.py`(9 +contract tests), `test_carla_reward_state.py`(1), `test_termination_logic.py`, `test_reward.py`, `test_v2x_env_integration.py`(25, **not collected: carla import**), `tests/test_v2x_integration.py`(17), `tests/test_observation_heuristic.py`(20), `tests/test_controllers_observation_heuristic.py`(12). (k-selection tests in `test_grouping*`.)

### envs/obs_builder.py — **CARLA-FREE / SOURCE CODE**

- **Purpose:** "Pure-NumPy construction of the normalized 56-value CARLA observation." 195 lines. No classes. **Functions:** `_finite`,`_clip`,`_wrap_angle`,`to_ego_frame`,`make_action_mask`,`_traffic_light_feature`,`build_observation`.
- **Constants:** EGO=8; ROUTE=6; M_CANDIDATES=6; CAND_FEATURES=6; CAND=M_CANDIDATES*CAND_FEATURES=36; MASK=6; OBS_DIM=EGO+ROUTE+CAND+MASK=56; V_MAX=30.0; A_MAX=8.0; D_MAX=150.0; LANE_WIDTH_MAX=6.0; MAX_LANES=6.0; ROUTE_FRAME_MAX=20.0; CANDIDATE_RANGE=50.0. Layout `[8 ego][6 route][6×6 candidates][6 mask]`; candidates sorted by distance then actor id; ≤6; missing zero+valid=0; 50m filter.
- **Paired test:** `tests/test_obs_builder.py` (7).

### envs/reward.py — **CARLA-FREE / SOURCE CODE**

- **Purpose:** reward per contract v1; `RewardCalculator`. 164 lines. **DEFAULT_WEIGHTS:** progress=1.0; collision=-10.0; ttc=-0.5; ttc_threshold=3.0; comfort=-0.05; goal=10.0; idle=-0.1; team_collision=-10.0. Terms progress/collision/safety(TTC)/comfort(|accel|+|jerk|)/goal/idle; `team_reward`=mean+team_collision; `compute`,`compute_terms`,`compute_batch`. `envs/reward_integration.py` separate (`__all__`). Caller passes one-time event flags.
- **Paired test:** `tests/test_reward.py` (20).

### envs/termination.py — **CARLA-FREE / SOURCE CODE**

- **Purpose:** episode termination. 180 lines. **`TerminationResult`** dataclass; **functions** `update_off_road_steps`,`is_off_road`,`is_goal_reached`,`evaluate_termination`,`build_step_info`. **OFF_ROAD_STEP_LIMIT=51.** No canonical `ending_reason` string in env info; `scripts/milestone9/logging.py::derive_ending_reason`. `envs/carla_env.py` `MAX_STEPS=300`,`STUCK_*`.
- **Paired test:** `tests/test_termination_logic.py` (11 +1 parametrize); `tests/test_script_termination_reasons.py`(2); `tests/test_termination.py`(script, `scripts/test_termination.py`); `tests/test_route_light_reset.py`(3); `scripts/test_termination.py`. Also env `scripts/test_termination.py`. `docs/audit/milestone9a_implementation.md` notes env doesn't emit canonical ending_reason.

### envs/safety.py — **CARLA-FREE / SOURCE CODE**

- **Purpose:** "Collision monitoring utilities for CARLA-based agent environments." 153 lines. **`CollisionMonitor`.** No module constants.
- **Paired test:** `tests/test_collision_monitor.py` (5).

### envs/metrics.py — **CARLA-FREE / SOURCE CODE**

- **Purpose:** "CARLA-independent episode metric calculations." 96 lines. No classes. **Functions** `longitudinal_ttc`,`jerk_magnitude`,`longitudinal_dynamics`. **Constants:** TTC_CAP_SECONDS=10.0; DECISION_DT_SECONDS=0.2; MAX_LONGITUDINAL_ACCELERATION=8.0; MAX_LONGITUDINAL_JERK=20.0.
- **Paired test:** `tests/test_metrics.py` (3).

### envs/v2x_channel.py — **CARLA-FREE / SOURCE CODE**

- **Purpose:** "Pure-NumPy V2X broadcast channel (no CARLA / highway-env dependency)." sender `[x,y,vx,vy,heading,intent]`; Euclidean range check; independent per-(sender,receiver,step) Bernoulli loss; fixed decision-step delay; own-message exclusion. 308 lines. **`V2XConfig`** (range_m=50.0;delay_steps=0;loss_prob=0.0; validated finite>=0 / int>=0 / [0,1]); **`ReceivedMessage`** NamedTuple(sender_id,age,message); **`V2XChannel`** (`__init__(config,seed)`,`reset(seed=None)` replays seed,`step`,`messages_to_candidates`; counters sent/delivered/dropped_by_range/dropped_by_loss/mean_age/in_flight; `np.random.default_rng(seed)`); **`messages_to_candidates`.** MESSAGE_FIELDS=6; X,Y,VX,VY,HEADING,INTENT=range(6). **`docs/v2x_channel.md`.**
- **Paired test:** `tests/test_v2x_channel.py` (16 +6 parametrize). **Protected file** (`docs/audit/milestone9a_fix.md`).

### envs/v2x_adapter.py — **CARLA-FREE / SOURCE CODE**

- **Purpose:** only component translating `ReceivedMessage`→candidate dict; no range filtering; no normalization; no CARLA. 91 lines. **`received_to_candidates`.** Output `{actor_id,x,y,vx,vy,yaw,valid=true,age,intent}`; age/intent preserved metadata, ignored by 6-feature block; `ego` arg unused. No filtering by comm range (channel) or 50m (build_observation). No constants.
- **Paired test:** `tests/test_v2x_integration.py` (17); `tests/test_v2x_env_integration.py` (25, not collected here); `tests/test_grouping_integration.py`. NOTE milestone7 v2x_adapter version used raw world coords; `messages_to_candidates` in `v2x_channel.py` is separate path. **Protected `envs/v2x_adapter` not in protected list**; `envs/obs_builder.py`,`tests/test_v2x_channel.py`,`docs/v2x_channel.md`,`envs/v2x_channel.py` protected.

### grouping/* — **CARLA-FREE / SOURCE CODE**

- **`grouping/base.py`** (108 lines; "Shared selection result representation and validation helpers"): **`Selection`** immutable; `_validate_pool`,`_id_sort_key`. k=2 default; output `strategy`,`k`,`indices`,`ids`,`records`,`scores`,`pool_size`. Pool validation: mapping, finite x/y, unique actor ids; padding `-1`/`None`; `k>=0`. (Exact Selection fields: `Selection(strategy,k,indices,ids,records,scores,pool_size)`.)
- **`grouping/radius.py`** (99; "Nearest-k candidate selection (baseline: k closest candidates)"): **`NearestSelector`**; name `nearest_k`; Euclidean dist on (x,y); tie-break distance then actor id; no RNG; pad to k; `ego` reference x/y used for distance (`ego=None`->origin (0.0,0.0); `rng` accepted but unused); k>=1. 
- **`grouping/random_sel.py`** (101; "Random-k ... without replacement"): **`RandomSelector`**; name `random_k`; uniform without replacement via explicit `numpy.random.Generator`; `rng=None`→`np.random.default_rng()`; pad to k.
- **`grouping/learned_sel.py`** (42; "Learned candidate selection — future work"): **`LearnedSelector`**; name `learned_k`; `select(...)->Selection` **raises `NotImplementedError("learned selection is not implemented in Milestone 2; use NearestSelector or RandomSelector instead")`. NOT IMPLEMENTED.**
- **`grouping/__init__.py`** (70): **`make_selector`**; `_SELECTORS`={nearest_k,random_k,learned_k}; `_LEGACY_MODES`={None,'legacy','disabled','none','off'}→None (no selection/legacy full-pool); no silent fallback, `ValueError`. "without modifying the 56-dimensional observation contract."
- **Paired tests:** `tests/test_grouping.py` (21 +4 parametrize); `tests/test_grouping_integration.py` (13 +3 parametrize).

### controllers/* — **CARLA-FREE / SOURCE CODE**

- **`controllers/observation_heuristic.py`** (327; "Deterministic observation-conditioned heuristic controller (Milestone 8A)"): **`Candidate`,`ObservationHeuristicController`.** Index constants EGO/ROUTE/CAND_START/MASK_START; `M_CANDIDATES`,`CAND_FEATURES`; `C_REL_X=0,C_REL_Y=1,C_REL_VX=2,C_REL_VY=3,C_REL_HEADING=4,C_VALID=5`. Deterministic; 6 actions; no RNG. **M9 controller:** `controllers.observation_heuristic.ObservationHeuristicController`, params `{}` (`scripts/milestone9/config.py` `CONTROLLER_MODULE`,`CONTROLLER_CLASS`).
- **Paired tests:** `tests/test_controllers_observation_heuristic.py`(12); `tests/test_observation_heuristic.py`(20).
- **`controllers/__init__.py`** (190).

### marl/* — **CARLA-FREE / SOURCE CODE (HIGHWAY/CARLA adapters use it; no CARLA import in marl)**

- **`marl/vdn.py`** (188; "VDN: Q_tot = sum_i Q_i(o_i, a_i). Trained end to end on team reward."): **`VDN`.** **Paired test:** `tests/test_vdn.py`(7).
- **`marl/qmix.py`** (561; "QMIX with shared per-agent utilities and a state-conditioned monotonic mixer"): **`SharedAgentQNetwork`,`QMixer`,`QMIXReplayBuffer`,`QMIX`.** NEGATIVE_INF not here. `QMIX.from_checkpoint`. **Paired tests:** `tests/test_qmix.py`(13); `tests/test_qmix_correctness.py`(8 +3 parametrize).
- **`marl/mappo.py`** (744; "MAPPO: shared masked actor with a centralized team-value critic"): **`SharedActor`,`CentralCritic`,`RolloutBuffer`,`MAPPO`,`compute_gae`.** NEGATIVE_INF=-1000000000.0. **Paired test:** `tests/test_mappo.py`(11).
- **`marl/heuristic_controller.py`** (422; "Deterministic observation-conditioned heuristic controller (Milestone 8)"): **`ParsedCandidate`,`HeuristicController`.** same index constants. Used by `scripts/milestone8` config `marl.heuristic_controller.HeuristicController`. **Paired test:** `tests/test_heuristic_controller.py`(12).
- **`marl/networks.py`** (22; "Shared-weight per-agent Q network (used by VDN now, QMIX later)"): **`AgentQNet`.**
- **`marl/buffers.py`** (33; "Simple circular replay buffer for cooperative multi-agent transitions"): **`ReplayBuffer`.**
- **`marl/normalization.py`** (51; "Optional fixed state normalization for global-state learners"): **`StateNormalizer`.**
- **`marl/__init__.py`** (0, empty). QMIX `state_dim=20`(HIGHWAY)/24(CARLA); obs_dim=56; n_actions=6; n_agents=4. HIGHWAY `state()`=4×5=20; CARLA `state()`=4×6=24.

### `envs/base.py` (shared contract; **CARLA-FREE / SOURCE CODE**)

`MultiAgentEnv`; M_CANDIDATES=6;CAND_FEATURES=6; `candidate_block`; `Action` IntEnum KEEP/ACCEL/DECEL/BRAKE/LANE_LEFT/LANE_RIGHT=0..5; N_ACTIONS=6; REQUIRED_STEP_INFO=("collision","goal_reached","steps"); REQUIRED_EPISODE_INFO=("success","min_ttc","jerk"). `envs/control.py`,`envs/highway_env.py`,`envs/toy_env.py`,`envs/reward_integration.py`. **Paired test:** `tests/test_toy_env.py`,`tests/test_contract.py`.

---

## 7. Tests

**[CARLA-FREE / UNIT TEST]** `tests/` has **35 `test_*.py` modules** (verified `glob('tests/test_*.py')` length=35; `tests/test_termination.py` is NOT in `tests/`; `scripts/test_termination.py` is separate). `tests/milestone9/` empty; `tests/data/highway_no_scenario_baseline.json`. `pytest.ini` `pythonpath=.`. `tests/` counts below = number of `def test_*` (not parametrized expansions); `@pytest.mark.parametrize` count separately; **collected counts in this inspection env = not available** (see actual run results). No conftest.py.

### 7.1 Per test module counts (def test_ count + @pytest.mark.parametrize count)

| module | def test_ | parametrize |
|---|---|---|
| test_action_dispatch.py | 4 | 2 |
| test_carla_reward_state.py | 1 | 0 |
| test_check_obs_script.py | 1 | 0 |
| test_collision_monitor.py | 5 | 0 |
| test_contract.py | 9 | 0 |
| test_control.py | 4 | 0 |
| test_controllers_observation_heuristic.py | 12 | 0 |
| test_env_info.py | 4 | 1 |
| test_grouping.py | 21 | 4 |
| test_grouping_integration.py | 13 | 3 |
| test_heuristic_controller.py | 12 | 0 |
| test_highway_adapter.py | 13 | 3 |
| test_highway_scenarios.py | 11 | 4 |
| test_mappo.py | 11 | 0 |
| test_metrics.py | 3 | 0 |
| test_milestone9_config.py | 5 | 1 |
| test_milestone9_integration.py | 2 | 0 |
| test_milestone9_lifecycle.py | 6 | 0 |
| test_milestone9_logging.py | 3 | 0 |
| test_milestone9_reproducibility.py | 6 | 0 |
| test_milestone9_snapshot_policy.py | 8 | 0 |
| test_milestone9_validation.py | 13 | 0 |
| test_obs_builder.py | 7 | 0 |
| test_observation_heuristic.py | 20 | 0 |
| test_qmix.py | 13 | 0 |
| test_qmix_correctness.py | 8 | 3 |
| test_reward.py | 20 | 0 |
| test_route_light_reset.py | 3 | 0 |
| test_script_termination_reasons.py | 2 | 0 |
| test_termination_logic.py | 11 | 1 |
| test_toy_env.py | 7 | 0 |
| test_v2x_channel.py | 16 | 6 |
| test_v2x_env_integration.py | 25 | 1 |
| test_v2x_integration.py | 17 | 0 |
| test_vdn.py | 7 | 0 |
| **TOTAL def test_** | **323** | |

All 35 modules listed above (def-test total **323**); actual collected totals per repo docs differ (see §12). `tests/test_termination.py` not in tests/. `scripts/test_termination.py` separate (not counted).

### 7.2 Required CARLA-free run: `pytest tests -q`

**[CARLA-FREE / UNIT TEST]** Command run exactly: `pytest tests -q`. Python = C:\Users\souro\AppData\Local\Programs\Python\Python313\python.exe, Python 3.13.3, pytest 8.3.4. No CARLA server; no CARLA launched; no training. Output (verbatim last lines):

```
=========================== short test summary info ===========================
ERROR tests/test_highway_adapter.py
ERROR tests/test_highway_scenarios.py
ERROR tests/test_v2x_env_integration.py
!!!!!!!!!!!!!!!!!!! Interrupted: 3 errors during collection !!!!!!!!!!!!!!!!!!!
3 errors in 15.61s
```

**Exact summary line: `3 errors in 15.61s`.** No tests ran; collection interrupted. Failures/causes (verbatim):

- `tests/test_highway_adapter.py` line 8 `import envs.highway_env as highway_env` → `envs/highway_env.py` line 9 `import gymnasium as gym` → `ModuleNotFoundError: No module named 'gymnasium'`. (`ImportError while importing test module ... Hint: make sure your test modules/packages have valid Python names.`)
- `tests/test_highway_scenarios.py` line 8 `from envs.highway_env import HighwayV2XEnv` → `ModuleNotFoundError: No module named 'gymnasium'`.
- `tests/test_v2x_env_integration.py` line 22 `from envs.carla_env import KEEP, CarlaMultiAgentEnv` → `envs/carla_env.py` line 18 `import carla` → `ModuleNotFoundError: No module named 'carla'`.

(An identical run earlier in this session gave `3 errors in 18.97s`.)

### 7.3 Supplementary diagnostic run (clearly separate; NOT the required command)

**[CARLA-FREE / UNIT TEST]** `pytest tests -q --continue-on-collection-errors` (same py3.13 env): progress to 100% then same 3 collection ERRORS. **Exact summary line: `330 passed, 23 skipped, 3 errors in 66.79s (0:01:06)`.** 23 skips = strict-mode / unavailable-env / CARLA-server skips (`tests/test_contract.py` `pytest.skip`; highway/strict; etc.); `test_highway_adapter.py`,`test_highway_scenarios.py`,`test_v2x_env_integration.py` not collected.

### 7.4 Project CARLA venv `C:\Users\souro\venvs\v2x-carla312` (documented; NOT the required command)

**[CARLA-FREE / UNIT TEST]** python 3.12.10; pytest **9.2.0**; gymnasium **1.4.0**; highway_env **1.12.1**; carla package present (`carla.libcarla`; no server). `python -m pytest tests -q` in this venv: **no summary line; `Fatal Python error: Aborted`** (native abort) during `tests/test_milestone9_lifecycle.py::test_persistence_failure_invalidates_episode`, in `scripts/milestone9/logging.py` `atomic_write_text`→`tempfile._mkstemp_inner`. One `F` (failure) appeared before abort at ~17%; exact failing test name not in captured output → not available. Documented scenario env "pytest 9.2.0, highway-env 1.12.1, Python 3.13.5" (`docs/SCENARIO_TEST_REPORT.md`); default `pytest` on PATH = py3.13 `pytest 8.3.4`. (Venv `pip` freeze copies in `docs/audit/pip_freeze*.txt`, untracked.)

**Environment matrix (facts):** default `pytest tests -q` target = Python 3.13.3 + pytest 8.3.4, NO gymnasium, NO carla (`ModuleNotFoundError`); py3.12.10 system Python has carla module but no pytest; venv v2x-carla312 = py3.12.10+pytest9.2.0+gymnasium1.4.0+highway-env1.12.1+carla (CARLA package; server presence not verified in this inspection); repo `docs` record `CARLA 0.9.16`, server `f06817e84`, `results/validation/environment_manifest.json` server/client=f06817e84. No CARLA server launched for this inspection.

### 7.5 Scripts' own test entry points (not part of `pytest tests`, not run here)

`scripts/test_env.py`,`scripts/test_highway.py`,`scripts/test_termination.py`,`scripts/test_toy.py`,`scripts/train_toy.py`,`scripts/check_*.py`,`scripts/check_api.py`,`scripts/check_tick.py`. `scripts/evaluate.py`,`scripts/train.py`,`scripts/make_report.py` empty (0 bytes).

---

## 8. Reproducibility mechanisms actually present

**[CARLA-FREE / SOURCE CODE]** M9 infra `scripts/milestone9/` (`config.py`,`logging.py`,`run_paired.py`,`validate_pair.py`,`__init__.py`). "Additive... No existing experiment directories/results are overwritten." NOTE protected files and `docs/audit/milestone9a_*`. Scenario reproducibility separate (`docs/SCENARIO_IMPLEMENTATION_LOG.md`, `tests/data/...`, `road.np_random`, `CONTRACT_STRICT`). Highway training `scripts/train_*` `np.random`/`torch.manual_seed`, checkpoint `resume.pt`,`from_checkpoint`. NOT verified to run; read-only.

- **Seed derivation** (`scripts/milestone9/config.py`): `stable_seed(*parts, modulo=2**31-1)` = `int(sha256(canonical-json).hexdigest()[:16],16) % (2**31-1)`; `seed_key=scenario_seed:episode_index:strategy`. `SCENARIO_SEEDS_DEFAULT=(7,17,27,37,47)`. `SeedConfig` `scenario_seeds`,`selection_seed_base=10000`,`v2x_seed_base=20000`,`explicit_selection_seeds`,`explicit_v2x_seeds`; validated non-negative, no duplicate scenario seeds. `derive_selection_seed(cfg,scenario_seed,episode_index,strategy)`; `derive_v2x_seed(...)`. `pair_id`,`episode_id`. Explicit policy: "scenario_seed identical across strategies; selection seeds explicit... v2x seeds explicit." `pairs_requested`. Constructor scenario seed vs `reset()`. **V2X `V2XChannel.reset(None)` replays last seed** (`envs/v2x_channel.py`). `CarlaMultiAgentEnv` selection RNG seeded at construction, not reseeded on reset (M9A uses fresh env per episode; `docs/audit/milestone9a_implementation.md`). M8 seed=7; M8A seeds=[7]; M7 env_seed=7,selection_seed=42,v2x_seed=7; scenario seeds 100-109; highway train seeds; `reset(seed)`.
- **Manifests** (`scripts/milestone9/logging.py` `ExperimentLogger`/`manifest.json`): `experiment_id`,`created_utc`,`git_sha`,`platform`,`python`,`files`,`episodes`,`status`,`updated_utc`,`phase`,`pairs`,`pairs_valid_for_analysis`,`all_pairs_valid_for_analysis`,`reason`. `update_status` allowed {running,incomplete,failed,completed}. `git_sha_short` `git rev-parse --short HEAD`. `SUBDIRS=(raw,episodes,summaries,statistics,figures,tables,metadata)`. `make_experiment_id=label_ts_utc_git_sha8_config_hash8`. `config_hash` sha256(canonical json)[:8]. `utc_now_iso`.
- **Checksums** (`scripts/milestone9/logging.py::sha256_file`, `register_file`, manifest `sha256`,`size_bytes`; `results/milestone9/preflight/.../checksums.json`; M9B `G_persistence_reporting`; `docs/audit/milestone9a_implementation.md`; atomic write + fsync note in `docs/audit/milestone9a_fix.md`). `scripts/evaluate_h1_scenarios`... scenario `metadata.git_sha`.
- **Atomic writing** (`scripts/milestone9/logging.py::atomic_write_text`,`atomic_write_json`,`atomic_write_csv`; temp + `os.replace`, fsync; same-filesystem; `docs/audit/milestone9a_fix.md` "same-filesystem atomic replace/fsync used; catastrophic interruption... can still leave partially advanced but explicitly non-completed manifests/artifacts (not marked completed/valid)"). NOTE `test_milestone9_lifecycle` persistence-failure invalidation.
- **No-overwrite** (`scripts/milestone9/logging.py::_prepare`,`run_paired`): `FileExistsError` if experiment dir exists & non-empty; new unique output dir; "No existing milestone results targeted"; pilot `m9b_preflight_...Z` new unique; `docs/audit/milestone9a_implementation.md`. `m9b_preflight` temp `opencode/m9b...Z`. Failed episodes retained raw artifacts.
- **Pair validation** (`scripts/milestone9/validate_pair.py::validate_pair`): `PairValidationReport(valid,issues,checked_fields)`. Never marks mismatched pair valid. Compares `pair_id`,`scenario_seed`,`episode_index`,`execution_status`,`cleanup_status`,`persistence_status`, config equivalence `town`,`n_agents`,`max_steps`,`spawn_mode`,`spawn_cluster_max_distance_m`,`candidate_source`,`v2x`,`controller` (strategy + strategy-specific selection seed excepted), **strict route_applied==True** (missing→invalid), initial scenario `world`,`controlled_agents`,`background_and_traffic_lights`, vehicle count, agent id order, snapshot schema policy, traffic-light states, routes (tolerance), weather, etc.; classify `initial_scenario_mismatch` vs `infrastructure_failure`; trajectory divergence after start not a failure; `DEFAULT_TOLERANCES`. `tol`. Separate selection/v2x seed not mismatch. `docs/audit/milestone9a_fix.md`. **Paired strategy order** `choose_strategy_order`, `counterbalance_order=True` (deterministic alternation by pair index) / `--randomize-order --strategy-order-seed 0`. **Fresh env per episode create→reset→close**, lifecycle cleanup gates, failed member/persistence invalidates pair `valid_for_analysis=false`. `scripts/milestone9/run_paired.py`. `derive_ending_reason`.
- **Pilot/no-experiment guards** `scripts/milestone9/run_paired.py`: runner refuses unless `--pilot` or `--dry-run-config`; `--pilot` scenario seed/episode; `--dry-run-config`. `docs/audit/milestone9a_implementation.md`. `scripts/milestone9/validate_pair.py`.
- **Validated config** `scripts/milestone9/config.py::Milestone9Config.validate`; frozen dataclasses; `STRATEGIES_DEFAULT`; controller fixed `CONTROLLER_MODULE`,`CONTROLLER_CLASS`,params{}; k=2; Town03; 4; cluster45; v2x; max_steps300;20/5;56/6/6; comm50/0/0; cavs_and_background; town must be Town03; no silent strategy fallback. `scripts/milestone9/logging.py`.
- **Scenario reproducibility** (`envs/scenarios/highway_scenarios.py`,`docs/SCENARIO_TEST_REPORT.md`,`docs/SCENARIO_IMPLEMENTATION_LOG.md`): `road.np_random`, `reset(seed)`, deterministic spawn ordering, immutable `ScenarioProfile`, no-scenario baseline `tests/data/highway_no_scenario_baseline.json` (excludes unseeded reset `action`), reward-equality test, `scenario_id`, `OMP_NUM_THREADS=1`,`MKL_NUM_THREADS=1`, `CONTRACT_STRICT`, seeds100-109, `metadata.git_sha`. `scripts/evaluate_h1_scenarios.py`. M9B checksums. `results/validation/environment_manifest.json`. M9B TM read-back limitations noted.
- **Environment snapshot** (`scripts/milestone9/run_paired.py`, `results/milestone9/preflight/.../{connectivity_snapshot,reset1_snapshot,reset2_snapshot,sequential_comparison}.json`,`docs/audit/milestone9a_fix.md`, M9B C/E/F): world settings, weather, traffic-light states, vehicle ids, controlled agents, route, `route_applied`. CARLA/TM read-back limits (see §3/§11).
- **NOT present / not available:** `results/raw/` (gitignored; `results/raw/comparison`,`results/raw/eval`,`results/raw/scenarios` not in repo); `docs/protocol.md`; `docs/sota_rows_1.md`,`docs/sota_rows_2.md`; `scripts/validate_carla.py`,`scripts/m9b_preflight_smoke.py`; `scripts/milestone8...` no-overwrite extras; no confirmed CARLA determinism harness (M9B F observational only); `learned_k` no checkpoint; `results/qmix_highway` no separate run-metadata JSON. (Cross-check `docs/REPO_STATUS_AUDIT.md`.)


## 9. Docs inventory

**[CARLA-FREE / DOCUMENTATION]** Every file in `docs/`, one line, last-modified (filesystem mtime; `yyyy-MM-dd`). 42 files (excluding this output); 43 including `docs/audit/PROJECT_INSPECTION.md`. Empty (0-byte) shown. `docs/research/*` pre-existing untracked (not created by this inspection); `docs/audit/*` pre-existing untracked + this inspection output `docs/audit/PROJECT_INSPECTION.md`. Content summary = title/first heading + role; "not available" where no clear content.

| path | last-modified | size (bytes) | contents (one line) |
|---|---|---|---|
| docs/architecture.md | 2026-10-26 | 0 | empty; no content |
| docs/env_spec.md | 2026-11-22 | 8861 | "Env spec v1 (proposal to agree on)"; contract v1; sec 12; obs56/action/reward/termination proposal |
| docs/env_spec_section12.md | 2026-11-08 | 2748 | `**## 12. Contract v1 (frozen; overrides A9 and A6 where they differ)**` |
| docs/highway_adapter.md | 2026-11-09 | 4888 | "Highway-Env Contract Adapter"; contract56 layout |
| docs/PROGRESS.md | 2026-11-16 | 16898 | "PROGRESS"; project progress log |
| docs/qmix_audit.md | 2026-11-15 | 6512 | "QMIX / VDN audit (contract56, highway-env only)" |
| docs/three_way_results.md | 2026-11-16 | 9893 | "Three-way comparison: QMIX vs VDN vs MAPPO (preliminary)"; §5 |
| docs/sota_A.md | 2026-11-08 | 760 | "SOTA rows (Person A): VDN, QMIX, MAPPO" |
| docs/sota_B.md | 2026-11-08 | 15866 | "State of the art: communication and teammate selection in cooperative driving"; literature review; citation cautions; GoMARL naming note |
| docs/v2x_channel.md | 2026-11-15 | 10874 | "V2X channel"; semantics + open questions |
| docs/H1_SCENARIO_EVALUATION_REPORT.md | 2026-11-23 | 8757 | "H1 Scenario Evaluation Report"; §4 |
| docs/SCENARIO_DESIGN.md | 2026-11-23 | 2698 | "H1 Scenario Design"; §4 |
| docs/SCENARIO_IMPLEMENTATION_LOG.md | 2026-11-23 | 2209 | "Scenario Implementation Log"; §4 |
| docs/SCENARIO_TEST_REPORT.md | 2026-11-23 | 1921 | "H1 Scenario Test Report"; §4/§7 |
| docs/SCENARIO_PROGRESS.md | 2026-11-23 | 2485 | "Scenario / H1 Progress"; stages A–F |
| docs/BRANCH_HANDOFF_FEAT_TEAMMATE_SELECTION.md | 2026-11-21 | 48883 | "Branch Handoff — `feat/teammate-selection`"; untracked; M0–M9C status, known limitations |
| docs/REPO_STATUS_AUDIT.md | 2026-11-22 | 59794 | "REPO_STATUS_AUDIT.md"; untracked; repo audit |
| docs/research/RESEARCH_DESIGN.md | 2026-11-29 | 26858 | untracked; research-design doc (not created by this inspection; § earlier Phase 2) |
| docs/research/OPEN_RESEARCH_DECISIONS.md | 2026-11-29 | 11111 | untracked; open decision register |
| docs/research/EXPERIMENT_PROTOCOL_DRAFT.md | 2026-11-29 | 17220 | untracked; experiment protocol draft |
| docs/audit/REPOSITORY_AUDIT.md | 2026-11-22 | 42333 | "Repository Audit - V2X-MARL" |
| docs/audit/TECHNICAL_AUDIT_SPECIFICATION.md | 2026-11-22 | 78419 | "Technical Audit Specification — V2X Teammate Selection + CARLA Integration" |
| docs/audit/V2X_INTEGRATION_DECISIONS.md | 2026-11-22 | 20267 | "V2X Integration Decisions"; disconnected V2X vs obs path; D9 selection→policy |
| docs/audit/milestone9_experimental_readiness.md | 2026-11-22 | 45555 | "Milestone 9 — Experimental Readiness Audit"; NOT READY; risks/blockers |
| docs/audit/milestone9a_implementation.md | 2026-11-22 | 18525 | "Milestone 9A — Reproducible Experimental Infrastructure Implementation"; limitations; exact commands |
| docs/audit/milestone9a_fix.md | 2026-11-22 | 19234 | "Milestone 9A-Fix — Pre-Pilot Readiness Corrections"; remaining limitations; protected files |
| docs/audit/BASELINE_SNAPSHOT.md | 2026-11-29 | 4843 | untracked; "Baseline Snapshot - 2026-11-29 11:21" |
| docs/audit/diff_stat.txt | 2026-11-29 | 0 | empty |
| docs/audit/empty_files.txt | 2026-11-29 | 412 | untracked; list of empty files |
| docs/audit/git_branches.txt | 2026-11-29 | 4642 | untracked; branch list capture |
| docs/audit/git_ignored.txt | 2026-11-29 | 1180 | untracked; gitignore/ignored + untracked capture |
| docs/audit/git_log.txt | 2026-11-29 | 1184 | untracked; `git log --oneline -10` capture |
| docs/audit/git_status.txt | 2026-11-29 | 706 | untracked; `git status` capture |
| docs/audit/pip_freeze.txt | 2026-11-29 | 1532 | untracked; pip freeze (CARLA wheel etc.) |
| docs/audit/pip_freeze_after_pyyaml.txt | 2026-11-29 | 1562 | untracked; pip freeze after pyyaml |
| docs/audit/smoke_log.txt | 2026-11-29 | 1960 | untracked; smoke connect log |
| docs/audit/uncommitted.patch | 2026-11-29 | 0 | empty |
| docs/audit/untracked_backup.zip | 2026-11-29 | 37416 | untracked; zip backup |
| docs/audit/PROJECT_INSPECTION.md | (this file) | — | this inspection output; created by this task; only file added |
| docs/figures/heldout_summary.png | 2026-11-16 | 114733 | figure; §10 |
| docs/figures/action_histogram.png | 2026-11-16 | 65622 | figure; §10 |
| docs/figures/cost.png | 2026-11-16 | 68604 | figure; §10 |

(Order above not guaranteed; full set verified `Get-ChildItem docs -Recurse -File`.)

---
## 10. Figures

**[CARLA / HIGHWAY / CARLA-FREE]** Every PNG in repo = 19 files; no SVG/PDF/JPG; no separate CSV-rendered images beyond those below (charts generated from CSV by the listed scripts; raw `results/raw/*` not committed). Sizes in KB = bytes/1024 (source bytes shown). "What it shows" = title/axes from the generating script; **this model has no image input**, so pixel-level reading is not available; titles/axes cited from script source (no caption files). `results/vdn_toy_curve.png` from `scripts/train_toy.py`. M8 `scripts/smoke_heuristic_carla.py`. M8A `scripts/m8a_plot.py`. Highway `scripts/plot_comparison.py` (output `docs/figures` + `results/raw/plots`, raw not committed) and committed `results/qmix_highway/*`. `results/keep_speed.png` `scripts/visualize_run.py`. `results/qmix_highway` demo figs no in-repo generator found on main (committed in `42889f7`).

| path | size (KB) | bytes | environment / run | producing script | what it shows (title/axes per script) |
|---|---:|---:|---|---|---|
| docs/figures/heldout_summary.png | 112.0 | 114733 | HIGHWAY three-way QMIX/VDN/MAPPO (not committed raw) | `scripts/plot_comparison.py` → output `heldout_summary`; `docs/three_way_results.md` | `_plot_heldout` per-metric held-out summary; title carries PRELIMINARY/layout/seeds/budget/date |
| docs/figures/action_histogram.png | 64.1 | 65622 | HIGHWAY three-way | `scripts/plot_comparison.py` `action_histogram` | action-share histogram (a0..a5); PRELIMINARY title |
| docs/figures/cost.png | 67.0 | 68604 | HIGHWAY three-way | `scripts/plot_comparison.py::_plot_cost` | "Wall-clock" & "Throughput" per seed/algorithm; PRELIMINARY title |
| results/keep_speed.png | 72.0 | 73688 | CARLA keep policy Town03 seed0 | `scripts/visualize_run.py` | `results/keep_speed.png`, dpi150; Keep policy Town03 seed0 title, target 9 m/s, 60 s (from observed output; no in-repo viewer) |
| results/milestone8/figures/action_distribution.png | 51.4 | 52623 | CARLA M8 smoke (mode nearest_k/random_k) | `scripts/smoke_heuristic_carla.py` | title "Action distribution ({mode})"; y "Count"; from `results/milestone8/per_step_log.csv` |
| results/milestone8/figures/candidate_availability.png | 79.1 | 80991 | CARLA M8 smoke | `scripts/smoke_heuristic_carla.py` | "Candidate availability ({mode})"; x "Simulation step"; y "Count (mean over agents)" |
| results/milestone8/figures/ego_speed_over_steps.png | 184.6 | 189067 | CARLA M8 smoke | `scripts/smoke_heuristic_carla.py` | "Ego speed over steps ({mode})"; x "Simulation step"; y "Speed (m/s)" |
| results/milestone8/figures/safety_responses.png | 160.9 | 164712 | CARLA M8 smoke | `scripts/smoke_heuristic_carla.py` | two rows "Safety-related actions per step" / "Nearest ahead candidate distance"; x "Simulation step" |
| results/milestone8/figures/selected_candidate_counts.png | 59.8 | 61206 | CARLA M8 smoke | `scripts/smoke_heuristic_carla.py` | "Selected candidate counts ({mode})"; x "Simulation step"; y "Selected count" |
| results/milestone8/figures/v2x_reception.png | 83.5 | 85531 | CARLA M8 smoke | `scripts/smoke_heuristic_carla.py` | "V2X messages per step ({mode})"; x "Simulation step"; y "Messages" |
| results/milestone8a/smoke/figures/success_termination.png | 69.0 | 70649 | CARLA M8A smoke | `scripts/m8a_plot.py::plot_success_termination` | "Success and termination comparison"; bar of success/goal_reached/collision/off_road/stuck/timeout; **all values 0** (smoke), nothing rendered; y "Rate" |
| results/milestone8a/smoke/figures/mean_episode_reward.png | 45.9 | 46971 | CARLA M8A smoke | `scripts/m8a_plot.py::plot_bar_metric` | "Mean episode reward (total)"; y "Team reward"; err std; nearest_k=random_k=-6.651484704897936 |
| results/milestone8a/smoke/figures/episode_length.png | 48.8 | 49965 | CARLA M8A smoke | `scripts/m8a_plot.py::plot_bar_metric` | "Episode length comparison"; y "Steps"; both 20.0 |
| results/milestone8a/smoke/figures/collision_rate.png | 45.3 | 46390 | CARLA M8A smoke | `scripts/m8a_plot.py::plot_collision_rate` | "Collision rate comparison"; y "Collision rate"; both 0.0 |
| results/milestone8a/smoke/figures/candidate_pool_statistics.png | 78.3 | 80147 | CARLA M8A smoke | `scripts/m8a_plot.py::plot_candidate_pool` | "Mean eligible candidate pool size" & "Mean missing selection slots"; mean_pool_size=2.675 mean_missing_slots=0.025 both modes |
| results/qmix_highway/highway_learning_curves.png | 221.7 | 227059 | HIGHWAY QMIX+VDN demo | committed `42889f7`; no in-repo generator; source `highway_training_metrics.csv` | learning curves from `results/qmix_highway/highway_training_metrics.csv` |
| results/qmix_highway/training_stability.png | 47.1 | 48239 | HIGHWAY QMIX+VDN demo | committed `42889f7`; no in-repo generator | training stability curves (per title; no caption file) |
| results/qmix_highway/qmix_parameter_evolution.png | 38.4 | 39362 | HIGHWAY QMIX | committed `42889f7`; `qmix_parameter_evolution.csv` | parameter norms `agent_first_layer_norm`,`mixer_hyper_w1_norm`,`mixer_hyper_w2_norm` vs episode |
| results/vdn_toy_curve.png | 131.7 | 134850 | HIGHWAY/toy VDN | `scripts/train_toy.py`; `results/vdn_toy_log.csv` | episode-return curve (`plt.legend()`,savefig dpi150); title not set |

**Not images:** `results/vdn_toy_log.csv`, `results/qmix_highway/highway_training_metrics.csv`, `results/qmix_highway/qmix_parameter_evolution.csv`, `results/milestone8/per_step_log.csv`, `results/milestone8a/**/per_step_log.csv`, `scenario_results/*.json`, `results/milestone7/*.json`. Raw `results/raw/plots/*`, `docs/figures/*` extras not committed. **`docs/three_way_results.md` references** `docs/figures/{heldout_summary,action_histogram,cost}.png` (committed) + `results/raw/plots/{training_return_curve,eval_return_curve,eval_collision_curve}.png` + `results/raw/plots/heldout_*.png` (not committed → not available).

---
## 11. Existing statements of limits (verbatim quotes with paths)

**[CARLA / HIGHWAY / CARLA-FREE / DOCUMENTATION / EXPERIMENT RESULT / SMOKE RUN]** Short verbatim quotes (unmodified punctuation where captured; source encoding quirks not normalized). Not exhaustive; listed in file order.

### Highway MARL — docs/three_way_results.md

**Limitations (## Limitations):**
- "No goal or success metric. The reward rewards speed and penalises collision, so the comparison cannot show whether any policy reaches a destination."
- "Keep-speed is a trivial optimum under this reward and scenario."
- "The scenario is crash-dominated for random (collision 1.000, length 9.5) and uses density 3.0 with 12 background vehicles."
- "The paired comparison has only three seeds for QMIX/VDN and MAPPO 0-2. MAPPO has two extra seeds but they are not in the paired test."
- "CPU-only budget: roughly 18-31 min per QMIX/VDN seed and 20-24 min per MAPPO seed; MAPPO gets only about 15 updates."
- "Held-out evaluation is deterministic greedy on 30 test seeds per checkpoint. It is not a distribution of driving conditions."
- "All results are preliminary and were generated from the raw files under `results/raw/`, which are not tracked."

**Honest reading:** "Keep-speed is the bar to beat, and it is a degenerate bar... No learner beats it on return or collision... MAPPO is bimodal... Two of five seeds reproduce keep-speed exactly; the other three crash within a few steps... The paired return CIs exclude zero... this is not evidence of a learned winner... We do not declare a winner." "At 15,000 steps MAPPO receives about 15 PPO updates (rollout 1,024), so this budget is very small for on-policy learning." "QMIX has a higher return than VDN but also a much higher collision rate (0.956 vs 0.556), shorter episodes and higher jerk; that is not a safety win." "Only MAPPO beats the random reference on return." Title "preliminary". **Header:** "Everything here is preliminary." `docs/PROGRESS.md` "No learned winner is declared."

### docs/qmix_audit.md

"Scope ... No CARLA, no MAPPO implementation." "Open QUESTIONABLE items..." `docs/PROGRESS.md` `docs/qmix_audit.md`.

### H1 scenarios (main) — docs/SCENARIO_* + docs/H1_*

- `docs/SCENARIO_DESIGN.md`: "A profile counts as useful only if keep-speed fails; current scripted measurements show that all three implemented H1 profiles still let keep-speed survive, so none is yet a cooperation benchmark." / "Keep-speed currently survives every H1 profile; H1 is not a selection benchmark as implemented." / "V2X channel, grouping/Top-K=2, reward changes, H2, merge, intersection and roundabout scenarios are not implemented here." / "No learner performance is validated." / "Planned next step (not started): evaluate the smallest blocking-lead change that would make keep-speed fail, after approval."
- `docs/H1_SCENARIO_EVALUATION_REPORT.md`: "keep-speed survived... Fails the usefulness gate." / "None of the implemented profiles forces cooperation. They must not be described as cooperation or teammate-selection benchmarks." / "**'Most relevant = lowest TTC' needs approval.**" / "No observation or reward field was changed for this check." / "Goal completion is `N/A (highway-env has no goal)`." / "No VDN/QMIX/MAPPO runs were performed; no learner performance or research hypothesis is validated here." / "Measured facts... keep-speed still survived all profiles... not evidence that denser traffic improves cooperative learning." / "technically ready as a contract/spawn harness, but **not ready as the benchmark baseline for H2**" / "Smallest proposed change (not implemented, needs approval)." / "Seeds: development-only 100-109." / `docs/SCENARIO_IMPLEMENTATION_LOG.md` "Unresolved: keep-speed gate still passes on all H1 profiles; relevance definition needs approval; no learner validation was run." / `docs/SCENARIO_TEST_REPORT.md`.

### M9B preflight — results/milestone9/preflight/m9b_preflight_20261121T093409Z/preflight_report.json

- meta scope="bounded_operational_smoke_check_only"; not_pilot=true; not_m9c=true; not_scientific_experiment=true.
- A provenance_note="Client version read from installed dist-info; server reports a build hash (not a semver), so server semver cannot be independently API-verified."
- TM note="TM settings read-back limited; recorded where API permits"; tm_state_pre note="Traffic Manager synchronous mode / random seed have setters but no getters in CARLA 0.9.16; restoration cannot be read back through the Python API."
- C note="Empty lists may mean none observed; *_error fields indicate API/capture issues."
- E PARTIAL; F notes="Observational comparison only; not proof of simulator isolation."; conclusion="observational_only_not_proof_of_isolation". errors=[].
- `docs/audit/milestone9a_fix.md` §9/§10 verbatim "Live CARLA isolation not proven..." etc. (see §11 below; quotes retained).

### docs/audit/milestone9_experimental_readiness.md

Title "Milestone 9 — Experimental Readiness Audit"; **"Overall readiness:** **NOT READY**..."**; "No frozen protocol...", M9 readiness "Five-seed runs remain exploratory", `docs/audit/milestone9a_implementation.md` "Do not claim statistical or performance conclusions from a single pilot pair." (Full "Identified risks and blockers" not reproduced; see file.)

### docs/audit/milestone9a_fix.md (verbatim §9/§10)

- "**Live CARLA isolation not proven:** fresh env/close/reset does not guarantee equivalent CARLA server world/TM/traffic-light phase/weather/unmanaged-actor state across pair members or episodes. No world reload was added to avoid unverified side effects."
- "**Background/traffic-light equivalence:** snapshots capture best-effort descriptors/states; unmanaged actor populations and traffic-light timing/phase may vary or be incompletely observable. Validator treats unstable/best-effort details as diagnostic per policy, so physical/behavioral equivalence is not guaranteed."
- "**CARLA actor IDs:** diagnostic only; not used as sole identity criterion."
- "**Cleanup semantics:** runner records/invalidates on `close()` exceptions and uses explicit lifecycle gates, but cannot verify internal partial CARLA-side cleanup without live simulator introspection."
- "**Atomic persistence bounds:** same-filesystem atomic replace/fsync used; catastrophic interruption during multi-file/manifest updates can still leave partially advanced but explicitly non-completed manifests/artifacts (not marked completed/valid)."
- "Actual CARLA server/world/TM state cleanliness... No CARLA run, no experiments, no results modified." etc.

### docs/audit/milestone9a_implementation.md (verbatim §8)

- "**CARLA nondeterminism/uncontrollable state:** exact scenario equivalence across runs is not guaranteed despite seeding/TM controls..."
- "**Selection RNG lifecycle in env:** pre-existing `CarlaMultiAgentEnv` initializes selection RNG once at construction and does not reseed on `reset()`... no in-env reset reseed hook added"
- "**V2X seed/reset coupling:** protected `V2XChannel.reset()` replays constructor seed (unchanged)... explicit per-episode `v2x_seed` is passed at env construction."
- "**Env-level `ending_reason`:** `envs/termination.py`/env info do not emit a canonical `ending_reason` string; runner/logging derive it from flags/steps (`derive_ending_reason`) without changing env semantics."
- "**End-to-end CARLA verification untested:** actual pilot pair execution, CARLA cleanup behavior under failures, and live scenario equivalence remain unverified until an authorized CARLA pilot is run."
- "**Metrics/analysis:** M9A provides logging/infrastructure only; no confirmatory statistical results. Five-seed runs remain exploratory per audit."
- "**Episode-horizon configurability in env:** ... baseline 300 ..."
- "The runner refuses execution unless `--pilot`... A new experiment ID/directory is created; existing result directories are not overwritten. Failed episode members invalidate the pair... raw artifacts/manifests are retained..."

### Milestone 8 / 8A smoke artifacts

- `results/milestone8a/validation/summary.json` notes="Small live validation only; not a safety proof and not a performance comparison."
- `results/milestone8a/smoke` aggregate n_episodes=1, no success; `docs/SCENARIO_*`-style not; M8 smoke min_ttc=null,jerk=null; M8A mean_min_ttc=null mean_jerk=null; `not available`.
- `results/milestone8/evidence.json` no limitation text; `results/milestone8/smoke_summary.json`.

### grouping/* 

- `grouping/learned_sel.py` NotImplementedError("learned selection is not implemented in Milestone 2; use NearestSelector or RandomSelector instead"); "future work"; "never mistaken for a working strategy."
- `docs/audit/V2X_INTEGRATION_DECISIONS.md`: V2X implemented but nothing calls it in that doc's snapshot; etc. (doc version-specific; note §12).
- `envs/v2x_adapter.py` docstring: "NOT filter... NOT normalize... age/intent... ignored by build_observation... kept available for logging / future use."
- `envs/v2x_channel.py` "open questions" `docs/v2x_channel.md`.

### QMIX/VDN integration & qmix run guide

`docs/audit/V2X_INTEGRATION_DECISIONS.md`; `results/qmix_run_guide.md`; `test/qmix-on-carla` commit "interface only, no learning claimed"; `docs/audit/milestone9a_fix.md` protected files.

### Repo-level

`docs/REPO_STATUS_AUDIT.md`, `docs/BRANCH_HANDOFF_FEAT_TEAMMATE_SELECTION.md` "Known Limitations and Technical Debt"; `docs/sota_B.md` evidence/citation cautions + GoMARL note; `docs/sota_A.md`; `docs/env_spec.md`.

### origin/feat/scenario-suite (not merged; quoted via git show)

`docs/SCENARIO_GATE_REPORT.md` "...does **not** demonstrate the intended ranking `oracle < nearest`..."; `docs/g6_diagnosis.md`; Stage-2 "...both scenarios remain unvalidated."; `docs/SCENARIO_SPEC_FOR_CARLA.md` (spec); branch `docs/SCENARIO_TEST_REPORT.md`. (see §4.6)

---
## 12. Inconsistencies

**[CARLA / HIGHWAY / CARLA-FREE / SOURCE CODE / DOCUMENTATION / EXPERIMENT RESULT / UNIT TEST]** Where docs, results, config, code, or commit hashes disagree. Numbers/hashes copied from cited files. No resolution implied.

### Names / strategy names

1. `grouping/learned_sel.py` exposes `learned_k` (name="learned_k"), `_SELECTORS` includes `learned_k`, but `select()` always raises `NotImplementedError(..."not implemented in Milestone 2...")`. Research Phase-2 docs (`docs/research/*`, untracked) and `docs/audit/V2X_INTEGRATION_DECISIONS.md` discuss `learned_k`, but M9 `STRATEGIES_DEFAULT=("nearest_k","random_k")` and `config.validate` rejects anything but `("nearest_k","random_k")`. Learned teammate selection NOT run. (`grouping/learned_sel.py`,`grouping/__init__.py`,`scripts/milestone9/config.py`,`docs/audit/V2X_INTEGRATION_DECISIONS.md`.)
2. `grouping/radius.py` strategy name is `nearest_k`, "not 'radius'" (docstring); file `radius.py`. Selection "NearestSelector".
3. `docs/SCENARIO_DESIGN.md` says "grouping/Top-K=2 ... not implemented here." yet repo has `grouping` Top-K=2 + selection_k=2 in M9; scenario docs on main predate grouping/M9 merge. Separate modules; not contradictory in code.
4. `docs/qmix_audit.md` says "no MAPPO implementation." but `marl/mappo.py` exists + `scripts/train_mappo_highway.py` + `tests/test_mappo.py` (MAPPO committed `80bf389`,`24ae44f`,`f0c14d7` 2026-11-15; audit dated 2026-11-09). `docs/qmix_audit.md` itself "no MAPPO implementation" vs repo has it (audit scope `qmix/vdn`, date predates MAPPO). `docs/REPO_STATUS_AUDIT.md` etc.
5. `docs/qmix_audit.md` open question: "QMIX and VDN expose different default reward_scale (1.0 vs 0.1)." BUT code `marl/qmix.py` `reward_scale=1.0`, `marl/vdn.py` `reward_scale=1.0`. Train scripts `--reward-scale 0.1`; `docs/three_way_results.md` `reward_scale=0.1`. `docs/PROGRESS.md` "reward scale 0.1"; `docs/qmix_audit` itself says trainer passes identical value. 
6. "GoMARL": earlier planning mentions GoMARL; `docs/sota_B.md` says "**'GoMARL' is not the paper's title or a verified canonical method name**" and refers to Du et al. "Goal-Oriented Multi-Agent Reinforcement Learning for Decentralized Agent Teams", IEEE CCNC 2026, DOI 10.1109/CCNC65079.2026.11366321. `docs/research/RESEARCH_DESIGN.md` (untracked) discusses it. No GoMARL in code.
7. "Trust-MARL": `docs/sota_B.md` verified name (Pan et al. arXiv:2506.12600, 2025 preprint); not implemented.
8. `docs/research/*` labels earlier V2X state; note inconsistency with current merged main (they were written 2026-11-29; §11).

### Numbers

9. **Pytest counts disagree across docs.** Required `pytest tests -q` here = **`3 errors in 15.61s`** (collection; py3.13.3+pytest8.3.4, no gymnasium/carla). Supplementary = **`330 passed, 23 skipped, 3 errors in 66.79s`**. Repo docs claim (not re-run, not validated): `docs/SCENARIO_TEST_REPORT.md` `19 passed`,`192 passed,4 skipped,33 deselected`,`20 passed`,`16 passed`,`5 passed,4 skipped`,`9 passed`,`pytest 9.2.0`,`Python 3.13.5`,`highway-env 1.12.1`; `docs/PROGRESS.md` `136 passed,4 skipped,33 deselected`,`136 passed,4 skipped`; `docs/SCENARIO_PROGRESS.md` `20 passed`,`19 passed`,`192...`,`207 passed,4 skipped,33 deselected`,`34 passed`,`36 passed`; branch `207 passed,4 skipped,33 deselected`. Actual `def test_` count here = 323 across **35** modules. `tests/test_termination.py` referenced in `docs/audit/*`? `scripts/test_termination.py` exists; `tests/test_termination.py` does NOT. (`docs/SCENARIO_TEST_REPORT.md` says `tests/test_highway_scenarios.py` 19 passed; current file 11 def-test+4 parametrize.)
10. **M8 `evidence.json` vs `smoke_summary.json`:** `steps_executed` nearest_k=20 in smoke_summary but `evidence.nearest_k.steps_executed`=20 vs `evidence.random_k.steps_executed`=10; smoke_summary random_k `steps_executed`=10. M8 smoke `config.steps`=20 but random_k ended at 10. `results/milestone8/evidence.json`,`results/milestone8/smoke_summary.json`. (nearest 20 in both.)
11. **M8A smoke nearest==random.** identical reward `-6.651484704897936`/`-0.3325742352448968`, `delta_*`=0; `docs/SCENARIO...`; selector no effect in this smoke config. `results/milestone8a/smoke/*`. 
12. **M8A validation nearest==random.** identical `-8.729181778628035`/`-0.2196745735874285`, 30 steps. `results/milestone8a/validation/summary.json`. `docs/audit/milestone9a_implementation.md` "selection RNG... not reseeded".
13. **M8 controller name mismatch.** `results/milestone8/config.json` controller=`marl.heuristic_controller.HeuristicController`; `docs/audit/milestone9a...`/M8 `evidence` says marl heuristic; M8A uses `controllers.observation_heuristic.ObservationHeuristicController`; M8 `controller` field `marl.heuristic_controller.HeuristicController`; `controllers/observation_heuristic.py` is separate module (Milestone 8A). M9 uses `controllers.observation_heuristic.ObservationHeuristicController`. `docs/audit/milestone9_experimental_readiness.md` references `controllers/observation_heuristic.py`. Two heuristic controllers exist (`marl/heuristic_controller.py`, `controllers/observation_heuristic.py`).
14. **State dim disagreement.** `docs/three_way_results.md` `state_dim=20`. `envs/highway_env.py` state=4×5=20 (HIGHWAY). `envs/carla_env.py` state=4×6=24 (CARLA). `test/qmix-on-carla` commit message "24-D state". `docs/qmix_audit.md` contract56 20-D (highway). `docs/audit/milestone9...` CARLA 56/6/6 obs but state 24. `marl/qmix.py` no hardcoded state_dim. 
15. **`results/qmix_highway/highway_training_metrics.csv` vs `docs/three_way_results.md`.** CSV=61 lines/30+30 episodes seeds0-29, episodes~5-300, NA metrics, NOT 15,000-step training; three-way says 15,000-step budget, seeds0-2 (+0-4 MAPPO), 90/150 episodes, 420 raw held-out, separate not-committed `results/raw`. `docs/PROGRESS.md` references `results/raw/...`. Committed `qmix_highway.pt`/`vdn_highway.pt` are the 30-episode demo checkpoints, not the three-way seed-0-2 checkpoints.
16. **`docs/PROGRESS.md` background vehicles.** says 12 minimum (lower ignored) + `docs/three_way` 12; train script `--background-vehicles 0` default; `docs/three_way` scenario 12; code `MIN_BACKGROUND_VEHICLES=12` scenario; `demo_qmix_highway` 0; actual three-way raw not present. Also `docs/PROGRESS` says reward scale 0.1 vs script default flag 0.1 vs `marl` constructor 1.0.
17. **PyTorch threads.** `docs/three_way_results.md` "CPU, 2 PyTorch threads"; `scripts/train_*` `--torch-threads 1` default; `docs/PROGRESS` doesn't pin. 
18. **V2X integration doc vs current main.** `docs/audit/V2X_INTEGRATION_DECISIONS.md` (branch `d4b5674`, 2026-11-16, pre-M9-merge) says V2X `envs/v2x_channel.py` "nothing calls it"; current main `envs/carla_env.py` supports `candidate_source="v2x"` and uses `V2XChannel`; M9 uses v2x. `docs/REPO_STATUS_AUDIT.md` current main notes. `docs/SCENARIO_DESIGN.md` says V2X channel not implemented in scenario layer (true; V2X is CARLA env separate).
19. **`docs/REPO_STATUS_AUDIT` / `docs/BRANCH_HANDOFF` branch hashes.** `docs/audit/milestone9_experimental_readiness.md` header `feat/teammate-selection` @ `a82dc6d`; `docs/audit/V2X_INTEGRATION_DECISIONS.md` `main @ d4b5674`; current main `c3c98f09...`. `docs/SCENARIO_PROGRESS.md` Stage A "baseline origin/main", commits f1156fa/...; current main c3c98f0. `docs/audit/V2X_INTEGRATION_DECISIONS.md` line refs `envs/carla_env.py:702-741`,`obs_builder.py:133-175`; current `obs_builder.py` 195 lines, `carla_env.py` 1529 lines (line numbers moved). `docs/qmix_audit.md` line refs `marl/qmix.py:...`,`marl/vdn.py:...` (as inspected then; current line counts differ; some `reward_scale` line 242/26 vs doc not line-pinned there; it cites lines for others). `docs/audit/milestone9a...` `grouping/__init__.py`/`envs/carla_env.py` "pre-existing uncommitted modifications"; current tree read-only here.
20. **H1 report commit.** `docs/H1_SCENARIO_EVALUATION_REPORT.md` "Code: commit `665b6b4`." raw JSON `metadata.git_sha=5d17e37c9d960690444732bf23811a56c75cdee0`. `git log`: `665b6b4` "feat: measure scripted policies on H1 profiles"; `5d17e37` child "docs: record stage D test results". H1 progress `docs/SCENARIO_PROGRESS.md` Stage E commit `665b6b4`; Stage D commit `faf8ef6`; actual `5d17e37`. 
21. **Branch `origin/feat/scenario-suite` gate numbering.** SCENARIO_GATE_REPORT original table labels G1,G2,G3,G4,G5,G6(VOI) with "G6 pass criterion oracle<nearest & none>all6" + G5; `docs/g6_diagnosis.md` fixed numbering renumbers earlier G3→G4, G4→G2(folded), G5→G5, G6→**G3 Information value**, adds **G6 Repeatability**; Stage2 note says Stage1 oracle2 (uncorrected `_oracle_ranks`) "must not be read as valid Stage 2 G3 results." Gate threshold G3 "oracle k=2 at least 15 percentage points below nearest k=2". `docs/SCENARIO_GATE_REPORT` says "fixed-numbering". 
22. **`docs/SCENARIO_TEST_REPORT` vs current repo.** reports env pytest9.2.0 py3.13.5 highway-env1.12.1; this inspection env py3.13.3 pytest8.3.4 no highway-env; `results/validation/environment_manifest` py3.12.10 venv. `docs/SCENARIO_PROGRESS` StageB `20 passed`, StageD `19 passed`, main `docs/SCENARIO_TEST_REPORT` `19 passed`. 
23. **H1 gate naming.** Main H1 "keep-speed gate" (not G1-G6); branch scenario-suite G1-G6. `docs/SCENARIO_DESIGN` main vs branch `docs/SCENARIO_DESIGN` modified. 
24. **CARLA version.** repo `docs/env_spec.md`,`docs/audit/*`,`scripts` `CARLA 0.9.16`; `results` `carla_version=0.9.16`,`client_version_dist=0.9.16`,`client_is_0_9_16=true`; `server_version=f06817e84`,`server_version_is_semver=false`; `results/validation` server=client=f06817e84. `docs/audit/pip_freeze*.txt` `carla-0.9.16-cp312-cp312-win_amd64.whl`. Part A PARTIAL because server semver not API-verifiable. **`docs/audit/milestone9_experimental_readiness.md` header `CARLA 0.9.16`.** 
25. **`docs/audit/pip_freeze` interpreter.** `pip_freeze.txt` lists `carla ... cp312` while default `pytest`=Python3.13; venv v2x-carla312=py3.12.10 has carla. `docs/audit/...` uses `C:\Users\souro\venvs\v2x-carla312`. `docs/SCENARIO_TEST_REPORT` py3.13.5 no carla. `results/validation` py3.12.10. Scenario raw JSON `python=3.13.5`. 
26. **`results/milestone9/readiness_pilot_*` (untracked)** vs no M9C results in `git ls-files`. M9 pilots created 2026-11-29, `git status` untracked, all `execution_status=failed`, no metrics; `results/milestone9` tracked only `preflight/m9b_...`. `results/validation` untracked. 
27. **`docs/PROGRESS.md` stage gate counts** `136 passed,4 skipped` (older) vs later `192 passed,4 skipped,33 deselected` (scenario) vs my `330 passed,23 skipped,3 errors`. 
28. **Empty required files.** `configs/env.yaml`,`configs/eval.yaml`,`configs/train.yaml`,`docs/architecture.md`,`scripts/evaluate.py`,`scripts/train.py`,`scripts/make_report.py`,`scripts/train.py`,`marl/__init__.py`,`grouping`(non-empty),`envs/__init__.py`,`envs/scenarios/__init__.py`(filled on scenario branch main has exports), `results/milestone8a...`, `docs/audit/diff_stat.txt`,`uncommitted.patch`,`results/vdn_toy_check/`, `tests/milestone9/`. `scripts/evaluate.py`,`scripts/train.py`,`scripts/make_report.py` 0 bytes despite docs/PROGRESS. (Cross-check `docs/audit/empty_files.txt`.)
29. **Missing referenced artifacts.** `results/raw/`,`results/raw/comparison`,`results/raw/eval`,`results/raw/plots`,`results/raw/scenarios`,`docs/protocol.md`,`docs/sota_rows_1.md`,`docs/sota_rows_2.md`,`scripts/validate_carla.py`,`scripts/m9b_preflight_smoke.py`,`scripts/make_report.py`(0),`scripts/plot_comparison.py`(exists! `docs/three_way` repro; not missing),`results/milestone9...scripts/m9b...`. `docs/three_way` repro `scripts/plot_comparison.py` exists. `docs/audit/milestone9a_implementation` `scripts/m9b_preflight_smoke.py` referenced by M9B meta but not in `scripts/`. `docs/three_way` `results/raw/...` not committed. 
30. **`scripts/plot_comparison.py` output dirs** `results/raw/plots`,`docs/figures` vs `results/qmix_highway`. `docs/three_way` says figures copied to `docs/figures`; raw plots not committed. `docs/PROGRESS` regen `results/raw/plots`. 
31. **`docs/audit/V2X_INTEGRATION_DECISIONS.md` `get_candidates()` raw world state** vs current `candidate_source=v2x`. See (18).
32. **`docs/qmix_audit.md` `tests/test_qmix.py:173`** "asserts old per-agent key shape" bug noted; current `tests/test_qmix.py` 13 tests; not re-run here.
33. **`docs/SCENARIO_*` mtime `docs/H1...` 2026-11-23 vs commit dates 2026-11-20** (filesystem vs git dates differ); inspection uses filesystem mtime for §9. **Encoding artifacts in source docs** e.g. `docs/SCENARIO_DESIGN.md` `±`/`→` rendered as `A`/`A�0.75` (source encoding not UTF-8 clean); `docs/...` `—`/`'`. Quotes in §11 marked verbatim from file but console rendering can differ. 

---

## Open items you could not determine

- **learned_k** training objective, architecture, checkpoint, validation/test split, genuine effect on policy input (not implemented).
- **No 3-way (nearest_k/random_k/learned_k) CARLA or Highway paired results**; no M9C; only nearest_k vs random_k smoke/pilot evidence; M9 pilots failed; not determinable whether selector affects outcomes.
- **No CARLA server launched** in this inspection; live reproducibility/isolation, TM read-back, route feasibility, cleanup, unmanaged actors, traffic-light phase, weather restoration, CARLA determinism — not verified (M9B PARTIAL/observational).
- **`results/raw/`** (comparison/eval/plots/scenarios; collapse_check, run_metadata, raw per-episode) gitignored & not present; three-way raw numbers can't be re-derived here.
- **`docs/protocol.md`, `docs/sota_rows_1/2.md`, `scripts/validate_carla.py`, `scripts/m9b_preflight_smoke.py`, `scripts/train.py`, `scripts/evaluate.py`, `scripts/make_report.py`, empty `configs/*.yaml`, `docs/architecture.md`** absent/empty.
- **Pilot-run metrics** for `results/milestone9/readiness_pilot_*`: none (failed before steps; step CSVs header-only); `step_log_count=0`.
- **steps/s (ticks/s)** not logged in any artifact inspected.
- **min_ttc / jerk** null in M8/M8A smoke + validation; `mean_min_ttc`/`mean_jerk`=null; `success`=false; no CARLA driving-performance metrics for M9B.
- **Exact per-step pool/selected/missing for M8/M8A** beyond provided aggregates + `per_step_log.csv` raw (not tabulated).
- **Figure pixel content** not verifiable (no image input in this model); titles/axes taken from generating script; no caption files. `results/keep_speed.png`, `results/qmix_highway/*.png` no in-repo generator found on main.
- **`docs/three_way_results.md` raw CIs** rely on not-committed `results/raw/eval/*`; only doc-rounded values copyable.
- **`docs/qmix_audit.md` line-number references** not re-validated against current line counts.
- **`results/qmix_highway` checkpoint internals** (network shapes beyond `QMIX.from_checkpoint` checks; torch load) not inspected without running.
- **`origin/feat/scenario-suite` raw scenario JSON** (`results/raw/scenarios/*`, gitignored) not present; only committed doc tables via `git show`.
- **`tests/` collected per-parametrized counts** per module not available in this env (3 collection errors); only `def test_`+parametrize counts; venv full-suite aborts native (`Fatal Python error: Aborted`), one `F` before abort not attributed.
- **M8A `episode_results.json`/`episodes.json` per-episode V2X detail** not aggregated here beyond summary; `min_ttc`/`jerk` null.
- **Untracked pre-existing files** preserved; authorship not claimed (`docs/research/*`, `docs/audit/*`, `docs/REPO_STATUS_AUDIT.md`, `docs/BRANCH_HANDOFF_*`, `results/validation`, `results/milestone9/readiness_pilot_*`, `scripts/smoke_connect.py`, `results/vdn_toy_log.csv`...); my scratch only in `C:\Users\souro\AppData\Local\Temp\opencode`, not in repo.
