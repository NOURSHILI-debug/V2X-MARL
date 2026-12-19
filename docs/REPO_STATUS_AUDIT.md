> **SUPERSEDED (review of 2026-12-13).** This audit is a snapshot of the repository as checked on 2026-11-22 and is kept unchanged for the record. It is superseded by `docs/DECISIONS.md`. Do not read its findings as the current state of the repository.

# REPO_STATUS_AUDIT.md

## 1. Executive Summary

This audit is an evidence-based snapshot of `C:\Users\souro\Desktop\V2X-MARL` as checked on **2026-11-22**. It compares the current repository against the original 50/50 plan in `C:\Users\souro\Downloads\parallel_plan_50_50.pdf` and inspects source code, tests, configs, docs, Git history, and result artifacts.

**Bottom line:** the repository contains substantial environment, V2X, grouping, M9 experiment-infrastructure, and Highway MARL scaffolding, but it does **not** yet support a scientifically defensible answer to the central research question. The main blocker is that `learned_k` teammate selection is not implemented/trained/validated as a CARLA-ready selector, and there is no 3-variant paired CARLA evaluation with frozen protocol and statistical analysis.

**Highest-confidence completed contributions (evidence-backed):**
- Shared env contract primitives exist (`envs/base.py`, `tests/test_contract.py`, `docs/env_spec.md`). [SOURCE CODE, UNIT TEST, DOCUMENTATION]
- 56-D CARLA observation builder, action masks, reward/termination/safety modules, and CARLA env integration exist. [SOURCE CODE, UNIT TEST]
- V2X channel + adapter + env integration exist, with CARLA-free tests. [SOURCE CODE, UNIT TEST/INTEGRATION TEST]
- Grouping interface with `nearest_k`, `random_k`, padding/fixed-k semantics exists; `learned_k` is a placeholder raising `NotImplementedError`. [SOURCE CODE, UNIT TEST]
- Milestone 9 paired-runner infrastructure (config, seed derivation, atomic logging/checksums, snapshot/pair validation, lifecycle handling) exists with CARLA-free tests. [SOURCE CODE, UNIT TEST/INTEGRATION TEST]
- Highway QMIX/VDN/MAPPO training/evaluation scripts and Highway artifacts exist. [SOURCE CODE, TRAINING ARTIFACT, DOCUMENTATION]

**Highest-confidence gaps/blockers:**
- `learned_k` not implemented; no learned selector checkpoint/provenance for CARLA. [SOURCE CODE]
- M9 config/runner only supports `nearest_k` vs `random_k` (`strategies must be exactly ('nearest_k','random_k')`). [SOURCE CODE]
- No frozen `docs/protocol.md`; no M9C paired statistical analysis for 3-variant CARLA blocks. [SOURCE CODE/DOCUMENTATION]
- Phase 2/3 plan deliverables missing/empty: `scripts/train.py` (0B), `scripts/validate_carla.py` missing, `configs/scenarios.yaml/env.yaml/train.yaml/eval.yaml` (0B), `envs/scenarios/__init__.py` (0B), `docs/sota_rows_1.md` missing. [SOURCE CODE/DOCUMENTATION]
- No live CARLA 3-variant experiment answering the central RQ. [EXPERIMENT RESULT: absent]

**Audit boundary:** Read-only inspection. No CARLA launched, no training/experiments run, no files modified except creation of this report.

## 2. Project Objective and Research Question

**Central research question (user-provided, aligned with branch handoff/M9C design):**
> Does learned teammate selection improve cooperative V2X driving compared with fixed nearest-neighbor and random teammate selection when group size is held constant?

**Operational requirements implied by repo/plan:**
- Three comparable selector variants: `nearest_k`, `random_k`, `learned_k`.
- Fixed `k` across variants (current M9 config enforces `k=2`).
- Equivalent candidate pool / V2X / environment conditions.
- Driving policy controlled across selector variants.
- Matched scenario seeds/pairing and independent seed streams.
- Metrics + paired statistical analysis sufficient for a defensible claim.

**Current answerability:** **Not answerable yet** from existing artifacts. Existing results include M7 comm-sensitivity, M8/M8A heuristic smoke, M9B preflight, and Highway MARL training artifacts, but no 3-variant CARLA paired selector comparison. [EXPERIMENT RESULT, INFERENCE]

## 3. Original 50/50 Work Distribution

Source: `parallel_plan_50_50.pdf` (4 pages, 38,257 bytes, `C:\Users\souro\Downloads\parallel_plan_50_50.pdf`). Extracted via `pypdf` using `py -3`. [DOCUMENTATION]

### 3.1 Plan summary (as extracted)

| Phase | "You" days | "Her" days | Focus |
|---|---:|---:|---|
| Phase 0 Contract (days 1-2) | 1.5 | 2.0 | Contract, toy/highway feasibility, toy env |
| Phase 1 Core env and algorithms (weeks 1-2) | 9 | 11 | CARLA env v1, reward/obs/metrics/baselines/SOTA; QMIX/MAPPO/highway adapter/SOTA |
| Phase 2 Scenarios, V2X, grouping (weeks 3-4) | 11 | 8 | Scenarios/train/validate CARLA; V2X channel/grouping/learned selection |
| Phase 3 Integration and protocol (week 5) | 6.5 | 7 | Protocol freeze, CARLA env v2 with V2X+grouping, paired eval; protocol, tuning, analysis scripts |
| Phase 4 Experiments (weeks 6-7) | 9 | 9 | Main CARLA runs, unseen-town eval, V2X robustness, demos; reproduction review, selection analysis, group-size sweep, stats/final tables |
| Phase 5 Report (week 8) | 4 | 4 | Report sections, README/repro, presentation split |
| **Total** | **41** | **41** | ~50/50 |

### 3.2 Complete task ownership matrix

Status labels used: COMPLETE; IMPLEMENTED, NOT FULLY VALIDATED; PARTIAL; NOT IMPLEMENTED; BLOCKED; REPLACED BY EQUIVALENT; NOT APPLICABLE. Evidence types cited per row.

| Phase | Original task | Owner | Required deliverable | Original acceptance criteria | Actual repository status | Evidence | Remaining work |
|---|---|---|---|---|---|---|---|
| 0 | Write `envs/base.py`, `tests/test_contract.py`, update `env_spec.md` (candidate schema, info keys, 6 actions) | You | 3 files pushed; contract test passes on toy and CARLA | Contract files exist; `MultiAgentEnv` ABC, required info keys, 6-action enum/candidate constants in base; contract tests present. CARLA pass not evidenced in this audit. | IMPLEMENTED, NOT FULLY VALIDATED | `envs/base.py:1-72` defines ABC/Action/REQUIRED_*; `tests/test_contract.py:1-175`; `docs/env_spec.md:1-195` [SOURCE CODE, UNIT TEST, DOCUMENTATION] | Run/record contract on CARLA server; resolve ToyEnv strict-contract drift. |
| 0 | Install highway-env, check multi-agent config on one scenario | Her | Short feasibility note; N controlled vehicles run with discrete actions | `highway-env` in requirements; `envs/highway_env.py` and `scripts/test_highway.py` exist; no explicit feasibility note found. | PARTIAL | `requirements.txt:4 highway-env>=1.10`; `envs/highway_env.py`; `scripts/test_highway.py`; no `feasibility` note doc found [SOURCE CODE, DOCUMENTATION gap] | Add feasibility note/artifact with exact scenario/config and run evidence. |
| 0 | Fix `toy_env.py` to spec: reset returns `(obs,info)`, dict terminated/truncated, seeded random starts, freeze at goal, goal bonus, `RewardCalculator` wired in | Her | Pushed toy env; contract test passes; scripted clean crossing scores above crash | Toy env exists but strict contract failures indicate drift (`obs_dim/n_actions` attrs, `goal_reached` info key). `RewardCalculator` not obviously wired in toy env. | PARTIAL | `tests/test_contract.py:139-175`; strict run in this audit: 16 passed, 2 failed, 9 deselected (`test_attributes[toy]`, `test_info_keys[toy]`) [UNIT TEST]; `envs/toy_env.py` present [SOURCE CODE] | Align ToyEnv with contract (attrs/info keys), wire reward semantics as required, re-run strict contract. |
| 1 | Collision sensor and termination (collision, goal, timeout, stuck) | You | `carla_env.py` v1; forced collision ends episode with `collision=True` in info | `CollisionMonitor`, termination evaluator, CARLA env wiring exist. Forced-collision live CARLA evidence not run in this audit. | IMPLEMENTED, NOT FULLY VALIDATED | `envs/safety.py`; `envs/termination.py:11-159`; `envs/carla_env.py` imports/uses termination & monitor [SOURCE CODE, UNIT TEST: `tests/test_collision_monitor.py`, `tests/test_termination_logic.py`] | Live CARLA forced-collision validation artifact. |
| 1 | Observation vector (ego 8, route 6, candidates 36, mask 6 = 56) and action masks | You | Obs builder; shape (56,), no NaNs over 100 episodes, lane-change masked where no adjacent lane | Implemented; obs builder has shape/finite/clipping and mask logic. 100-episode CARLA proof not present. | IMPLEMENTED, NOT FULLY VALIDATED | `envs/obs_builder.py:10-195`; `tests/test_obs_builder.py` (7 tests) [SOURCE CODE, UNIT TEST] | CARLA 100-episode obs validity artifact. |
| 1 | Reward from `RewardCalculator`, plus team reward (weights agreed against spec §6) | You | Reward integration; logged per-term rewards; scripted "drive on" beats "crash" | RewardCalculator and integration exist; team reward present. Scripted comparison artifact not found. | IMPLEMENTED, NOT FULLY VALIDATED | `envs/reward.py`; `envs/reward_integration.py`; `tests/test_reward.py` (20 tests) [SOURCE CODE, UNIT TEST] | Produce scripted drive-vs-crash CARLA/baseline evidence. |
| 1 | Per-episode metrics CSV, plus random and scripted baselines | You | Baseline table; success, collision, travel time, jerk for both baselines | M8A/M9 runners produce CSV/JSON summaries; random/scripted baselines exist in pieces. Canonical Phase 1 baseline table not found. | PARTIAL | `scripts/m8a_run.py`, `scripts/milestone9/run_paired.py`, `results/milestone8a/smoke/*` [SOURCE CODE, EXPERIMENT RESULT] | Create Phase 1 baseline table artifact with required metrics. |
| 1 | SOTA rows: VDN, QMIX, MAPPO, checked against papers | You | `docs/sota_rows_1.md`; row fields as specified | `docs/sota_rows_1.md` missing. `docs/sota_A.md` has VDN/QMIX/MAPPO rows but not named deliverable. | PARTIAL | `docs/sota_A.md` exists; `docs/sota_rows_1.md` absent [DOCUMENTATION] | Create `docs/sota_rows_1.md` with required columns/citations. |
| 1 | QMIX (mixer with hypernetworks, uses `state()`) | Her | `marl/qmix.py`; learning curve on fixed toy env at least matches VDN | QMIX implemented with hypernetwork mixer, state-conditioned, double_q option; toy learning-curve comparison artifact not clearly present. | IMPLEMENTED, NOT FULLY VALIDATED | `marl/qmix.py:1-200+`; `tests/test_qmix.py`, `tests/test_qmix_correctness.py` [SOURCE CODE, UNIT TEST] | Fixed toy-env learning curve comparison vs VDN. |
| 1 | MAPPO (shared actor, centralized critic, GAE, action masks) | Her | `marl/mappo.py`; learning curve on fixed toy env above random | MAPPO implemented with shared actor, centralized critic, GAE, masked logits; toy learning curve above random not clearly evidenced. | IMPLEMENTED, NOT FULLY VALIDATED | `marl/mappo.py:1-120+`; `tests/test_mappo.py` [SOURCE CODE, UNIT TEST] | Fixed toy-env MAPPO curve vs random. |
| 1 | Highway adapter v1 (obs, candidates, 6-to-5 action mapping, info keys) | Her | `envs/highway_adapter.py`; contract test passes on highway-env | Actual file is `envs/highway_env.py` (`HighwayV2XEnv`), not `highway_adapter.py`; supports contract56 and action mapping/masks. | REPLACED BY EQUIVALENT | `envs/highway_env.py`; `tests/test_highway_adapter.py` (13 tests); `tests/test_contract.py` includes highway factory [SOURCE CODE, UNIT TEST] | Confirm contract pass on installed highway-env in CI/log; document naming deviation. |
| 1 | SOTA rows: GoMARL, Trust-MARL, cooperative-driving MARL | Her | `docs/sota_rows_2.md`; merged into one table | `docs/sota_rows_2.md` missing; `docs/sota_B.md` has broader coop-driving SOTA rows including GoMARL/Trust-MARL/others. | PARTIAL | `docs/sota_B.md`; missing `docs/sota_rows_2.md` [DOCUMENTATION] | Produce named deliverable and merged table. |
| 2 | Scenario suite (intersection, merge, lane change) with seeded generator, `scenarios.yaml` | You | `envs/scenarios/`; same seed gives same spawns/routes/goals | `envs/scenarios/__init__.py` 0B; `configs/scenarios.yaml` 0B. No intersection/merge/lane-change scenario suite. | NOT IMPLEMENTED | file sizes/contents [SOURCE CODE] | Implement scenario suite + seeded generator + tests. |
| 2 | Train and unseen town split, scenario ID logging, determinism test | You | Split config, test; identical trajectories same seed | No split config; M9 hardcodes Town03. Determinism tests limited; no trajectory-identity CARLA test artifact. | NOT IMPLEMENTED | `scripts/milestone9/config.py:84-85 Town03 only`; empty config files [SOURCE CODE] | Add split config, scenario ID logging, determinism test. |
| 2 | `scripts/train.py`: config-driven, `--env`, `--device`, checkpoint and resume, CSV logging | You | Runner; runs on toy with config and resumes after kill | `scripts/train.py` is 0B. Other train scripts exist (`train_qmix_highway.py`, `train_mappo_highway.py`, `train_toy.py`). | PARTIAL / REPLACED BY EQUIVALENT (incomplete) | `scripts/train.py` 0 bytes; other train scripts present [SOURCE CODE] | Either implement `train.py` per spec or document accepted equivalent with same CLI/behavior. |
| 2 | `scripts/validate_carla.py` (contract test, smoke training, steps per second, random-baseline check) | You | Writes `results/validation/<commit>.json` in <15 min | Missing. Some validation scripts exist (`m8a_validate_controller.py`, `smoke_heuristic_carla.py`, `check_*`). | NOT IMPLEMENTED | file absent; other scripts present [SOURCE CODE] | Implement required validator and output schema. |
| 2 | First validation of her VDN, QMIX, MAPPO on CARLA, report to her | You | Report pass/fail per algorithm and steps/s | No CARLA validation report for VDN/QMIX/MAPPO found. Highway three-way results exist, explicitly not CARLA. | NOT IMPLEMENTED | `docs/three_way_results.md` says "single highway scenario, not CARLA"; no CARLA report artifact [DOCUMENTATION] | Run CARLA validation and publish report. |
| 2 | V2X channel as a pure function (range, delay, packet loss, seeded) with unit tests | Her | `v2x_channel.py`; loss/delay rates match settings over 10,000 messages | Implemented as `envs/v2x_channel.py` class/module (pure NumPy), seeded, range/delay/loss; tests include empirical loss-rate checks. | COMPLETE | `envs/v2x_channel.py:1-260+`; `tests/test_v2x_channel.py` 16 tests [SOURCE CODE, UNIT TEST] | Keep protected; no contract change. |
| 2 | Grouping interface plus radius and random variants (fixed k) | Her | `grouping/`; all variants return exactly k teammates, or padded and masked | Implemented: `Selection` + nearest/random + factory + padding/missing slots. | COMPLETE | `grouping/base.py`, `radius.py`, `random_sel.py`, `__init__.py`; `tests/test_grouping.py` 21 tests [SOURCE CODE, UNIT TEST] | Extend to learned_k when ready. |
| 2 | Learned selection (attention top-k, fixed k) | Her | `grouping/learned_sel.py`; trains on highway-env, selection weights logged | Placeholder only; raises `NotImplementedError`. No training/logged weights. | NOT IMPLEMENTED | `grouping/learned_sel.py:1-42` [SOURCE CODE] | Implement model, training, checkpoint, logs, CARLA-compatible interface. |
| 3 | Both: freeze protocol (seeds, checkpoint rule, step budget, metrics, paired evaluation) | Shared | `docs/protocol.md`; both sign off | `docs/protocol.md` missing. Audit/proposal docs exist but not frozen sign-off protocol. | NOT IMPLEMENTED | `docs/protocol.md` absent; `docs/audit/milestone9_experimental_readiness.md` exists [DOCUMENTATION] | Draft, review, sign off, freeze. |
| 3 | Plug V2X channel and grouping into CARLA env (candidates come from received messages) | You | CARLA env v2; contract test passes with each of 3 variants | V2X+nearest/random integrated. `learned_k` not available; 3-variant contract pass impossible. | PARTIAL | `envs/carla_env.py` selection/v2x config and obs path [SOURCE CODE]; M9B/M8A artifacts [LIVE CARLA smoke] | Implement learned_k and validate all 3 variants. |
| 3 | Paired evaluation harness: same scenario seeds for every variant, unseen towns, CSV output, bootstrap CIs | You | `scripts/evaluate.py`; one command evaluates checkpoint on all test seeds | M9 runner has pairing, CSV/JSON, validation, manifests; but only nearest/random, Town03 only, no bootstrap CIs. `scripts/evaluate.py` is 0B. | PARTIAL | `scripts/milestone9/run_paired.py`, `config.py`, `logging.py`, `validate_pair.py`; `scripts/evaluate.py` 0B [SOURCE CODE] | Add 3-variant support, unseen-town, bootstrap CI, single-command eval. |
| 3 | Both: freeze protocol | Shared | `docs/protocol.md`; as above | Same as above. | NOT IMPLEMENTED | same | same |
| 3 | Hyperparameter tuning of VDN, QMIX, MAPPO on highway-env, learning curves | Her | Config files and curves; each method beats random on highway scenario | Highway training scripts and result artifacts exist (`results/qmix_highway/*`, three-way docs). "Beats random" needs artifact-based confirmation per method. | PARTIAL | `scripts/train_qmix_highway.py`, `train_mappo_highway.py`, `docs/three_way_results.md`, `results/qmix_highway/*` [SOURCE CODE, TRAINING ARTIFACT, DOCUMENTATION] | Consolidate config files/curves and explicit random-baseline comparison per method. |
| 3 | Analysis scripts: statistics, tables, plots (success, collision, travel time, jerk, with CIs) | Her | `scripts/make_report.py`; produces final tables/figures from CSVs | `scripts/make_report.py` is 0B. `evaluate_comparison.py` and `plot_comparison.py` provide partial analysis/plots. | PARTIAL | `scripts/make_report.py` 0B; `scripts/evaluate_comparison.py`, `scripts/plot_comparison.py` exist [SOURCE CODE] | Implement report pipeline for required metrics/CIs. |
| 4 | Run main experiments: 3 grouping variants × 2 seeds on CARLA, overnight queue, monitoring, crash recovery | You | Raw results in `results/raw/`; all 6 runs finished with frozen checkpoint rule | Not present. M9 runner exists but no 3-variant main CARLA runs. | NOT IMPLEMENTED | absence in `results/`; M9 constraints [SOURCE CODE, EXPERIMENT RESULT absent] | Implement blockers, then run controlled main experiments. |
| 4 | Unseen-town evaluation with paired harness | You | `results/eval/`; every variant evaluated on same test seeds | Not present; Town03 hardcoded in M9 config. | NOT IMPLEMENTED | `scripts/milestone9/config.py:84-85` [SOURCE CODE] | Add unseen-town config/splits and run eval. |
| 4 | V2X robustness runs (delay, packet loss) | You | Robustness table; at least one delay and one loss setting for every variant | M7 has sensitivity artifacts; not 3-variant, not main-protocol table. M9 config currently forces loss=0, delay=0. | PARTIAL | `results/milestone7/*`; `scripts/milestone9/config.py:120-124` [EXPERIMENT RESULT, SOURCE CODE] | Run protocol-compliant robustness matrix for all variants. |
| 4 | Demo videos and trajectory visualizations | You | `demo/`; one clip per variant | No `demo/` dir; some plotting/visual scripts exist. | NOT IMPLEMENTED | repo tree; `scripts/visualize_run.py` exists [SOURCE CODE] | Generate per-variant clips/trajectories. |
| 4 | Review reproduction runs (VDN, QMIX, MAPPO in CARLA, results from your queue) | Her | Short analysis; learning curves compared and explained | No CARLA reproduction runs found. Highway comparison docs exist. | BLOCKED | no CARLA VDN/QMIX/MAPPO run artifacts; depends on CARLA runs [EXPERIMENT RESULT absent] | Run CARLA reproductions, then analyze. |
| 4 | Selection analysis: who gets chosen (distance, speed, TTC) for learned vs radius | Her | Figures; at least one plot comparing learned selection with radius selection | Learned selector absent. Some selection logs exist in M8A/M9 infra, but not learned-vs-radius analysis. | BLOCKED | `learned_sel.py` placeholder [SOURCE CODE] | Implement learned_k, log selection features, produce plots. |
| 4 | Group-size sweep on highway-env as supporting ablation, labelled as development data | Her | Sweep plots; k=1,2,3,4 compared | Not found in results/docs. | NOT IMPLEMENTED | results/docs search [DOCUMENTATION/RESULT absent] | Run sweep and label as dev ablation. |
| 4 | Statistics and final tables for main question: does selection add value beyond group size? | Her | Final tables; CIs for all variants | Not possible without 3-variant main results. | BLOCKED | missing 3-variant results/analysis [EXPERIMENT RESULT absent] | Complete experiments + paired stats. |
| 5 | Report sections: environment, scenarios, V2X, protocol, experimental setup. README and reproducibility notes. Half of presentation | You | Draft sections | Docs exist partially (`env_spec`, audits, handoff), README is 0B, no protocol, no final report sections. | PARTIAL | `README.md` 0B; docs exist [DOCUMENTATION] | Write report sections and reproducibility notes after evidence exists. |
| 5 | Report sections: SOTA, algorithms, grouping, results and analysis, conclusion. Half of presentation | Her | Draft sections | SOTA/three-way docs exist partially; final results/analysis/conclusion for main RQ absent. | PARTIAL | `docs/sota_B.md`, `docs/three_way_results.md` [DOCUMENTATION] | Complete after main experiment/analysis. |
| 5 | Each proofreads other's sections | Shared | Proofread complete | No final report draft. | NOT IMPLEMENTED | absence [DOCUMENTATION] | Do after drafts. |

## 4. Current Git and Repository State

### 4.1 Commands recorded before investigation

```powershell
git branch --show-current
git status --short
git log -1 --oneline
git log --oneline --decorate -15
git diff --stat
git diff --cached --stat
```

**Observed (audit start, 2026-11-22):**
- Branch: `main`
- Status: `?? docs/BRANCH_HANDOFF_FEAT_TEAMMATE_SELECTION.md` (pre-existing untracked handoff; left untouched)
- HEAD: `906c8f2 Merge pull request #7 from NOURSHILI-debug/feat/teammate-selection`
- `git diff --stat`: empty; `git diff --cached --stat`: empty. [SOURCE CODE/Git]

### 4.2 Repository inventory

- Tracked/non-ignored file inventory snapshot (excluding `.git`, `__pycache__`, `.pytest_cache`): **192 files**.
- By extension: `.py` 96, `.json` 25, `.md` 24, `.png` 19, `.txt` 12, `.csv` 6, `.yaml` 4, `.ini` 2, `.pt` 2, `.gitignore` 1, other 1. [SOURCE CODE]

### 4.3 Preservation note

This audit created only `docs/REPO_STATUS_AUDIT.md`. No existing files were modified. No git-mutating commands were run. No CARLA/training/experiments were launched.

## 5. Full Repository Architecture

```mermaid
flowchart TD
    A[configs/*.yaml mostly empty] --> B[envs/base.py MultiAgentEnv]
    B --> C[envs/carla_env.py]
    B --> D[envs/highway_env.py]
    B --> E[envs/toy_env.py]
    F[envs/obs_builder.py 56D protected contract] --> C
    F --> D
    G[envs/v2x_channel.py protected] --> H[envs/v2x_adapter.py]
    H --> C
    I[grouping/base.py Selection] --> J[nearest_k]
    I --> K[random_k]
    I --> L[learned_k NotImplemented]
    J --> M[grouping.make_selector]
    K --> M
    L --> M
    M --> C
    N[controllers/observation_heuristic.py] --> O[scripts/milestone9/run_paired.py]
    P[scripts/milestone9/config.py] --> O
    Q[scripts/milestone9/logging.py] --> O
    R[scripts/milestone9/validate_pair.py] --> O
    O --> C
    S[marl/qmix.py] --> T[scripts/train_qmix_highway.py]
    U[marl/vdn.py] --> T
    V[marl/mappo.py] --> W[scripts/train_mappo_highway.py]
    D --> T
    D --> W
    X[scripts/evaluate_comparison.py] --> Y[Highway results]
```

### 5.1 Package roles

| Package/path | Role | Maturity | Evidence |
|---|---|---|---|
| `envs/` | Env contract, CARLA/highway/toy envs, obs builder, V2X, reward/termination/safety | Partial-high | [SOURCE CODE] |
| `grouping/` | Selector contract + nearest/random; learned placeholder | Partial | [SOURCE CODE, UNIT TEST] |
| `controllers/`, `policies/`, `marl/heuristic_controller.py` | Heuristic driving controllers | Implemented for smoke/validation | [SOURCE CODE] |
| `marl/` | VDN/QMIX/MAPPO/buffers/networks/normalization | Implemented; Highway evidence | [SOURCE CODE, TRAINING ARTIFACT] |
| `scripts/milestone9/` | Paired CARLA experiment infra | Implemented CARLA-free, partial for M9C | [SOURCE CODE, UNIT TEST] |
| `scripts/train_*`, `evaluate_comparison.py` | Highway training/eval | Implemented, Highway-only | [SOURCE CODE, TRAINING ARTIFACT] |
| `results/` | M7/M8/M8A/M9B/Highway artifacts | Mixed | [EXPERIMENT RESULT] |

## 6. Environment and Observation Contracts

### 6.1 Base contract

`envs/base.py` defines `MultiAgentEnv` ABC: `reset(seed=None)->(obs,info)`, `step(actions)->(obs,rewards,terminated,truncated,info)`, `state()`, `action_masks()`, `close()`. Required info keys: step `(collision, goal_reached, steps)`, episode `(success, min_ttc, jerk)`. Defines 6-action `Action` enum and candidate block helpers (`M_CANDIDATES=6`, `CAND_FEATURES=6`). [SOURCE CODE `envs/base.py:1-72`]

### 6.2 Observation builder (protected)

`envs/obs_builder.py` builds 56-D normalized observation: `EGO=8, ROUTE=6, M_CANDIDATES=6, CAND_FEATURES=6, MASK=6`. Scaling: `V_MAX=30`, `A_MAX=8`, `D_MAX=150`, `LANE_WIDTH_MAX=6`, `MAX_LANES=6`, `ROUTE_FRAME_MAX=20`, `CANDIDATE_RANGE=50`. Emergency brake mask forced valid. Candidates sorted by distance then actor id; missing slots zero with `valid=0`. [SOURCE CODE `envs/obs_builder.py:1-195`]

### 6.3 CARLA env

`envs/carla_env.py` supports CARLA 0.9.16 synchronous setup, Town03 default, `N_AGENTS=4`, `OBS_DIM=56`, `N_ACTIONS=6`, `TICKS_PER_STEP` for 5Hz decision at 20Hz sim, `MAX_STEPS=300`. Configurable: `selection_mode/k/seed`, `candidate_source` (`ground_truth`/`v2x`), V2X config/seed/broadcasters, spawn mode cluster/default, `max_steps`. Integrates V2X channel/adapter/selector, reward calculator, termination, safety, metrics. [SOURCE CODE `envs/carla_env.py`]

### 6.4 Highway env

`envs/highway_env.py` provides `HighwayV2XEnv` with `obs_layout` `kinematics25` or `contract56`, 6-action mapping/masks, candidate extraction, and contract56 formatting. Used by Highway training scripts. [SOURCE CODE `envs/highway_env.py`]

### 6.5 Toy env

`envs/toy_env.py` exists but strict contract mode shows drift: missing `obs_dim/n_actions` attributes and `goal_reached` info key mismatch in current strict run. [UNIT TEST executed 2026-11-22]

## 7. V2X Architecture and Parameters

### 7.1 Channel (protected)

`envs/v2x_channel.py`: pure NumPy broadcast channel, message `[x,y,vx,vy,heading,intent]`. `V2XConfig` defaults: `range_m=50.0`, `delay_steps=0`, `loss_prob=0.0`. Deterministic seeded RNG, `reset(seed)` replay, `step()` returns per-receiver `ReceivedMessage(sender_id, age, message)` and stats. `episode_stats()` aggregates sent/delivered/dropped/mean_age. [SOURCE CODE `envs/v2x_channel.py:1-260`]

### 7.2 Adapter

`envs/v2x_adapter.py` converts `ReceivedMessage` to world-frame candidate dict with `actor_id,x,y,vx,vy,yaw,valid,age,intent`. No range/normalization/obs filtering (delegated). [SOURCE CODE `envs/v2x_adapter.py:1-91`]

### 7.3 Env integration

CARLA env validates `candidate_source` as `ground_truth|v2x`; V2X channel created only in V2X mode. Reset clears V2X state; reset obs uses `advance_v2x=False` so first action is teammate-blind (empty inbox). During step, V2X advances once per decision step, builds senders from post-tick vehicle state, converts received messages to candidates, runs selector, and passes selected records to obs builder. [SOURCE CODE, LIVE CARLA smoke evidence in M8/M8A/M9B artifacts]

### 7.4 V2X parameter table

| Parameter | Actual value | Source | Meaning | Frozen/configurable |
|---|---:|---|---|---|
| `range_m` default | 50.0 | `envs/v2x_channel.py` | Euclidean comm range | Configurable; M9 enforces 50 |
| `delay_steps` default | 0 | `envs/v2x_channel.py` | Decision-step delay | Configurable; M9 enforces 0 |
| `loss_prob` default | 0.0 | `envs/v2x_channel.py` | Bernoulli loss | Configurable; M9 enforces 0 |
| `candidate_source` M9 | `v2x` | `scripts/milestone9/config.py` | Candidate origin | M9 frozen |
| `broadcasters` M9 | `cavs_and_background` | `scripts/milestone9/config.py` | Sender set | M9 frozen |
| Message | `[x,y,vx,vy,heading,intent]` | `envs/v2x_channel.py` | Payload | Protected behavior |

## 8. Teammate Selection and Grouping

### 8.1 Selection contract

`grouping/base.py` defines immutable `Selection(strategy,k,indices,ids,records,scores,pool_size)`, `selected_count`, `missing_slots`, `selected_records()`. Pool validation enforces mapping, `actor_id,x,y`, finite x/y, unique actor ids. [SOURCE CODE `grouping/base.py:17-108`]

### 8.2 Strategies

| Strategy | Implementation | Behavior | Evidence |
|---|---|---|---|
| `nearest_k` | `grouping/radius.py` | Euclidean world x,y distance from ego; tie-break distance then actor-id sort key; deterministic; pads to k. | [SOURCE CODE, UNIT TEST] |
| `random_k` | `grouping/random_sel.py` | Explicit `numpy.random.Generator` required; uniform without replacement via permutation; stable metadata order; pads to k. | [SOURCE CODE, UNIT TEST] |
| `learned_k` | `grouping/learned_sel.py` | Placeholder; raises `NotImplementedError`. | [SOURCE CODE] |
| legacy/disabled | `grouping/__init__.py` | `make_selector` returns `None`. | [SOURCE CODE] |

### 8.3 Integration

CARLA env runs selector with eligible pool, `k=selection_k`, ego `{x,y}`, and explicit selection RNG. Selected records feed `build_observation`; 56-D obs contract unchanged. M9 config enforces `selection_k==2` and strategies `nearest_k,random_k` only. [SOURCE CODE `envs/carla_env.py`, `scripts/milestone9/config.py`]

## 9. MARL Algorithms and Driving Controllers

### 9.1 VDN

`marl/vdn.py`: shared `AgentQNet`, sum decomposition `Q_tot=sum_i Q_i`, target network, soft target update, MSE TD loss, optional double Q, epsilon-greedy masked act. Defaults: `lr=3e-4, gamma=0.99, hidden=128, tau=0.01, reward_scale=0.1, double_q=False`. [SOURCE CODE]

### 9.2 QMIX

`marl/qmix.py`: shared per-agent Q network, state-conditioned monotonic mixer with hypernetworks, global state for mixer/training only, replay buffer stores obs/state/actions/rewards/next/done/masks. Defaults include `hidden_dim=128, mixing_dim=32, hypernet_dim=64, gamma=0.99, tau=0.01, lr=3e-4`. [SOURCE CODE]

### 9.3 MAPPO

`marl/mappo.py`: shared masked actor (local obs+agent id), centralized team-value critic (global state), GAE, PPO clip, entropy/value loss, rollout buffer. Defaults: `hidden_dim=128, gamma=0.99, gae_lambda=0.95, clip_ratio=0.2, entropy_coef=0.01, value_coef=0.5, ppo_epochs=4, minibatch_size=256`. [SOURCE CODE]

### 9.4 Driving controllers

- `controllers/observation_heuristic.py`: deterministic observation-conditioned heuristic driving controller (not learned). [SOURCE CODE]
- `marl/heuristic_controller.py`, `policies/observation_heuristic.py`: heuristic variants/wrappers. [SOURCE CODE]
- **Critical separation:** nearest/random/learned_k are teammate-selection strategies; heuristic/MARL are driving/action policies. [INFERENCE supported by code structure]

### 9.5 Training/eval scripts

| Script | Purpose | Key defaults | Evidence |
|---|---|---|---|
| `scripts/train_qmix_highway.py` | QMIX/VDN Highway contract56 | seeds 0-2, eval 7001-7003, total 15000, eval interval 3000, replay 5000, warmup 1000, batch 128, hidden 128, mix 32, hypernet 64, lr 3e-4, gamma 0.99, tau 0.01 | [SOURCE CODE] |
| `scripts/train_mappo_highway.py` | MAPPO Highway contract56 | seeds 0-2, eval 7001-7003, total 15000, eval interval 3000, rollout 1024, hidden 128, lr 3e-4, gamma 0.99, gae 0.95, clip 0.2 | [SOURCE CODE] |
| `scripts/train_toy.py` | Toy training | present | [SOURCE CODE] |
| `scripts/train.py` | Phase 2 named deliverable | **0 bytes** | [SOURCE CODE] |
| `scripts/evaluate.py` | Phase 3 named deliverable | **0 bytes** | [SOURCE CODE] |
| `scripts/make_report.py` | Phase 3/4 analysis deliverable | **0 bytes** | [SOURCE CODE] |

## 10. Scenarios and CARLA Configuration

| Area | Actual state | Evidence |
|---|---|---|
| Town | Town03 default/enforced in M9 | `envs/carla_env.py`, `scripts/milestone9/config.py` |
| Spawn | cluster, max distance 45m in M9 | `scripts/milestone9/config.py` |
| Agents | 4 CAVs default/M9 | `envs/carla_env.py`, `scripts/milestone9/config.py` |
| Sim/decision | 20Hz sim, 5Hz decision, 300 steps M9 | `scripts/milestone9/config.py` |
| V2X baseline | range 50, loss 0, delay 0, cavs_and_background | `scripts/milestone9/config.py` |
| Scenarios | `envs/scenarios/__init__.py` 0B; `configs/scenarios.yaml` 0B | file inventory |
| Unseen-town split | Not implemented; M9 Town03 only | `scripts/milestone9/config.py` |
| Background traffic | M9B observed no background vehicles | [LIVE CARLA smoke: M9B preflight report] |

## 11. Training and Checkpoint Inventory

| Artifact | Path | Type | Meaning | Limitation |
|---|---|---|---|---|
| QMIX Highway checkpoint | `results/qmix_highway/qmix_highway.pt` | TRAINING ARTIFACT | Highway QMIX checkpoint | Not CARLA selector; not M9C |
| VDN Highway checkpoint | `results/qmix_highway/vdn_highway.pt` | TRAINING ARTIFACT | Highway VDN checkpoint | Not CARLA selector |
| Highway metrics/plots | `results/qmix_highway/*.csv`, `*.png` | TRAINING ARTIFACT | Training/eval curves | Highway-only |
| Three-way doc | `docs/three_way_results.md` | DOCUMENTATION | QMIX/VDN/MAPPO Highway comparison | Explicitly not CARLA |

No `learned_k` selector checkpoint found. No CARLA VDN/QMIX/MAPPO validation report found.

## 12. Evaluation Infrastructure

### 12.1 Milestone 9

- `scripts/milestone9/config.py`: validated config, seed derivation, pair/episode IDs, strict M9 baseline constraints. [SOURCE CODE]
- `scripts/milestone9/logging.py`: atomic write, sha256, manifest, no-overwrite layout. [SOURCE CODE]
- `scripts/milestone9/validate_pair.py`: strict pair validation; invalidates execution/cleanup/persistence/route/snapshot mismatches. [SOURCE CODE]
- `scripts/milestone9/run_paired.py`: fresh env per episode, pilot-only CLI, dry-run config, paired execution, per-step CSV, pair/experiment summaries, interruption handling. [SOURCE CODE]

### 12.2 Other evaluation scripts

- `scripts/evaluate_comparison.py`, `scripts/plot_comparison.py`: Highway comparison/plots/bootstrap. [SOURCE CODE]
- `scripts/m8a_run.py`, `scripts/m8a_validate_controller.py`, `scripts/smoke_heuristic_carla.py`: CARLA smoke/validation helpers. [SOURCE CODE]
- `scripts/evaluate.py`, `scripts/make_report.py`: **0 bytes**. [SOURCE CODE]

## 13. Complete Parameter Reference

### 13.1 Environment parameters

| Parameter | Actual value | Source | Meaning | Frozen/configurable |
|---|---:|---|---|---|
| CARLA version (M9 target) | 0.9.16 | `scripts/milestone9/config.py` | Target sim version | Config field |
| Town | Town03 | `scripts/milestone9/config.py`, `envs/carla_env.py` | Map | M9 frozen |
| n_agents | 4 | config/env defaults | Controlled CAVs | M9 frozen |
| Spawn mode | cluster | M9 config | Spawn strategy | M9 frozen |
| Cluster max distance | 45.0m | M9 config | Spawn constraint | M9 frozen |
| Sim Hz | 20 | M9 config | Physics tick | M9 frozen |
| Decision Hz | 5 | M9 config | Action cadence | M9 frozen |
| Max steps | 300 | M9 config/env default | Horizon | M9 frozen |
| Obs dim | 56 | `obs_builder.py`/M9 config | Per-agent obs | Contract-frozen |
| Candidate capacity | 6 | obs builder | Candidate slots | Contract-frozen |
| Action space | 6 discrete | base/action enum | Meta-actions | Contract-frozen |
| Candidate range | 50m | obs builder/M9 | Candidate radius | M9 frozen |

### 13.2 Reward/termination/safety parameters

| Parameter | Value | Source | Meaning |
|---|---:|---|---|
| Reward weights | progress 1.0, collision -10.0, ttc -0.5, ttc_threshold 3.0, comfort -0.05, goal 10.0, idle -0.1, team_collision -10.0 | `envs/reward.py` | Default reward terms |
| TTC cap | 10.0s | `envs/metrics.py` | TTC cap |
| Max accel / jerk bounds | 8.0 m/s^2, 20.0 m/s^3 | `envs/metrics.py` | Comfort input bounds |
| Off-road step limit | 51 | `envs/termination.py` | Consecutive off-road termination |
| Stuck step limit default | 50 | `envs/termination.py` | Stuck threshold |

### 13.3 Training parameters (from scripts)

| Parameter | QMIX/VDN Highway | MAPPO Highway | Source |
|---|---:|---:|---|
| Obs layout | contract56 | contract56 | train scripts |
| Duration | 60s | 60s | train scripts |
| Total steps | 15000 | 15000 | train scripts |
| Eval interval | 3000 | 3000 | train scripts |
| Train seeds | 0,1,2 | 0,1,2 | train scripts |
| Eval seeds | 7001-7003 | 7001-7003 | train scripts |
| LR | 3e-4 | 3e-4 | train scripts |
| Gamma | 0.99 | 0.99 | train scripts |
| Hidden | 128 | 128 | train scripts |
| Tau | 0.01 | n/a | QMIX script |
| Replay/warmup/batch | 5000/1000/128 | rollout 1024 | train scripts |
| Epsilon end/fraction | 0.05/0.7 | n/a | QMIX script |
| PPO epochs/minibatch/clip/GAE/entropy | n/a | 4/256/0.2/0.95/0.01 | MAPPO script |



## 14. Test and Validation Audit

### 14.1 Inventory (static scan)

Total `def test*` functions scanned: **314** across 34 test files. [SOURCE CODE static count]

| Test module | Tests | Type | CARLA required? | Primary validation |
|---|---:|---|---:|---|
| `test_action_dispatch.py` | 4 | unit | no | action dispatch/control |
| `test_carla_reward_state.py` | 1 | integration/mocked | possibly mocked | CARLA reward state wiring |
| `test_check_obs_script.py` | 1 | script/unit | no | obs script behavior |
| `test_collision_monitor.py` | 5 | unit/mocked | no | collision monitor |
| `test_contract.py` | 9 | contract | optional | API contract across env factories |
| `test_control.py` | 4 | unit | no | control calculations |
| `test_controllers_observation_heuristic.py` | 12 | unit | no | heuristic controller |
| `test_env_info.py` | 4 | unit | no | info keys |
| `test_grouping.py` | 21 | unit | no | selector contract/behavior |
| `test_grouping_integration.py` | 13 | integration | no | grouping integration |
| `test_heuristic_controller.py` | 12 | unit | no | heuristic controller |
| `test_highway_adapter.py` | 13 | integration | highway-env optional | highway adapter/contract56 |
| `test_mappo.py` | 11 | unit | no | MAPPO logic/GAE/update |
| `test_metrics.py` | 3 | unit | no | TTC/jerk metrics |
| `test_milestone9_config.py` | 5 | unit | no | M9 config/seed derivation |
| `test_milestone9_integration.py` | 2 | integration/mocked | no | M9 integration |
| `test_milestone9_lifecycle.py` | 6 | lifecycle/mocked | no | cleanup/reset/persistence failures |
| `test_milestone9_logging.py` | 3 | unit | no | atomic/checksum/manifest |
| `test_milestone9_reproducibility.py` | 6 | reproducibility | no | deterministic selector/seed behavior |
| `test_milestone9_snapshot_policy.py` | 8 | validation | no | snapshot requirements |
| `test_milestone9_validation.py` | 13 | validation | no | pair validation rules |
| `test_obs_builder.py` | 7 | unit | no | 56D obs construction |
| `test_observation_heuristic.py` | 20 | unit | no | observation heuristic |
| `test_qmix.py` | 13 | unit | no | QMIX components |
| `test_qmix_correctness.py` | 8 | unit | no | TD target/masking/double-Q |
| `test_reward.py` | 20 | unit | no | reward calculator |
| `test_route_light_reset.py` | 3 | integration/mocked | no | route/light/reset behavior |
| `test_script_termination_reasons.py` | 2 | unit | no | termination reason scripts |
| `test_termination_logic.py` | 11 | unit | no | termination evaluator |
| `test_toy_env.py` | 7 | unit | no | toy env behavior |
| `test_v2x_channel.py` | 16 | unit (protected) | no | V2X channel semantics |
| `test_v2x_env_integration.py` | 25 | integration/mocked | no | V2X+selection in env path |
| `test_v2x_integration.py` | 17 | integration | no | V2X adapter/integration |
| `test_vdn.py` | 7 | unit | no | VDN logic |

### 14.2 Executed in this audit (safe, CARLA-free)

| Command | Result | Evidence type |
|---|---:|---|
| `$env:CONTRACT_STRICT="1"; pytest -q tests/test_contract.py -k "not carla"` | **2 failed, 16 passed, 9 deselected in 11.75s** | UNIT TEST executed 2026-11-22 |
| `pytest -q tests/test_milestone9_config.py tests/test_milestone9_logging.py tests/test_milestone9_validation.py tests/test_milestone9_snapshot_policy.py` | **43 passed in 1.70s** | UNIT/INTEGRATION executed 2026-11-22 |

### 14.3 Previously reported evidence (not re-run now)

`docs/BRANCH_HANDOFF_FEAT_TEAMMATE_SELECTION.md` reports CARLA-free subset: **202 passed, 17 skipped, 0 failed** (251.54s), and strict contract **16 passed, 2 failed, 9 deselected**. This is consistent with the strict-contract re-run above. [DOCUMENTATION - prior report]

### 14.4 Known strict-contract failures

- `test_attributes[toy]`: ToyEnv missing `.obs_dim`. [UNIT TEST executed]
- `test_info_keys[toy]`: missing `goal_reached` in step info. [UNIT TEST executed]

### 14.5 Validation gaps

- No live CARLA contract run executed in this audit.
- No full CARLA forced-collision/100-episode obs validity artifact revalidated.
- M9 lifecycle tests are mostly mocked; live CARLA isolation not proven.
- No 3-variant M9C paired validation exists.

## 15. Experiment and Result Interpretation

| Experiment | Research question | Configuration | Runs | Metrics | Actual results | Valid conclusions | Limitations |
|---|---|---|---:|---|---|---|---|
| M7 comm sensitivity | V2X range/loss/delay effect on comm/selection behavior | `results/milestone7/*.json` (Town03, 4 agents, cluster, k2, 30 steps; baselines/A-F) | 8 JSON artifacts | sent/delivered/dropped, age, eligible/selected candidates, obs validity | Artifacts exist; inspected baselines show 280/360 delivered in 30-step snapshots | V2X+selection pipeline produced measurable comm/candidate stats | Not 3-variant learned comparison; not main RQ; limited driving-performance conclusions |
| M8 heuristic smoke | Can heuristic controller run with V2X+selection in CARLA? | `results/milestone8/config.json`: Town03, 4 agents, cluster 45m, V2X 50/0/0, k2, 20 steps, nearest_k + random_k check | 1 smoke config + summary/evidence | obs shape/finite/mask, V2X populated, rewards/terminations | `evidence.json` reports checks true for nearest_k and random_k check; no ending reason in short run | Basic live integration smoke passed for checked conditions | Short; no terminal events; not performance |
| M8A paired validation/smoke | Paired nearest/random with identical heuristic | `results/milestone8a/validation` 30 steps; `smoke` 20 steps, seed 7 | 2 validation episodes + 2 smoke episodes | success/collision/off-road/stuck, reward, V2X, pool/missing, obs violations | Validation: 30 steps both modes, no terminal events, V2X delivered 274/360. Smoke: identical outcomes nearest/random in 20-step run | Bounded CARLA pairing/selection/V2X path ran | Tiny N/horizon; identical outcomes not interpretable as no effect |
| M9B preflight | CARLA operational readiness for M9 pilot? | `results/milestone9/preflight/m9b_preflight_20261121T093409Z/preflight_report.json`: Town03, seed 7, 2 steps, max_steps 5 | 1 report, 2 resets, 6 artifacts | PASS/PARTIAL checks, snapshots, cleanup, V2X, checksums | A PARTIAL, A2 PASS, B/C/D PASS, E/F PARTIAL, G PASS | Bounded operational smoke mostly passed with explicit limitations | Not pilot/M9C; no background vehicles; isolation observational; TM readback unavailable |
| Highway three-way | QMIX vs VDN vs MAPPO in Highway | `docs/three_way_results.md`, `results/qmix_highway/*` | per doc/artifacts | team return, collision, eval metrics | Doc reports Highway-only comparative results; checkpoints/CSVs/PNGs exist | Highway training/comparison pipeline executed | **Not CARLA**; not teammate-selection RQ; cannot support CARLA M9C claim |

**Central RQ status:** No experiment currently answers it. Missing learned_k, 3-variant CARLA paired runs, frozen protocol, and paired statistical analysis. [INFERENCE]

## 16. Chronological Git and Milestone History

| Date (commit) | Commit(s) | Main implementation | Evidence | Validation |
|---|---|---|---|---|
| 2026-11-16 | `a82dc6d4` | Selection interface/baselines (`Selection`, nearest/random, learned placeholder, tests) | `git show --stat`: 6 files, 733 insertions | Unit tests [UNIT TEST] |
| 2026-11-20 | `5f781fb4` | Large integration: CARLA env V2X/selection wiring, controllers, M7/M8/M8A artifacts, M9 scripts/tests, audit docs | `git show --stat`: 77 files (truncated list) | CARLA-free tests + CARLA smoke artifacts [UNIT/INTEGRATION/LIVE CARLA smoke] |
| 2026-11-21 | `80ec2556` | Preserved env_spec launch-fix and M9B preflight artifacts | `git show --stat`: 7 files, 4782 insertions, 1 deletion | checksums/JSON artifacts [DOCUMENTATION/EXPERIMENT RESULT] |
| 2026-11-22 | `906c8f20` | Merge PR #7 feat/teammate-selection into main | git log/decorate | merge commit [Git] |

Older milestones (VDN/QMIX/MAPPO, v2x-channel, phase1-core) exist in history/branches and are reflected in docs/results; authorship attribution is uncertain from metadata alone. [INFERENCE]

## 17. My Contribution Assessment (PDF "You" Tasks)

### 17.1 Completed / strong
- Phase 0 contract files: base/contract/spec present. [SOURCE CODE, UNIT TEST, DOCUMENTATION]
- Phase 1 CARLA env core components: obs builder, reward, termination/safety, env integration. [SOURCE CODE, UNIT TEST]
- Phase 2/3 partial: M9 runner infrastructure, V2X+grouping integration for nearest/random, CARLA smoke/preflight evidence. [SOURCE CODE, LIVE CARLA smoke]

### 17.2 Partial
- Phase 1 metrics/baseline table and SOTA row deliverable naming. [PARTIAL]
- Phase 2 train/validate/scenario/unseen split deliverables mostly missing or replaced incompletely. [PARTIAL/NOT IMPLEMENTED]
- Phase 3 paired harness missing 3-variant, unseen-town, bootstrap CIs, evaluate.py deliverable. [PARTIAL]
- Phase 4/5 experiments/report deliverables largely not done. [NOT IMPLEMENTED/BLOCKED]

### 17.3 Remaining (mine, per plan)
- Scenario suite/scenarios.yaml/seeded generator/split/determinism test.
- `train.py` or accepted equivalent; `validate_carla.py` with required JSON output.
- CARLA VDN/QMIX/MAPPO first validation report.
- CARLA env v2 support for all 3 variants.
- Paired harness: 3 variants, unseen town, CSV, bootstrap CIs, one-command eval.
- Main 3Ã—2 CARLA runs, unseen-town eval, V2X robustness matrix, demo videos.
- Report sections (env/scenarios/V2X/protocol/setup), README/repro, half presentation.

## 18. Colleague Contribution Assessment (PDF "Her" Tasks)

### 18.1 Implemented / evidenced
- V2X channel pure module + tests. [COMPLETE]
- Grouping interface + nearest/random fixed-k. [COMPLETE]
- QMIX/VDN/MAPPO implementations and Highway training scripts/artifacts. [IMPLEMENTED, NOT FULLY VALIDATED for CARLA RQ]
- Highway adapter equivalent (`HighwayV2XEnv`) and tests. [REPLACED BY EQUIVALENT]

### 18.2 Partial / missing
- Phase 0 toy env spec alignment and highway feasibility note. [PARTIAL]
- Learned selection attention top-k, trained on highway-env, logged weights. [NOT IMPLEMENTED]
- SOTA rows deliverable names/merged table as specified. [PARTIAL]
- Hyperparameter tuning/curves packaging and explicit random-baseline comparison. [PARTIAL]
- Analysis/report scripts (`make_report.py`) and final statistics tables for main RQ. [PARTIAL/BLOCKED]

### 18.3 Remaining (colleague, per plan)
- Learned selector implementation + training + checkpoint + selection logs.
- Toy env contract alignment and highway feasibility note.
- Hyperparameter tuning package and clear comparison curves.
- Analysis scripts/tables/plots with CIs.
- CARLA reproduction review (blocked by CARLA runs).
- Learned-vs-radius selection analysis and group-size sweep ablation.
- Final stats/tables/report sections/presentation.

## 19. Shared Responsibilities and Dependencies

| Shared task | Status | Dependency |
|---|---|---|
| Freeze protocol (`docs/protocol.md`, sign-off) | NOT IMPLEMENTED | Required before main experiments |
| End-to-end CARLA run with grouping | PARTIAL (nearest/random smoke only) | learned_k, protocol, stable runner |
| Main experiment execution & result handoff | NOT IMPLEMENTED | checkpoints/configs, CARLA queue, validation |
| Report proofreading | NOT IMPLEMENTED | draft sections |

**Cross-dependencies:** learned selector blocks 3-variant CARLA RQ; env contract/obs shape blocks training compatibility; M9 runner must accept all variants; CARLA raw results block statistics/report; protocol blocks defensible execution.

## 20. Research Validity Assessment

| Aspect | Status | Evidence | Impact |
|---|---|---|---|
| RQ operationalized | PARTIAL | audit/handoff propose; no frozen protocol | Ambiguity risk |
| Three variants comparable | NOT IMPLEMENTED | learned_k missing; M9 nearest/random only | Cannot test central RQ |
| k fixed | IMPLEMENTED in M9 config | `scripts/milestone9/config.py` | Good if preserved |
| Eligible candidate pool equivalent | IMPLEMENTED for nearest/random | shared selector call, V2X candidate source | Must extend to learned_k |
| V2X conditions controlled | PARTIAL | M9 enforces 50/0/0; M7 separate sensitivity | Need protocol-compliant matrix |
| Driving policy held constant | PARTIAL | M9 uses same heuristic controller config | Good for selector comparison |
| Paired scenarios/seeds | IMPLEMENTED for nearest/random M9 | run_paired/config seed derivation | Extend to 3-way blocks |
| Seed independence | IMPLEMENTED | separate scenario/selection/v2x seeds | Good |
| Train/test separation for learned_k | NOT IMPLEMENTED | no learned_k training | Leakage risk |
| Checkpoint selection independent of test | NOT IMPLEMENTED | no checkpoint policy | Major validity risk |
| Metrics adequate | PARTIAL | success/collision/reward/ttc/jerk/selection/V2X logged | Need formal definitions/aggregation |
| Statistical analysis adequate | NOT IMPLEMENTED for M9C | no paired CI/permutation | Cannot claim effect |
| Missing/invalid episodes handled | IMPLEMENTED in M9 pair validation | `validate_pair.py` | Extend to 3-way |
| Unseen-town claim | NOT IMPLEMENTED | Town03 only | No generalization claim |
| Background traffic/sim isolation | PARTIAL | M9B limitations noted | Limits confidence |

**Cold-start first action:** reset builds obs with `advance_v2x=False`; first action uses empty V2X inbox and is teammate-blind. This must be documented and handled consistently in analysis. [SOURCE CODE, LIVE CARLA smoke]

**Five matched seeds:** exploratory only; insufficient for confirmatory claims due low power/unstable CIs/outlier sensitivity. [INFERENCE]

## 21. Current Status Dashboard

| Area | Status | Confidence | Evidence |
|---|---|---:|---|
| Environment contract/base | IMPLEMENTED / NOT FULLY VALIDATED | High | base.py, tests, env_spec |
| CARLA obs/reward/termination/safety | IMPLEMENTED / NOT FULLY VALIDATED | High | env modules, unit tests |
| V2X channel/adapter | COMPLETE (module-level) | High | v2x_channel, adapter, tests |
| Nearest/random grouping | COMPLETE | High | grouping + tests |
| Learned_k selector | NOT IMPLEMENTED | High | placeholder raises NotImplementedError |
| CARLA integration | PARTIAL | Medium | code + smoke, no 3-variant/full validation |
| Highway MARL (VDN/QMIX/MAPPO) | IMPLEMENTED / NOT FULLY VALIDATED for CARLA RQ | High | marl modules, training scripts, highway artifacts |
| Scenarios/splits | NOT IMPLEMENTED | High | empty files, Town03 hardcode |
| M9 evaluation infra | PARTIAL | High | scripts + CARLA-free tests |
| M9B operational preflight | IMPLEMENTED / NOT FULLY VALIDATED | High | 6 preflight artifacts, PASS/PARTIAL |
| 3-variant CARLA experiment | NOT IMPLEMENTED | High | no artifacts/config support |
| Statistical analysis for main RQ | NOT IMPLEMENTED | High | no M9C CI script |
| Frozen protocol | NOT IMPLEMENTED | High | docs/protocol.md missing |
| Reporting | PARTIAL | Medium | docs exist; README 0B; no final RQ report |

## 22. Known Bugs, Gaps and Technical Debt

- ToyEnv strict-contract drift: missing `obs_dim/n_actions`; `goal_reached` info key issue. [UNIT TEST executed]
- Empty/placeholder deliverables: `scripts/train.py`, `scripts/evaluate.py`, `scripts/make_report.py`, `configs/*.yaml`, `envs/scenarios/__init__.py`. [SOURCE CODE]
- Missing named deliverables: `docs/protocol.md`, `docs/sota_rows_1.md`, `docs/sota_rows_2.md`, `scripts/validate_carla.py`. [DOCUMENTATION]
- M9 enforces nearest/random only and Town03 only. [SOURCE CODE]
- M9B limitations: TM sync/seed readback unavailable; server semver not API-readable; sequential isolation observational; no background vehicles observed. [LIVE CARLA smoke]
- No learned_k training/checkpoint/provenance. [SOURCE CODE]
- Highway evidence is not CARLA evidence. [DOCUMENTATION/INFERENCE]

## 23. Immediate Blockers

1. **Protocol freeze** - define 3-variant scope, seeds, horizons, metrics, invalid-block rules, CI method, M9B limitation handling.
2. **Learned_k implementation** - selector interface-compatible, fixed-k, deterministic policy, checkpoint format.
3. **Learned_k training/provenance** - dataset/split, training signal, checkpoint hash, selection rule, leakage protection.
4. **M9 3-way support** - config/run_paired/validation/logging/analysis for matched 3-variant blocks.
5. **Paired statistical analysis** - bootstrap/permutation/effect sizes/missing-block handling.
6. **CARLA preflight hardening** - isolation/background/TM limitation checks or explicit scope narrowing.

## 24. Dependency-Ordered Roadmap

| Priority | Task | Owner | Dependency | Exact files/modules | Acceptance criteria | Estimated effort |
|---:|---|---|---|---|---|---|
| P0 | Approve RQ scope and protocol decisions | Shared | none | `docs/protocol.md` (to create) | Signed decisions on D1-D8 | Needs human estimation |
| P0 | Freeze protocol | Shared | decisions | `docs/protocol.md` | Versioned, signed, frozen checklist | Needs human estimation |
| P0 | Implement learned_k selector | Her/Shared | protocol design | `grouping/learned_sel.py`, `grouping/__init__.py`, tests | Passes interface/padding/determinism tests; no obs contract change | Needs human estimation |
| P0 | Train learned_k + provenance | Her/Shared | learned_k impl | training script/config, checkpoint path | Hashed checkpoint, config, split/seed manifest, selection rule | Needs human estimation |
| P0 | Extend M9 to 3-variant matched blocks | You | learned_k impl, protocol | `scripts/milestone9/config.py`, `run_paired.py`, `validate_pair.py`, `logging.py` | Dry-run + mocked tests pass for 3 variants | Needs human estimation |
| P0 | Implement M9C paired analysis | Her/You | M9 schema, protocol | new analysis script | Paired deltas, CIs, effect sizes, missing-block report, CARLA-free tests | Needs human estimation |
| P1 | CARLA preflight hardening | You | M9 runner | preflight script/docs | Isolation/background/TM checks documented; PASS/PARTIAL criteria explicit | Needs human estimation |
| P1 | 1-block CARLA pilot (3 variants) | Shared | P0s | M9 runner | Valid checksummed artifacts; no invalid pair/block | Needs human estimation |
| P1 | Unseen-town/scenario scope | You/Shared | protocol | `envs/scenarios/*`, configs | Deterministic scenario IDs/splits as approved | Needs human estimation |
| P2 | V2X robustness matrix | You | main pilot | M9/config | Delay/loss settings for all variants with same protocol | Needs human estimation |
| P2 | Selection analysis/ablation | Her | learned_k + logs | analysis scripts/results | Learned-vs-radius plots; k-sweep labeled dev data | Needs human estimation |
| P3 | Final report/repro/figures | Shared | valid results | docs/report, README, figures | Claims match evidence; reproducible commands | Needs human estimation |

## 25. Recommendations and Next Actions

1. **Strongest engineering achievement:** modular selection+V2X+M9 infrastructure with CARLA-free validation and integrity safeguards. [SOURCE CODE, UNIT TEST]
2. **Strongest validated result:** M9B bounded operational preflight and M8A bounded CARLA smoke show nearest/random+V2X+heuristic path runs under controlled short conditions; not a performance result. [LIVE CARLA smoke]
3. **Most important incomplete component:** `learned_k` as a real, trained, reproducible selector integrated into M9C. [SOURCE CODE]
4. **Largest risk:** running experiments before freezing protocol/checkpoint selection/data split, producing invalid or unpublishable comparisons. [INFERENCE]
5. **Architecture suitability:** mostly suitable - selector abstraction and M9 infra are good foundations; need 3-variant generalization and analysis. [INFERENCE]
6. **Preserve:** `envs/base.py`, `obs_builder.py`, `v2x_channel.py`, grouping contract, M9 logging/validation patterns, tests. [SOURCE CODE]
7. **Do not change casually:** obs layout, action mask semantics, reward/termination semantics, V2X channel behavior, seed derivation rules, pair validation strictness. [SOURCE CODE]
8. **My next work:** protocol freeze, M9 3-way extension, CARLA preflight hardening, pilot, scenario/split deliverables as approved.
9. **Colleague next work:** learned_k design/implementation/training/provenance, selection analysis, final statistical tables/report sections.
10. **Decide together:** D1-D8 (scope, learned_k signal/domain, towns, budget, background traffic, cold-start handling, deliverable disposition).
11. **Shortest credible path:** freeze protocol -> implement/train learned_k with provenance -> extend M9+analysis -> 1-block pilot -> small exploratory matched M9C -> only then larger/confirmatory.
12. **Safe to defer without invalidating central RQ:** extra scenarios beyond approved scope, demo polish, MAPPO/CARLA reproduction beyond needed controls, large unseen-town matrix - if explicitly documented as deferred and not claimed.

## 26. Final Audit Conclusion

The repository demonstrates meaningful engineering progress toward a V2X teammate-selection experiment, especially in contracts, V2X plumbing, nearest/random selection, and reproducible evaluation infrastructure. However, the central research question remains unanswered. The project is **not ready for M9C**: `learned_k` is absent, 3-variant paired CARLA evaluation is not implemented, protocol/statistical analysis are not frozen, and several original Phase 2-5 deliverables are missing. The next phase should be controlled completion of blockers, not more unscoped experiments.

## 27. Evidence and Repository References

### Primary code refs
- `envs/base.py:1-72` - env contract/action/required info keys.
- `envs/obs_builder.py:1-195` - 56D obs, mask, candidate scaling/sorting.
- `envs/v2x_channel.py:1-260` - V2X config/message/step/stats.
- `envs/v2x_adapter.py:1-91` - received message -> candidate dict.
- `envs/carla_env.py` - CARLA env config, V2X/selection integration.
- `envs/reward.py` - default reward weights.
- `envs/termination.py` - termination/off-road/info building.
- `envs/metrics.py` - TTC/jerk/longitudinal dynamics.
- `grouping/base.py` - Selection contract/validation.
- `grouping/radius.py` - nearest_k.
- `grouping/random_sel.py` - random_k.
- `grouping/learned_sel.py` - NotImplemented placeholder.
- `scripts/milestone9/config.py` - M9 config, nearest/random only, seed derivation.
- `scripts/milestone9/run_paired.py` - paired runner lifecycle/CLI/pilot.
- `scripts/milestone9/logging.py` - atomic writes/checksums/manifest.
- `scripts/milestone9/validate_pair.py` - pair validation rules.

### Test evidence
- Static inventory: 314 test functions, 34 files.
- Executed this audit (CARLA-free): strict contract not-carla = **2 failed, 16 passed, 9 deselected**; M9 config/logging/validation/snapshot = **43 passed**.
- Prior reported CARLA-free subset in `docs/BRANCH_HANDOFF_FEAT_TEAMMATE_SELECTION.md`: 202 passed, 17 skipped, 0 failed.

### Result artifacts
- M7: `results/milestone7/*.json`
- M8: `results/milestone8/*`
- M8A: `results/milestone8a/smoke/*`, `results/milestone8a/validation/*`
- M9B preflight: `results/milestone9/preflight/m9b_preflight_20261121T093409Z/*`
- Highway training: `results/qmix_highway/*`
- Three-way Highway doc: `docs/three_way_results.md`

### Git evidence
- Branch/HEAD at audit start: `main@906c8f209382b8f5565c0d4cbb9036c75822d85b`
- Untracked pre-existing: `docs/BRANCH_HANDOFF_FEAT_TEAMMATE_SELECTION.md`
- Key commits: `a82dc6d4` (733 insertions, 6 files), `5f781fb4` (77 files, integration), `80ec2556` (7 files, M9B evidence), `906c8f20` (merge PR #7)

### Original plan
- `C:\Users\souro\Downloads\parallel_plan_50_50.pdf` (4 pages, 38,257 bytes). Extracted with `py -3` + `pypdf`; used as authoritative task allocation.

