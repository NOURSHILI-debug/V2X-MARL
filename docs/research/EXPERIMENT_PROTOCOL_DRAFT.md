# Experiment Protocol Draft

**Status:** Draft - NOT FROZEN. Documentation only.  
**Date:** 2026-11-29  
**Protocol ID:** `V2X-MARL-M9C-PROTOCOL-DRAFT-0.1`  
**Applies to:** Proposed 3-variant teammate-selection comparison (`nearest_k`, `random_k`, `learned_k`).

## Label legend

- **VERIFIED**: directly confirmed by repository code/artifacts/docs inspected in this checkout.
- **SUPERVISOR REQUIREMENT**: explicitly required by project/user instruction.
- **RECOMMENDED**: reasoned recommendation; not approved/frozen.
- **PROPOSED**: possible option; not decided.
- **REQUIRES APPROVAL**: must be confirmed before protocol freeze or execution.
- **UNKNOWN**: not established.

## 1. Experiment purpose

**Purpose** [SUPERVISOR REQUIREMENT]: Evaluate whether learned teammate selection improves cooperative V2X driving compared with nearest-neighbor and random teammate selection when selected group size is held constant.

**Scientific boundary** [RECOMMENDED]: This protocol evaluates teammate-selection treatments. It is not a primary MARL-algorithm benchmark unless a separate, explicitly labeled algorithm-comparison arm is approved.

## 2. Experimental arms

### 2.1 Primary arms (required)

| Arm | Selector | k | Candidate pool | Driving policy | Status |
|---|---|---:|---|---|---|
| A1 | `nearest_k` | fixed (default 2) | same eligible V2X pool | same fixed policy/controller | VERIFIED implementation |
| A2 | `random_k` | fixed (default 2) | same eligible V2X pool | same fixed policy/controller | VERIFIED implementation |
| A3 | `learned_k` | fixed (default 2) | same eligible V2X pool | same fixed policy/controller | PROPOSED; not implemented |

### 2.2 Optional arms (not primary claim)

| Arm | Purpose | Label |
|---|---|---|
| Ground-truth candidates debug | Diagnose V2X vs selection effects; never for main V2X claim | PROPOSED debug-only |
| All-candidates+mask ablation | Test selection signal without information removal | PROPOSED |
| V2X delay/loss robustness | Robustness, not primary baseline | PROPOSED |
| Per-selector trained policy | Co-adaptation study; confounded for primary RQ | PROPOSED secondary |

## 3. Experimental variables and controls

### 3.1 Independent variable
- Teammate-selection strategy: `nearest_k`, `random_k`, `learned_k`. [SUPERVISOR REQUIREMENT]

### 3.2 Dependent variables
- Primary: one pre-registered metric (candidate: team success rate or collision rate). [REQUIRES APPROVAL]
- Secondary: collision/off-road/stuck/timeout rates, reward, arrival/duration, min TTC, jerk, V2X delivery/pool/missing-slot metrics, selection overlap/action disagreement. [RECOMMENDED]

### 3.3 Controlled variables (must be fixed across primary arms)

| Control | Default/proposed value | Evidence |
|---|---|---|
| k | 2 | VERIFIED in M9 config |
| Candidate source | `v2x` | VERIFIED in M9 config |
| V2X range/loss/delay | 50m / 0 / 0 for baseline | VERIFIED in M9 config |
| Town | Town03 for pilot | VERIFIED in M9 config |
| Spawn | cluster, max distance 45m | VERIFIED in M9 config |
| Agents | 4 CAVs | VERIFIED in M9 config |
| Sim/decision | 20Hz / 5Hz | VERIFIED in M9 config |
| Horizon | 300 decision steps (60s) | VERIFIED in M9 config; REQUIRES APPROVAL for final |
| Obs contract | 56-D, 6 action mask semantics | VERIFIED |
| Driving policy | identical across arms | SUPERVISOR REQUIREMENT |

## 4. Fixed configuration

**Baseline fixed config (pilot draft)** [RECOMMENDED, derived from M9]:

```yaml
town: Town03
n_agents: 4
spawn_mode: cluster
spawn_cluster_max_distance: 45.0
sim_hz: 20
decision_hz: 5
max_steps: 300
obs_dim: 56
n_actions: 6
candidate_source: v2x
communication_range_m: 50.0
candidate_observation_range_m: 50.0
packet_loss: 0.0
delay_steps: 0
selection_k: 2
broadcasters: cavs_and_background
strategies: [nearest_k, random_k, learned_k]  # proposed extension; current M9 supports nearest/random only
```

**REQUIRES APPROVAL**: any deviation from this baseline, especially obs contract, reward, horizon, town, or policy.

## 5. Candidate pool

### 5.1 Source
- Primary: received V2X messages only (`candidate_source=v2x`). [RECOMMENDED]
- Debug-only: ground-truth candidates, never mixed into primary reported results. [PROPOSED]

### 5.2 Construction
1. Each decision step, environment builds broadcaster messages from post-tick vehicle state. [VERIFIED code behavior]
2. V2X channel steps once per decision step and returns received messages/stats. [VERIFIED]
3. Adapter converts received messages to candidate records (`actor_id,x,y,vx,vy,yaw,valid,age,intent`). [VERIFIED]
4. Selector receives eligible pool and ego reference; outputs fixed-k `Selection`. [VERIFIED for nearest/random]
5. Obs builder consumes selected records and produces 56-D obs. [VERIFIED]

### 5.3 Eligibility/filtering
- Include only valid, unique, finite records from received messages. [VERIFIED]
- Exclude self-messages. [VERIFIED in V2X channel]
- Apply range/loss/delay per V2X config. [VERIFIED]
- Log raw received count, eligible pool size, selected count, missing slots. [RECOMMENDED]

### 5.4 Empty pool handling
- Pad to `k` with invalid slots. [VERIFIED]
- Do not crash/fail silently; log condition. [RECOMMENDED]
- Pre-register cold-start first step handling: include with separate flag, or exclude from primary metric while reporting separately. [REQUIRES APPROVAL]

## 6. Selector and driving-policy interaction

### 6.1 Validity rule
A selector treatment is valid only if it changes the information available to the driving policy or an explicitly documented policy-conditioning mechanism. [SUPERVISOR REQUIREMENT]

### 6.2 Main protocol interaction (recommended)
- **Selected-only input**: policy consumes selected `k` candidate slots (padded). [RECOMMENDED]
- Nearest/random/learned use identical policy checkpoint/controller and identical obs/action interface. [REQUIRED]

### 6.3 Learned_k requirements
Before learned_k can enter pilot/main runs:
- Implement `grouping/learned_sel.py` with `select(pool,k,*,ego=None,rng=None)->Selection`. [REQUIRED]
- Deterministic inference in eval mode. [REQUIRED]
- Checkpoint hash, model config, feature schema, training split manifest logged. [REQUIRED]
- No test-seed/town leakage. [REQUIRED]
- Unit tests for padding, uniqueness, determinism, invalid pool handling. [REQUIRED]

## 7. Scenario design

### 7.1 Pilot scenario (feasible now)
- Town03, 4 CAVs, cluster spawn 45m, 300 steps, V2X 50/0/0. [VERIFIED M9 baseline]

### 7.2 Scenario extensions (proposed)
- Intersection/merge/lane-change scenarios per original plan. [PROPOSED; scenarios empty in repo]
- Unseen town for generalization. [PROPOSED]
- Background traffic density variations. [PROPOSED; M9B observed no background vehicles]

### 7.3 Scenario control
- Same scenario seed across all arms in a matched block. [REQUIRED]
- Log spawn transforms, routes/goals, route lengths, map/town, traffic-light/traffic-manager settings where available. [RECOMMENDED]

## 8. Training and validation procedure

> Applies to learned selector and/or learned driving policy. If heuristic controller is used, mark training sections N/A and scope claim accordingly. [RECOMMENDED]

### 8.1 Split policy
- **Training split**: only training seeds/towns/scenarios. [REQUIRED]
- **Validation split**: disjoint; used for hyperparameter tuning and checkpoint selection. [REQUIRED]
- **Test split**: disjoint; touched only for final evaluation. [REQUIRED]

### 8.2 Checkpoint selection
- Pre-register selection metric and rule (e.g., best validation primary metric over fixed validation episodes). [REQUIRES APPROVAL]
- Store checkpoint hash, training config, git SHA, seed, data/split manifest. [REQUIRED]

### 8.3 Training budget
- Pre-register max steps/epochs/wall-clock/compute budget before training. [RECOMMENDED]
- No budget extension based on test outcomes. [REQUIRED]

## 9. Pilot experiments

### 9.1 Development/pilot purpose
Pilot runs are for integration, logging, runtime estimation, and failure-mode discovery. **Pilot results are not final scientific evidence.** [REQUIRED label]

### 9.2 Pilot gates
- P1: CARLA-free unit/integration tests pass for 3-way config/logging/validation. [REQUIRED]
- P2: Learned_k interface/determinism tests pass. [REQUIRED]
- P3: CARLA dry-run config validates for 3 arms. [REQUIRED]
- P4: 1 matched block CARLA pilot completes with valid artifacts/checksums. [REQUIRED]
- P5: Pilot report includes runtime, invalidation rate, seed behavior, V2X/pool stats. [RECOMMENDED]

### 9.3 Pilot size
- 1-5 matched blocks, 300-step or approved short horizon, Town03. [RECOMMENDED]
- Label as exploratory. [REQUIRED]

## 10. Main evaluation

### 10.1 Main evaluation design
- Matched blocks: for each scenario seed/episode index, run A1/A2/A3 with identical controlled config. [REQUIRED]
- Fresh env per episode; clean close/reset; log lifecycle. [VERIFIED M9 pattern]
- Exclude entire block if any arm invalid by pre-registered rule. [RECOMMENDED]

### 10.2 Main evaluation size
- Minimum for exploratory report: 5 matched blocks (not confirmatory). [VERIFIED caution]
- Confirmatory target: power-based N determined after pilot variance estimate. [REQUIRES APPROVAL]

### 10.3 Primary output
- Paired deltas, CIs, effect sizes, raw/summary tables, manifests/checksums. [REQUIRED]

## 11. Unseen-town evaluation

- **Status**: not implemented in current M9. [VERIFIED]
- **Pilot**: optional/not required. [RECOMMENDED]
- **Strong generalization claim**: requires pre-registered unseen town/scenario split and same protocol. [REQUIRES APPROVAL]
- If not run, final report must explicitly state no generalization claim. [REQUIRED]

## 12. Ablations

| Ablation | Question | Priority | Label |
|---|---|---|---|
| V2X delay/loss | Is learned_k robust under degraded comms? | After baseline | PROPOSED |
| k sensitivity (k=1,2,3,4) | Is effect dependent on group size? | Secondary | PROPOSED |
| All-candidates+mask vs selected-only | Does selection signal help when context retained? | Secondary | PROPOSED |
| Ground-truth vs V2X candidates | How much does V2X delivery affect selection? | Debug/secondary | PROPOSED debug-only for GT |
| Per-selector trained policy | Does co-adaptation change result? | Late/optional | PROPOSED |

All ablations must be labeled as ablations/development unless pre-registered as confirmatory. [REQUIRED]

## 13. Metrics and definitions

| Metric | Definition | Direction | Primary/Secondary | Notes |
|---|---|---|---|---|
| Team success rate | Fraction of episodes with team goal success per termination rules. | Higher better | Candidate primary | Exclude invalid blocks by rule |
| Collision rate | Fraction of episodes ending/flagged as collision. | Lower better | Candidate primary | Safety-critical |
| Off-road rate | Episode fraction ending off-road. | Lower better | Secondary |  |
| Stuck rate | Episode fraction ending stuck. | Lower better | Secondary |  |
| Timeout rate | Episode fraction truncated by horizon. | Lower/contextual | Secondary | Horizon-sensitive |
| Team reward | Total/mean step team reward. | Higher better | Secondary | Shaped reward; not sole claim |
| Arrival/duration | Steps to arrival or termination. | Lower better for success | Secondary | Report censoring |
| Min TTC | Minimum capped TTC. | Higher better | Secondary | Approximate |
| Jerk | Mean/aggregate longitudinal jerk. | Lower better | Secondary | Comfort proxy |
| V2X delivery ratio | delivered/sent. | Contextual | Mechanism |  |
| Pool size/missing slots | Candidate availability/selection padding. | Contextual | Mechanism |  |
| Selection overlap | Jaccard/overlap of selected IDs across arms. | Descriptive | Mechanism |  |
| Action disagreement | Fraction of steps/actions differing across paired arms. | Descriptive | Mechanism |  |

**REQUIRES APPROVAL**: primary metric, exact aggregation, and whether any composite metric is allowed.

## 14. Statistical analysis

### 14.1 Design
- Matched-pair/block analysis. Primary unit = episode/block, not agent-step. [RECOMMENDED]

### 14.2 Comparisons
- `learned_k - nearest_k`
- `learned_k - random_k`
- `nearest_k - random_k` (sanity/context) [RECOMMENDED]

### 14.3 Methods
- Report paired deltas, bootstrap 95% CIs, and effect sizes. [RECOMMENDED]
- Use paired permutation test or Wilcoxon signed-rank as appropriate for N/distribution. [RECOMMENDED]
- Handle multiple comparisons transparently (pre-registered correction or explicit family-wise reporting). [REQUIRES APPROVAL]
- Small N (<=5) labeled exploratory; no confirmatory significance claim. [REQUIRED]

### 14.4 Missing/invalid data
- Exclude full matched block if any arm is invalid. [RECOMMENDED]
- Report invalidation causes and rates by arm. [REQUIRED]
- No imputation of missing outcomes. [REQUIRED]

## 15. Logging and artifacts

### 15.1 Required artifacts per run

| Artifact | Content | Status |
|---|---|---|
| Config JSON | Full validated config, config hash, git SHA | VERIFIED pattern in M9 |
| Per-step CSV/JSONL | actions, masks, obs validity summary, selected IDs/scores, pool/missing, V2X stats, rewards, terminations | PARTIALLY VERIFIED; extend |
| Episode summary JSON | metrics, ending reason, seeds, artifact refs | VERIFIED pattern |
| Pair/block validation report | equivalence, invalidation reasons | VERIFIED for pair; extend to 3-way |
| Manifest/checksums | SHA-256 for artifacts | VERIFIED |
| Environment snapshot | CARLA/TM/map/settings where available | PARTIALLY VERIFIED; M9B limits noted |

### 15.2 Storage layout (proposed)

```text
results/milestone9c/
  <experiment_id>/
    config/
    raw/
    episodes/
    blocks/
    summaries/
    statistics/
    figures/
    metadata/manifest.json
```

No overwrite of existing results. [SUPERVISOR REQUIREMENT / VERIFIED M9 practice]

## 16. Reproducibility requirements

- Pin Python/CARLA/package versions; record in manifest. [RECOMMENDED]
- Record git SHA and dirty-state policy (prefer clean tree for final). [RECOMMENDED]
- Log all seeds: scenario, selection, V2X, training/validation, env reset. [REQUIRED]
- Record learned_k checkpoint hash/config/split. [REQUIRED for learned_k]
- Deterministic evaluation mode for learned_k. [REQUIRED]
- CARLA not available on all machines: document which machine ran CARLA and exact runtime conditions. [REQUIRED]

## 17. Failure handling

| Failure | Handling | Label |
|---|---|---|
| CARLA crash/disconnect | Mark episode invalid, capture traceback/logs, restart CARLA if needed, do not reuse contaminated state | RECOMMENDED |
| Spawn/route failure | Invalidate episode/block per rule; log details | RECOMMENDED |
| Invalid obs/mask/NaN | Invalidate episode; investigate before continuing | REQUIRED |
| Checksum/manifest write failure | Treat run as invalid/incomplete | REQUIRED |
| Learned_k checkpoint missing/incompatible | Block run before start | REQUIRED |
| Partial block completion | Do not include in main paired analysis unless pre-registered | REQUIRED |

## 18. Experiment gates

| Gate | Pass criteria | Blocks |
|---|---|---|
| G0 - Doc freeze | Protocol reviewed/signed; decisions D-001..D-024 resolved or explicitly deferred | All runs beyond dev smoke |
| G1 - Code readiness | 3-way selector support, logging, validation, tests pass CARLA-free | CARLA pilot |
| G2 - CARLA preflight | M9B-style preflight passes required checks; limitations documented | Pilot |
| G3 - Pilot block | 1 valid 3-way matched block with checksums/manifests | Main evaluation |
| G4 - Analysis readiness | Paired analysis script tested on mock data; exclusion rules implemented | Final analysis |
| G5 - Main evaluation | Pre-registered N valid blocks completed | Scientific claim |
| G6 - Reporting | Results, limitations, repro package complete; claims scoped | Final report |

## 19. Execution order

1. **Freeze protocol** (G0). [REQUIRED]
2. **Implement learned_k + 3-way M9C runner/logging/validation** (G1). [REQUIRED]
3. **Run CARLA preflight** (G2). [REQUIRED]
4. **Run 1-block pilot** (G3). [REQUIRED]
5. **Run analysis dry-run on pilot/mock** (G4). [REQUIRED]
6. **Run exploratory main evaluation** (small N, labeled exploratory). [RECOMMENDED]
7. **Assess variance/power; decide confirmatory N**. [REQUIRES APPROVAL]
8. **Run confirmatory evaluation if approved** (G5). [PROPOSED]
9. **Run ablations/unseen-town only after primary baseline**. [RECOMMENDED]
10. **Finalize report** (G6). [REQUIRED]

## 20. Completion criteria

### 20.1 Pilot completion (engineering milestone)
- 3-way runner executes; at least one valid matched block produced; artifacts/checksums/manifest present; failures documented. [RECOMMENDED]

### 20.2 Defensible scientific completion (main RQ)
- All G0-G6 passed.
- 3 arms compared under fixed k, same policy, same V2X/pool rules, pre-registered metrics.
- Learned_k checkpoint provenance and split separation documented.
- Paired CIs/effect sizes/tests reported; invalid blocks handled by pre-registered rule.
- Claims scoped to tested conditions; no Highway-only evidence presented as CARLA result; no pilot labeled confirmatory. [REQUIRED]

**Current readiness** [VERIFIED]: Not complete. Major blockers remain: learned_k missing, M9 2-variant only, no frozen protocol, no 3-variant CARLA paired results.