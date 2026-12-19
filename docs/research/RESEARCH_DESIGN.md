# Research Design

**Status:** Draft research-design document (documentation only).  
**Date:** 2026-11-29  
**Scope:** Phase 2 research design for the V2X-MARL teammate-selection study. No source code changed, no CARLA runs, no training executed.  
**Review 2026-12-13:** statements about the repository that the current code contradicts were corrected in place; each correction is marked *[corrected 2026-12-13]*. The design proposals (PROPOSED, RECOMMENDED) are left as written on 2026-11-29 and may be out of date. The current study design is in `configs/m225_study_protocol.json` (a draft) and `docs/DECISIONS.md`. For example, the draft protocol tests `learned_k`, `fixed_radius_k` and `random_k`, not `nearest_k` (`scripts/milestone9/protocol.py:33`).

## Label legend

- **VERIFIED**: directly confirmed by repository code/artifacts/docs inspected in this checkout.
- **SUPERVISOR REQUIREMENT**: explicitly required by the user/project instruction for this phase.
- **RECOMMENDED**: reasoned recommendation; not implemented/approved.
- **PROPOSED**: possible design option; not decided.
- **REQUIRES APPROVAL**: cannot be finalized safely without supervisor/team confirmation.
- **UNKNOWN**: not established by current evidence.

## 1. Research objective and research question

**Research objective** [SUPERVISOR REQUIREMENT]: Determine whether learned teammate selection improves cooperative V2X driving compared with nearest-neighbor and random teammate selection when selected group size is held constant.

**Primary research question** [SUPERVISOR REQUIREMENT]: *Does learned teammate selection improve cooperative V2X driving compared with nearest-neighbor and random teammate selection when group size is held constant?*

**Repository grounding** [VERIFIED]:
- The repo already frames teammate selection as a research treatment over an eligible candidate pool (`grouping/base.py`, `grouping/radius.py`, `grouping/random_sel.py`, `grouping/learned_sel.py`).
- *[corrected 2026-12-13]* `nearest_k`, `fixed_radius_k`, `random_k` and `learned_k` exist (`grouping/radius.py:24`, `:105`; `grouping/random_sel.py:21`; `grouping/learned_sel.py:38`). `learned_k` is a linear scorer over seven ego-frame candidate features (`grouping/learned_sel.py:27-50`), trained by evolution strategies on the team return of whole Town03 episodes (`scripts/milestone9/train_learned_selector.py:1-4`).
- *[corrected 2026-12-13]* M9 infrastructure accepts any two or more distinct strategies among `nearest_k`, `random_k`, `learned_k` and `fixed_radius_k`. The default is still `("nearest_k","random_k")` (`scripts/milestone9/config.py:28-29`, `:297-301`).
- V2X candidates are delivered through `envs/v2x_channel.py` and adapted by `envs/v2x_adapter.py`; CARLA env can use `candidate_source="v2x"` (`envs/carla_env.py`).
- Prior audit concluded the project is **not ready** for a scientifically defensible 3-variant M9C comparison (`docs/REPO_STATUS_AUDIT.md`, `docs/BRANCH_HANDOFF_FEAT_TEAMMATE_SELECTION.md`).

## 2. Hypothesis and null hypothesis

**H1 (primary, directional)** [PROPOSED]: Under fixed `k`, controlled V2X conditions, and an equivalent driving policy/evaluation protocol, `learned_k` yields better cooperative driving performance than `nearest_k` and `random_k` on pre-specified primary metrics.

**H0 (null)** [PROPOSED]: Under the same controlled conditions, `learned_k` does not produce a meaningful improvement over `nearest_k` and/or `random_k`; observed differences are consistent with chance or uncontrolled variation.

**Notes** [RECOMMENDED]:
- Hypotheses should be frozen in a protocol before M9C runs. 
- Use two-sided paired tests for primary confirmatory comparisons unless a directional hypothesis is explicitly pre-registered and justified.
- Report effect sizes and confidence intervals regardless of p-values.

## 3. Experimental treatments

| Treatment | Definition | Current repo status | Label |
|---|---|---|---|
| `nearest_k` | Select `k` closest eligible candidates by Euclidean world (x,y) distance from ego; deterministic tie-break distance then actor id; pad to fixed `k` with invalid slots. | Implemented. | VERIFIED |
| `random_k` | Select `k` distinct eligible candidates uniformly without replacement using an explicit `numpy.random.Generator`; pad to fixed `k`. | Implemented. | VERIFIED |
| `learned_k` | Learned scoring/selection policy that selects `k` eligible candidates from the same candidate pool under the same interface/constraints. | *[corrected 2026-12-13]* Implemented: a linear scorer over ego-frame candidate features, trained by evolution strategies (`grouping/learned_sel.py:27-50`; `scripts/milestone9/train_learned_selector.py:1-4`). | VERIFIED |

**Treatment-control requirement** [SUPERVISOR REQUIREMENT]: The selector must genuinely influence the information consumed by the driving policy. A selector that only logs IDs or computes scores without changing policy input/behavior is invalid for this RQ.

## 4. Valid teammate selection and what the selector must influence

### 4.1 Definition of a valid teammate selection

A selection is valid only if all are true [RECOMMENDED; grounded in `grouping/base.py` and M9 validation patterns]:

1. **Same interface/contract**: input is an eligible candidate pool; output is a `Selection` with `strategy`, `k`, `indices`, `ids`, `records`, optional `scores`, and `pool_size`.
2. **Fixed k**: every treatment returns exactly `k` slots; if pool < `k`, missing slots are explicit padding (`-1`/`None`) and not silent drops.
3. **Eligible inputs only**: candidates have required fields, finite x/y, unique actor IDs; invalid pools are rejected.
4. **No replacement**: selected IDs are unique unless padded.
5. **Determinism/reproducibility**: nearest is deterministic; random is deterministic given explicit RNG; learned must be deterministic given model weights, inputs, and evaluation mode.
6. **Comparable pool**: all treatments receive the same eligible candidate pool for the same agent/step/episode condition in a paired comparison.
7. **Policy influence**: selected teammates must alter the driving policy’s consumed observation/features or a documented policy-conditioning mechanism.

### 4.2 What the selector must actually influence

**Minimum acceptable influence** [RECOMMENDED / REQUIRES APPROVAL]:
- The selected `k` records determine which candidate slots are populated in the 56-D observation consumed by the driving controller/policy. This is already the natural integration point (`envs/obs_builder.py` takes candidates; CARLA env passes selected records).

**Insufficient influence** [VERIFIED rationale]:
- Logging `selected_ids` only.
- Computing attention scores but feeding all candidates unchanged.
- Changing reward only, while policy input remains identical.

**Audit implication** [VERIFIED]: `docs/audit/V2X_INTEGRATION_DECISIONS.md` D9 identifies this as a core validity decision; selected-only or an explicitly masked alternative must be chosen so selection is a real treatment.

## 5. Candidate pool design

### 5.1 Candidate-pool source

| Option | Description | Scientific implication | Status |
|---|---|---|---|
| Raw ground-truth world actors | Env enumerates nearby vehicles directly from simulator state. | Invalid for V2X research claim; bypasses comm constraints. Useful only as debug baseline. | VERIFIED risk; PROPOSED debug-only |
| Received V2X messages | Candidates are built from messages actually received by the ego through V2X channel. | Correct for RQ: selection operates under communication realism/constraints. | RECOMMENDED / REQUIRES APPROVAL |

**Repo fact** [VERIFIED]: CARLA env supports `candidate_source="ground_truth"` and `candidate_source="v2x"`; V2X adapter converts `ReceivedMessage` to candidate records. M9 config currently fixes `candidate_source="v2x"`. Reset uses `advance_v2x=False` causing an empty first inbox (intentional cold-start behavior documented in audit).

### 5.2 Filtering and eligibility

**Current implemented filters** [VERIFIED]:
- V2X channel: range check, Bernoulli loss, fixed delay, own-message exclusion (`envs/v2x_channel.py`).
- Adapter: drops malformed messages; preserves age/intent metadata (`envs/v2x_adapter.py`).
- Obs builder: sorts candidates by distance then actor id, keeps up to 6 slots, marks valid; candidate range scaling uses `CANDIDATE_RANGE=50.0` (`envs/obs_builder.py`).
- Grouping validation: mapping with finite `actor_id,x,y`, unique IDs (`grouping/base.py`).

**Recommended eligibility rule** [RECOMMENDED]:
- Eligible candidate pool = valid, unique, received V2X records for other vehicles at current decision step, after channel delivery; optionally exclude ego and vehicles outside configured candidate range as defined by obs/selection policy.
- Do not use future information, post-step state, or ground-truth-only actors in reported V2X treatments.

### 5.3 Empty candidate pools

**Current behavior** [VERIFIED]: selectors pad to `k` when pool is smaller than `k`; obs builder pads missing slots with zeros and `valid=0`. V2X empty inbox is possible (especially reset cold-start).

**Recommended handling** [RECOMMENDED / REQUIRES APPROVAL]:
- Treat empty/partial pools as valid operating conditions, not silent errors.
- Log `pool_size`, `selected_count`, `missing_slots`, `v2x_received_count`, and `candidate_source`.
- For analysis, report selection-availability metrics separately from driving metrics.
- Pre-register whether first-step cold-start is included, excluded, or separately reported; do not change after seeing results.

## 6. Learned-selector design alternatives

> The learned-selector designs below were **PROPOSED/RECOMMENDED** on 2026-11-29. *[corrected 2026-12-13]* `grouping/learned_sel.py` is no longer a placeholder. The implemented selector is a linear scorer over seven ego-frame candidate features that returns the top `k` (`grouping/learned_sel.py:1-8`, `:27-50`). It is trained by evolution strategies, with the team return of whole Town03 episodes driven by a frozen policy as the training signal (`scripts/milestone9/train_learned_selector.py:1-4`). [VERIFIED]

### 6.1 Alternatives

| Alternative | Description | Benefit | Cost/drawback | Feasibility | Label |
|---|---|---|---|---|---|
| A. Attention scoring over candidates | Score each eligible candidate with a small attention/MLP model using ego+candidate features; select top-k. | Simple, matches fixed-k interface; interpretable scores; easy to log. | Needs training signal; may overfit to heuristic/sim distribution. | High relative to others. | RECOMMENDED |
| B. GNN/message-passing selector | Build graph over ego+candidates and learn node/edge relevance. | Can model interactions among candidates. | More complex, data hungry, harder to reproduce/debug. | Medium-low. | PROPOSED |
| C. RL selector (bandit/contextual) | Selector is trained by RL reward/advantage signal. | End-to-end with task reward. | Credit assignment hard; confounds selector and driving policy; high variance. | Medium-low. | PROPOSED |
| D. Imitation/distillation selector | Train selector to mimic an oracle (e.g., future-outcome-aware or exhaustive-eval oracle) or distill from privileged info offline. | Stable supervised-like training. | Oracle may be expensive/biased; privileged info leakage risk if mishandled. | Medium. | PROPOSED |
| E. Heuristic-plus-learned residual | Start from nearest/random and learn reranking adjustment. | Lower risk; easier baseline. | May limit expressivity; still needs careful evaluation. | Medium. | PROPOSED |

### 6.2 Recommended approach (not confirmed implementation)

**Recommendation** [RECOMMENDED]: Start with **A. attention/MLP top-k scoring** over ego-local features and candidate features available at decision time, trained with a clearly separated training/validation procedure. 

**Why scientifically appropriate**:
- Preserves fixed `k`, same candidate pool, same interface as nearest/random.
- Produces explicit per-candidate scores for logging/interpretability.
- Minimizes added confounders compared with end-to-end RL selector.

**Expected benefit**:
- Can prioritize candidates that are behaviorally relevant, not merely closest.
- Low integration risk into existing `Selection` contract.

**Cost/drawback**:
- Requires defining a training signal and avoiding leakage from test scenarios/seeds.
- May learn proxy heuristics unless evaluation is carefully controlled.

**Implementation feasibility**:
- *[corrected 2026-12-13]* Implemented since this draft: `learned_k` has a deterministic model, checkpoint save and load (`grouping/learned_sel.py:1`, `:227-236`), tests (`tests/test_learned_selector_training.py`, `tests/test_selection_validity.py`) and a training pipeline (`scripts/milestone9/train_learned_selector.py`).

**REQUIRES APPROVAL**: training signal/objective, data source (Highway vs CARLA), checkpoint selection rule, and whether selector is trained jointly or separately from driving policy.

## 7. Driving-policy and observation design

This is a central validity decision. The selector must affect what the driving policy consumes. [SUPERVISOR REQUIREMENT]

| Option | Description | Scientific implication | Benefit | Cost/drawback | Feasibility | Label |
|---|---|---|---|---|---|---|
| Selected-only | Policy receives only selected `k` candidate slots (padded/masked) in obs. | Clean causal test of selection: policy cannot use unselected candidates. | Strong internal validity for RQ. | May remove useful context; performance may drop; needs careful obs construction. | Medium (obs builder already supports selected records) | RECOMMENDED for main comparison |
| All candidates plus selection mask | Policy receives all candidate slots plus a mask/weight indicating selected ones. | Tests whether selection signal helps, but policy can ignore selector and use all candidates. | Less information loss; useful ablation. | Weaker causal attribution to selection unless mask is enforced. | Medium; requires obs contract/version decision | PROPOSED ablation |
| All candidates, selector only for logging | Selector not used in policy input. | Invalid for RQ. | None for this RQ. | Fatal confound: no treatment applied. | N/A | NOT ACCEPTABLE |
| Selected-only + summary of others | Selected k plus compact summary statistics of non-selected candidates. | Compromise: selection matters but context preserved. | Potentially robust. | Adds design complexity and new confound; contract change. | Medium-low | PROPOSED |

**Repo grounding** [VERIFIED]: `docs/audit/V2X_INTEGRATION_DECISIONS.md` D9 recommends `selected_only` for main causal test and `all_plus_mask` as ablation. Current 56-D contract has 6 candidate slots; M9 currently passes selected records into obs builder.

**REQUIRES APPROVAL**: whether to keep 56-D contract with 6 slots and selected/padded semantics, or version the observation. Any contract change must update `docs/env_spec.md`, tests, and invalidate old checkpoints.

## 8. Fair comparison with fixed group size

**Fixed-group-size rule** [SUPERVISOR REQUIREMENT / VERIFIED in M9 config]: `selection_k` must be identical across all primary treatments. M9 config enforces `selection_k == 2`.

**Fair-comparison checklist** [RECOMMENDED]:

| Control | Requirement | Evidence/status |
|---|---|---|
| Group size | Same `k` for nearest/random/learned. | VERIFIED in config; maintain for learned_k. |
| Candidate pool | Same eligibility/filtering/source per paired step. | PARTIALLY VERIFIED (nearest/random) |
| V2X config | Same range/loss/delay/broadcasters. | VERIFIED in M9 defaults (50/0/0/cavs_and_background) |
| Driving policy | Same policy/checkpoint/controller across treatments. | REQUIRED for selector comparison |
| Scenario seeds | Same scenario seed per pair/block. | VERIFIED in M9 design |
| Horizon/town/spawn | Same max_steps, town, spawn config. | VERIFIED in M9 config |
| Obs contract | Same obs layout and action mask semantics. | VERIFIED by contract; protect changes |
| Logging | Same fields and aggregation rules. | PARTIALLY VERIFIED |

**Confound to avoid** [VERIFIED]: comparing selectors with different `k`, different candidate pools, different V2X budgets, or different trained driving policies unless the comparison is explicitly a different experiment.

## 9. Controller and driving-policy alternatives

| Option | Description | Benefit | Cost/drawback | Feasibility | Label |
|---|---|---|---|---|---|
| Heuristic driving controller, selector swapped | Use deterministic observation heuristic for all selector treatments. | Isolates selector effect; low compute; reproducible. | Heuristic may underuse rich selected info; ceiling effect possible. | High now. | RECOMMENDED for pilot / REQUIRES APPROVAL for main claim |
| Fixed learned driving policy, selector swapped | Train/freeze one driving policy, then evaluate selectors. | Better realism than heuristic while preserving selector isolation. | Requires suitable policy and proof it consumes selected slots. | Medium. | RECOMMENDED for main if feasible |
| Independently trained policy per selector | Train separate driving policy for nearest/random/learned. | Captures co-adaptation. | Confounds selector with policy training; expensive. | Low-medium. | PROPOSED secondary ablation only |
| Jointly learned selector+policy | End-to-end training. | Potential best performance. | Hardest attribution; highest compute/risk. | Low. | PROPOSED, not for first defensible comparison |

**Repo grounding** [VERIFIED]: M8A and the M9 infrastructure runs used `ObservationHeuristicController` (`controllers/observation_heuristic.py`), deterministic and candidate-aware. *[corrected 2026-12-13]* The M9 config now also accepts a frozen MARL policy as controller (`controllers/marl_team.py`; `scripts/milestone9/config.py:36-37`, `:182-189`), and study runs refuse the heuristic controller (`scripts/milestone9/protocol.py:426-427`). No learned CARLA driving policy has been frozen yet as the study policy (`configs/m225_study_protocol.json:3`).

**Recommendation** [RECOMMENDED]: Use heuristic controller for **pilot/integration validation only**; for the primary scientific claim, prefer a **fixed learned or fixed validated driving policy** that demonstrably consumes selected candidate slots. If heuristic is used for main, explicitly scope the claim to heuristic-driving regime.

## 10. MARL algorithms to consider for reproduction and why

> Distinguish MARL driving-policy reproduction from teammate-selector comparison. [SUPERVISOR REQUIREMENT]

### 10.1 Algorithm assessment

| Method | Role in this project | Why consider | Evidence/citation status | Feasibility | Label |
|---|---|---|---|---|---|
| VDN | Value-decomposition MARL baseline | Simple CTDE baseline; already implemented in repo. | VERIFIED in repo (`marl/vdn.py`); paper Sunehag et al. 2017 cited in `docs/sota_B.md`. | High for Highway; CARLA reproduction UNKNOWN. | RECOMMENDED baseline |
| QMIX | Value-decomposition with mixer | Strong cooperative baseline; implemented in repo. | VERIFIED in repo (`marl/qmix.py`); Rashid et al. 2018 cited in `docs/sota_B.md`. | High for Highway; CARLA reproduction UNKNOWN. | RECOMMENDED baseline |
| MAPPO | On-policy actor-critic MARL | Different learning paradigm; implemented in repo. | VERIFIED in repo (`marl/mappo.py`); Yu et al. 2022 cited in `docs/sota_B.md`. | High for Highway; CARLA reproduction UNKNOWN. | RECOMMENDED baseline |
| GoMARL | Cited in planning as method to consider | Planning mentions it, but name must be verified. | *[corrected 2026-12-13]* `docs/sota_A.md` lists GoMARL as the method of Zang et al., "Automatic Grouping for Efficient Cooperative Multi-Agent Reinforcement Learning", NeurIPS 2023. "Goal-Oriented Multi-Agent Reinforcement Learning for Decentralized Agent Teams" (Du et al., IEEE CCNC 2026, DOI 10.1109/CCNC65079.2026.11366321), in `docs/sota_B.md` row [4], is a different paper. Which paper the brief means is to be confirmed by the supervisor. | Low-medium; not implemented. | REQUIRES APPROVAL before citing as GoMARL |
| Trust-MARL | Trust-aware cooperative merging MARL | Relevant to trust/coordination; not the same as teammate selection. | VERIFIED as cited name in `docs/sota_B.md`: Pan et al., arXiv:2506.12600, 2025, preprint. | Low; not implemented. | PROPOSED context, not primary reproduction |
| IntNet / When2com / Who2com / ATOC | Communication/selection-related literature | Relevant mechanisms for discussion/ablation inspiration. | VERIFIED citations in `docs/sota_B.md` (with abstract-level evidence limits noted). | Variable; mostly inspiration. | PROPOSED context |

**Verification note** [VERIFIED]: I did not invent citations. Method names/citations above are only those already present in `docs/sota_B.md` or directly verifiable in repo docs. External web verification was not performed in this documentation pass; `docs/sota_B.md` already contains an evidence note and cautions.

**Recommendation** [RECOMMENDED]: Reproduce/evaluate **VDN, QMIX, MAPPO** only as driving-policy/learning baselines where feasible (Highway first; CARLA only with explicit validation). Do not present them as teammate-selection treatments. Treat GoMARL/Trust-MARL as literature context unless supervisor approves a specific reproduction target.

## 11. Training, validation, and testing separation

**Requirement** [SUPERVISOR REQUIREMENT / RECOMMENDED]: Strict separation to avoid leakage.

| Split | Purpose | Contents | Leakage rule |
|---|---|---|---|
| Training | Fit learned selector/driving policy parameters. | Training scenario seeds/towns/configs only. | No test seeds/towns/scenarios. |
| Validation | Model selection, hyperparameter tuning, checkpoint selection. | Disjoint val seeds/towns or held-out scenario set. | No test use for tuning. |
| Test | Final reported comparison. | Held-out seeds and ideally unseen town/scenario set, pre-registered. | Run once/finally; no tuning after observing results. |

**Repo gap** [VERIFIED]: *[corrected 2026-12-13]* no longer a gap in the code. The M9 config accepts Town03, Town04 and Town05 (`scripts/milestone9/config.py:105-106`). The draft protocol trains in Town03 and holds out Town04 and Town05 (`scripts/milestone9/protocol.py:31-32`; `configs/m225_study_protocol.json:66-105`). It sets separate seeds for selector training and validation (`configs/m225_study_protocol.json:44-56`), and the protocol check rejects seed lists that overlap (`scripts/milestone9/protocol.py:188-196`).

**REQUIRES APPROVAL**: exact seed ranges and town split. Recommended default: reserve test seeds/towns before any learned_k tuning.

## 12. Scenario and town selection

**Current state** [VERIFIED]: *[corrected 2026-12-13]* the M9 config defaults to Town03 and also accepts Town04 and Town05 (`scripts/milestone9/config.py:87`, `:105-106`). The other settings in this sentence (cluster spawn, 4 CAVs, 20Hz sim, 5Hz decision, 300 steps) were not re-checked in this review. `envs/scenarios/__init__.py` and `configs/scenarios.yaml` are no longer empty, but they define scenarios for another simulator and are not used by the CARLA code (`envs/scenarios/__init__.py:1`). Original plan included intersection/merge/lane-change scenarios and unseen-town evaluation.

**Options** [PROPOSED]:

| Option | Benefit | Cost/risk | Feasibility |
|---|---|---|---|
| Town03 only, fixed cluster scenario | Fastest; matches current M9. | Limited generalization; higher overfitting risk. | High. |
| Town03 train/val + unseen Town05/Town02 test | Tests generalization. | Requires scenario compatibility, assets, and CARLA runtime. | Medium-low. |
| Multiple scenario types in same town | Tests interaction diversity. | Requires scenario implementation. | Medium. |

**Recommendation** [RECOMMENDED]: Pilot in Town03 with fixed M9 scenario; final defensible claim should include at least one pre-registered held-out scenario/town generalization slice, or explicitly scope the claim to Town03/cluster.

## 13. Evaluation metrics

| Metric | Definition | Type | Better | Source/status |
|---|---|---|---|---|
| Team success rate | Fraction of episodes where all required CAVs reach goal per termination rule. | Primary/secondary | Higher | VERIFIED in termination logic |
| Collision rate | Fraction of episodes with collision termination/flag. | Primary safety | Lower | VERIFIED |
| Off-road rate | Fraction of episodes ending off-road. | Secondary safety | Lower | VERIFIED |
| Stuck rate | Fraction of episodes ending stuck. | Secondary | Lower | VERIFIED |
| Timeout rate | Fraction truncated by horizon. | Secondary | Lower/contextual | VERIFIED |
| Team reward (total/mean step) | Aggregated shaped reward. | Secondary | Higher | VERIFIED, but shaped reward caution |
| Episode duration / arrival steps | Steps/time to completion or termination. | Secondary efficiency | Lower for success | VERIFIED |
| Min TTC | Minimum observed TTC. | Secondary safety | Higher | VERIFIED |
| Jerk/comfort | Longitudinal jerk/comfort proxy. | Secondary comfort | Lower jerk | VERIFIED |
| V2X delivery ratio / drops / age | Communication quality metrics. | Secondary mechanism | Contextual | VERIFIED |
| Pool size / selected_count / missing_slots | Selection availability. | Mechanism | Contextual | VERIFIED |
| Action disagreement / selection overlap | How often selectors differ and induce different actions. | Mechanism | Descriptive | PARTIALLY VERIFIED (needs logging) |

**Recommendation** [RECOMMENDED]: Pre-register one **primary** metric (e.g., team success rate or collision-adjusted return) and treat others as secondary/mechanistic. Do not pick primary metric after seeing results.

## 14. Statistical analysis

**Recommended analysis** [RECOMMENDED]:

- **Paired design**: compute within-block/within-pair deltas for `learned_k - nearest_k`, `learned_k - random_k`, and `nearest_k - random_k`.
- **Unit of analysis**: paired episode/block, not individual agent-steps as independent samples.
- **Effect sizes**: absolute delta, relative delta where meaningful, and standardized effect (e.g., paired Cohen's d_z or Cliff's delta) with caveats.
- **Uncertainty**: bootstrap CIs over paired units; report CI method.
- **Tests**: paired permutation test or Wilcoxon signed-rank for small N; use multiple-comparison control/reporting when making 3 pairwise claims.
- **Missing/invalid episodes**: if any arm in a matched block is invalid, exclude the full block by pre-registered rule; report exclusions.
- **N=5 seeds**: exploratory only; no confirmatory claim. [VERIFIED caution from M9 readiness audit]

**REQUIRES APPROVAL**: primary metric, alpha, multiple-comparison procedure, exclusion rules, and minimum N.

## 15. Reproducibility and experiment logging

**Current strengths** [VERIFIED]: M9 config has explicit seed derivation, atomic JSON/CSV writing, checksums, manifests, pair validation, no-overwrite layout. Tests cover config/logging/validation/snapshot.

**Required logging additions for M9C** [RECOMMENDED]:
- Learned selector checkpoint hash, architecture config, training data/split manifest, selection rule.
- Per-step selected IDs, scores, pool size, missing slots, received IDs/ages.
- Per-episode ending reason, invalidation reason, config hash, git SHA, CARLA/TM settings.
- Raw per-step logs and aggregated summaries; checksums for all artifacts.

**REQUIRES APPROVAL**: artifact retention policy and whether raw CARLA sensor/state dumps are stored.

## 16. Limitations and risks

| Risk | Impact | Evidence | Label |
|---|---|---|---|
| `learned_k` absent *[resolved; corrected 2026-12-13]* | Was: cannot run the 3-variant RQ. `learned_k` is now implemented. | VERIFIED (`grouping/learned_sel.py:38-50`) | Resolved |
| M9 runner 2-variant only *[resolved; corrected 2026-12-13]* | Was: blocks M9C execution. The runner now accepts two or more strategies. | VERIFIED (`scripts/milestone9/config.py:297-301`) | Resolved |
| No frozen protocol | Invalid/confounded experiments. | VERIFIED (`docs/protocol.md` missing) | High |
| V2X cold-start first step | First action teammate-blind. | VERIFIED (audit) | Medium |
| CARLA nondeterminism/TM readback limits | Scenario equivalence uncertainty. | VERIFIED (M9B/M9 readiness) | High |
| Low sample size | Underpowered, unstable CIs. | VERIFIED caution | High |
| Heuristic policy ceiling | May mask selector benefit. | PROPOSED | Medium |
| Train/test leakage for learned_k | Invalid scientific claim. | PROPOSED risk | High |
| Hardware single-CARLA-machine constraint | Runtime bottleneck; queueing/variance in execution. | SUPERVISOR REQUIREMENT context | Medium |

## 17. Definition of a successful and scientifically defensible experiment

A successful M9C experiment is achieved only when [RECOMMENDED / REQUIRES APPROVAL]:

1. **Valid treatments**: `nearest_k`, `random_k`, `learned_k` all run through the same interface, same `k`, same eligible V2X candidate pool.
2. **Real treatment effect path**: selected teammates influence policy input/behavior; logging proves it.
3. **Fair pairing**: matched scenario seeds/configs/V2X/horizon/policy across arms; invalid blocks excluded by pre-registered rule.
4. **Separated splits**: learned selector/policy training, validation/checkpoint selection, and final test are disjoint.
5. **Reproducibility**: config hashes, git SHA, seeds, checkpoint hash, manifests, checksums, raw logs available.
6. **Adequate analysis**: pre-registered primary metric, paired CIs/effect sizes/tests, missing-data handling, explicit exploratory vs confirmatory labeling.
7. **Scoped claim**: conclusions limited to tested towns/scenarios/V2X settings/policy regime; no CARLA claims from Highway-only evidence.

**Current status** [VERIFIED]: These conditions are not yet met.