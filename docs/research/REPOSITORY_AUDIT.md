# Repository audit: CARLA teammate-selection study

**Audit date:** 2026-12-01. **Audited revision:** `efec6a0` (`main`, clean tree).
**This describes the repository *before* the upgrade.** Fixes are mapped to the
defect IDs below in [IMPLEMENTATION_CHANGELOG.md](IMPLEMENTATION_CHANGELOG.md).
The older `docs/audit/REPOSITORY_AUDIT.md` is a separate, historical document.

## 1. Scope and method

- **Read line by line:** `envs/carla_env.py`, the V2X, observation, reward and
  termination modules, all of `grouping/`, `marl/` (VDN, QMIX, MAPPO, buffers,
  adapter), `controllers/observation_heuristic.py`, `scripts/train_carla_marl.py`,
  `scripts/carla_marl_results.py`, the runner, configuration, validation, logging,
  selector-training and readiness modules in `scripts/milestone9/`, the CARLA
  experiment configs, the tests that fix those interfaces, the research design,
  protocol and decision documents, and the M2.24 result files.
- **Listed or searched, not read line by line:** older diagnostic scripts,
  `policies/`, `marl/heuristic_controller.py`, and older reports and results.
- **Out of scope:** code that does not use CARLA. It was not changed and is not
  used as evidence here.
- **Not run:** CARLA. It is not installed on the development machine. Statements
  about live behaviour come from stored artifacts, not from new runs.
- Defects marked **reproduced** were triggered by running the unmodified code.
  Defects marked **by inspection** were found by reading it.

**Test baseline before any change** (Python 3.13.5, no `carla`, no `PyYAML`):
a plain `pytest tests` run stops during collection with 3 errors, so **no tests
run**. With `--continue-on-collection-errors`: **429 passed, 1 failed, 22 skipped,
3 collection errors**. The failure and two of the errors are out-of-scope modules
that need `PyYAML`. The third error is `tests/test_v2x_env_integration.py`, which
imports `carla` without a stub, so the environment's V2X wiring was not tested on
any machine without CARLA.

## 2. Architecture as found

```text
CARLA 0.9.16 (20 Hz) -> CarlaMultiAgentEnv (5 Hz decisions, 4 CAVs)
  -> V2XChannel.step() once per decision -> received_to_candidates()
  -> eligible pool (received, not self/finished, <= 50 m, freshest message)
  -> selector (k=2) -> build_observation(): 56 values, selected teammates only
       |
       +--> A. train_carla_marl.py: VDN/QMIX/MAPPO, nearest_k ONLY
       |        -> checkpoint -> validation -> Town03 + Town04 + Town05 evaluation
       |
       +--> B. milestone9/run_paired.py: heuristic controller ONLY, one pair per call
       |        -> pair validation -> episode files        (no analysis stage)
       |
       +--> C. milestone9/train_learned_selector.py: command line is dry-run ONLY
```

**Branches A, B and C were not connected.** No code path could evaluate a trained
MARL policy under learned, fixed-radius and random selection. That comparison *is*
the research question.

### Execution flow, stage by stage

| Stage | Code | State as found |
|---|---|---|
| Simulator and lifecycle | `CarlaMultiAgentEnv`, `TrafficManagerLease` | Implemented. Stored M2.23 runs cover the lifecycle. |
| Observations | `envs/obs_builder.py` | 8 ego + 6 route + 36 candidate + 6 mask = 56 values. Correct. |
| Central state | `marl/carla_adapter.py` | Four 56-value observations in fixed agent order = 224. Correct. `env.state()` (24 values) is a different interface that the CARLA learners do not use. |
| V2X | `envs/v2x_channel.py`, `v2x_adapter.py` | Range, loss and delay are applied per link. Selectors only see received messages. |
| Candidates | `CarlaMultiAgentEnv._v2x_candidates` | Same pool for every strategy. |
| Selection | `grouping/` | One interface. The learned selector is scientifically unsuitable (D3, D4). |
| Learners | `marl/` | Core updates correct, with defects at episode boundaries (D1, D2, D6, D10). |
| Reward and termination | `envs/reward.py`, `termination.py` | Termination and truncation are separate. The truncated transition is wrong (D6). |
| Checkpoint selection | `train_carla_marl.py` | Validation only, but incomplete (D11, D12). |
| Held-out evaluation | `train_carla_marl.py` | Runs after **every** training run, including pilots (D13). |
| Logging | `milestone9/logging.py` | Atomic writes, hashes and manifests. Good. |
| Statistics for the research question | none | **Missing.** |

## 3. Components

**Working, and kept:** the environment lifecycle and Traffic Manager ownership;
the 56/224/6 contracts; the V2X channel and adapter; the shared `Selection`
interface; nearest, fixed-radius and random selectors; the VDN and QMIX TD updates
(target networks, masked next actions, a monotonic mixer with non-negative
weights); MAPPO masking, clipping and GAE within an episode; pair validation;
hashed artifact manifests.

**Missing or unreachable:**

1. Evaluating a frozen MARL checkpoint under different selectors.
2. Running a complete paired experiment (the runner refused anything but one pilot pair).
3. Training the learned selector from the command line.
4. Training policies with any selector other than `nearest_k`.
5. Any comparison that controls group size during the run.
6. Paired statistics, group-size-conditioned analysis and the resulting figures.
7. A way to freeze the protocol and protect the held-out towns.
8. Resuming an interrupted CARLA training run or paired experiment.
9. Checkpoints during training, and a selected checkpoint for each training seed.

## 4. Defects

Severity: **critical** = can invalidate a conclusion; **major** = wrong result or
blocked milestone; **minor** = limited or currently inactive effect.

| ID | Severity | Defect | Evidence |
|---|---|---|---|
| **D1** | minor | `MAPPO.update` computed scaled rewards and then used the unscaled ones, so `reward_scale` had no effect. Inactive in CARLA configs, which use 1.0. | Reproduced: identical weights for scales 1.0 and 0.01. |
| **D2** | major | After a step error, MAPPO's rollout had no boundary, so GAE joined two unrelated episodes. | Reproduced: advantage 94.05 instead of 0 for a zero-reward step. |
| **D3** | critical | `LearnedSelector` was linear in **world-frame** offsets and had no distance feature. It could not express "prefer nearer", and its choices depended on map orientation, so it could not be expected to transfer to other towns. | Reproduced: 7% correct on a nearest-neighbour target (chance is 17%). Rotating the scene changed the choice in 12 of 16 orientations. |
| **D4** | critical | Validation could choose the initial all-zero vector, which picks teammates by lowest actor ID. It was saved with `status: trained`. | Reproduced. |
| **D5** | major | `project_readiness` raised an issue when `carla_reproduced` was false *and* when it was true, so GO was impossible. It never looked at evidence. | Reproduced. |
| **D6** | critical | On timeout, agents were marked finished *before* the last observation was built. The learners then bootstrapped from an all-zero state, as if every agent had vanished. | Reproduced in the real environment code. Timeouts are common in the stored M2.24 training data. |
| **D7** | major | The random selector's generator was never re-seeded between episodes, so its choices depended on earlier episodes. The trainer passed no seed at all. | Reproduced. |
| **D8** | minor | The V2X seed depended on the strategy, so paired arms would see different packet loss. Inactive while loss is fixed at 0. | Reproduced. |
| **D9** | major | `ObservationHeuristicController` treats `rel_y > 0` as left. In CARLA's left-handed axes it is **right**, so lane-change clearance is checked on the wrong side. The same assumption is used for its preferred lane-change side. | Sign reproduced; effect by inspection. **Not changed, see section 7.** |
| **D10** | minor | Agents that had finished kept several valid actions. Their meaningless choices entered the value targets and the PPO loss. | By inspection. |
| **D11** | major | A checkpoint's validation score was the mean of whichever episodes completed, so one that completed a single easy episode could win. | By inspection. |
| **D12** | critical | Only the best training seed was evaluated. That estimate is optimistic and says nothing about variation between seeds. | By inspection. |
| **D13** | critical | Every training run, including budget pilots, evaluated Town04 and Town05. Reading those results while tuning would contaminate the test set. | By inspection. Stored M2.24 runs contain no Town04/05 evaluation. |
| **D14** | major | `route_completion_fraction` is the share of agents that **reached their goal**, not route progress. | By inspection. |
| **D15** | minor | When too many episodes failed, `training_failed_exclusion_limit` was overwritten with `validation_failed`. | By inspection. |
| **D16** | major | The paired runner matched observation slots to teammates using the ego position **after** the step. The selection used the position before it. | By inspection. Affects the audit trace only, not the policy input. |
| **D17** | minor | `MAPPO.load` would pass a GPU tensor as random-generator state when loading on CUDA, where PyTorch requires a CPU tensor. | By inspection. No GPU was available to test it. |
| **D18** | minor | `scripts/smoke_connect.py` overwrites the tracked `results/validation/environment_manifest.json` and uses the shared Traffic Manager port 8000. | By inspection. Do not use it as a preflight check. |

**Found while fixing the defects above.** These were also present at the audited
revision:

| ID | Severity | Defect | Evidence |
|---|---|---|---|
| **D19** | major | The runner reversed the strategy order on every second pair. With three strategies, the middle one **always ran second**, so order and strategy were confounded. | By inspection, then covered by a test. |
| **D20** | critical | Route points were read from `waypoint.x`, but a real `carla.Waypoint` stores its position in `transform.location`. Saved routes were empty, so pair validation compared two empty lists and **never checked that both arms had the same route**. | All 6 stored live episodes checked (M2.7.2 and M2.23) have **0 saved points for 31-waypoint routes**. |
| **D21** | major | If CARLA stopped during a selector-training generation, the search still updated from the vectors that had finished. That breaks its paired +/- perturbations and biases the update. | By inspection, then covered by a test. |

Because of D20, earlier "valid" pairs show matching starting positions,
destinations and settings, but **not** matching routes. Their files were not changed.

### Duplication, configuration and documentation

- Three heuristic controllers exist (`controllers/`, `policies/`,
  `marl/heuristic_controller.py`). Only the first is used by the paired runner.
  The others still have their own scripts and tests, so they were left in place.
- The training script and the paired runner count selections separately.
- `README.md`, `docs/architecture.md`, `configs/{env,train,eval}.yaml` and
  `scripts/{train,evaluate,make_report}.py` are empty. Do not use them as entry points.
- `t tests -q -k not carla and not highway` in the repository root is captured
  terminal output, not code. It was left for the owners to remove.
- `*.pt` is ignored by git. **The M2.24 checkpoints are not in the repository.**
  They exist only where they were produced, so back them up.
- Out of date: `RESEARCH_DESIGN.md` and `EXPERIMENT_PROTOCOL_DRAFT.md` (they call
  `learned_k` unimplemented), and the dry-run-only instructions in
  `MILESTONE_2_15_*`. They are kept as history.

## 5. Scientific validity risks

1. **Group size is confounded with strategy.** Every strategy draws from the same
   50 m pool, but `fixed_radius_k` can only choose teammates within 25 m. It will
   often select fewer than the others, so an unadjusted advantage for `learned_k`
   could simply be a larger group. **Analysing by realized size afterwards is not
   enough on its own**, because group size is itself affected by the strategy.
2. **M2.24 says little about grouping.** Its trainer did not apply the clustered
   spawns named in its config (found in the M2.24b review). Its six evaluation
   episodes never realized a group of two. Finished agents may also have been
   counted as active decisions. Each algorithm was evaluated on two episodes.
   Treat M2.24 as a historical baseline, **not** evidence for or against selection.
3. **Policy mismatch.** Following D-009, the main comparison freezes one policy
   and swaps the selector. That policy is trained with `nearest_k`, which is
   closest to `fixed_radius_k`. This may favour that baseline and must be reported.
4. **Few independent replicates.** Two training seeds support exploratory
   conclusions only. Agent-steps and episodes that share a policy are not
   independent samples.
5. **CARLA is not fully deterministic.** Seeds match the starting scenario, not
   the trajectories that follow. Equal seeds do not guarantee equal pools later on.
6. **First decision.** The V2X inbox is empty at reset, so every agent's first
   decision has an empty pool under every strategy. Report it separately.
7. **Perfect channel.** The baseline is 50 m, no loss and no delay (D-022).
   Conclusions do not extend to degraded communication.
8. **Metric floor.** M2.24 team success was 0%, 0% and 50%. If it stays near zero,
   it cannot separate the strategies. Choose the primary metric **before** the
   freeze, using Town03 development data only.

### Held-out status of Town04 and Town05

Stored runs there are short infrastructure checks that used the heuristic
controller with `nearest_k` and `random_k` (scenario seeds 8804, 8904, 9204 and
9326 in Town04, and 8805, 8905, 9205 and 9327 in Town05). No training, tuning or
MARL evaluation in either town was found, so both can still serve as held-out
towns. Earlier smoke-test seeds should stay out of the test set. The files cannot show
runs that were made but never saved, so **the team should confirm this before the
freeze.**

## 6. Dependencies

```text
envs.obs_builder <- envs.v2x_channel <- envs.v2x_adapter
envs.obs_builder <- grouping.learned_sel
grouping, V2X, reward, termination, TM ownership <- envs.carla_env
marl.{vdn,qmix,mappo} + marl.carla_adapter <- scripts.train_carla_marl
controllers.observation_heuristic <- milestone9.run_paired
milestone9.config <- run_paired, train_learned_selector, train_carla_marl
milestone9.run_paired <- train_learned_selector (episode evaluator)
scripts.carla_marl_results <- train_carla_marl (baseline figures)
```

Runtime needs: Python 3.12, the CARLA 0.9.16 client, NumPy, PyTorch, Matplotlib
and pytest. `requirements.txt` does not list `carla`, which is installed
separately. Only `envs/carla_env.py` and a few manual scripts import it.

## 7. Decisions on ambiguous points

| Question | Decision | Reason |
|---|---|---|
| Does 25 m limit every strategy's pool? | **No.** Everyone shares the 50 m V2X pool; 25 m is the fixed-radius *selection rule*. | This is the existing contract, and it is why realized sizes differ. |
| How should group size be controlled? | Keep the natural comparison. Add a matched condition that caps **every** strategy, at each decision, at the number the fixed-radius rule would pick from the **same pool**. | It separates *who* from *how many*, never invents a teammate, and leaves fixed-radius unchanged. |
| Freeze the policy, or train one per selector? | Frozen policy is primary (D-009). Training per selector is supported as a secondary study. | It isolates the effect of the selector. |
| Fix the heuristic's left/right error (D9)? | **Document it, do not change it.** | Stored pilot runs used this behaviour, and the main study does not use this controller. The team should decide. |
| Change V2X loss and delay? | **No.** Both stay at 0 for the baseline. | D-022. A robustness study needs its own protocol. |
| Approve the protocol automatically? | **No.** Freezing needs a named approver. | The primary metric and budgets are research decisions. |

## 8. Priorities

1. Fix the learning defects (D1, D2, D6, D10) before any new training. Existing
   checkpoints are historical and should not be reused as M2.24b results.
2. Fix selection (D3, D4, D7, D8, D21) and add the group-size-matched condition.
3. Connect MARL policies, selector training and paired evaluation, and fix the
   paired runner (D16, D19, D20).
4. Protect the held-out towns (D13), then add the protocol freeze.
5. Select and evaluate a checkpoint for every training seed (D11, D12); add resume.
6. Add the statistical analysis, then make the readiness check use evidence (D5).
7. Run the live checks on the CARLA machine before any long experiment.

## 9. Milestone readiness at the audited revision

| Milestone | Ready? | What blocks it |
|---|---|---|
| M2.24b Stronger MARL baselines | **No** | D2, D6, D11-D13. No live pilot has run. |
| M2.25 Freeze the protocol | **No** | No freeze tool. Needs M2.24b evidence and team decisions. |
| M2.26 Train the learned selector | **No** | D3, D4. Cannot be started from the command line or use a MARL policy. |
| M2.27 Compare the strategies | **No** | Cannot evaluate MARL policies, run a full experiment or control group size. |
| M2.28 Unseen towns | **No** | D13. Depends on M2.25-M2.27. |
| M2.29 Statistics | **No** | Not implemented. |
| M2.30 Final report and package | **No** | Depends on everything above. |
