# Milestone 2.16: project requirements and training readiness

## Requirement audit

| Project requirement | Repository evidence | Status |
|---|---|---|
| CARLA Python API/cooperative driving | `envs/carla_env.py` has 4 CAVs, Town03, synchronous 20 Hz/5 Hz control, 56-D observations, six actions, V2X, reward and termination. M2.8.1 and earlier reports contain bounded live CARLA evidence. | Implemented and smoke-validated; not a trained cooperative MARL result. |
| VDN, QMIX, MAPPO algorithms | `marl/vdn.py`, `marl/qmix.py`, `marl/mappo.py`; Highway training scripts and metrics exist. | Algorithms implemented and Highway-Env work/artifacts exist. No verified CARLA training/reproduction artifacts found. |
| Reproduce 2–3 MARL methods in CARLA | No CARLA MARL training adapter or CARLA-trained VDN/QMIX/MAPPO checkpoints/evidence found. | Open requirement. Readiness gate requires all three currently listed methods to acquire evidence before GO. |
| Learned, fixed-radius, random grouping | Learned selector and random selector exist; prior “nearest” is nearest-k, not a radius cutoff. | Fixed-radius cutoff was absent; added as `fixed_radius_k`. |
| Same scenarios, two training seeds per variant | Existing M2.15 selector config has two training seeds; old M9 runner keeps strategies on matched scenarios. | New protocol declares the same Town03 scenario and exactly two training seeds for every grouping arm. Two seeds are an initial development comparison only. |
| Predefined checkpoint selection | M2.15 harness selects the highest mean complete-episode team return among saved ES generation centers. | Reused verbatim in the grouping protocol. |
| Paired evaluation on unseen CARLA towns | Existing M9 config/environment restrict execution to Town03. No Town04/05 paired evaluation support or evidence found. | Declared Town04/Town05 as unseen targets; currently blocked pending runner/map support and validation. |
| Answer selector value beyond group size | The M9 observation contract fixes selected capacity at k=2 and pads missing rows. Radius filtering can return fewer than two valid candidates even when the 50 m V2X pool contains more. | Protocol holds maximum capacity at two and requires primary comparisons stratified by matched realized `selected_count`; coverage must be reported. Without overlapping matched strata, the “beyond group size” question remains unanswered. |

## Fixed-radius implementation

`FixedRadiusSelector(radius_m=25)` filters the existing eligible candidate pool
by inclusive Euclidean distance. With more than k in-radius candidates, it picks
the nearest k, breaking equal-distance ties by the existing numeric-first
actor-ID rule. With fewer than k, it returns those candidates and uses existing
padding slots. The experiment config keeps V2X/candidate range at 50 m and sets
selection radius separately to 25 m. The policy observation remains 56-D and
the action contract remains six actions.

Padding preserves fixed maximum capacity, but it does not make realized group
size equal. The protocol therefore requires matched-`selected_count` primary
comparisons and reporting the fraction of episodes/steps covered by each common
count stratum. A later research decision may instead choose a fill rule, but
that would change the fixed-radius treatment and must be frozen before training.

## MARL method comparison

| Method | Core idea | Training/execution | State/action needs | Project fit and CARLA reproduction readiness |
|---|---|---|---|---|
| VDN | Add local agent action-values to represent team value. | Centralized team TD training; decentralized local-observation action selection. | Per-agent observations, discrete actions, shared team return; no separate global mixer state. | Existing implementation/training artifacts are Highway-only. Easiest first CARLA adapter because the current env already supplies per-agent observations/masks and six discrete actions. |
| QMIX | Monotonic state-conditioned mixer combines local values. | CTDE: centralized mixer during training; decentralized local Q policies at execution. | Local observations/actions plus a centralized state vector for the mixer. Current CARLA env does not expose a dedicated global state API. | Existing Highway implementation/checkpoints are not CARLA reproduction. Strong second candidate after a documented CARLA training-state adapter is defined. |
| MAPPO | PPO actors with centralized value critic; shared parameters for homogeneous agents. | CTDE: local decentralized actors; centralized critic during training. | Per-agent observation/action masks and a centralized critic state; current env has no explicit global-state method. | Existing Highway implementation/trainer; relevant diverse on-policy baseline. Needs a defined CARLA critic state and rollout adapter. |
| GoMARL (name ambiguous) | The repository's SOTA review uses **Goal-Oriented MARL for Decentralized Agent Teams**: goal-conditioned selective communication. A different NeurIPS paper proposes **Group-oriented MARL** and automatic dynamic value groups. | Decentralized communication/policy coordination (goal-oriented); group-oriented variant adds learned subgroup values/hierarchical control. | Goal/local-history and communication graph (goal-oriented); dynamic group membership and group action-values (group-oriented). | Neither is in the repo. The two papers are not interchangeable. Both evaluate non-CARLA benchmark domains; the group-oriented version's learned grouping also conflicts with holding grouping treatments fixed. Defer until the intended paper is explicitly selected. |
| Trust-MARL | Trust over interaction histories guides cooperation and game-theoretic lane-change decisions in heterogeneous on-ramp merging. | Multi-agent trust-aware coordination; not simply a partner selector. | Interaction history, trust state, mixed CAV/HV behavior, lane-change/game module. | Not implemented. Literature context only; it changes the driving policy and does not isolate fixed-radius/random/learned teammate selection. |
| ICP-MAPPO / cooperative-driving MARL | CARLA cooperative-positioning work uses MAPPO with dynamic cooperation graphs; other recent CARLA intersection work uses MAPPO/attention. | CTDE with decentralized connected vehicles or centralized roadside control, depending on method. | Paper-specific localization beliefs/graph or RSU/global perception; not the current V2X 56-D driving state/action interface. | Relevant CARLA literature, but different task/control assumptions and no reproduction in this repository. Use as a protocol reference, not existing project evidence. |

VDN, QMIX, and MAPPO remain the recommended 2–3 reproduction candidates because
their algorithm implementations already exist locally and cover two distinct
value-factorization variants plus an on-policy actor-critic. They are **not yet
reproduced in CARLA**. The seven-weight selector ES is an optimizer for a
teammate-ranking rule; it is not VDN, QMIX, MAPPO, or a driving-policy MARL
reproduction.

Reference sources: [VDN](https://arxiv.org/abs/1706.05296),
[QMIX](https://arxiv.org/abs/1803.11485),
[MAPPO](https://arxiv.org/abs/2103.01955),
[Group-oriented GoMARL](https://papers.neurips.cc/paper_files/paper/2023/file/906c860f1b7515a8ffec02dcdac74048-Paper-Conference.html),
[Trust-MARL](https://arxiv.org/abs/2506.12600),
[CARLA cooperative-driving MAPPO example](https://arxiv.org/abs/2505.04231).
The exact Goal-Oriented MARL naming caveat is recorded in `docs/sota_B.md` and
`docs/research/OPEN_RESEARCH_DECISIONS.md`.

## Readiness outcome

The CARLA-free checker validates grouping variants, exact two-seed training
partition, seed disjointness, unseen-town split, scenario identity, k/radius and
effective-size policy, checkpoint rule, retry/exclusion policy, algorithm-status
claims, CARLA-town support declaration, and output-path collisions. It returns
actionable failures. The checked-in configuration is structurally complete but
**NO-GO** because VDN/QMIX/MAPPO lack CARLA reproduction evidence and the current
runner does not support the declared unseen evaluation towns.

The exact current command is:

```powershell
python -m scripts.milestone9.project_readiness --config-json configs/milestone9_grouping_pretraining_protocol.json
```

It intentionally exits non-zero with `NO_GO`; it does not launch CARLA. The
selector-training config dry-run is separate:

```powershell
python -m scripts.milestone9.train_learned_selector --config-json configs/milestone9_selector_training.json --dry-run
```

## Decision

**NO-GO for learned-selector training.** The grouping baseline and protocol
config are ready for review, but project-mandated CARLA MARL reproductions,
unseen-town support, and approval of matched realized-group-size analysis remain
open. Do not train until the readiness command reaches GO under a frozen revised
protocol and its listed evidence is present. No CARLA episodes or training were
run for this milestone; no performance claims are made.
