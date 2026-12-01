# Slide content and speaking notes

This file goes with `V2X_MARL_Project_Progress.pptx`. Its speaking notes are the same as
the notes in PowerPoint. To see them while you present, use Presenter View.

- **Length:** 15 slides, about 29 minutes without questions
- **Audience:** a university professor or review panel
- **Evidence for every number:** [RESULTS_TRACEABILITY.md](RESULTS_TRACEABILITY.md)

**Three points to keep clear while presenting**

1. All M2.24 results are preliminary and come only from Town03. They do not rank the algorithms.
2. The upgraded code has passed offline tests, but it has never run in live CARLA.
3. The remaining audit issue is **D9** (the test driver). The GPU item, **D17**, is one of the 20 addressed issues, but it has not been tested.

## Overview

| # | Slide | Section | Time |
|---:|---|---|---:|
| 1 | V2X-MARL | Context | 1 min |
| 2 | Why autonomous vehicles need to cooperate | Context | 1.5 min |
| 3 | Research question: who, or how many? | Context | 2 min |
| 4 | Objectives and methodology | Context | 1.5 min |
| 5 | System architecture | System | 2 min |
| 6 | What each vehicle sees and can do | System | 2 min |
| 7 | Three ways to learn teamwork | System | 2 min |
| 8 | Three ways to choose teammates | System | 2 min |
| 9 | Audit: 20 of 21 issues addressed | Work completed | 2.5 min |
| 10 | Train in Town03, test in unseen towns | Work completed | 2 min |
| 11 | M2.24 baseline: six preliminary episodes | Results | 2.5 min |
| 12 | M2.24 cannot compare selection methods | Results | 2 min |
| 13 | What has and has not been validated | Outlook | 2.5 min |
| 14 | Roadmap: what comes next | Outlook | 2 min |
| 15 | Conclusion: the question is still open | Outlook | 1.5 min |

---

## Slide 1: V2X-MARL

**Subtitle:** Intelligent V2X Communication for Cooperative Autonomous Driving

### On the slide

- **V2X-MARL:** Intelligent V2X Communication for Cooperative Autonomous Driving
- Project progress report, 1 December 2026
- **Preliminary:** no conclusion about teammate selection yet
- **Visual:** four connected vehicles exchanging V2X messages

### Speaking notes

Thank you for your time. Our project studies how connected autonomous vehicles can drive better together.

V2X means vehicle-to-everything communication: vehicles share information by radio. MARL means multi-agent reinforcement learning: several vehicles learn to drive as a team.

Our main question is whether it matters which neighbours a vehicle listens to. I will explain the system, the work completed and our first results.

One point before I begin: the results are preliminary. They do not yet support any conclusion about teammate selection.

---

## Slide 2: Why autonomous vehicles need to cooperate

**Subtitle:** One vehicle cannot see everything, and not every message is equally useful

### On the slide

- **Limited view:** buildings and other vehicles can hide a hazard from a car's own sensors.
- **Shared information:** each V2X message carries position, velocity, heading and latest action.
- **Limited attention:** in our study, each vehicle can use at most two teammates at a time, so the choice may matter.
- **Visual:** a building blocks car A's view of car B, but a V2X message still gets through. This is a conceptual sketch, not a recorded scene.

### Speaking notes

A vehicle can only see what its own sensors can reach. In this sketch, a building hides car B from car A. With V2X, car B can send its state directly to car A.

In our system, each message contains position, velocity, heading and the vehicle's latest action.

But more messages are not always more useful. In our study, each vehicle can use at most two teammates at a time. This makes choosing them a real decision, and that decision is what we study.

The drawing only explains the idea. It is not a recorded simulation scene.

*Sources: envs/v2x_channel.py (message fields); configs/m225_study_protocol.json (selection_k = 2)*

---

## Slide 3: Research question: who, or how many?

**Subtitle:** A strategy can change both who is chosen and how many are chosen

### On the slide

> Does intelligent teammate selection improve cooperative driving beyond the effect of group size alone?

- **Diagram:** the selection strategy affects driving in two ways: through **who** is chosen (the effect we want to measure) and **how many** are chosen (the effect we must control).
- **The problem:** the fixed-radius rule accepts only teammates within 25 m, so it may choose fewer. Better driving with another strategy could simply come from a larger group.
- **Our solution:** we repeat the comparison with a matched size limit. At each decision, a strategy may choose only as many teammates as the 25 m rule would choose from the same pool.

### Speaking notes

This is our research question: does intelligent teammate selection improve cooperative driving beyond the effect of group size alone?

A selection strategy can affect driving in two ways. It changes who is chosen, and it can also change how many are chosen.

For example, the fixed-radius rule only accepts teammates within 25 metres, so it may choose fewer than the other strategies. If another strategy then drives better, the reason could simply be that its groups are larger.

So we run the comparison twice. First, each strategy chooses its natural number of teammates. Then, at each decision, we limit each strategy to the number the 25-metre rule would choose from the same pool. This second comparison is the main test, because it separates who from how many.

The vehicles can still follow different paths, so our analysis also checks that the group sizes really were equal.

*Sources: configs/m225_study_protocol.json; docs/research/REPOSITORY_AUDIT.md, sections 5 and 7; grouping/size_matched.py*

---

## Slide 4: Objectives and methodology

**Subtitle:** Four objectives and one planned sequence of experiments

### On the slide

**Objectives**

1. **Simulate cooperation:** four connected vehicles in CARLA 0.9.16
2. **Learn to drive as a team:** train VDN, QMIX and MAPPO
3. **Compare who to listen to:** learned, fixed-radius and random selection
4. **Separate who from how many:** repeat the comparison with matched group sizes

**Planned method (not yet completed):** train driving policies (Town03) → freeze policies and rules → train selectors (Town03) → compare strategies (Town03, then Town04 and Town05) → analyse statistics

### Speaking notes

We have four objectives. First, simulate cooperation between four connected vehicles in CARLA. Second, train three multi-agent algorithms to drive them. Third, compare three ways of choosing teammates. Fourth, separate the effect of who is chosen from the effect of how many are chosen.

The bottom row shows the planned method. We first train the driving policies, then freeze them. Freezing means that we fix the trained policies, code, seeds and analysis rules, and do not change them afterwards.

Every selection strategy then uses the same frozen driving policy. If performance changes, it should come from the selection strategy rather than from different driving skills.

These steps are our plan. We have not completed them yet.

*Sources: docs/research/IMPLEMENTATION_CHANGELOG.md, section 1; configs/m225_study_protocol.json*

---

## Slide 5: System architecture

**Subtitle:** Selected V2X messages become part of what each driving policy sees

### On the slide

- **Driving loop:** CARLA 0.9.16 (20 updates per second) ↔ multi-agent environment (4 vehicles, 5 decisions per second) → V2X channel (50 m range; no loss or delay in the baseline) → teammate selection (up to 2 teammates) → observation (56 values per vehicle) → MARL driving policy (one action per vehicle) → back to the environment
- **Training only:** the central state (224 values) is used by QMIX and MAPPO.
- **While driving:** each vehicle decides using only its own observation.
- **Low-level control:** the policies choose high-level actions, and CARLA's Traffic Manager carries them out.

### Speaking notes

Let us follow one decision through the system.

CARLA simulates the vehicles 20 times per second. Our environment controls four connected vehicles, and each one makes five decisions per second.

The vehicles send messages through our V2X channel, which has a 50-metre range. Our baseline has no message loss or delay.

Each vehicle then selects up to two teammates from the messages it received. Only these teammates are added to its observation, so the selection really changes what the policy sees.

The policy chooses one action for each vehicle. These are high-level actions, such as accelerate or change lane. CARLA's Traffic Manager carries out the steering and speed control.

The dashed box is used only in training. QMIX and MAPPO use the observations of all four vehicles to learn. While driving, each vehicle uses only its own observation. This is called centralised training with decentralised execution.

*Sources: envs/carla_env.py; envs/v2x_channel.py; envs/obs_builder.py; grouping/; marl/carla_adapter.py*

---

## Slide 6: What each vehicle sees and can do

**Subtitle:** Four connected and automated vehicles (CAVs), each with the same inputs and actions

### On the slide

**One observation: 56 values**

| Own vehicle | Route | Teammate data | Action mask |
|---:|---:|---:|---:|
| 8 | 6 | 36 (6 slots × 6 values) | 6 |

- With k = 2, at most two of the six teammate slots are filled.
- **Central state:** 4 vehicles × 56 values = 224 values (training only; QMIX and MAPPO)
- **Six actions:** keep, accelerate, decelerate, emergency brake, lane left, lane right
- **Action masks:** a lane change is blocked if there is no lane on that side. When a vehicle has finished, the learners may only choose Keep for it.
- **Reward:** positive for route progress and reaching the goal; negative for collisions, short time to collision, harsh motion and idling
- **Episode:** up to 300 decisions (60 simulated seconds). It ends early if there is a collision, all vehicles reach their goals, a vehicle stays off the road, or every unfinished vehicle is stuck.

### Speaking notes

Each vehicle receives 56 numbers. Eight describe the vehicle itself, and six describe its route. Another 36 are for teammate information, and the last six show which actions are allowed.

There are six teammate slots with six values each. Because each vehicle can select only two teammates, at most two slots are filled.

During training, the observations of all four vehicles can be joined into a central state of 224 numbers. QMIX and MAPPO use this state, but VDN does not.

There are six actions. The action mask blocks impossible lane changes. Once a vehicle has finished, the learners can only choose Keep for it, so it no longer affects learning through meaningless choices.

The reward encourages progress and reaching the goal. It penalises collisions, short time to collision, harsh motion and idling.

An episode lasts at most 300 decisions, or 60 simulated seconds.

*Sources: envs/obs_builder.py; envs/carla_env.py; envs/reward.py; envs/termination.py; marl/carla_adapter.py*

---

## Slide 7: Three ways to learn teamwork

**Subtitle:** These algorithms learn how to drive. They do not choose teammates.

### On the slide

| Algorithm | Main idea | Central state in training | Role in the study |
|---|---|---|---|
| **VDN** | Adds the four vehicles' values to get one team value | Not used | The simplest baseline |
| **QMIX** | Combines the values with a mixing network; a better individual value never lowers the team value | Guides the mixing | Can model more complex teamwork |
| **MAPPO** | An actor chooses actions, and a critic estimates how well the team will do | Used by the critic | A policy-based alternative |

**All three:** one shared network with a vehicle ID, decisions based only on local observations, invalid actions blocked, and no memory of earlier steps

### Speaking notes

We use three well-known algorithms. All three reward the vehicles as a team, but they learn in different ways.

VDN is the simplest. Each vehicle estimates the value of its own action, and VDN adds the four values together.

QMIX replaces this simple sum with a mixing network. The team situation changes how the values are combined. A better value for one vehicle can never lower the team value.

MAPPO is different. An actor chooses the actions. During training, a critic looks at the whole team and estimates how well it will do.

All three share one network across the four vehicles and use only local observations while driving. None of them has memory, so each decision depends only on the current observation.

These algorithms drive the vehicles. They do not choose teammates. That is the job of the selection strategy on the next slide.

*References: Sunehag et al. (2017), arXiv:1706.05296; Rashid et al. (2018), ICML; Yu et al. (2022), NeurIPS. Code: marl/vdn.py, qmix.py, mappo.py*

---

## Slide 8: Three ways to choose teammates

**Subtitle:** Same candidate rules: messages received within 50 m; choose up to two

**Evidence label:** LEARNED SELECTOR NOT YET TRAINED IN CARLA

### On the slide

| Strategy | Rule | Teammates in this example |
|---|---|---:|
| **Learned** | Scores each candidate using 7 features relative to the vehicle, then chooses the two highest scores | 2 |
| **Fixed radius** | Chooses up to two of the nearest candidates within 25 m | 1 |
| **Random** | Chooses up to two candidates at random, with a recorded seed | 2 |

- **Visual:** the same example scene is shown for each strategy. The learned and random choices are only examples.
- **Matched-size test:** at each decision, every strategy may choose only as many teammates as the 25 m rule would choose from the same pool. In this example, the limit is one. It never adds a teammate.
- **Policy training** uses a fourth rule, the nearest two teammates (`nearest_k`). It is similar to fixed radius and may favour it.

### Speaking notes

These pictures show the same example scene for each strategy. The vehicle making the choice is in the centre. The inner circle is 25 metres and the outer circle is 50 metres.

Learned selection gives each candidate a score based on seven features: its relative position, distance, velocity and heading. It then chooses the two highest scores. It is a small linear model, and it has not been trained in CARLA yet. The choice shown here is only an example.

Fixed radius chooses up to two of the nearest candidates within 25 metres. Here only one candidate is close enough, so it chooses one.

Random selection chooses up to two candidates by chance, using a recorded seed so that we can repeat it.

Notice the problem: in this scene, learned and random choose two teammates, but fixed radius chooses only one. In the matched test, all three would choose one.

One limitation is that the driving policies are trained with the nearest two teammates. That is close to the fixed-radius rule, so it may favour fixed radius. We will report this.

*Sources: grouping/learned_sel.py, radius.py, random_sel.py, size_matched.py; configs/m225_study_protocol.json*

---

## Slide 9: Audit: 20 of 21 issues addressed

**Subtitle:** Each square is one issue found in the audit of the code

**Evidence label:** OFFLINE TESTS ONLY: NO NEW CARLA RUN

### On the slide

**21 issues, D1 to D21:** 6 critical, 9 major and 6 minor

- **19 addressed and covered by offline tests.** D18 uses a safe replacement tool; the old script is unchanged.
- **1 changed but not tested:** D17 (loading a MAPPO checkpoint on a GPU)
- **1 left unchanged for a team decision:** D9 (left/right error in the test driver, which the main study does not use)

**Main improvements**

- **Learning:** fixes for time limits, episode boundaries and finished vehicles
- **Selection:** features relative to the vehicle, and matched group sizes
- **Fair tests:** locked test towns, route checks and paired seeds
- **Reproducibility:** resume, file hashes, and a tested policy for each training seed

**Offline tests passed:** 429 before, 632 after. The full run after the upgrade also had 1 failure, 22 skipped tests and 2 collection errors. The failure and both errors come from out-of-scope modules that need PyYAML, which is not installed here. All three existed before the upgrade.

### Speaking notes

We audited the whole study and found 21 issues: six critical, nine major and six minor. Each square is one issue.

Twenty of the 21 have been addressed. Nineteen of these are covered by offline tests. One of the nineteen, D18, was solved with a safe replacement tool, and the old script itself is unchanged.

The other addressed issue is D17, in orange. We changed how MAPPO checkpoints load on a GPU, but had no GPU to test it. So D17 is one of the 20. It is not the remaining issue.

The remaining issue is D9, the white square. It is a left/right error in the simple test driver. We left it unchanged because earlier pilot runs used this behaviour, and the main study will not use this driver. The team still needs to decide whether to fix it.

The most important changes corrected how the algorithms learn at the end of episodes, made learned selection independent of the map's direction, and blocked early use of Town04 and Town05.

We reran the full test suite on both versions for this presentation. The number of passing tests rose from 429 to 632. Not every test passed: there was also one failure, 22 skipped tests and two collection errors. The failure and both errors come from modules outside this study that need a missing package, and they existed before the upgrade.

These tests use a simulated CARLA interface. They show that the code behaves as designed, not that it works in live CARLA or improves driving.

*Sources: docs/research/REPOSITORY_AUDIT.md, section 4; IMPLEMENTATION_CHANGELOG.md, sections 2 and 6; tests rerun for this presentation*

---

## Slide 10: Train in Town03, test in unseen towns

**Subtitle:** Each stage uses different seeds, and the test towns stay locked until the rules are frozen

**Evidence label:** DRAFT PROTOCOL: NOT FROZEN

### On the slide

| Stage | Purpose | Town | Seeds |
|---|---|---|---|
| M2.24b | Train driving policies | Town03 | 2311, 2321, 2331 |
| M2.24b | Choose checkpoints | Town03 | 2411–2415 |
| M2.24b | Evaluate policies | Town03 | 2511–2520 |
| **M2.25** | **Freeze policies, code, seeds and rules (named approver required)** | | |
| M2.26 | Train and validate selectors | Town03 | 2711–2714 and 2721–2724 |
| M2.27 | Compare strategies | Town03 | 2811–2820 |
| **M2.28** | **Held-out test** | **Town04, Town05** | **2611–2630 in each town** |

**Fair comparisons**

- Same frozen driving policy
- Same starting scenario and V2X seed
- Same rules for possible teammates
- Changing strategy order
- Natural and matched group sizes

**How strong can the evidence be?** The draft uses 2 training seeds per algorithm, so its results can only be exploratory. A confirmatory result needs at least 5 training seeds per algorithm and 20 scenarios per town. The main runs would train 3 seeds per algorithm, but the draft study uses only 2311 and 2321.

### Speaking notes

This is our proposed protocol. It is a draft and has not been frozen.

We train and develop everything in Town03. Town04 and Town05 are our test towns. Different seeds are used for training, validation, evaluation and the final test.

The orange row is the freeze. A named person must approve the policies, code, seeds and analysis rules before we continue. The code blocks normal study runs in Town04 and Town05 until then.

Earlier short technical checks did use those towns, but only with the simple test driver. The stored files show no training, tuning or trained-policy evaluation there. The team must confirm this before the freeze.

For a fair comparison, every strategy uses the same driving policy, starting scenario, V2X seed and rules for possible teammates. The running order changes, and the comparison is made with both natural and matched group sizes. CARLA is not fully deterministic, so matching seeds only match the start of an episode.

The draft uses two training seeds per algorithm, so its result can only be exploratory. A confirmatory result needs at least five training seeds per algorithm and 20 scenarios per town. The draft already has 20 scenarios per town, but not enough training seeds. The main runs would train three seeds per algorithm, but the draft study uses only two.

*Sources: configs/m224b_main_*.json; configs/m225_study_protocol.json; docs/research/FRIEND_EXECUTION_GUIDE.md*

---

## Slide 11: M2.24 baseline: six preliminary episodes

**Subtitle:** Earlier code, all in Town03, with two evaluation episodes per algorithm

**Evidence label:** PRELIMINARY: NOT A RANKING

### On the slide

**Chart: vehicles that reached their goal (out of 4)**

| Scenario seed | VDN | QMIX | MAPPO |
|---|---:|---:|---:|
| 377 | 0 | 0 | 3 |
| 387 | 2 | 0 | 4 |

**Table: Town03 evaluation**

| Algorithm | Team success | Vehicles at goal | Mean team reward |
|---|---:|---:|---:|
| VDN | 0 of 2 (0%) | 25% | −7.37 |
| QMIX | 0 of 2 (0%) | 0% | −7.89 |
| MAPPO | 1 of 2 (50%) | 87.5% | 13.28 |

**Team successes in each type of episode**

| Training | Validation | Town03 evaluation | Town04 and Town05 |
|---:|---:|---:|---:|
| 0 of 30 | 0 of 12 | 1 of 6 | Not run |

- **Do not rank the algorithms.** With two episodes, one outcome changes the success rate by 50 percentage points.
- **No collisions in evaluation:** 1 success, 1 timeout, and 4 episodes that ended off-road or stuck. The files do not say which.
- **Small training budget:** 1,200 decisions for each of 2 seeds per algorithm. Only the seed with the best validation reward was evaluated.
- Three of the 30 training episodes were cut short by the training budget.

### Speaking notes

These are our only results with trained policies in CARLA. They come from M2.24, before the upgrade I described earlier. All of these runs used Town03. They are not results from the test towns.

The chart shows all six evaluation episodes. Each bar shows how many of the four vehicles reached their goal. Team success requires all four to reach it.

VDN and QMIX succeeded in none of their two episodes. MAPPO succeeded in one of two, which is reported as 50 percent.

This does not show that MAPPO is better. With two episodes, one different outcome changes the rate by 50 percentage points. There are far too few episodes to measure statistical significance.

Looking at all the M2.24 runs, the team never succeeded in the 30 training episodes or the 12 validation episodes. Three training episodes were cut short by the training budget. MAPPO had the only success, in one Town03 evaluation episode. Training episodes also include deliberate exploration, so they should not be compared directly with evaluation episodes.

There were no collisions in evaluation. One episode succeeded and one timed out. The other four ended off-road or stuck, but the saved files do not say which.

Each training run had only 1,200 decisions, and only the best of the two seeds, based on validation reward, was evaluated. So these numbers may be optimistic, and they say nothing about differences between seeds.

The saved files call the vehicles-at-goal value "route completion". It actually means the share of vehicles that reached their goal, not the distance travelled.

*Sources: results/carla_marl/m224/*/training_metrics.csv, validation_metrics.csv, town03_evaluation.csv, config.json*

---

## Slide 12: M2.24 cannot compare selection methods

**Subtitle:** No evaluation decision used two teammates, so M2.24 cannot answer our question

**Evidence label:** PRELIMINARY: TOWN03 ONLY

### On the slide

**Chart: teammates used in each logged evaluation decision (%)**

| Algorithm | Logged decisions | 0 teammates | 1 teammate | 2 teammates |
|---|---:|---:|---:|---:|
| VDN | 720 | 80.6% | 19.4% | 0% |
| QMIX | 484 | 100% | 0% | 0% |
| MAPPO | 1,800 | 80.4% | 19.6% | 0% |

- **0 of 3,004** logged decisions used two teammates. Counts may include vehicles that had already finished.
- **Only one method was used:** `nearest_k`. M2.24 did not compare learned, fixed-radius and random selection.
- **Vehicles may have started too far apart:** the M2.24b review found that the trainer did not use the clustered starts in its config. This is a plausible cause, but not proven.
- **Groups of two can happen, but may be rare:** a separate live check in Town03 (M2.23) used clustered starts and the simple test driver. Two teammates were used in 46 of 1,200 logged decisions (3.8%) with each method tested, `nearest_k` and `random_k`. These counts also include finished vehicles. The M2.24b pilot must check this before the main runs.

### Speaking notes

The second problem with M2.24 is even more important for our research question. This chart shows how many teammates the vehicles used in the logged evaluation decisions.

None of the 3,004 logged decisions used two teammates. With QMIX, no vehicle used even one. Some of these decisions may come from vehicles that had already finished, so please do not treat the percentages as exact.

M2.24 also used only one selection method, the nearest teammates. It did not compare learned, fixed-radius and random selection. So it cannot tell us whether choosing teammates intelligently helps.

A later review found one plausible cause. The config requested clustered starting positions, but the trainer did not use them. The vehicles may have started too far apart to communicate. We cannot prove how much this affected the results. The newer code now uses clustered starts, but we have not tested it in live CARLA yet.

We know that groups of two are possible. A separate live check in Town03 used clustered starts and the simple test driver. With each of its two methods, 46 of 1,200 logged decisions used two teammates. These counts also include finished vehicles. This is a different experiment, so it should not be compared with the M2.24 chart as performance.

But 3.8 percent is still rare. The M2.24b pilot must check this first. If groups of two almost never occur, our guide says to stop, because the study could not compare the strategies well.

*Sources: m224/comparison_town03_20261130_v1/results_summary.json; m224b/MILESTONE_2_24B_STATUS.md; m223_tm_town03_v2 step logs*

---

## Slide 13: What has and has not been validated

**Subtitle:** Working code is not the same as code proven in live CARLA

### On the slide

| Component | In the code | Offline tests | Live CARLA |
|---|---|---|---|
| Environment and cleanup | Yes | Passed | Earlier version only (M2.23) |
| V2X range, loss and delay | Yes | Passed | Earlier version only (M7, Town03) |
| VDN, QMIX and MAPPO training | Yes | Passed | Earlier version only (M2.24) |
| Comparisons with frozen policies and matched sizes | Yes | Passed | Not run |
| Learned selector training | Yes | Passed | Not run |
| Route check between paired runs (D20) | Yes | Passed | Not run |
| Statistical analysis | Yes | Passed (test data) | No study data yet |
| Loading MAPPO on a GPU (D17) | Yes | Not tested | Not run |

**Unresolved issues**

- **D9:** the test driver has a left/right error. The team must decide whether to fix it.
- **M2.24 code:** the exact trainer and environment files it used are not in Git. Its checkpoints are not in Git either.
- **Earlier pairs:** all 10 saved live episodes we checked had empty routes, so matching routes were never confirmed.
- **Limited scope:** a perfect V2X channel, few training seeds, and possibly too few groups of two.

### Speaking notes

This table separates three things that are easy to confuse: whether something is in the code, whether it passed offline tests, and whether it has run in live CARLA.

The first three rows have live evidence, but only from earlier versions. M2.23 checked how the environment starts, runs and cleans up in three towns. This confirmed the technical setup, not driving performance. An early test called M7 checked V2X range, loss and delay in Town03. M2.24 trained the three algorithms. None of these runs used the upgraded code.

The next three features have passed offline tests but have never run in live CARLA. The statistical analysis was tested on data with known answers, but it has no study results to analyse yet. The GPU change has not been tested at all.

There are four main unresolved issues. First, the team must decide whether to fix D9.

Second, M2.24 was run with uncommitted code. We compared its recorded file hashes with the whole Git history. The exact trainer and environment files are not there. The trained checkpoints are not in Git either. We can still check its saved results, but we cannot fully reproduce the runs.

Third, all ten saved episodes we checked from earlier paired runs had empty routes. So we cannot confirm that the runs in each pair had the same route.

Finally, our scope is limited. We use a perfect V2X channel and few training seeds, and groups of two may be too rare.

*Sources: IMPLEMENTATION_CHANGELOG.md, sections 7 to 9; results/milestone7/ and milestone9/; M2.24 provenance.json and Git history*

---

## Slide 14: Roadmap: what comes next

**Subtitle:** Milestones must be completed in order, and the planned amounts are draft values

### On the slide

**Completed**

- **M2.23:** live technical checks in three towns, using earlier code and the test driver
- **M2.24:** preliminary baselines in Town03
- **Audit and upgrade:** 20 of 21 issues addressed; offline tests only

**In progress: M2.24b, stronger baselines.** The code and configs are ready. No live run has been completed. Next steps:

1. Offline checks on Python 3.12
2. Live CARLA checks
3. Three pilots, 6,000 decisions each
4. Main runs: 9 policies × 20,000 decisions

**Stop before step 4** if groups of two almost never occur.

**Planned**

| Milestone | Goal | Draft amount |
|---|---|---|
| M2.25 | Freeze the protocol | Named approver |
| M2.26 | Train the learned selectors | 624 episodes |
| M2.27 | Compare strategies in Town03 | 360 episodes |
| M2.28 | Test generalisation in Town04 and Town05 | 1,440 episodes |
| M2.29 | Run the statistical analysis | No new episodes |
| M2.30 | Write the final report and package | No new episodes |

### Speaking notes

This roadmap shows what is complete, what is in progress and what is still planned.

On the left is the completed work: live technical checks with an earlier version of the code, the preliminary M2.24 baselines, and the audit and upgrade. The upgrade has only been tested offline.

We are now preparing M2.24b, which will give us stronger baselines. The code and configs are ready, but no live run has been completed. We will first run offline checks on Python 3.12, then live CARLA checks, followed by three short pilot runs. If groups of two almost never occur in the pilots, we must stop before the main runs. Otherwise, we will train nine policies for 20,000 decisions each.

The remaining milestones are planned and must be completed in order. After the protocol is frozen, we will train the learned selectors, compare the strategies in Town03, and then test them in Town04 and Town05. The last two milestones are the statistical analysis and the final report.

The planned amounts are draft values and do not include retries. The pilots will show how long the runs take, so we can review the plan before the main runs.

*Sources: IMPLEMENTATION_CHANGELOG.md, section 10; FRIEND_EXECUTION_GUIDE.md; configs/m224b_*.json; configs/m225_study_protocol.json*

---

## Slide 15: Conclusion: the question is still open

**Subtitle:** The code is ready for live checks, but it is not yet proven in CARLA

### On the slide

- **Built:** one connected process, from MARL training to selection comparisons with matched group sizes. Tested offline; live checks come next.
- **Observed:** one preliminary baseline. It is too small to rank the algorithms and cannot compare selection methods.
- **Expected contribution, not a result:** a controlled test of whether who a vehicle listens to matters when group sizes are matched.
- **Next step:** M2.24b, starting with offline and live checks

**Project references**

- `docs/research/REPOSITORY_AUDIT.md`
- `docs/research/IMPLEMENTATION_CHANGELOG.md`
- `docs/research/FRIEND_EXECUTION_GUIDE.md`
- `configs/m225_study_protocol.json`
- `results/carla_marl/m224/`

**Method papers** (full references in `docs/sota_B.md`)

- VDN: Sunehag et al. (2017), arXiv:1706.05296
- QMIX: Rashid et al. (2018), ICML, PMLR 80
- MAPPO: Yu et al. (2022), NeurIPS, arXiv:2103.01955

**All sources for this presentation:** `presentation/RESULTS_TRACEABILITY.md`

### Speaking notes

To conclude, our research question is still open.

We have built one connected process, from training the driving policies to comparing selection strategies with matched group sizes. It has been tested offline. It is ready for its first live checks, but it is not yet proven in CARLA.

So far, our only results with trained policies in CARLA are preliminary. There are too few of them to rank the algorithms, and they cannot compare the selection methods.

Our expected contribution is a controlled test of whether who a vehicle listens to matters when group sizes are matched. This is our goal, not a result. If the learned selector does not perform better, that will apply only to this small linear selector. It will not prove that learned selection can never help.

Our next step is M2.24b, starting with the offline and live checks.

Thank you. I am happy to answer your questions.
