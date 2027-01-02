# D10 CARLA Validation — Bounded MAPPO Pilot (Partner Request)

**Date:** 2027-01-02
**Branch:** `action/d10-carla-validation`
**Requested by:** Partner A (laptop side) — handover `V2X-MARL_Partner_Handover.md` §5 + message of 2027-01-02
**Executed by:** Partner B (CARLA side)
**Code base:** `origin/main` @ `bb67764` (D10 PROPOSED + reward-term logging + Phase 4)

---

## 1. Request scope

1. Pull the D10 comfort-normalisation changes.
2. Very short run to confirm the new reward columns are filled.
3. Rerun the Phase 3 P1 MAPPO pilot (4,000 steps, seed 2311, no traffic, baseline
   obs) in a **new** run folder.
4. Return the whole folder + checkpoint.
5. Pass rule (proposed): average route progress over the last 5 training
   episodes ≥ 0.3.

## 2. D10 technical review — OK

`envs/reward.py` `_comfort_term`: `-0.05*(|a|+|jerk|)` → `-0.05*(|a|/8 + |jerk|/20)`
using the documented clip limits from `envs/metrics.py`.

- Per-agent comfort term bounded to **[-0.1, 0]** instead of [-1.4, 0].
- The pre-D10 arithmetic in `docs/DECISIONS.md` D10 is confirmed: at the
  measured comfort rate, 300 steps reach ≈ −38.4/agent while the maximum
  progress+goal reward is ≈ +32.3/agent — comfort was mathematically
  guaranteed to dominate, so stalling was the rational policy. The normalisation
  removes that incentive.
- Comparability caveat in D10 accepted: these returns are **not** comparable
  with any pre-D10 run; paired runs under the new reward are required.

## 3. Smoke run — reward columns verified

Config: `configs/p4_smoke_reward_columns.json` (600 steps, seed 2311, 1
validation seed, 1 Town03 eval seed).
Output: `results/carla_marl/p4_smoke/reward_columns`
Status: `training_validation_evaluation_complete`, `carla_reproduced: true`.

- `training_metrics.csv` gained 10 filled columns:
  `reward_term_progress, _collision, _safety, _comfort, _goal, _idle,
  _off_road_terminal, _stuck_terminal, _team_collision` + `reward_terms_sum`
  (JSON per-episode totals). Same columns present in `validation_metrics.csv`
  and `town03_evaluation.csv`.
- New per-step files written: `training_steps.csv` (2,400 rows = 600 × 4
  agents), `validation_steps.csv`, `town03_evaluation_steps.csv` with
  `team_reward, reward_terms, a_long, jerk, speed, stuck, off_road`.
- Example episode sums (episode 0): progress +64.45, goal +30.0,
  comfort −23.70 (= −0.0197/agent-step, within the new [−0.1, 0] bound),
  idle −35.20, terminals 0.0.
- Returns already positive (+8.9, +15.1) vs −73…−129 pre-D10; both smoke
  episodes reached the goal (goal term +30 team).

**Verdict: all new reward columns are filled and internally consistent.**

## 4. P1 pilot rerun — pass rule

Config: `configs/p4_pilot1_d10_rerun.json` — identical to
`configs/p3_pilot1_baseline.json` (4,000 steps, seed 2311, traffic 0,
baseline 56-D, validation 2411/2412, Town03 eval 2511–2520) except:
- new folder `results/carla_marl/p4_pilots/pilot1_baseline_d10`
- `checkpoint_selection_rule` switched to the Phase 4 rule
  `highest_mean_route_progress_then_team_success_on_complete_validation_episodes`

Status: `training_validation_evaluation_complete`, `carla_reproduced: true`.

### Pass rule

| | Pre-D10 (Phase 3 P1) | D10 rerun |
|---|---|---|
| Last-5 training route_progress | 0.084, 0.047, 0.057, 0.047, 0.019 | **1.000, 0.666, 1.000, 0.641, 0.656** |
| **Last-5 average** | 0.051 | **0.793** |
| Rule (≥ 0.3) | FAIL | **PASS** ✅ |

### Full training trajectory (17 episodes)

route_progress by episode: 0.815, 0.993, 0.750, 0.680, 0.309, 1.000, 1.000,
0.374, 0.056, 1.000, 1.000, 0.750, 1.000, 0.666, 1.000, 0.641, 0.656.

- Outcomes: `timeout` (11), `success` (2), `collision` (2), `other` (2).
  **No stalled episodes** (pre-D10 late episodes ended "stuck" at step 51).
- Returns: mostly +14…+27; only the two collision episodes are negative.
- Mean episode length 266 steps (pre-D10: 211 with many 51-step stalls).

### Validation and Town03 evaluation

| | D10 rerun | Pre-D10 |
|---|---|---|
| Validation route_progress | 0.506, 0.972 (×2 checkpoints) | 0.0 |
| Town03 eval mean route_progress | **0.962** (min 0.871, max 1.000) | 0.000 |
| Town03 eval team success | **5/10** | 0/10 |
| Town03 eval stuck episodes | 1/10 | 10/10 |
| Eval outcomes | success(5), timeout(4), collision(1) | all "other" @ step 51 |

### Checkpoint selection (Phase 4 rule)

Provenance records `validation_route_progress` per checkpoint; the selected
checkpoint was chosen on route progress (selected from checkpoints whose
validation rp was 0.739+), with team success/safety as tie-breakers — i.e. the
new rule selected a checkpoint with meaningful route progress, as requested.

### Stuck / off-road labels and terminal penalties

- `stuck` and `off_road` are labelled distinctly in step and episode rows
  (validation seed 2412: `stuck=True, outcome=timeout, rp=0.972`; eval 1/10
  stuck flag) — labels work.
- `reward_term_stuck_terminal` and `reward_term_off_road_terminal` are wired
  and populated (0.0 in every episode of this run): **no stuck/off-road
  terminations occurred**, because the stalling incentive disappeared once
  comfort was normalised. The −10 penalty code path therefore was not
  exercised in this run; it remains covered by offline tests
  (`tests/test_reward.py`, 38 reward/termination tests).

## 5. Offline test suite (this machine, CARLA live)

```
python -m pytest tests -q
→ 692 passed, 12 skipped, 0 failed (178.8 s)
```

Full suite with no exclusions — supersedes the 673/17 count from Phase 3 and
is consistent with (but broader than) Partner A's 638 passed / 1 deselected
(which excludes three test files on a CARLA-less machine).

## 6. Verdict and caveats

- **Pass rule: PASS (0.793 ≥ 0.3).**
- D10 + Phase 4 checkpoint rule behave as intended in CARLA: no stalling,
  route progress high in training, validation and held-in evaluation; reward
  columns complete.
- Caveats: single seed, 4,000-step bounded pilot — a pipeline/behaviour
  validation, **not** evidence for the research question and not a substitute
  for the main study. D10 returns are not comparable with pre-D10 numbers
  (paired re-runs required, per D10).
- Presentation note: the attached deck's slide 9 roadmap ("Phase 5 = Analysis,
  Phase 6 = Deliverables") contradicts the correction spec in the handover
  §7.4 (Phase 5 = protocol/freeze, 6 = experiments, 7 = analysis, 8 =
  deliverables); the deck needs that fix.

## 7. Files

- Configs: `configs/p4_smoke_reward_columns.json`,
  `configs/p4_pilot1_d10_rerun.json`
- Smoke output: `results/carla_marl/p4_smoke/reward_columns/`
- Rerun output: `results/carla_marl/p4_pilots/pilot1_baseline_d10/`
  (CSVs, run_state, provenance, figures, `selected_mappo_seed2311.pt`)
- All committed on this branch; `.pt` checkpoints remain gitignored and are
  returned to Partner A out-of-band as requested.
