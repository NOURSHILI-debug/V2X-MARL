# Phase 3 Pilot Report

**Date**: 2026-12-19 · **Status**: Phases 1-3 complete · **Phase 4 not started**
**Machine**: local Windows PC, CARLA build `f06817e84` (D9), Python `venvs/v2x-carla312`

This report records the Phase 1 measurements, the three Phase 3 ablation pilots,
the D2 rule decision, and the candidate-pool distributions required by the plan.
All numbers below come from `phase3_p1_measurements.json` and
`phase3_pilot_results.json` (regenerate with `p3_p1_measurements.py` /
`p3_analyze_pilots.py`).

---

## 1. Phase 1 measurements

### P1.1 — baseline speed (Town03, no background traffic)

| Metric | Value |
|---|---|
| Mean decisions/second | **15.66** |
| Mean seconds/episode | 16.33 |
| Mean steps/episode | 255.8 (of 300 max) |

### P1.2 — density sweep and reproducibility

| Traffic density | decisions/sec | bg actors spawned | mean s/episode |
|---|---|---|---|
| 0  | 15.86 | 0  | 18.91 |
| 5  | 14.97 | 5  | 13.74 |
| 10 | 13.91 | 10 | 18.28 |
| 20 | 12.57 | 20 | 21.83 |

- Actor counts match the requested density exactly at every level.
- **Reproducibility**: two runs with TM seed 4242 and 10 vehicles produced
  byte-identical spawn transforms (`identical: true`, 10/10 matching).
- Speed cost of traffic is modest (~15% at d=10, ~21% at d=20).

### P1.3 — road-feature cost (D7 feature group)

| API call | µs |
|---|---|
| `map.get_waypoint` | 105.56 |
| `waypoint.next(5m)` | 0.80 |
| `waypoint.lane_type` | 0.59 |
| `waypoint.lane_change` | 0.55 |
| `waypoint.lane_width` | 0.13 |
| `waypoint.is_junction` | 0.10 |
| `waypoint.lane_id` | 0.11 |
| **D7 group (get_waypoint + 3 attrs)** | **90.27** |

~90 µs/step against a ~64 ms decision step → **<0.15% overhead**. Road features
are effectively free.

---

## 2. Ablation pilots

Common setup for all three: **MAPPO, training seed 2311, Town03, 4000 total
steps**, validation seeds `[2411, 2412]`, Town03 evaluation seeds
`[2511-2520]` (10 scenarios), `max_steps=300`, nearest-k selection, k=2.

| | Pilot 1 | Pilot 2 | Pilot 3 |
|---|---|---|---|
| Config | `p3_pilot1_baseline.json` | `p3_pilot2_traffic.json` | `p3_pilot3_traffic_road.json` |
| Traffic density | 0 | 10 | 10 |
| Observation profile | baseline (56-D) | baseline (56-D) | road (60-D) |
| Central state dim | 224 | 224 | 240 |
| Status | complete | complete | complete |
| `carla_reproduced` | true | true | true |
| Training episodes | 19 | 23 | 23 |
| Training episodes w/ collision | 3 | 5 | 7 |
| Validation team_success | 0.0% (n=4) | 0.0% (n=4) | 0.0% (n=4) |
| **Town03 eval team_success** | **0.0% (n=10)** | **0.0% (n=10)** | **0.0% (n=10)** |
| Town03 eval mean route_progress | 0.000 | 0.010 | 0.009 |

### Candidate-pool distribution (recorded per plan)

% of decisions whose candidate pool has **3+ alternatives** (the "rich choice"
regime the selector needs to matter):

| Split | Pilot 1 | Pilot 2 | Pilot 3 |
|---|---|---|---|
| Training | **59.3%** (9189/15485) | **71.1%** (11027/15520) | **50.9%** (8012/15740) |
| Town03 eval | 98.0% (2000/2040) | 98.2% (2204/2244) | 98.2% (2200/2240) |

Full histograms (pool sizes 0/1/2/3+) are in `phase3_pilot_results.json`.
Interpretation: traffic increases pool richness (more neighbours in range);
the road profile slightly reduces it (road-aware agents keep more distance).
Evaluation scenarios are pool-rich (~98%), so the grouping choice is
well-exercised at eval time.

---

## 3. Learning behaviour: reward hacking, not a bug

Early-vs-late training route_progress (first 5 vs last 5 episodes):

| Pilot | First 5 episodes | Last 5 episodes | Last-5 outcomes |
|---|---|---|---|
| 1 baseline | 0.815, 0.858, 0.739, 0.462, 0.046 | 0.084, 0.047, 0.057, 0.047, 0.019 | timeout, other×4 |
| 2 +traffic | 0.815, 0.805, 0.739, 0.543, 0.028 | 0.048, 0.028, 0.018, 0.028, 0.037 | other×5 |
| 3 +traffic+road | 0.764, 0.596, 0.350, 0.420, 0.046 | 0.029, 0.009, 0.028, 0.028, 0.028 | other×5 |

- **The pipeline works**: untrained/early policies drive to 0.76–0.86 route
  progress, so spawning, routing, V2X grouping, step loop, and metrics are all
  functional in all three configurations (including 60-D road profile).
- Within ~4000 steps the policy collapses to **stalling** ("stuck" episodes,
  small negative returns) to minimise movement penalties — classic
  reward-hacking at a tiny budget. Eval episodes end at step 51 with
  outcome `other` and route_progress ≈ 0.
- This is genuine learned behaviour under the current reward/budget, not an
  observation or adapter bug (verified: dims correct, contract validation
  passing, full test suite green).

---

## 4. D2 rule decision (recorded, applied in Phase 4)

**Plan rule (Phase 3.3/3.5)**: the primary metric must land in (10%, 90%)
success; if stuck near 0% or 100%, switch the primary metric to
`route_progress`. Decision from pilot data only, before freeze.

- Town03 eval success across pilots: **[0.0, 0.0, 0.0]%** (n=10 each)
- **Verdict: `switch_to_route_progress`** (stored as
  `d2_verdict: "switch_to_route_progress_low"` in `phase3_pilot_results.json`)

The switch is **recorded only**. Editing `configs/m225_study_protocol.json`
(primary metric field) and any reward/budget changes are Phase 4 work and
were deliberately not performed.

---

## 5. Inputs ready for Phase 4 (nothing decided here)

- **Budget input**: 15.66 dec/s baseline, 13.91 dec/s at d=10, 12.57 at d=20;
  60k-step budget ≈ 64 min baseline / ≈ 72 min at d=10 per seed, single process
  (rough estimate from P1.1/P1.2; exact freeze is Phase 4).
- **Profile input**: road features cost ~90 µs/step (negligible); pilot 3 shows
  the 60-D path trains and evaluates correctly. Selection between baseline and
  road is a Phase 4 decision.
- **Metric input**: D2 says primary metric → `route_progress`.
- **Density input**: pilots used d=10 (D6 default); sweep shows d=20 costs
  ~21% speed for richer pools.

## 6. Reproducing

```powershell
# Phase 1 measurements (CARLA required)
python p3_p1_measurements.py
# Ablation pilots (CARLA required, ~8-12 min each)
python scripts/train_carla_marl.py --config configs/p3_pilot1_baseline.json
python scripts/train_carla_marl.py --config configs/p3_pilot2_traffic.json
python scripts/train_carla_marl.py --config configs/p3_pilot3_traffic_road.json
# Analysis (offline)
python p3_analyze_pilots.py
# Full test suite
python -m pytest tests -q
```

Checkpoints (`*.pt`) are gitignored — back up with
`research/backup_pt_hashes.py`.
