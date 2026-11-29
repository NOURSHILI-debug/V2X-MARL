# Milestone 2.7.3: first valid CARLA paired-pilot audit

## Scope and integrity

This is a read-only audit of experiment
`milestone272_first_valid_pair_seed7`.  CARLA was not run and no result
artifact was modified.  All nine files registered in the experiment manifest
have a SHA-256 value matching the manifest.

The runner reported two persisted episodes and one pair valid for analysis:

```json
{
  "experiment_id": "milestone272_first_valid_pair_seed7",
  "pairs_valid_for_analysis": 1,
  "episodes_count": 2
}
```

## Configuration and matched-condition evidence

The manifest and configuration record CARLA `0.9.16`, `Town03`, scenario seed
`7`, episode index `0`, four controlled CAVs, cluster spawning (maximum
distance 45 m), V2X candidates/range 50 m, `k=2`, zero loss, zero delay,
20 Hz simulation, 5 Hz decisions, six actions, and a 56-value observation.
Both use the same heuristic controller and a 300-step configured horizon.

The pair validator marked the pair `valid: true` with no issues.  It checked
the pair identity, successful execution/persistence/cleanup, configuration,
routes, map/world settings, controlled-agent initial states and later
trajectory.  The initial snapshots are compatible; CARLA actor IDs differ
between fresh environments as explicitly allowed by the snapshot policy.

The derived selection seeds differ (`443385214` nearest; `203924824` random),
as required for the two strategies.  The derived V2X seeds also differ
(`1735994119`; `1180492277`), but with configured loss `0.0` and delay `0`,
the recorded channel totals are identical: 918 sent, 430 delivered, 488
dropped by range, and none dropped by loss.

## Execution and outcome

| Strategy | Execution/persistence/cleanup | Decision steps (CSV rows) | Terminal record | Team reward |
| --- | --- | ---: | --- | ---: |
| `nearest_k` | success / success / success | 77 (308) | `ended=true`; `ending_reason=null`; team `success=false`; no collision, off-road, stuck, or timeout | -20.628931 |
| `random_k` | success / success / success | 77 (308) | Same values | -20.628931 |

For each strategy, `cav_3` reached its goal at step 77 and is the only
terminal CAV.  `cav_0` and `cav_1` ended at red lights; `cav_2` had stop
reason `none`.  No CAV collision, off-road, or stuck flag was recorded.
Per-agent cumulative rewards are respectively -17.636135, -26.029329,
-25.558213, and -13.292047 (`cav_0` through `cav_3`) for both strategies.
Thus these are normal, successfully persisted executions, but they are not a
team-goal success: the episode-level outcome records `success=false` and does
not populate an ending reason.

## Candidate selection evidence

For each strategy, the 308 decision rows contain 235 rows with a non-empty
candidate pool (minimum 0; maximum 3), including 56 rows with at least three
candidates.  There are 139 full selections (`selected_count=2`,
`missing_slots=0`) and 169 padded rows.  The latter include empty pools and
the expected two null ID slots.

Actor-ID diagnostics map the controlled CAVs as follows:

| Strategy | `cav_0` | `cav_1` | `cav_2` | `cav_3` |
| --- | ---: | ---: | ---: | ---: |
| `nearest_k` | 109 | 110 | 111 | 112 |
| `random_k` | 117 | 118 | 119 | 120 |

Across all 616 strategy-row checks, no selected actor ID matched its ego CAV.
Across all non-null selections, every selected ID occurred in that row's
logged V2X received-ID list.  For example, at step 1 `nearest_k` selected
`cav_1,cav_2` for `cav_0`, while `random_k` selected `cav_2,cav_3`; each row
had a pool of three.  After mapping the distinct diagnostic actor IDs back to
the CAV identities, 37 of 308 matched agent-step rows have different selected
teammate sets.  This establishes that the strategies actually diverged when
three candidates were available.

The CSV does **not** persist the complete post-filter eligible-candidate ID
set; it persists `candidate_pool_size`, selected IDs, and V2X received IDs.
Therefore the audit can verify selection membership in the logged V2X input
and ego exclusion, but cannot independently reconstruct exact membership in
the final eligible pool from artifacts alone.

`selected_scores` is a present CSV column in every row.  It is populated for
all 235 non-empty `nearest_k` selections, with the number of non-null scores
matching `selected_count` in every such row.  Example: nearest `cav_0` at
step 1 has IDs `[110, 111]` and scores
`[8.75727637658054, 35.41231928939239]`.  `random_k` records `[null, null]`
scores, which is expected because this strategy has no ranking score.

## Observation evidence and material limitation

All 616 logged `observation_summary` objects are marked `available`; the
runner only sets that representation for an array of exactly 56 values.
Thus the artifacts support the 56-D shape at every logged decision row.

They do **not** support the requested end-to-end claim that selected teammate
data populated the 36-D candidate block (`obs[12:48]`).  The summaries show:

| Strategy | Rows with selected candidates | Rows with non-zero candidate-block validity | Detail |
| --- | ---: | ---: | --- |
| `nearest_k` | 235 | 1 | step 18 / `cav_2`: one valid candidate, despite two selected IDs (`[109,110]`) |
| `random_k` | 235 | 0 | no valid candidate slot recorded |

The single non-zero nearest row contains one relative-position record
(`rel_x=-49.996656 m`, `rel_y=50.0 m`, `rel_vx=9.620132 m/s`,
`rel_vy=10.624767 m/s`).  The rest of the summaries report
`valid_candidate_count_obs=0` and no candidate positions even when selection
metadata reports a populated pool and two selected IDs.

The compact summary stores neither the complete 56 values nor a finite-value
flag.  It consequently cannot independently prove the absence of NaNs or
infinities; nor can it map candidate-block slots back to selected IDs.  The
environment's finite-value guarantees were not re-executed in this read-only
audit.  These are logging/evidence gaps, and the near-empty candidate block is
a substantive pipeline-validation concern rather than a basis to infer that
selection reached the policy.

The 37 rows with different teammate sets all have the same recorded action
between the strategies.  Combined with identical rewards and outcomes, these
artifacts offer no action-level evidence that selection changed the heuristic
policy's actions.  No such causal claim is made here.

## Assessment

This is a valid matched CARLA **execution and selection-logging** pilot:
both runs completed, have decision data, pass the existing pair validator,
record real CARLA initial snapshots, preserve V2X/selection metadata, and
clean up normally.  It is not yet sufficient as a complete V2X-to-policy
observation-pipeline validation result, and it does not answer the learned
selector research question.  The candidate-block evidence must be diagnosed
and corrected or captured more completely before this pilot can support the
claim that selected teammates affected policy observations.

## Inspected evidence

- `results/milestone9/milestone272_first_valid_pair_seed7/metadata/manifest.json`
- `results/milestone9/milestone272_first_valid_pair_seed7/metadata/config.json`
- `results/milestone9/milestone272_first_valid_pair_seed7/summaries/experiment_summary.json`
- `results/milestone9/milestone272_first_valid_pair_seed7/summaries/milestone272_first_valid_pair_seed7__seed7__ep0.json`
- `results/milestone9/milestone272_first_valid_pair_seed7/episodes/milestone272_first_valid_pair_seed7__seed7__ep0__nearest_k.json`
- `results/milestone9/milestone272_first_valid_pair_seed7/episodes/milestone272_first_valid_pair_seed7__seed7__ep0__random_k.json`
- `results/milestone9/milestone272_first_valid_pair_seed7/raw/milestone272_first_valid_pair_seed7__seed7__ep0__nearest_k_raw.json`
- `results/milestone9/milestone272_first_valid_pair_seed7/raw/milestone272_first_valid_pair_seed7__seed7__ep0__random_k_raw.json`
- `results/milestone9/milestone272_first_valid_pair_seed7/episodes/milestone272_first_valid_pair_seed7__seed7__ep0__nearest_k_steps.csv`
- `results/milestone9/milestone272_first_valid_pair_seed7/episodes/milestone272_first_valid_pair_seed7__seed7__ep0__random_k_steps.csv`
