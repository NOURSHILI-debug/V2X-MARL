# Milestone 2.8.1: corrected CARLA candidate-trace validation

## Result

One fresh, matched CARLA pilot completed successfully and validates the
corrected candidate-observation logging.

- Experiment: `milestone28_corrected_observation_trace_seed7`
- Command: `C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe -m scripts.milestone9.run_paired --pilot --scenario-seed 7 --episode-index 0 --experiment-id milestone28_corrected_observation_trace_seed7`
- CARLA readiness before run: RPC `localhost:2000` responded to
  `client.get_world()`; it initially reported `Carla/Maps/Town10HD_Opt` and
  the runner loaded its frozen `Town03` scenario.
- Runner outcome: `episodes_count=2`, `pairs_valid_for_analysis=1`.

Both `nearest_k` and `random_k` executed successfully, persisted normally,
and cleaned up successfully.  Each has 77 decision steps and 308 per-agent
CSV rows.  The existing pair validator returned `valid: true` with no issues.
All nine manifest-registered files had SHA-256 values matching the manifest.

This is pipeline-validation evidence only.  It does not answer whether a
learned selector improves cooperative driving.

## Frozen conditions

The matched pair used the established pilot configuration: CARLA `0.9.16`,
Town03, seed 7, episode index 0, four CAVs, clustered spawning (45 m), V2X
candidate source/range 50 m, loss 0, delay 0, `k=2`, 20 Hz simulation, 5 Hz
decisions, a 56-D observation, and six actions.  The common controller was
`ObservationHeuristicController`.

Both episodes ended at step 77 without collision, off-road, stuck, or timeout.
`cav_3` reached its goal; the episode-level team success flag is false, and
both team reward totals are `-20.62893115335399`.  This outcome parity is
reported, not interpreted as an effect of selection.

## Candidate-observation evidence

Every one of the 308 rows for each strategy records:

- `obs_dim=56`;
- `candidate_block_start=14` and `candidate_block_stop=50`;
- a six-by-six, finite `candidate_block`;
- a six-slot `candidate_slot_actor_ids` trace alongside the normalized block.

For each strategy, 235 rows have a populated eligible pool and a non-empty
slot trace.  Of the 308 rows, 139 are full two-teammate selections and 169
are padded selections.  The following checks had zero failures for **both**
strategies:

| Check | Failures |
| --- | ---: |
| Observation dimension is 56 | 0 |
| Candidate boundary is `[14:50]` | 0 |
| Summary finite flag / all 36 block values finite | 0 / 0 |
| Block shape is `(6, 6)` | 0 |
| Slot-ID set equals selected-ID set | 0 |
| Valid-slot count equals selected count and non-null slot IDs | 0 |
| Empty slots are all-zero padding | 0 |
| Ego actor appears in a traced candidate slot | 0 |

At nearest step 1 for `cav_0`, selected IDs `[110,111]` occupy slot IDs
`[110,111,null,null,null,null]`; both candidate rows have `valid=1`, followed
by four zero rows.  Random step 1 for `cav_0` instead records selected and
slot IDs `[119,120]`, again with two valid rows and four padded rows.  These
are direct artifact traces of the selected records supplied to policy under
the builder's existing distance/actor-ID slot ordering.

The strategies select different CAV teammate sets in 37 matched agent-step
rows.  The full 36-D candidate block differs in all 37 such rows.  The logged
heuristic action is the same in those 37 rows, so this pilot supplies no
action-level evidence that the different teammate observations changed action.

## Minimal implementation advance

The M2.8 repair already corrected the runner's candidate slice.  This pilot
also required slot identity to be auditable, so the runner now adds
`candidate_slot_actor_ids` to each observation summary.  It is a metadata-only
six-slot mapping computed from the selected records with the exact frozen
builder ordering (valid/in-range, distance then actor ID).  It does not change
selection, observation values, action selection, rewards, V2X behavior, or
scenario conditions.

Files changed for this trace:

- `scripts/milestone9/run_paired.py`
- `tests/test_milestone9_lifecycle.py`

The trace regression covers known selected IDs, deterministic builder order,
and zero padding.  The relevant CARLA-free suite passed:

```text
C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe -m pytest tests\test_obs_builder.py tests\test_v2x_integration.py tests\test_grouping.py tests\test_grouping_integration.py tests\test_selection_pipeline.py tests\test_v2x_env_integration.py tests\test_milestone9_lifecycle.py tests\test_milestone9_logging.py -q --basetemp .pytest-m29-full-tmp
# 115 passed

C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe -m py_compile scripts\milestone9\run_paired.py tests\test_milestone9_lifecycle.py
# passed
```

Pytest produced one non-failing warning because the repository's pre-existing
`.pytest_cache` is access restricted.

## Evidence paths

- `results/milestone9/milestone28_corrected_observation_trace_seed7/metadata/manifest.json`
- `results/milestone9/milestone28_corrected_observation_trace_seed7/metadata/config.json`
- `results/milestone9/milestone28_corrected_observation_trace_seed7/summaries/experiment_summary.json`
- `results/milestone9/milestone28_corrected_observation_trace_seed7/summaries/milestone28_corrected_observation_trace_seed7__seed7__ep0.json`
- `results/milestone9/milestone28_corrected_observation_trace_seed7/episodes/milestone28_corrected_observation_trace_seed7__seed7__ep0__nearest_k.json`
- `results/milestone9/milestone28_corrected_observation_trace_seed7/episodes/milestone28_corrected_observation_trace_seed7__seed7__ep0__nearest_k_steps.csv`
- `results/milestone9/milestone28_corrected_observation_trace_seed7/episodes/milestone28_corrected_observation_trace_seed7__seed7__ep0__random_k.json`
- `results/milestone9/milestone28_corrected_observation_trace_seed7/episodes/milestone28_corrected_observation_trace_seed7__seed7__ep0__random_k_steps.csv`
- `results/milestone9/milestone28_corrected_observation_trace_seed7/raw/milestone28_corrected_observation_trace_seed7__seed7__ep0__nearest_k_raw.json`
- `results/milestone9/milestone28_corrected_observation_trace_seed7/raw/milestone28_corrected_observation_trace_seed7__seed7__ep0__random_k_raw.json`

## Remaining blocker before learned_k integration

The nearest/random data path and live evidence are now suitable for selection
pipeline validation.  `learned_k` should not enter a CARLA comparison until a
fitted, frozen selector checkpoint plus its training-data/provenance rule is
specified and the paired runner is explicitly configured to load and identify
that checkpoint.  That is a separate research-protocol decision; no learned
selector was trained or run here.
