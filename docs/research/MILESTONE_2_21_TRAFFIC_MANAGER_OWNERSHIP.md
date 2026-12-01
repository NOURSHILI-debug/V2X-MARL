# Milestone 2.21: Traffic Manager ownership and isolation

## Decision

**NO-GO for MARL training and analysis-valid pairs.** The CARLA-free contract
and tests are implemented. No M2.21 live pilots were run in this turn: no CARLA
server was confirmed running, and a prior API/RPC probe timed out. The runner
must keep `live_carla_isolation_verified=false` until fresh live evidence passes
all checks below.

## API investigation

The installed CARLA 0.9.16 Python API exposes `TrafficManager.get_port()`,
`set_synchronous_mode()` and `shut_down()`, but has no synchronous-mode getter.
`Client.get_trafficmanager(port)` can create a manager or return a client
connected to one already running. `get_port()` identifies the port; it does not
prove whether the object is the server or a client. CARLA documents the first
Traffic Manager on a port as the TM-server and later managers as TM-clients;
shutting down the server also shuts down its clients. An abrupt client process
exit does not provide a safe state restoration/readback guarantee. See the
[CARLA 0.9.16 Python API](https://carla.readthedocs.io/en/0.9.16/python_api/),
[Traffic Manager architecture](https://carla.readthedocs.io/en/0.9.16/adv_traffic_manager/),
and [CARLA TM implementation](https://carla.org/Doxygen/html/db/d04/TrafficManager_8cpp_source.html).

The installed local API was inspected through the configured Python
environment. A live RPC probe was not completed because CARLA was unavailable;
the API inventory is not live isolation evidence.

## Ownership contract implemented

- M9 selects an explicit experiment port from `18000-18999` (smoke configs use
  `18000`). The environment currently requires CARLA at `localhost` or
  `127.0.0.1` so local endpoint ownership can be inspected.
- On Windows, before CARLA TM lookup, the lease inspects the TCP endpoint table
  and requires the selected TM port to be unused, a distinct local CARLA RPC
  listener, and no unrelated established CARLA RPC clients. After lookup, the
  TM port must have a listener owned by this process and no connected TM peers.
  If the API returned a TM-client or ownership is ambiguous, it fails closed
  before any TM setter or shutdown call.
- Only after exclusive ownership is established does the environment request
  TM asynchronous mode as a known setup baseline, enable synchronous mode for
  the episode, and recheck ownership/no peers at each environment decision.
  It records accepted setter calls and their purpose; it does not claim state
  readback because the API has no getter.
- Teardown destroys owned actors, restores/readbacks world settings, requests
  asynchronous mode only while exclusive ownership remains, then shuts down
  only the owned TM-server. Isolation passes only when the required setter
  sequence was accepted, shutdown succeeded, the listener is absent, actor
  cleanup passed, and world-setting restoration passed. Setup/RPC/ownership
  errors fail closed and invalidate cleanup/pair verification.
- On abnormal episode exit, the runner's existing `finally` cleanup attempts
  disposal. Process termination, machine failure, or RPC loss can prevent that
  cleanup; such runs cannot be marked isolated. CARLA does not expose a
  supported server-side peer registry/state getter here. Periodic TCP checks
  cannot rule out a brief client attach/detach between checks; this remains a
  limitation for live verification.

This mechanism is a local Windows process-ownership contract, not a general
cross-host isolation mechanism. It does not change shared termination logic,
reward, observations/actions, V2X, or grouping.

## Changes and tests

- Added `envs/traffic_manager_ownership.py` with a fail-closed lease, Windows
  TCP endpoint inspection, ownership/peer checks, setter evidence, disposal,
  and diagnostics.
- Integrated lease acquisition, initialization, per-decision checks, cleanup,
  and lifecycle metadata in `envs/carla_env.py` and the paired runner.
- Restricted M9 to the dedicated TM port range and updated the three existing
  smoke configs to port `18000`; scenario and strategy settings are unchanged.
- Added mocked tests for owner acquisition, conflict, attached TM/CARLA peers,
  TM-client rejection, setter/shutdown RPC errors, duplicate leases, disposal,
  and incomplete verification. Updated adapter fixtures for lease behavior.

Validation in this turn:

- Focused and adjacent CARLA-free regression suite: **89 passed**.
- `py_compile` on changed runtime and test modules: passed.
- Town03/Town04/Town05 M9 configuration dry-runs: passed; each shows
  `nearest_k`, `random_k`, `tm_port=18000`; no CARLA was launched.
- `git diff --check`: passed (Git reports a line-ending normalization warning
  for one test file only).
- Mock tests establish code behavior only; they do not prove live isolation.

## Live verification status and next step

No M2.21 experiment IDs or result artifacts exist yet. The earlier M2.18-M2.20
evidence is preserved and is not retroactively upgraded. After the user starts
CARLA 0.9.16, run three fresh paired pilots sequentially with the existing
configs and unique IDs, for example:

```powershell
$py = 'C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe'
& $py -m scripts.milestone9.run_paired --config-json configs/m217_smoke_town03.json --pilot --scenario-seed 9321 --experiment-id m221_tm_town03_v1 --results-root results/milestone9
& $py -m scripts.milestone9.run_paired --config-json configs/m217_smoke_town04.json --pilot --scenario-seed 9322 --experiment-id m221_tm_town04_v1 --results-root results/milestone9
& $py -m scripts.milestone9.run_paired --config-json configs/m217_smoke_town05.json --pilot --scenario-seed 9323 --experiment-id m221_tm_town05_v1 --results-root results/milestone9
```

Stop after each town if lease acquisition, peer checks, episode mode requests,
cleanup, world restoration, actor absence, or pair validation fails. Inspect
both strategy lifecycle records and TM diagnostics. For same-server consecutive
episode verification, the pilot must show the owned TM listener disposed after
each strategy and a new process-owned listener acquired for the next strategy;
no unrelated client may connect to either CARLA RPC or the leased TM port.
Because the API lacks state readback and peer attachment can occur between
polls, report those limits even if the pilots pass. Any failed required check
means `live_carla_isolation_verified=false` and invalid pairs.

## Remaining blockers

1. Fresh live Town03/Town04/Town05 evidence is pending.
2. Live proof must confirm TCP owner/peer diagnostics correspond to the actual
   CARLA/TM processes and that consecutive lease creation/disposal works in the
   user's server session.
3. CARLA offers no TM synchronous-state getter; evidence can show exclusive
   server ownership and successful setter requests, not direct state readback.
4. The current periodic peer check cannot prove that no short-lived external
   client attached between checks. Strict absolute no-interference proof would
   need a CARLA-side supported ownership/peer/readback API or enforced OS-level
   port isolation beyond the current Python process checks.

Therefore the next action is live smoke validation, not MARL training. Even if
smokes pass, the report must retain these API/monitoring limits and only mark
pairs valid if the project's full lifecycle gate accepts the evidence.

## M2.23 live follow-up (2026-11-30)

The user-started CARLA 0.9.16 server responded on localhost:2000. Fresh runs
were executed sequentially; all used TM port 18000, with no observed TM peers or
unrelated CARLA RPC clients at the ownership checks.

| Town / experiment | Episode outcomes | Lifecycle and pair evidence |
| --- | --- | --- |
| Town03 / `m223_tm_town03_v1` | Both strategies executed; first run exposed sensor destroy errors. | Actor absence was true, but duplicate destroy responses said `unable to destroy actor: not found`; isolation was false. Preserved as defect evidence, not accepted as a passing pilot. |
| Town03 / `m223_tm_town03_v2` | `nearest_k` and `random_k` each reached the 300-step timeout; route success was false. | 300 in-episode ownership checks each; mode requests accepted; TM listener absence, actor absence, world restoration, cleanup, pair validation, and all 9 manifest file hashes passed. Live isolation flag true for both episodes. |
| Town04 / `m223_tm_town04_v1` | Both strategies reached the team goal at step 78. | 78 ownership checks each; TM disposal, actor absence, world restoration, cleanup, pair validation, and all 9 manifest file hashes passed. Live isolation flag true. |
| Town05 / `m223_tm_town05_v1` | Both strategies reached the 300-step timeout; route success was false. | 300 ownership checks each; TM disposal, actor absence, world restoration, cleanup, pair validation, and all 9 manifest file hashes passed. Live isolation flag true. |

Evidence is under `results/milestone9/<experiment-id>/`, including each
`episodes/*.json`, `episodes/*_steps.csv`, `summaries/experiment_summary.json`,
`summaries/<pair-id>.json`, and `metadata/manifest.json`.

The first Town03 run found that `CollisionMonitor.destroy()` had already sent
sensor destroy requests, but the current world inventory remained stale until a
tick. The environment then submitted the same sensor IDs in `apply_batch_sync`,
which CARLA rejected as not found. Cleanup also failed to propagate a failed
actor-cleanup status to the overall cleanup status, and the runner could mark a
pair valid while live isolation was false. The fix skips batch re-destruction
only for sensors whose destroy call returned true, then verifies all owned IDs
absent after the tick; actor-cleanup failures now invalidate overall cleanup.
The paired runner now requires `live_carla_isolation_verified is true` for
analysis validity. Regression coverage reproduces these defects.

CARLA still provides no TM synchronous-state getter. The evidence records
exclusive local process ownership and accepted mode setter calls, not direct
state readback. Periodic peer checks cannot rule out every brief client
connection or prove cross-host isolation. These limitations remain explicit;
no performance conclusion is drawn from the smoke runs.
