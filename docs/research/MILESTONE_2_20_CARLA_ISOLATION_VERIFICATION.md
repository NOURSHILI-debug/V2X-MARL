# Milestone 2.20: CARLA actor cleanup and episode isolation verification

## Result

**NO-GO for MARL training or claims of verified live isolation.** The paired
runner completed the requested consecutive-town smoke episodes and verified
owned-actor absence and world-setting restoration. CARLA 0.9.16's installed
Traffic Manager API has no getter for its synchronous-mode state, so the
environment cannot restore the actual pre-run value or verify isolation. The
runner correctly leaves `live_carla_isolation_verified=false`; cleanup is
reported as `unverified` and the pairs are invalid for analysis.

## Lifecycle audit and changes

- The environment owns only its four successfully spawned controlled vehicles
  and four collision sensors. Sensor IDs are registered as soon as they spawn.
  Background traffic, traffic lights, map actors, and other clients' actors are
  not owned and are never destroyed by cleanup.
- Cleanup stops/destroys the collision monitor, checks currently live owned
  IDs against the full `world.get_actors()` inventory, submits only those IDs
  with `Client.apply_batch_sync`, records each response, ticks the world, and
  checks the full inventory again. Actors already absent are reported
  separately. A new reset is refused when actor absence or world-setting
  restoration cannot be verified.
- CARLA 0.9.16 documents `Client.apply_batch()` as returning `None`;
  `Client.apply_batch_sync(commands, False)` returns the response list. The
  first Town03 attempt exposed this live API difference. It also showed that
  ID-filtered `world.get_actors(ids)` can expose stale actor proxies after
  destruction. Verification now compares IDs from the current full inventory.
- Before the environment changes the world, it captures synchronous mode and
  fixed delta. On close it applies and reads back both original values. The
  runner persists cleanup diagnostics and invalidates an episode when cleanup
  is unverified. If a step exception and cleanup issue both occur, both reasons
  remain recorded.
- Traffic Manager exposes `set_synchronous_mode` but not
  `get_synchronous_mode` in the installed API. The code does not guess an
  asynchronous prior value or set a shared Traffic Manager to a guessed mode.
  It records that synchronous mode was requested during the episode, but its
  observed post-close value is unavailable and restoration is not attempted
  when the original state was not captured. The shared TM may therefore retain
  the episode's synchronous setting; this is a real isolation limitation, not
  evidence that its value returned to baseline.
- The inventory audit establishes absence of this environment's owned actors.
  It does not prove restoration of arbitrary unmanaged actor behavior, traffic
  light phase, weather, or state changed by other clients. No world reload was
  used as an isolation mechanism.

## Tests and static checks

Added CARLA-free cleanup tests for successful destruction, destroy-response
errors, actors that remain, actors already gone, RPC errors/timeouts, collision
sensor cleanup, exact world-setting restore/readback, and both verifiable and
unverifiable Traffic Manager states. Existing lifecycle tests cover cleanup
after shared termination and truncation; an added exception-path test confirms
cleanup diagnostics persist and isolation remains false.

```powershell
python -m pytest -q -o cache_dir=.pytest-work/cache --basetemp=.pytest-work/tmp tests/test_carla_isolation_cleanup.py tests/test_milestone9_lifecycle.py
python -m py_compile envs\carla_env.py envs\safety.py scripts\milestone9\run_paired.py tests\test_carla_isolation_cleanup.py tests\test_milestone9_lifecycle.py
git diff --check
```

Result: **28 passed**; compilation succeeded; `git diff --check` succeeded.
These mocks are not evidence of live isolation.

## Live CARLA evidence

CARLA was started manually by the user. Each command ran the existing paired
pilot (nearest_k then random_k) in a fresh, uniquely named result directory;
each pair therefore exercised two consecutive environments in that server
session. The Town03 first attempt is preserved as diagnostic evidence; after
it exposed the API/query issues, the corrected implementation was re-tested in
a second unique Town03 experiment.

```powershell
& 'C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe' -m scripts.milestone9.run_paired --pilot --scenario-seed 9203 --experiment-id m220_isolation_town03_s9203 --results-root results/milestone9
& 'C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe' -m scripts.milestone9.run_paired --pilot --scenario-seed 9203 --experiment-id m220_isolation_town03_s9203_r2 --results-root results/milestone9
& 'C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe' -m scripts.milestone9.run_paired --config-json configs/m217_smoke_town04.json --pilot --scenario-seed 9204 --experiment-id m220_isolation_town04_s9204 --results-root results/milestone9
& 'C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe' -m scripts.milestone9.run_paired --config-json configs/m217_smoke_town05.json --pilot --scenario-seed 9205 --experiment-id m220_isolation_town05_s9205 --results-root results/milestone9
```

| Town / experiment | nearest_k | random_k | Owned actors before → after each cleanup | Monitor | World restore | Traffic Manager restore | Pair / isolation |
|---|---|---|---:|---|---|---|---|
| Town03 `m220_isolation_town03_s9203` (diagnostic attempt) | 86 steps, shared goal, 4/4 goals | 93 steps, shared goal, 4/4 goals | 8 → inventory showed 0; filtered-ID check falsely showed 8 | Sensor `destroy()` true; initial post-check false positive | exact readback true | unavailable | invalid / false |
| Town03 `m220_isolation_town03_s9203_r2` | 86 steps, shared goal, 4/4 goals | 93 steps, shared goal, 4/4 goals | inventory 93 → 85; owned IDs 8 → 0 | verified absent | exact readback true | unavailable | invalid / false |
| Town04 `m220_isolation_town04_s9204` | 95 steps, shared goal, 4/4 goals | 89 steps, shared goal, 4/4 goals | inventory 131 → 123; owned IDs 8 → 0 | verified absent | exact readback true | unavailable | invalid / false |
| Town05 `m220_isolation_town05_s9205` | 300 steps, timeout, 1/4 goals | 300 steps, timeout, 1/4 goals | inventory 122 → 114; owned IDs 8 → 0 | verified absent | exact readback true | unavailable | invalid / false |

For the three corrected pilots, each episode recorded eight synchronous batch
responses, zero owned IDs in the post-cleanup full inventory, monitor absence,
and matching world settings. Inventory counts after cleanup matched the
captured pre-episode baseline for the subsequent episode in each town. Town03
and Town04 shared goals; Town05 shared timeout. These are execution and
cleanup observations, not strategy comparisons or performance evidence.

All registered files in the corrected pilot manifests were present and their
SHA-256 hashes matched:

- `results/milestone9/m220_isolation_town03_s9203_r2/`
- `results/milestone9/m220_isolation_town04_s9204/`
- `results/milestone9/m220_isolation_town05_s9205/`

All three manifests report `failed`, `pairs_valid_for_analysis=0`, and
`cleanup_status=unverified` because the required Traffic Manager check is
unavailable. Historical M2.18/M2.19 artifacts were not modified.

## Remaining blocker and next action

The exact blocker is the missing Traffic Manager synchronous-mode getter in
the installed CARLA 0.9.16 Python API. The environment requests synchronous
mode but cannot prove the initial value or restore it afterward, and the
configured TM port may be shared. A safe path to GO requires an explicit,
supported way to own or establish the TM port's initial state and read it back
(for example, a dedicated experiment-owned TM server/port with an enforceable
initialization contract), followed by fresh live repeated-episode verification.
Until that control is established, do not set the isolation flag true, run MARL
training, or treat these pairs as valid research data.
