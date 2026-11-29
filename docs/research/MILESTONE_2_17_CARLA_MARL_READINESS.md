# Milestone 2.17: CARLA MARL and town readiness

## Implemented

- Added an explicit `Town03`/`Town04`/`Town05` allowlist. The environment
  validates the requested map before loading and verifies the loaded map name.
  Its existing reset path derives spawn points and routes from the active map;
  no Town03 spawn or route coordinates were added to the runner. Town03 remains
  the default. M9 configs now accept all three towns.
- Added `marl.carla_adapter.CarlaMARLAdapter`: ordered per-agent 56-D local
  observations, six-action masks, action dictionary conversion, episode flags,
  and unchanged `info["team_reward"]` extraction. QMIX and MAPPO CTDE state is
  exactly the concatenation of four current local observations (224 floats).
  Their execution actors still use only their own observation and mask. VDN
  requires no centralized state.
- Added a CARLA training entry point reusing the existing VDN/QMIX/MAPPO
  learners and replay/rollout buffers, plus separate Town03 configs with two
  training seeds and disjoint validation seeds. Evaluation towns/seeds are
  never used by training or checkpoint selection. It records episode status,
  team return, seeds, checkpoint hashes and validation metrics. A frozen
  checkpoint is selected by highest mean complete validation team return.
- Updated the readiness checker to recognize configured town support and to
  distinguish adapters from actual CARLA reproduction evidence.

## Checks and limitations

The town whitelist/map-name checks and adapters are CARLA-free tested. They do
not prove that CARLA 0.9.16 has usable spawn clusters, valid 150 m routes, or
successful Traffic Manager paths in Town04/Town05. That requires the manual
smoke check below. Training outputs are unique and the runner refuses to
overwrite existing directories.

The adapter supplies the already-declared 56-D observation, six discrete
actions, action masks, per-agent lifecycle flags and existing cooperative team
reward. Centralized state contains only the ordered concatenated local
observations, including their current teammate slots; no extra CARLA state or
reward terms are introduced. This is a practical CTDE state, not a claim that
it contains all simulator state.

The trainer does not perform held-out Town04/Town05 evaluation. Its status stays
`carla_reproduced: false`; full reproduction evidence still requires completed
training episodes, complete validation records, selected checkpoint and hash,
resolved config, seed/episode provenance, followed by evaluation evidence.
The evaluator must load the selected policy without updates and record metrics
on both held-out towns before any method is called reproduced.

## CARLA-free verification commands

```powershell
pytest -q -o cache_dir=.pytest-work/cache --basetemp=.pytest-work/tmp tests/test_town_config.py tests/test_carla_marl_adapter.py tests/test_carla_marl_training_config.py tests/test_milestone9_config.py tests/test_project_readiness.py
python -m py_compile envs/towns.py envs/carla_env.py marl/carla_adapter.py scripts/train_carla_marl.py scripts/milestone9/config.py scripts/milestone9/project_readiness.py
python -m scripts.train_carla_marl --config configs/carla_marl_vdn.json --dry-run
python -m scripts.train_carla_marl --config configs/carla_marl_qmix.json --dry-run
python -m scripts.train_carla_marl --config configs/carla_marl_mappo.json --dry-run
```

## Manual live-CARLA smoke procedure

Start CARLA 0.9.16 yourself. In separate terminal invocations, use an M9 config
with `environment.town` set to each town and `--dry-run-config` first. Then run
one existing M9 pilot for Town03, Town04, and Town05 (unique experiment IDs and
output roots). Verify reset metadata reports the requested town, four distinct
spawns, all `route_applied` flags true, route/goal snapshots are finite, each
episode steps and terminates or truncates, and `close()` removes controlled
actors and disables synchronous mode. Retain logs and manifests. This procedure
has not been run in this milestone.

## Manual CARLA training commands

Run only after the smoke check, with CARLA already started and the relevant
dependencies installed. Each command trains one method on Town03; use a fresh
output directory if repeating a run.

```powershell
python -m scripts.train_carla_marl --config configs/carla_marl_vdn.json
python -m scripts.train_carla_marl --config configs/carla_marl_qmix.json
python -m scripts.train_carla_marl --config configs/carla_marl_mappo.json
```

Reproduction remains **NO-GO** until each method has completed two training
seeds, valid complete-episode validation metrics and a selected hashed
checkpoint, and frozen-policy evaluation records on Town04 and Town05. No
CARLA episodes, checkpoint training, evaluation, or performance claims were
made for M2.17.
