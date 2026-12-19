# V2X-MARL

This project asks whether intelligent V2X teammate selection improves cooperative driving beyond the effect of group size alone.
Four connected vehicles in CARLA, driven by a multi-agent reinforcement learning policy (VDN, QMIX or MAPPO), each choose k = 2 teammates from the V2X messages they receive.
A learned selector is compared with a fixed-radius (25 m) and a random selector, trained in Town03 and tested in the held-out towns Town04 and Town05.

No experimental results are reported yet.

## Repository layout

| Folder | Contents |
|---|---|
| `envs/` | CARLA multi-agent environment (`carla_env.py`): observations, actions, reward, termination, safety, and the V2X channel and adapter (`v2x_channel.py`, `v2x_adapter.py`). |
| `grouping/` | Teammate selectors: `nearest_k` and `fixed_radius_k` (`radius.py`), `random_k` (`random_sel.py`), `learned_k` (`learned_sel.py`), and the group-size control (`size_matched.py`). |
| `marl/` | VDN, QMIX and MAPPO learners, with their networks, buffers, checkpoints and CARLA adapter. |
| `controllers/` | Driving controllers for paired runs: a frozen MARL team policy (`marl_team.py`) and an observation heuristic (`observation_heuristic.py`). |
| `scripts/` | CARLA training (`train_carla_marl.py`) and the study pipeline in `scripts/milestone9/`: preflight, protocol check and freeze, paired runs, selector training, analysis and reproducibility checks. |
| `configs/` | Run configurations: M2.24b pilot and main training (`m224b_*.json`) and the draft study protocol (`m225_study_protocol.json`). |
| `docs/` | Decisions, state of the art and research documents. Live CARLA runs follow `docs/research/FRIEND_EXECUTION_GUIDE.md`. |

## Offline checks (no CARLA needed)

These commands are copied from `docs/research/FRIEND_EXECUTION_GUIDE.md` (`:77` and `:87`). `$py` is the project's Python interpreter, set at the start of the guide (`:41-47`). `tests/test_contract.py` is left out because it would wait for a CARLA server (`:73-74`).

```powershell
& $py -m pytest tests -q --ignore=tests/test_contract.py --ignore=tests/test_highway_adapter.py --ignore=tests/test_highway_scenarios.py --deselect tests/test_qmix.py::test_highway_environment_interaction
& $py -m scripts.milestone9.protocol check --protocol configs/m225_study_protocol.json
```

## Where to read next

- `docs/DECISIONS.md`: decisions to settle before the protocol freeze, with their status and evidence.
- `docs/sota_A.md`: state-of-the-art comparative table.
