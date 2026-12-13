"""Scratch preflight for the Phase-1 CARLA measurements.

Read-only: checks imports, study config, controller, town and (when CARLA is
running) client/server compatibility. It does not spawn actors or change any
project file.

    python research/phase1_carla/preflight_scratch.py
"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.phase1_carla import common


def port_open(host: str = "127.0.0.1", port: int = 2000, timeout: float = 1.0) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


def sha256(path: Path) -> str:
    # Same CRLF->LF normalization as the measurement metadata.
    return common.sha256_file(path)


def main() -> int:
    report: dict = {"python": sys.executable, "python_version": sys.version.split()[0]}

    import carla

    report["carla_client_module"] = getattr(carla, "__file__", "n/a")
    report["carla_port_2000_open"] = port_open()
    report["tm_port_18000_open"] = port_open(port=18000)

    from controllers.observation_heuristic import ObservationHeuristicController

    controller = ObservationHeuristicController()
    report["controller"] = type(controller).__name__

    from envs.v2x_channel import V2XConfig

    kwargs = common.env_kwargs(9101)
    V2XConfig(**{k: getattr(kwargs["v2x_config"], k) for k in ("range_m", "delay_steps", "loss_prob")})
    report["env_kwargs_ok"] = True
    report["obs_dim"] = common.OBS_DIM
    report["selection_k"] = common.SELECTION_K

    from envs.carla_env import CarlaMultiAgentEnv

    for name in ("reset", "step", "action_masks", "close", "_extract_observation_inputs", "_get_obs"):
        report[f"has_{name}"] = hasattr(CarlaMultiAgentEnv, name)

    if report["carla_port_2000_open"]:
        client, world = common.carla_client(common.TOWN)
        report["client_version"] = client.get_client_version()
        report["server_version"] = client.get_server_version()
        report["map"] = world.get_map().name
        report["client_server_match"] = report["client_version"] == report["server_version"]
        report["town_ok"] = world.get_map().name.split("/")[-1] == common.TOWN
        report["spawn_points"] = len(world.get_map().get_spawn_points())
    else:
        report["carla_note"] = "CARLA not running; start it and rerun for the version/town checks"

    report["study_config_sha256"] = sha256(common.STUDY_CONFIG)
    report["git_status_porcelain"] = common.git("status", "--porcelain=v1")

    print(json.dumps(report, indent=2))
    ok = (
        report["env_kwargs_ok"]
        and report["has_reset"]
        and report["has_step"]
        and report["carla_port_2000_open"]
        and report.get("town_ok", False)
        and report.get("client_server_match", False)
    )
    report["ready"] = bool(ok)
    print("READY" if ok else "NOT READY")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
