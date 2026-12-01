"""Read-only check of the experiment computer before running anything long.

It checks Python, the packages, free disk space and the preserved M2.24
results. With ``--carla`` it also asks a running simulator for its version and
current map. It never changes the simulator: it does not load a map, create
vehicles, change settings or create a Traffic Manager. It writes no files.

Do not use ``scripts/smoke_connect.py`` for this. It overwrites a tracked
manifest and uses the shared Traffic Manager port.
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
from typing import Any, Optional, Sequence

from scripts.milestone9.config import TM_EXPERIMENT_PORT_MIN, default_config
from scripts.milestone9.protocol import REPO_ROOT
from scripts.milestone9.reproducibility import check_m224_baseline

REQUIRED_PYTHON = (3, 12)
REQUIRED_CARLA = "0.9.16"
MINIMUM_FREE_GB = 10.0


def check_local() -> dict[str, dict[str, Any]]:
    """Run the checks that do not need a simulator."""
    results: dict[str, dict[str, Any]] = {}
    version = sys.version_info[:2]
    results["python"] = {
        "ok": version == REQUIRED_PYTHON,
        "detail": f"{sys.executable} ({version[0]}.{version[1]}; experiments need 3.12)",
    }
    for name in ("numpy", "torch", "matplotlib", "pytest"):
        try:
            module = importlib.import_module(name)
            results[name] = {"ok": True, "detail": str(getattr(module, "__version__", "installed"))}
        except ImportError as exc:
            results[name] = {"ok": False, "detail": f"cannot be imported: {exc}"}
    free_gb = shutil.disk_usage(REPO_ROOT).free / 1e9
    results["disk"] = {
        "ok": free_gb >= MINIMUM_FREE_GB,
        "detail": f"{free_gb:.0f} GB free (at least {MINIMUM_FREE_GB:.0f} GB recommended)",
    }
    problems = check_m224_baseline()
    results["m224_results"] = {
        "ok": not problems,
        "detail": "unchanged" if not problems else "; ".join(problems[:5]),
    }
    return results


def check_carla(host: str, port: int, timeout: float = 20.0) -> dict[str, dict[str, Any]]:
    """Ask a running simulator for its version and map, without changing it."""
    try:
        carla = importlib.import_module("carla")
    except ImportError as exc:
        return {"carla_package": {"ok": False, "detail": f"cannot be imported: {exc}"}}
    results: dict[str, dict[str, Any]] = {
        "carla_package": {"ok": True, "detail": str(getattr(carla, "__file__", "installed"))}
    }
    try:
        client = carla.Client(host, port)
        client.set_timeout(timeout)
        client_version, server_version = client.get_client_version(), client.get_server_version()
        world = client.get_world()
        synchronous = bool(world.get_settings().synchronous_mode)
        current_map = world.get_map().name
    except RuntimeError as exc:
        results["carla_server"] = {
            "ok": False,
            "detail": f"no answer from {host}:{port}. Start CARLA and wait for its map to load. ({exc})",
        }
        return results
    results["carla_version"] = {
        "ok": client_version == server_version == REQUIRED_CARLA,
        "detail": f"client {client_version}, server {server_version} (both must be {REQUIRED_CARLA})",
    }
    results["carla_server"] = {"ok": True, "detail": f"{host}:{port}, current map {current_map}"}
    results["carla_not_synchronous"] = {
        "ok": not synchronous,
        "detail": ("ready" if not synchronous else
                   "a previous run left synchronous mode on; restart CARLA before experiments"),
    }
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    cfg = default_config()
    parser = argparse.ArgumentParser(description="Read-only check of this computer (changes nothing).")
    parser.add_argument("--carla", action="store_true", help="Also check a running CARLA server.")
    parser.add_argument("--host", default=cfg.host)
    parser.add_argument("--port", type=int, default=cfg.port)
    args = parser.parse_args(argv)
    results = check_local()
    if args.carla:
        results.update(check_carla(args.host, args.port))
    ready = all(item["ok"] for item in results.values())
    print(json.dumps({
        "ready": ready,
        "carla_checked": bool(args.carla),
        "traffic_manager_port_used_by_experiments": TM_EXPERIMENT_PORT_MIN,
        "checks": results,
    }, indent=2))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
