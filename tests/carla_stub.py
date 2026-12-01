"""Import the real CARLA environment module on computers without CARLA.

The stub only exists while the module is imported, so tests that should be
skipped without CARLA (``pytest.importorskip("carla")``) are still skipped.
"""

from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace


def make_stub() -> ModuleType:
    stub = ModuleType("carla")
    stub.LaneType = SimpleNamespace(Driving=1)
    stub.TrafficLightState = SimpleNamespace(Red=1, Yellow=2, Green=3)
    stub.command = SimpleNamespace(DestroyActor=lambda actor_id: actor_id)
    return stub


def import_carla_env() -> ModuleType:
    """Return ``envs.carla_env``, using the real ``carla`` when it is installed."""
    try:
        importlib.import_module("carla")
    except ModuleNotFoundError as exc:
        if exc.name != "carla":
            raise
    else:
        return importlib.import_module("envs.carla_env")

    previous = sys.modules.pop("envs.carla_env", None)
    sys.modules["carla"] = make_stub()
    try:
        return importlib.import_module("envs.carla_env")
    finally:
        del sys.modules["carla"]
        sys.modules.pop("envs.carla_env", None)
        if previous is not None:
            sys.modules["envs.carla_env"] = previous
