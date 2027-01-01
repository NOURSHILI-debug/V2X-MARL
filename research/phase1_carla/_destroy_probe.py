"""Probe: how does CARLA report a destroyed actor to the same client?"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.phase1_carla import common


def main() -> int:
    import carla

    client, world = common.carla_client(common.TOWN)
    bp = world.get_blueprint_library().find(common.BACKGROUND_BLUEPRINT)
    points = list(world.get_map().get_spawn_points())[:2]
    actors = [world.try_spawn_actor(bp, t) for t in points]
    actors = [a for a in actors if a is not None]
    world.tick()
    ids = [int(a.id) for a in actors]
    print("spawned", ids)

    world.tick()
    for actor in actors:
        print("destroy", int(actor.id), actor.destroy())
    world.tick()

    print("get_actor immediately:", {i: world.get_actor(i) is not None for i in ids})
    print("get_actors immediately:", {i: i in {int(a.id) for a in world.get_actors()} for i in ids})
    world.tick()
    print("get_actor after tick:", {i: world.get_actor(i) is not None for i in ids})
    print("get_actors after tick:", {i: i in {int(a.id) for a in world.get_actors()} for i in ids})
    print("get_actor after refresh:", {i: (world.get_actors() is not None and world.get_actor(i) is not None) for i in ids})
    print("vehicles now:", [int(a.id) for a in world.get_actors().filter("vehicle.*")])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
