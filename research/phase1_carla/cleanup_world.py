"""Scratch utility: remove vehicles leaked by an aborted P1.2 episode.

Town03 has no default traffic, so any vehicle present outside an active episode
is a leftover from a failed scratch spawn. Prints an inventory, destroys every
vehicle, and verifies absence.

    python research/phase1_carla/cleanup_world.py --dry-run
    python research/phase1_carla/cleanup_world.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.phase1_carla import common


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    client, world = common.carla_client(common.TOWN)
    vehicles = list(world.get_actors().filter("vehicle.*"))
    report = {
        "map": world.get_map().name,
        "vehicles": [
            {
                "id": int(v.id),
                "type_id": v.type_id,
                "role_name": v.attributes.get("role_name"),
                "x": float(v.get_transform().location.x),
                "y": float(v.get_transform().location.y),
            }
            for v in vehicles
        ],
    }
    print(json.dumps(report, indent=2))

    if args.dry_run or not vehicles:
        print("dry_run" if args.dry_run else "nothing_to_destroy")
        return 0

    import carla

    ids = [int(v.id) for v in vehicles]
    client.apply_batch_sync([carla.command.DestroyActor(actor_id) for actor_id in ids], True)

    still_present = [int(v.id) for v in world.get_actors().filter("vehicle.*")]
    report["destroyed_requested"] = ids
    report["still_present"] = [int(i) for i in still_present]
    common.atomic_json(common.OUT_ROOT / "cleanup_world.json", report)
    print(json.dumps({"still_present": report["still_present"]}, indent=2))
    return 0 if not still_present else 1


if __name__ == "__main__":
    raise SystemExit(main())
