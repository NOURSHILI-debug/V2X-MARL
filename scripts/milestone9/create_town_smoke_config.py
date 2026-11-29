"""Create a no-overwrite M9 smoke config for one supported town."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from envs.towns import validate_town
from scripts.milestone9.config import default_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--town", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    town = validate_town(args.town)
    path = Path(args.output)
    config = default_config().to_dict()
    config["environment"]["town"] = town
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"town": town, "config": str(path), "strategies": config["strategies"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
