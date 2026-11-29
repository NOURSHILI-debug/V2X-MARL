"""CARLA maps supported by the current route/spawn generator."""

SUPPORTED_TOWNS = ("Town03", "Town04", "Town05")


def validate_town(town: str) -> str:
    if not isinstance(town, str) or town not in SUPPORTED_TOWNS:
        raise ValueError(f"unsupported CARLA town {town!r}; supported towns are {list(SUPPORTED_TOWNS)}")
    return town
