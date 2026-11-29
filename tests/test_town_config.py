import pytest

from envs.towns import SUPPORTED_TOWNS, validate_town


def test_town_whitelist_and_unsupported_map_error():
    assert tuple(SUPPORTED_TOWNS) == ("Town03", "Town04", "Town05")
    for town in SUPPORTED_TOWNS:
        assert validate_town(town) == town
    with pytest.raises(ValueError, match="unsupported CARLA town"):
        validate_town("Town01")
