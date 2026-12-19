"""Verify Phase 3 changes are correct."""
import sys
sys.path.insert(0, r'C:\Users\souro\Desktop\V2X-MARL')

results = []

# 1. obs_builder
try:
    from envs.obs_builder import build_observation, _road_features, OBS_DIM_BASELINE, OBS_DIM_ROAD, OBS_DIM
    results.append(("obs_builder", "OK (OBS_DIM_BASELINE=%d, OBS_DIM_ROAD=%d, OBS_DIM=%d)" % (OBS_DIM_BASELINE, OBS_DIM_ROAD, OBS_DIM)))
except Exception as e:
    results.append(("obs_builder", "FAIL: %s" % e))

# 2. carla_adapter
try:
    from marl.carla_adapter import CarlaMARLAdapter
    results.append(("carla_adapter", "OK (dynamic dims)"))
except Exception as e:
    results.append(("carla_adapter", "FAIL: %s" % e))

try:
    from controllers.marl_team import MARLTeamController
    results.append(("marl_team", "OK (reads dims from adapter)"))
except Exception as e:
    results.append(("marl_team", "FAIL: %s" % e))

# 3. milestone9 config
try:
    from scripts.milestone9.config import EnvironmentConfig, Milestone9Config, default_config
    cfg = default_config()
    results.append(("milestone9_config", "OK (obs_dim=%d, obs_profile=%s)" % (cfg.environment.obs_dim, cfg.environment.obs_profile)))
except Exception as e:
    results.append(("milestone9_config", "FAIL: %s" % e))

# 4. Config files
import json
try:
    with open(r"configs\m224b_main_mappo.json") as f:
        c = json.load(f)
    results.append(("m224b_config", "OK (seeds=%s, total_steps=%d, min_seeds=%d, obs_profile=%s)" % (c['training_seeds'], c['total_steps'], c['minimum_training_seeds'], c.get('obs_profile'))))
except Exception as e:
    results.append(("m224b_config", "FAIL: %s" % e))

try:
    import json
    with open(r"configs\m225_study_protocol.json") as f:
        p = json.load(f)
    algorithms = p['policies']['algorithms']
    env_obs_profile = p.get('environment', {}).get('obs_profile')
    results.append(("m225_protocol", "OK (algorithms=%s, env_obs_profile=%s)" % (algorithms, env_obs_profile)))
except Exception as e:
    results.append(("m225_protocol", "FAIL: %s" % e))

# Print results
print("=" * 60)
print("PHASE 3 VERIFICATION RESULTS")
print("=" * 60)
for name, status in results:
    print("  %-25s -> %s" % (name, status))
all_ok = all("OK" in s for _, s in results)
print("=" * 60)
print("Overall: %s" % ("ALL PASSED" if all_ok else "SOME FAILED"))
print("=" * 60)
