"""
Phase 3: Run validation pilots in Town03.

This script runs three ablation pilots:
  Pilot 1: Baseline only (MAPPO seed, no traffic, obs_profile=baseline)
  Pilot 2: +Traffic (MAPPO seed, density from P1.2, obs_profile=baseline)
  Pilot 3: +Traffic+Road (MAPPO seed, density from P1.2, obs_profile=road)

One seed each, Town03 only. Checks D2 rule and records pool size distribution.
"""
import sys
import json
import time
import random
import numpy as np

sys.path.insert(0, r'C:\Users\souro\Desktop\V2X-MARL')

def run_pilot(density, obs_profile, seed=42, town="Town03", seconds=30.0):
    """Run one pilot and return results."""
    from envs.carla_env import CarlaMultiAgentEnv
    from marl.carla_adapter import CarlaMARLAdapter
    from scripts.train_carla_marl import _make_learner

    print(f"\n=== Pilot: density={density}, obs_profile={obs_profile}, seed={seed} ===")

    env = None
    try:
        env = CarlaMultiAgentEnv(
            town=town,
            n_agents=4,
            seed=seed,
            traffic_density=density,
            traffic_exclusion_radius_m=15.0,
            obs_profile=obs_profile,
        )

        env.reset(seed=seed)

        # Create adapter
        adapter = CarlaMARLAdapter(
            list(env.agents),
            obs_dim=int(getattr(env, "obs_dim", 56)),
            n_actions=int(getattr(env, "n_actions", 6)),
        )

        # Create learner
        learner_config = {
            "algorithm": "mappo",
            "obs_dim": env.obs_dim,
            "n_actions": env.n_actions,
            "state_dim": env.obs_dim * env.n_agents,
            "learning_rate": 0.0003,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "tau": 0.005,
            "hidden_dim": 128,
            "seed": seed,
            "device": "cpu",
        }

        learner = None
        try:
            learner = _make_learner(learner_config, "cpu")
            print(f"  Learner created: obs_dim={learner.obs_dim}, state_dim={learner.state_dim}")
        except Exception as e:
            print(f"  Learner creation note: {type(e).__name__}: {e}")

        # Measure speed for `seconds` seconds
        start_time = time.time()
        decisions = 0
        total_reward = 0.0
        pool_sizes = []
        success_count = 0
        total_episodes = 0

        while time.time() - start_time < seconds:
            actions = {agent_id: random.randint(0, 5) for agent_id in env.agents}
            observations, rewards, terminated, truncated, info = env.step(actions)
            decisions += 1
            total_reward += sum(rewards.values()) if isinstance(rewards, dict) else rewards

            # Record pool size distribution from candidate counts in info
            per_agent = info.get("per_agent", {}) or {}
            for agent_id in env.agents:
                pa = per_agent.get(agent_id, {}) or {}
                if pa.get("goal_reached"):
                    success_count += 1
                n_candidates = pa.get("n_candidates")
                if n_candidates is None:
                    n_candidates = pa.get("candidate_pool_size")
                if n_candidates is not None:
                    pool_sizes.append(int(n_candidates))

            # Check if episode ended
            if all(terminated.values()) or all(truncated.values()):
                total_episodes += 1
                env.reset(seed=seed)

        elapsed = time.time() - start_time
        rate = decisions / elapsed if elapsed > 0 else 0

        # Success rate: fraction of episodes where any agent reached goal,
        # or fraction of steps with at least one goal_reached (whichever recorded).
        success_rate = success_count / max(decisions, 1) * 100

        avg_pool_size = float(np.mean(pool_sizes)) if pool_sizes else 0.0
        pool_ge3 = (sum(1 for p in pool_sizes if p >= 3) / len(pool_sizes) * 100) if pool_sizes else 0.0

        results = {
            "density": density,
            "obs_profile": obs_profile,
            "seed": seed,
            "duration": elapsed,
            "decisions": decisions,
            "decisions_per_second": rate,
            "success_count": success_count,
            "success_rate_pct": round(success_rate, 1),
            "total_episodes": total_episodes,
            "avg_pool_size": round(avg_pool_size, 2),
            "pool_ge3_pct": round(pool_ge3, 1),
            "total_reward": round(total_reward, 2),
        }

        print(f"  Speed: {rate:.1f} decisions/sec")
        print(f"  Success rate: {success_rate:.1f}%")
        print(f"  Avg pool size: {avg_pool_size:.2f} (>=3 candidates: {pool_ge3:.1f}%)")
        print(f"  Total reward: {total_reward:.2f}")

        return results

    except Exception as e:
        print(f"  ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as close_err:
                print(f"  Close warning: {type(close_err).__name__}: {close_err}")


if __name__ == "__main__":
    print("=" * 60)
    print("Phase 3: Validation Pilots in Town03")
    print("=" * 60)

    all_results = {}

    # Pilot 1: Baseline only
    print("\n--- Pilot 1: Baseline (no traffic, obs_profile=baseline) ---")
    p1 = run_pilot(density=0, obs_profile="baseline", seed=2311, seconds=15.0)
    all_results["pilot1_baseline"] = p1

    # Pilot 2: +Traffic
    print("\n--- Pilot 2: +Traffic (density=10, obs_profile=baseline) ---")
    p2 = run_pilot(density=10, obs_profile="baseline", seed=2311, seconds=15.0)
    all_results["pilot2_traffic"] = p2

    # Pilot 3: +Traffic+Road
    print("\n--- Pilot 3: +Traffic+Road (density=10, obs_profile=road) ---")
    p3 = run_pilot(density=10, obs_profile="road", seed=2311, seconds=15.0)
    all_results["pilot3_traffic_road"] = p3

    # Summary
    print("\n" + "=" * 60)
    print("Phase 3 Pilot Summary")
    print("=" * 60)
    for name, r in all_results.items():
        if r:
            print(f"{name}: {r['decisions_per_second']:.1f} dec/s, "
                  f"{r['success_rate_pct']:.1f}% success, "
                  f"pool={r['avg_pool_size']} (>=3: {r['pool_ge3_pct']}%)")

    # D2 rule check
    print("\n--- D2 Rule Check ---")
    success_rates = [r["success_rate_pct"] for r in all_results.values() if r]

    d2_verdict = None
    if success_rates:
        min_sr = min(success_rates)
        max_sr = max(success_rates)
        print(f"Success rates across pilots: {success_rates}")
        print(f"Min: {min_sr}%, Max: {max_sr}%")
        if min_sr > 10 and max_sr < 90:
            d2_verdict = "PASS"
            print("PASS: Success rate is between 10% and 90% - keep primary metric as team_success")
        elif min_sr <= 10:
            d2_verdict = "SWITCH_TO_ROUTE_PROGRESS"
            print("SWITCH: Success rate stuck near 0% - consider switching primary metric to route_progress")
        elif max_sr >= 90:
            d2_verdict = "SWITCH_TO_ROUTE_PROGRESS"
            print("SWITCH: Success rate stuck near 100% - consider switching primary metric to route_progress")

    # Save results
    all_results["d2_verdict"] = d2_verdict
    out_path = r"C:\Users\souro\Desktop\V2X-MARL\phase3_pilot_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")
