"""
P1.2 Prototype background traffic in a scratch script outside hashed folders.

Try 0, 5, 10 and 20 vehicles. Record speed for each. Check whether a fixed seed
reproduces the same traffic (synchronous mode, Traffic Manager seed).
"""
import time
import sys
import random
import numpy as np

sys.path.insert(0, r'C:\Users\souro\Desktop\V2X-MARL')

def prototype_traffic_density():
    """Try different traffic densities and record speeds."""
    from envs.carla_env import CarlaMultiAgentEnv
    
    densities = [0, 5, 10, 20]
    results = {}
    
    for density in densities:
        print(f"\n=== Testing density={density} ===")
        try:
            env = CarlaMultiAgentEnv(
                town="Town03",
                n_agents=4,
                seed=42,
                traffic_density=density,
                traffic_exclusion_radius_m=15.0,
            )
            
            env.reset(seed=42)
            
            # Measure speed for 10 seconds
            start_time = time.time()
            decisions = 0
            while time.time() - start_time < 10.0:
                actions = {agent_id: random.randint(0, 5) for agent_id in env.agents}
                _, _, terminated, truncated, _ = env.step(actions)
                decisions += 1
                if all(terminated.values()) or all(truncated.values()):
                    env.reset(seed=42)
            
            elapsed = time.time() - start_time
            rate = decisions / elapsed if elapsed > 0 else 0
            
            # Check reproducibility by resetting with same seed
            env2 = CarlaMultiAgentEnv(
                town="Town03",
                n_agents=4,
                seed=42,
                traffic_density=density,
                traffic_exclusion_radius_m=15.0,
            )
            env2.reset(seed=42)
            
            # Count actors
            actor_count = len([v for v in env.vehicles.values() if v is not None])
            actor_count2 = len([v for v in env2.vehicles.values() if v is not None])
            
            print(f"  Speed: {rate:.1f} decisions/sec")
            print(f"  Actors: {actor_count} (repro: {actor_count2})")
            
            env.close()
            env2.close()
            
            results[density] = {"rate": rate, "actors": actor_count}
            
        except Exception as e:
            print(f"  ERROR: {e}")
            results[density] = {"rate": None, "actors": None, "error": str(e)}
    
    print("\n=== Summary ===")
    for d, r in results.items():
        if r["rate"] is not None:
            print(f"  Density {d}: {r['rate']:.1f} decisions/sec, {r['actors']} actors")
        else:
            print(f"  Density {d}: ERROR - {r.get('error', 'unknown')}")
    
    return results


if __name__ == "__main__":
    prototype_traffic_density()
