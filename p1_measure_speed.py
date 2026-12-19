"""
P1.1 Measure CARLA simulation speed in Town03 with no background traffic.

Measures decisions per second to determine training budget.
"""
import time
import sys
import random
import numpy as np

sys.path.insert(0, r'C:\Users\souro\Desktop\V2X-MARL')

def measure_speed_no_traffic(density=0, exclusion_radius=15.0, town="Town03", seconds=15.0):
    """
    Measure the simulation speed (decisions/second) with given traffic density.
    
    Returns (decisions_per_second, total_decisions, elapsed_time)
    """
    from envs.carla_env import CarlaMultiAgentEnv
    
    try:
        env = CarlaMultiAgentEnv(
            town=town,
            n_agents=4,
            seed=42,
            traffic_density=density,
            traffic_exclusion_radius_m=exclusion_radius,
        )
        
        env.reset(seed=42)
        
        start_time = time.time()
        decisions = 0
        
        while time.time() - start_time < seconds:
            # Take random valid actions
            actions = {agent_id: random.randint(0, 5) for agent_id in env.agents}
            _, _, terminated, truncated, _ = env.step(actions)
            decisions += 1
            
            # Reset if all finished to continue measuring
            if all(terminated.values()) or all(truncated.values()):
                env.reset(seed=42)
        
        elapsed = time.time() - start_time
        rate = decisions / elapsed if elapsed > 0 else 0
        
        env.close()
        return rate, decisions, elapsed
        
    except Exception as e:
        print(f"Error with density={density}: {e}")
        return None, 0, 0


if __name__ == "__main__":
    print("=" * 50)
    print("P1.1: Measure Simulation Speed (No Traffic)")
    print("=" * 50)
    
    # Measure with no background traffic
    rate, decs, elapsed = measure_speed_no_traffic(
        density=0, 
        exclusion_radius=15.0,
        town="Town03",
        seconds=15.0
    )
    
    if rate is not None:
        print(f"\nResults:")
        print(f"  Duration: {elapsed:.2f} seconds")
        print(f"  Total decisions: {decs}")
        print(f"  Decisions per second: {rate:.1f}")
        print(f"\nExpected per plan: ~12 decisions/sec")
        print(f"  {'MATCH' if 10 <= rate <= 14 else 'CHECK: measure again'}")
    else:
        print("Failed to measure speed - CARLA may not be running")
