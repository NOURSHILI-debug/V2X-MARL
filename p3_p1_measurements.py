"""
Phase 3 measurements: P1.1 speed, P1.2 density sweep, P1.3 road-feature cost.

Runs outside the hashed folders (envs/, grouping/, marl/, controllers/, scripts/).
Writes phase3_p1_measurements.json in the repo root.

Usage:
    C:\\Users\\souro\\venvs\\v2x-carla312\\Scripts\\python.exe p3_p1_measurements.py
"""
import sys
import json
import time
import random

sys.path.insert(0, r'C:\Users\souro\Desktop\V2X-MARL')

REPO = r'C:\Users\souro\Desktop\V2X-MARL'
OUT = REPO + r'\phase3_p1_measurements.json'


def _wait_for_carla(timeout_s=60.0):
    """Poll until the CARLA server answers (guards between env teardown/setup)."""
    import carla
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            client = carla.Client('localhost', 2000)
            client.set_timeout(3.0)
            client.get_world()
            return
        except Exception:
            time.sleep(2.0)
    raise RuntimeError('CARLA server not reachable on localhost:2000')


def _ensure_async():
    """Force the world out of synchronous mode (recovers a stuck server)."""
    import carla
    client = carla.Client('localhost', 2000)
    client.set_timeout(15.0)
    world = client.get_world()
    s = world.get_settings()
    if s.synchronous_mode:
        s.synchronous_mode = False
        s.fixed_delta_seconds = None
        world.apply_settings(s)
        time.sleep(1.0)


def _make_env(density, seed=2311, obs_profile='baseline', attempts=3):
    """Create an env, recovering the server and retrying on transient timeouts."""
    from envs.carla_env import CarlaMultiAgentEnv
    last_err = None
    for i in range(attempts):
        _wait_for_carla()
        _ensure_async()
        time.sleep(2.0)
        try:
            return CarlaMultiAgentEnv(
                town='Town03', n_agents=4, seed=seed,
                traffic_density=density,
                traffic_exclusion_radius_m=15.0,
                obs_profile=obs_profile,
            )
        except Exception as e:
            last_err = e
            print(f'  env creation attempt {i + 1}/{attempts} failed: '
                  f'{type(e).__name__}: {e}; recovering...')
            _ensure_async()
            time.sleep(5.0)
    raise RuntimeError(f'env creation failed after {attempts} attempts: {last_err}')


def _count_background(env):
    return len(getattr(env, 'background_actor_ids', set()) or set())


def _bg_transforms(env):
    """Spawn transforms of background vehicles, sorted for comparison."""
    out = []
    for aid in sorted(getattr(env, 'background_actor_ids', set()) or set()):
        actor = env.world.get_actor(aid)
        if actor is None:
            continue
        t = actor.get_transform().location
        out.append((round(t.x, 2), round(t.y, 2), round(t.z, 2)))
    return sorted(out)


def _run_episodes(env, n_episodes, seed):
    """Run n episodes with random actions; return per-episode and speed stats."""
    episodes = []
    total_decisions = 0
    total_wall = 0.0
    for ep in range(n_episodes):
        env.reset(seed=seed + ep)
        t0 = time.time()
        decisions = 0
        collisions = 0
        outcome = None
        while True:
            actions = {a: random.randint(0, 5) for a in env.agents}
            _, _, terminated, truncated, info = env.step(actions)
            decisions += 1
            if info.get('collision'):
                collisions += 1
            if all(terminated.values()) or all(truncated.values()):
                outcome = info.get('ending_reason') or (
                    'success' if info.get('success') else 'ended')
                break
        wall = time.time() - t0
        episodes.append({
            'episode': ep,
            'steps': decisions,
            'wall_seconds': round(wall, 2),
            'decisions_per_second': round(decisions / wall, 2) if wall else None,
            'outcome': outcome,
            'collision_steps': collisions,
        })
        total_decisions += decisions
        total_wall += wall
    return {
        'episodes': episodes,
        'mean_decisions_per_second': round(total_decisions / total_wall, 2)
        if total_wall else None,
        'mean_steps_per_episode': round(sum(e['steps'] for e in episodes) / len(episodes), 1),
        'mean_seconds_per_episode': round(
            sum(e['wall_seconds'] for e in episodes) / len(episodes), 2),
    }


def p1_1_speed():
    """P1.1: speed in Town03 with no traffic (decisions/sec, seconds/episode)."""
    print('\n=== P1.1: speed, Town03, no traffic ===')
    env = _make_env(density=0)
    try:
        stats = _run_episodes(env, n_episodes=5, seed=2311)
        print(f"  {stats['mean_decisions_per_second']} dec/s, "
              f"{stats['mean_seconds_per_episode']} s/episode, "
              f"{stats['mean_steps_per_episode']} steps/episode")
        return stats
    finally:
        env.close()


def p1_2_density():
    """P1.2: density sweep 0/5/10/20 + same-seed reproducibility check."""
    from envs.carla_env import CarlaMultiAgentEnv
    results = {}
    for density in (0, 5, 10, 20):
        print(f'\n=== P1.2: density={density} ===')
        env = _make_env(density=density)
        try:
            stats = _run_episodes(env, n_episodes=3, seed=2311)
            env.reset(seed=9999)  # a fresh episode before reading actors
            bg_count = _count_background(env)
            bg_tf = _bg_transforms(env)
            stats['background_actors'] = bg_count
            stats['background_transforms'] = bg_tf
            results[str(density)] = stats
            print(f"  {stats['mean_decisions_per_second']} dec/s, "
                  f"bg_actors={bg_count}, "
                  f"mean {stats['mean_seconds_per_episode']} s/episode")
        finally:
            env.close()

    # Reproducibility: same seed twice at density=10 must give same transforms.
    print('\n=== P1.2: reproducibility check (density=10, same seed twice) ===')
    repro = {}
    try:
        env = _make_env(density=10)
        try:
            env.reset(seed=4242)
            first = _bg_transforms(env)
            env.reset(seed=4242)
            second = _bg_transforms(env)
            repro = {
                'seed': 4242,
                'run1': first,
                'run2': second,
                'identical': first == second,
                'n_vehicles': len(first),
            }
            print(f"  identical={repro['identical']} ({len(first)} vehicles)")
        finally:
            env.close()
    except Exception as e:
        repro = {'error': f'{type(e).__name__}: {e}'}
        print(f"  reproducibility check failed: {e}")
    results['reproducibility'] = repro
    return results


def p1_3_road_features():
    """P1.3: cost of cheap road-information calls per step."""
    import carla
    print('\n=== P1.3: road feature call cost ===')
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    carla_map = world.get_map()
    spawn = carla_map.get_spawn_points()[0]
    loc = spawn.location

    n = 500
    costs = {}

    def timed(label, fn):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        costs[label] = round((time.perf_counter() - t0) / n * 1e6, 2)  # microseconds

    timed('map.get_waypoint', lambda: carla_map.get_waypoint(loc))
    wp = carla_map.get_waypoint(loc)
    timed('waypoint.lane_id', lambda: wp.lane_id)
    timed('waypoint.is_junction', lambda: wp.is_junction)
    timed('waypoint.lane_width', lambda: wp.lane_width)
    timed('waypoint.lane_type', lambda: wp.lane_type)
    timed('waypoint.lane_change', lambda: wp.lane_change)
    timed('waypoint.next(5m)', lambda: wp.next(5.0))

    # Features already used by D7 road profile, as a group:
    def four_features():
        w = carla_map.get_waypoint(loc)
        return (w.lane_change, w.is_junction, w.lane_type, w.lane_width)

    timed('d7_feature_group(get_waypoint+3attrs)', four_features)

    print('  per-call cost (microseconds):')
    for k, v in costs.items():
        print(f'    {k}: {v} us')
    return costs


if __name__ == '__main__':
    print('=' * 60)
    print('Phase 3: P1 measurements (speed, density, road features)')
    print('=' * 60)
    out = {}
    try:
        out['p1_1_speed'] = p1_1_speed()
    except Exception as e:
        import traceback
        traceback.print_exc()
        out['p1_1_speed'] = {'error': f'{type(e).__name__}: {e}'}
    try:
        out['p1_2_density'] = p1_2_density()
    except Exception as e:
        import traceback
        traceback.print_exc()
        out['p1_2_density'] = {'error': f'{type(e).__name__}: {e}'}
    try:
        out['p1_3_road_features'] = p1_3_road_features()
    except Exception as e:
        import traceback
        traceback.print_exc()
        out['p1_3_road_features'] = {'error': f'{type(e).__name__}: {e}'}

    with open(OUT, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\nSaved to {OUT}')
    print(json.dumps({k: (v if k == 'p1_3_road_features' else
                          {kk: vv for kk, vv in v.items() if kk != 'episodes'}
                          if isinstance(v, dict) else v)
                      for k, v in out.items()}, indent=2))
