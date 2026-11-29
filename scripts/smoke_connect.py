import carla, sys, json, subprocess, datetime, os

def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()

c = carla.Client("localhost", 2000); c.set_timeout(20)
cv, sv = c.get_client_version(), c.get_server_version()
print("client", cv, "| server", sv)
w = c.get_world(); mp = w.get_map().name; print("map", mp)

tm = c.get_trafficmanager(8000); print("traffic manager 8000 OK")

orig = w.get_settings()
n0 = len(w.get_actors().filter("vehicle.*"))
s = w.get_settings(); s.synchronous_mode = True; s.fixed_delta_seconds = 0.05
w.apply_settings(s)
bp = w.get_blueprint_library().filter("vehicle.*")[0]
v = w.try_spawn_actor(bp, w.get_map().get_spawn_points()[0])
print("spawned:", v is not None)
for i in range(2):
    print("tick", w.tick())
if v: v.destroy()
w.tick()
w.apply_settings(orig)
n1 = len(w.get_actors().filter("vehicle.*"))
leak = n1 != n0
print("vehicles before/after:", n0, n1, "LEAK" if leak else "OK")

m = {
 "timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
 "python": sys.executable, "python_version": sys.version.split()[0],
 "carla_module": carla.__file__,
 "carla_client_version": cv, "carla_server_version": sv,
 "map": mp, "rpc_port": 2000, "tm_port": 8000,
 "carla_exe": r"C:\Users\souro\Downloads\CARLA_Latest\CarlaUE4.exe",
 "git_commit": git("rev-parse", "HEAD"),
 "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
 "git_dirty": bool(git("status", "--porcelain")),
 "smoke_actor_leak": leak,
}
os.makedirs("results/validation", exist_ok=True)
json.dump(m, open("results/validation/environment_manifest.json", "w"), indent=2)
print("manifest written")
