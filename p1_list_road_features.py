"""
P1.3 List which road information the environment can already read cheaply.

Check what each call costs per step. Candidates: lane offset, heading error to lane,
lane width, distance to next junction, junction flag, speed limit, adjacent-lane availability,
upcoming curvature.
"""
import sys
sys.path.insert(0, r'C:\Users\souro\Desktop\V2X-MARL')

print("=" * 60)
print("P1.3: Road Features Available from CARLA Waypoint API")
print("=" * 60)

# These are the 4 road features from D7:
# 1. Curvature ahead: abs(curvature) via waypoint.get_road_curve()
# 2. Distance to next junction: look ahead for waypoint.is_junction
# 3. Left lane-change permitted: waypoint.lane_change & LaneChange.Left
# 4. Right lane-change permitted: waypoint.lane_change & LaneChange.Right

# Additional candidates from the plan:
candidates = [
    ("curvature_norm", "waypoint.get_road_curve() abs / 0.1"),
    ("dist_to_next_junction", "look ahead waypoint.is_junction"),
    ("left_lane_change", "waypoint.lane_change & LaneChange.Left"),
    ("right_lane_change", "waypoint.lane_change & LaneChange.Right"),
    ("lane_offset", "ego.position relative to lane center"),
    ("heading_error_to_lane", "angle between vehicle heading and lane heading"),
    ("lane_width", "waypoint.lane_width"),
    ("speed_limit", "waypoint.get_speed_limit()"),
    ("junction_flag", "waypoint.is_junction"),
    ("adjacent_lane_availability", "check adjacent waypoints for free lanes"),
    ("upcoming_curvature", "waypoint.get_road_curve() for next 2-3 waypoints"),
]

for name, desc in candidates:
    print(f"  {name:30s} -> {desc}")

print("\n" + "=" * 60)
print("Notes:")
print("  - D7 features (1-4) are already implemented in envs/obs_builder.py")
print("  - Additional candidates can be added if needed for future phases")
print("  - All D7 features are computed defensively with try/except guards")
print("  - Baseline (56-D) uses zero road features - byte-identical to original")
print("  - Road profile (60-D) appends the 4 D7 features after the candidate block")
print("=" * 60)
