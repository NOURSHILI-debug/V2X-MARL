"""
Phase 3: analyze the three ablation pilots (D2 rule + pool size distribution).

Reads results/carla_marl/p3_pilots/{pilot1_baseline,pilot2_traffic,pilot3_traffic_road}
and phase3_p1_measurements.json, writes phase3_pilot_results.json.

D2 rule (plan section Phase 3.3): policies must still succeed sometimes.
If success is stuck near 0% or 100% (thresholds 10% / 90%), the primary
metric must switch to route_progress. Decision from pilot data only.
"""
import csv
import json
from pathlib import Path

REPO = Path(r"C:\Users\souro\Desktop\V2X-MARL")
PILOTS = {
    "pilot1_baseline": "baseline (no traffic, 56-D)",
    "pilot2_traffic": "+traffic d=10 (56-D)",
    "pilot3_traffic_road": "+traffic d=10 +road (60-D)",
}
OUT = REPO / "phase3_pilot_results.json"


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def as_rate(rows, field="team_success"):
    """Percentage of True values in a column of 'True'/'False' strings."""
    vals = [(r.get(field) or "").strip().lower() for r in rows]
    vals = [v for v in vals if v in ("true", "false")]
    if not vals:
        return None, 0
    return sum(1 for v in vals if v == "true") / len(vals) * 100.0, len(vals)


def pool_distribution(rows):
    """Aggregate candidate-pool histogram over episode rows."""
    keys = ["candidate_pool_size_0", "candidate_pool_size_1",
            "candidate_pool_size_2", "candidate_pool_size_3_plus"]
    totals = {k: 0 for k in keys}
    decisions = 0
    for r in rows:
        for k in keys:
            totals[k] += int(as_float(r.get(k)) or 0)
        decisions += int(as_float(r.get("candidate_decisions")) or 0)
    if decisions == 0:
        return totals | {"candidate_decisions": 0, "pct_3_plus": None}
    totals["candidate_decisions"] = decisions
    totals["pct_3_plus"] = round(totals["candidate_pool_size_3_plus"] / decisions * 100, 1)
    return totals


def main():
    measurements = json.loads((REPO / "phase3_p1_measurements.json").read_text())
    speed_by_density = {
        density: data["mean_decisions_per_second"]
        for density, data in measurements["p1_2_density"].items()
        if density != "reproducibility" and isinstance(data, dict)
    }

    results = {"p1_measurements": {
        "p1_1_speed_dec_per_s": measurements["p1_1_speed"]["mean_decisions_per_second"],
        "p1_1_seconds_per_episode": measurements["p1_1_speed"]["mean_seconds_per_episode"],
        "p1_2_speed_by_density": speed_by_density,
        "p1_2_reproducible": measurements["p1_2_density"]["reproducibility"].get("identical"),
        "p1_3_feature_cost_us": measurements["p1_3_road_features"],
    }, "pilots": {}}

    print("=" * 72)
    print("Phase 3 ablation pilots (MAPPO seed 2311, Town03, 4000 steps)")
    print("=" * 72)

    for name, label in PILOTS.items():
        root = REPO / "results" / "carla_marl" / "p3_pilots" / name
        training = read_csv(root / "training_metrics.csv")
        validation = read_csv(root / "validation_metrics.csv")
        evaluation = read_csv(root / "town03_evaluation.csv")
        state = json.loads((root / "run_state.json").read_text())

        eval_success, eval_n = as_rate(evaluation)
        val_success, val_n = as_rate(validation)
        train_success, train_n = as_rate(training)
        collisions = sum(1 for r in training if (r.get("collision") or "").lower() == "true")

        entry = {
            "label": label,
            "status": state.get("status"),
            "carla_reproduced": state.get("carla_reproduced"),
            "training_episodes": len(training),
            "training_team_success_pct": round(train_success, 1) if train_success is not None else None,
            "training_collision_episodes": collisions,
            "validation_team_success_pct": round(val_success, 1) if val_success is not None else None,
            "validation_n": val_n,
            "town03_eval_team_success_pct": round(eval_success, 1) if eval_success is not None else None,
            "town03_eval_n": eval_n,
            "town03_eval_mean_route_progress": None,
            "pool_distribution_training": pool_distribution(training),
            "pool_distribution_town03_eval": pool_distribution(evaluation),
        }
        rp = [as_float(r.get("route_progress")) for r in evaluation]
        rp = [v for v in rp if v is not None]
        if rp:
            entry["town03_eval_mean_route_progress"] = round(sum(rp) / len(rp), 3)

        results["pilots"][name] = entry
        print(f"\n--- {name}: {label} ---")
        print(f"  status: {entry['status']} | carla_reproduced: {entry['carla_reproduced']}")
        print(f"  Town03 eval team_success: {entry['town03_eval_team_success_pct']}% "
              f"(n={eval_n}) | route_progress: {entry['town03_eval_mean_route_progress']}")
        print(f"  validation team_success: {entry['validation_team_success_pct']}% (n={val_n})")
        print(f"  training team_success: {entry['training_team_success_pct']}% "
              f"(n={train_n}, collisions={collisions})")
        pd = entry["pool_distribution_training"]
        print(f"  pool (training): 0:{pd['candidate_pool_size_0']} 1:{pd['candidate_pool_size_1']} "
              f"2:{pd['candidate_pool_size_2']} 3+:{pd['candidate_pool_size_3_plus']} "
              f"-> {pd['pct_3_plus']}% of decisions see 3+ candidates")

    # ---- D2 rule ------------------------------------------------------------
    eval_rates = [p["town03_eval_team_success_pct"] for p in results["pilots"].values()
                  if p["town03_eval_team_success_pct"] is not None]
    print("\n" + "=" * 72)
    print("D2 rule check (primary metric team_success must be in (10%, 90%))")
    print("=" * 72)
    verdict = None
    if eval_rates:
        lo, hi = min(eval_rates), max(eval_rates)
        print(f"  Town03 eval success across pilots: {eval_rates} (min {lo}%, max {hi}%)")
        if lo > 10 and hi < 90:
            verdict = "keep_team_success"
            print("  PASS: keep primary metric = team_success")
        elif lo <= 10:
            verdict = "switch_to_route_progress_low"
            print("  FAIL (low): success stuck near 0% -> switch primary metric to route_progress")
        else:
            verdict = "switch_to_route_progress_high"
            print("  FAIL (high): success stuck near 100% -> switch primary metric to route_progress")
    results["d2_verdict"] = verdict
    results["d2_town03_eval_success_pct"] = eval_rates

    # ---- speed note for budget (input to Phase 4, not decided here) --------
    results["speed_note"] = (
        "Measured: baseline 15.9 dec/s, d=10 13.9 dec/s, d=20 12.6 dec/s (P1.2). "
        "Budget setting happens in Phase 4."
    )

    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
