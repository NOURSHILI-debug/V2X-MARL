"""Statistics checked on synthetic data whose correct answer is known."""

from __future__ import annotations

import math

import numpy as np
import pytest

from grouping.size_matched import MATCHED_FIXED_RADIUS, NATURAL
from scripts.milestone9 import analyze_grouping as ag

PLAN = {
    "primary_metric": "route_progress", "alpha": 0.05,
    "multiple_comparison_correction": "holm", "bootstrap_resamples": 1000,
    "random_seed": 1, "group_size_tolerance": 0.1,
    "minimum_replicates_confirmatory": 5, "minimum_scenarios_confirmatory": 20,
}


def _rows(effect, sizes=None, *, seeds=5, scenarios=20, stage="heldout", noise=0.02,
          per_teammate=0.0, rng_seed=0):
    """Build synthetic episodes.

    ``effect[control][strategy]`` is the true benefit of *who* is selected.
    ``per_teammate`` is the extra benefit of each realized teammate, which is
    the group-size effect. ``sizes[control][strategy]`` is the realized size.
    """
    rng = np.random.default_rng(rng_seed)
    sizes = sizes or {
        MATCHED_FIXED_RADIUS: dict.fromkeys(("learned_k", "fixed_radius_k", "random_k"), 1.0),
        NATURAL: {"learned_k": 1.8, "fixed_radius_k": 1.0, "random_k": 1.8},
    }
    rows = []
    for algorithm in ("vdn", "mappo"):
        for seed in range(seeds):
            policy = rng.normal(0.0, 0.05)
            for town in ("Town04", "Town05"):
                for scenario in range(scenarios):
                    difficulty = rng.normal(0.0, 0.1)
                    for control in (MATCHED_FIXED_RADIUS, NATURAL):
                        for strategy in ("learned_k", "fixed_radius_k", "random_k"):
                            size = sizes[control][strategy] + rng.normal(0.0, 0.02)
                            value = (0.5 + policy + difficulty + per_teammate * size
                                     + effect.get(control, {}).get(strategy, 0.0)
                                     + rng.normal(0.0, noise))
                            rows.append({
                                "stage": stage, "replicate": f"{algorithm}_s{seed}",
                                "algorithm": algorithm, "training_seed": seed, "town": town,
                                "control": control, "scenario_seed": scenario, "episode_index": 0,
                                "strategy": strategy, "team_success": 0.0, "collision": 1.0 - value,
                                "timeout": 0.0, "route_progress": value, "agent_goal_fraction": value,
                                "team_reward_total": value, "duration_steps": 100.0,
                                "mean_group_size": size, "mean_candidate_count": 2.0,
                                "candidate_availability": 1.0, "selection_frequency": 1.0,
                                "decisions": 100, "cold_start_decisions": 4, "group_size_0": 10,
                                "group_size_1": 50, "group_size_2": 40,
                                "v2x_delivery_ratio": 1.0, "v2x_mean_age": 0.0,
                            })
    return rows


def _verdict(rows, missing=0):
    effects = ag.paired_effects(rows, PLAN)
    return ag.research_verdict(effects, ag.evidence_level(rows, PLAN), PLAN, missing), effects


def _find(effects, control, second, metric="route_progress", algorithm="all", town="all"):
    return next(e for e in effects if (
        e["control"], e["first"], e["second"], e["metric"], e["algorithm"], e["town"]) == (
        control, "learned_k", second, metric, algorithm, town))


LEARNED_HELPS = {MATCHED_FIXED_RADIUS: {"learned_k": 0.1}, NATURAL: {"learned_k": 0.1}}


# ---- conclusions -----------------------------------------------------------
def test_a_real_selection_benefit_at_equal_size_is_supported():
    verdict, effects = _verdict(_rows(LEARNED_HELPS))
    assert verdict["status"] == "supported"
    for baseline in ("fixed_radius_k", "random_k"):
        effect = _find(effects, MATCHED_FIXED_RADIUS, baseline)
        assert effect["group_size_balanced"]
        assert effect["improvement"] == pytest.approx(0.1, abs=0.01)
        assert effect["ci_low"] < 0.1 < effect["ci_high"]
        assert effect["policies_improved"] == effect["policies"] == 10


def test_a_benefit_that_only_comes_from_larger_groups_is_not_credited_to_selection():
    # No strategy chooses better teammates. Each extra teammate helps, and
    # fixed-radius naturally realizes fewer of them.
    verdict, effects = _verdict(_rows({}, per_teammate=0.2))
    natural = _find(effects, NATURAL, "fixed_radius_k")
    matched = _find(effects, MATCHED_FIXED_RADIUS, "fixed_radius_k")
    assert natural["improvement"] == pytest.approx(0.16, abs=0.02)  # looks like a win
    assert natural["ci_low"] > 0.0 and not natural["group_size_balanced"]
    assert matched["improvement"] == pytest.approx(0.0, abs=0.01)
    assert verdict["status"] == "not_supported"


def test_an_advantage_seen_only_without_size_control_is_reported_as_not_separable():
    verdict, _ = _verdict(_rows({NATURAL: {"learned_k": 0.1}}))
    assert verdict["status"] == "not_separable_from_group_size"


def test_beating_only_one_baseline_is_not_enough():
    effect = {MATCHED_FIXED_RADIUS: {"learned_k": 0.1, "random_k": 0.1}}
    assert _verdict(_rows(effect))[0]["status"] == "not_supported"


def test_a_harmful_selector_is_not_supported():
    verdict, effects = _verdict(_rows({MATCHED_FIXED_RADIUS: {"learned_k": -0.1}}))
    assert verdict["status"] == "not_supported"
    assert _find(effects, MATCHED_FIXED_RADIUS, "random_k")["ci_high"] < 0.0


@pytest.mark.parametrize("seeds, scenarios", [(2, 20), (4, 20), (5, 19)])
def test_large_effects_with_too_little_evidence_stay_exploratory(seeds, scenarios):
    verdict, _ = _verdict(_rows(LEARNED_HELPS, seeds=seeds, scenarios=scenarios))
    assert verdict["status"] == "exploratory_only"
    assert "not a significance claim" in verdict["reason"]


def test_algorithms_do_not_count_as_extra_training_seeds():
    rows = _rows(LEARNED_HELPS, seeds=3)
    assert len({row["replicate"] for row in rows}) == 6
    assert ag.evidence_level(rows, PLAN)["training_seeds_per_algorithm"] == 3


def test_unequal_sizes_in_the_matched_condition_block_the_conclusion():
    sizes = {
        MATCHED_FIXED_RADIUS: {"learned_k": 1.3, "fixed_radius_k": 1.0, "random_k": 1.0},
        NATURAL: {"learned_k": 1.8, "fixed_radius_k": 1.0, "random_k": 1.8},
    }
    verdict, _ = _verdict(_rows(LEARNED_HELPS, sizes))
    assert verdict["status"] == "not_answerable"
    assert "group size cannot be ruled out" in verdict["reason"]


def test_partial_results_and_development_results_cannot_answer_the_question():
    assert _verdict(_rows(LEARNED_HELPS), missing=1)[0]["status"] == "not_answerable"
    verdict, effects = _verdict(_rows(LEARNED_HELPS, stage="development"))
    assert verdict["status"] == "not_answerable"
    assert {effect["stage"] for effect in effects} == {"development"}


def test_stages_are_never_combined():
    heldout = _rows({}, seeds=2, scenarios=3)
    development = _rows(LEARNED_HELPS, seeds=2, scenarios=3, stage="development")
    together = ag.paired_effects(heldout + development, PLAN)
    alone = ag.paired_effects(heldout, PLAN)
    assert [e for e in together if e["stage"] == "heldout"] == alone


# ---- estimates -------------------------------------------------------------
def test_fewer_collisions_count_as_an_improvement():
    _, effects = _verdict(_rows(LEARNED_HELPS, seeds=2, scenarios=5))
    collision = _find(effects, MATCHED_FIXED_RADIUS, "random_k", metric="collision")
    assert collision["improvement"] == pytest.approx(0.1, abs=0.03)


def test_only_the_two_primary_comparisons_get_p_values():
    _, effects = _verdict(_rows(LEARNED_HELPS, seeds=2, scenarios=5))
    tested = {(e["control"], e["second"]) for e in effects if e["p_value"] is not None}
    assert tested == {(c, s) for c in (MATCHED_FIXED_RADIUS, NATURAL)
                      for s in ("fixed_radius_k", "random_k")}
    assert all(e["p_holm"] >= e["p_value"] for e in effects if e["p_value"] is not None)
    assert all(e["metric"] == "route_progress" and e["algorithm"] == e["town"] == "all"
               and e["first"] == "learned_k" for e in effects if e["p_value"] is not None)


def test_size_adjusted_effect_removes_a_linear_group_size_effect():
    rng = np.random.default_rng(0)
    size = rng.normal(0.8, 0.4, size=(6, 40))
    outcome = 0.05 + 0.2 * size + rng.normal(0.0, 0.01, size=size.shape)
    weights = (rng.multinomial(6, [1 / 6] * 6, size=1000).astype(float),
               rng.multinomial(40, [1 / 40] * 40, size=1000).astype(float))
    result = ag.size_adjusted_effect(outcome, size, weights, 0.05)
    assert result["estimate"] == pytest.approx(0.05, abs=0.01)
    assert result["ci_low"] < 0.05 < result["ci_high"]
    assert np.nanmean(outcome) > 0.15  # the unadjusted difference is misleading
    constant = ag.size_adjusted_effect(outcome, np.full_like(size, 0.5), weights, 0.05)
    assert constant["estimate"] is None


def test_bootstrap_matches_the_plain_mean_and_ignores_excluded_blocks():
    table = np.array([[1.0, 2.0, np.nan], [3.0, 4.0, 5.0]])
    weights = (np.ones((10, 2)), np.ones((10, 3)))
    result = ag.bootstrap_mean(table, weights, 0.05)
    assert result == {"estimate": 3.0, "ci_low": 3.0, "ci_high": 3.0, "blocks": 5}
    empty = ag.bootstrap_mean(np.full((2, 3), np.nan), weights, 0.05)
    assert empty == {"estimate": None, "ci_low": None, "ci_high": None, "blocks": 0}


def test_between_policy_variation_widens_the_interval():
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 0.01, size=(5, 40))
    policy_effects = np.array([-0.3, -0.1, 0.1, 0.3, 0.5])[:, None]
    weights = (rng.multinomial(5, [0.2] * 5, size=2000).astype(float),
               rng.multinomial(40, [1 / 40] * 40, size=2000).astype(float))

    def width(table):
        result = ag.bootstrap_mean(table, weights, 0.05)
        return result["ci_high"] - result["ci_low"]

    # Counting every block as independent would hide nearly all of this.
    assert width(noise + policy_effects) > 20 * width(noise)


def test_bootstrap_resamples_within_algorithms_and_towns():
    rows = _rows({}, seeds=3, scenarios=4)
    design = ag.PairedDesign(rows, "learned_k", "random_k")
    policies, scenarios = design.weights(np.random.default_rng(0), 50)
    vdn = [i for i, (algorithm, _) in enumerate(design.policies) if algorithm == "vdn"]
    town04 = [i for i, (town, _, _) in enumerate(design.scenarios) if town == "Town04"]
    assert (policies[:, vdn].sum(axis=1) == 3).all() and (policies.sum(axis=1) == 6).all()
    assert (scenarios[:, town04].sum(axis=1) == 4).all() and (scenarios.sum(axis=1) == 8).all()


def test_sign_flip_test_is_exact_for_small_samples():
    rng = np.random.default_rng(0)
    # Five equal positive differences: only 2 of 32 sign patterns are as extreme.
    assert ag.sign_flip_p_value(np.ones((2, 5)), rng, 1000) == pytest.approx(2 / 32)
    assert ag.sign_flip_p_value(np.array([[1.0, -1.0]]), rng, 1000) == 1.0
    assert ag.sign_flip_p_value(np.zeros((2, 5)), rng, 1000) == 1.0
    assert ag.sign_flip_p_value(np.array([[1.0, np.nan]]), rng, 1000) is None
    large = ag.sign_flip_p_value(np.ones((1, 30)), rng, 1000)
    assert large == pytest.approx(1 / 1001)  # never exactly zero


def test_holm_correction():
    assert ag.holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert ag.holm([0.04, 0.03]) == pytest.approx([0.06, 0.06])
    assert ag.holm([0.9, 0.8]) == [1.0, 1.0]
    # A missing test still counts, so the correction cannot become weaker.
    assert ag.holm([None, 0.03]) == [None, pytest.approx(0.06)]


def test_results_do_not_depend_on_the_input_order():
    rows = _rows(LEARNED_HELPS, seeds=2, scenarios=3)
    assert ag.paired_effects(rows, PLAN) == ag.paired_effects(rows[::-1], PLAN)


# ---- inputs and descriptions -----------------------------------------------
def test_repeated_incomplete_and_contradictory_blocks_are_rejected():
    rows = _rows({}, seeds=1, scenarios=1)
    ag.check_rows(rows, [])
    with pytest.raises(ag.AnalysisError, match="more than once"):
        ag.check_rows(rows + rows[:1], [])
    with pytest.raises(ag.AnalysisError, match="without all three strategies"):
        ag.check_rows(rows[1:], [])
    with pytest.raises(ag.AnalysisError, match="more than one experiment"):
        ag.check_rows(rows, [rows[0]])


def test_episode_rows_keep_missing_values_missing():
    row = ag.episode_row({"strategy": "random_k", "termination": {"success": True}}, {"town": "T"})
    assert row["team_success"] == 1.0 and row["collision"] == 0.0
    assert math.isnan(row["route_progress"]) and math.isnan(row["mean_group_size"])
    assert math.isnan(row["v2x_delivery_ratio"])


def test_descriptions_report_size_and_variation_between_training_seeds():
    rows = _rows({}, seeds=2, scenarios=3)
    summary = ag.strategy_summary(rows)
    assert all(item["episodes"] == 6 and item["training_seeds"] == 2 for item in summary)
    assert all(item["team_reward_sd_between_training_seeds"] > 0 for item in summary)
    shares = ag.size_distribution(rows)[0]
    assert [shares[f"share_size_{size}"] for size in (0, 1, 2)] == [0.1, 0.5, 0.4]
    binned = ag.size_conditioned(rows)
    assert sum(item["episodes"] for item in binned) == len(rows)
    natural = {item["mean_group_size_range"]: item["episodes"] for item in binned
               if item["control"] == NATURAL and item["strategy"] == "learned_k"}
    assert natural["1.5-2.0"] == 24 and natural["0.0-0.5"] == 0
