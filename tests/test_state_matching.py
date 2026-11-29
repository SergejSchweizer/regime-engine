from __future__ import annotations

import json
import math

import numpy as np
import pytest

from regime_engine.state_matching import compare_summaries


def _summary(
    means: list[list[float]],
    covariances: list[list[list[float]]] | None = None,
    *,
    features: list[str] | None = None,
    k: int | None = None,
    estimate_id: str = "estimate",
) -> dict[str, object]:
    count = len(means) if k is None else k
    dimension = len(means[0])
    if covariances is None:
        covariances = [np.eye(dimension).tolist() for _ in range(count)]
    return {
        "k": count,
        "feature_names": features or [f"feature-{index}" for index in range(dimension)],
        "state_means_native": means,
        "state_covariances_native": covariances,
        "estimate_id": estimate_id,
        "as_of_date": "2026-11-28",
    }


def test_exact_permutation_returns_zero_based_local_matches_and_json_safe_result() -> None:
    current = _summary([[0.0], [10.0], [30.0]], estimate_id="current")
    reference = _summary([[30.0], [0.0], [10.0]], estimate_id="reference")
    reference["gold_estimate_manifest_sha256"] = "a" * 64

    result = compare_summaries(current, reference)

    assert result["schema_version"] == "regime-state-matching.v1"
    assert result["current_estimate_id"] == "current"
    assert result["reference_as_of_date"] == "2026-11-28"
    assert result["reference_gold_estimate_manifest_sha256"] == "a" * 64
    assert [state["status"] for state in result["current_states"]] == [
        "matched",
        "matched",
        "matched",
    ]
    assert [state["reference_local_state_id"] for state in result["current_states"]] == [
        1,
        2,
        0,
    ]
    assert result["unassigned_reference_local_state_ids"] == []
    json.dumps(result, allow_nan=False)


def test_distance_is_invariant_to_common_native_coordinate_scale() -> None:
    current = _summary([[0.0, 0.0]], [[[2.0, 0.2], [0.2, 1.0]]])
    reference = _summary([[0.3, -0.4]], [[[1.5, 0.1], [0.1, 0.8]]])
    scaled_current = _summary([[0.0, 0.0]], [[[18.0, 1.8], [1.8, 9.0]]])
    scaled_reference = _summary([[0.9, -1.2]], [[[13.5, 0.9], [0.9, 7.2]]])

    base = compare_summaries(current, reference)["current_states"][0]["candidates"][0]["distance"]
    scaled = compare_summaries(scaled_current, scaled_reference)["current_states"][0]["candidates"][
        0
    ]["distance"]
    assert scaled == pytest.approx(base)


def test_covariance_difference_contributes_to_distance() -> None:
    current = _summary([[0.0]], [[[1.0]]])
    reference = _summary([[0.0]], [[[4.0]]])

    candidate = compare_summaries(current, reference)["current_states"][0]["candidates"][0]

    expected = 0.5 * math.log(2.5 / 2.0)
    assert candidate["distance"] == pytest.approx(expected)


def test_tiny_positive_pivot_preserves_distance_above_cutoff() -> None:
    pivot = math.ulp(0.5)
    covariance = [[[2.0, 1.0], [1.0, 0.5 + pivot]]]
    current = _summary([[0.0, 0.0]], covariance)
    reference = _summary([[0.0, math.sqrt(8 * 0.8 * pivot)]], covariance)

    state = compare_summaries(current, reference)["current_states"][0]

    assert state["status"] == "unmatched"
    assert state["candidates"][0]["distance"] == pytest.approx(0.8)
    assert state["candidates"][0]["eligible"] is False


@pytest.mark.parametrize(
    ("variance", "shift"),
    [
        (2025.0000000000002, 1.206313194339134e-6),
        (2025.0 + 4 * math.ulp(2025.0), math.sqrt(8 * 0.8 * 4 * math.ulp(2025.0))),
    ],
)
def test_ill_conditioned_covariance_uses_accurate_distance(variance: float, shift: float) -> None:
    covariance = [[[2401.0, 2205.0], [2205.0, variance]]]
    current = _summary([[0.0, 0.0]], covariance)
    reference = _summary([[0.0, shift]], covariance)

    state = compare_summaries(current, reference)["current_states"][0]

    assert state["status"] == "unmatched"
    assert state["candidates"][0]["distance"] == pytest.approx(0.8)
    assert state["candidates"][0]["eligible"] is False


def test_exactly_singular_covariance_is_rejected() -> None:
    covariance = [[[2401.0, 2205.0], [2205.0, 2025.0]]]
    current = _summary([[0.0, 0.0]], covariance)
    reference = _summary([[0.0, 0.0]], covariance)

    with pytest.raises(ValueError, match="positive definite"):
        compare_summaries(current, reference)


def test_common_scale_invariance_for_subnormal_variances() -> None:
    smallest = math.ulp(0.0)
    current = _summary([[0.0] * 5], [(smallest * np.eye(5)).tolist()])
    reference = _summary([[0.0] * 5], [(2 * smallest * np.eye(5)).tolist()])

    state = compare_summaries(current, reference)["current_states"][0]

    assert state["status"] == "matched"
    assert state["candidates"][0]["distance"] == pytest.approx(2.5 * math.log(1.5 / math.sqrt(2.0)))


def test_matching_survives_roundoff_of_a_nearly_singular_covariance_average() -> None:
    step = math.ulp(1.0)
    current = _summary([[0.0, 0.0]], [[[1.0, 1 + step], [1 + step, 1 + 3 * step]]])
    reference = _summary([[0.0, 0.0]], [[[1.0, 1 + 2 * step], [1 + 2 * step, 1 + 5 * step]]])

    state = compare_summaries(current, reference)["current_states"][0]

    assert state["status"] == "matched"
    assert state["candidates"][0]["distance"] == pytest.approx(0.0, abs=1e-8)


def test_roundoff_of_an_average_does_not_change_a_near_singular_match() -> None:
    step = math.ulp(1.0)
    current = _summary([[0.0, 0.0]], [[[1.0, 1.0], [1.0, 1 + step]]])
    reference = _summary(
        [[0.0, math.sqrt(5 * step)]], [[[1.0, 1 + step], [1 + step, 1 + 3 * step]]]
    )

    state = compare_summaries(current, reference)["current_states"][0]

    assert state["status"] == "matched"
    assert state["candidates"][0]["distance"] == pytest.approx(0.625)


def test_assignment_is_global_instead_of_greedy() -> None:
    # The single closest edge is 0->0. Taking it greedily leaves 1->1, while
    # the globally better assignment is 0->1 and 1->0.
    current = _summary([[0.0], [1.0]])
    reference = _summary([[0.4], [-1.0]])

    result = compare_summaries(current, reference)

    assert [state["reference_local_state_id"] for state in result["current_states"]] == [1, 0]
    assert [state["status"] for state in result["current_states"]] == ["matched", "matched"]


def test_equal_candidate_tie_is_ambiguous() -> None:
    current = _summary([[0.0], [10.0]])
    reference = _summary([[0.1], [-0.1]])

    result = compare_summaries(current, reference)
    state = result["current_states"][0]

    assert state["status"] == "ambiguous"
    assert "reference_local_state_id" not in state
    assert [candidate["plausible"] for candidate in state["candidates"]] == [True, True]
    assert state["unmatched_plausible"] is False
    assert result["unassigned_reference_local_state_ids"] == [0, 1]


def test_unmatched_is_available_when_no_edge_is_eligible() -> None:
    current = _summary([[0.0], [3.0]])
    reference = _summary([[3.0], [4.0]])

    result = compare_summaries(current, reference)

    state = result["current_states"][0]
    assert state["status"] == "unmatched"
    assert state["candidates"] == [
        {"reference_local_state_id": 0, "distance": 1.125, "eligible": False, "plausible": False},
        {"reference_local_state_id": 1, "distance": 2.0, "eligible": False, "plausible": False},
    ]
    assert state["unmatched_plausible"] is True
    assert result["current_states"][1]["candidates"] == [
        {"reference_local_state_id": 0, "distance": 0.0, "eligible": True, "plausible": True},
        {"reference_local_state_id": 1, "distance": 0.125, "eligible": True, "plausible": False},
    ]
    assert result["unassigned_reference_local_state_ids"] == [1]


def test_distance_equal_to_cutoff_is_reported_and_ineligible() -> None:
    cutoff = math.log(2.0)
    current = _summary([[0.0]])
    reference = _summary([[math.sqrt(8 * cutoff)]])

    state = compare_summaries(current, reference)["current_states"][0]

    assert state["status"] == "unmatched"
    assert state["candidates"] == [
        {"reference_local_state_id": 0, "distance": cutoff, "eligible": False, "plausible": False}
    ]


def test_forced_unmatched_within_loss_tolerance_makes_state_ambiguous() -> None:
    current = _summary([[0.0]])
    # D is log(2)-0.02, so matching gains only 0.02 over the unmatched option.
    reference = _summary([[math.sqrt(8.0 * (math.log(2.0) - 0.02))]])

    state = compare_summaries(current, reference)["current_states"][0]

    assert state["status"] == "ambiguous"
    assert state["candidates"][0]["plausible"] is True
    assert state["unmatched_plausible"] is True


@pytest.mark.parametrize(
    ("loss", "status", "unmatched_plausible"),
    [
        (0.05 - 5e-13, "ambiguous", True),
        (0.05, "ambiguous", True),
        (0.05 + 5e-13, "matched", False),
    ],
)
def test_forced_unmatched_close_to_loss_tolerance(
    loss: float, status: str, unmatched_plausible: bool
) -> None:
    current = _summary([[0.0]])
    reference = _summary([[math.sqrt(8.0 * (math.log(2.0) - loss))]])

    state = compare_summaries(current, reference)["current_states"][0]

    assert state["status"] == status
    assert state["unmatched_plausible"] is unmatched_plausible


@pytest.mark.parametrize(("variance", "mean"), [(1e308, 3e154), (1.0, 1e308)])
def test_large_finite_parameters_do_not_create_false_matches(variance: float, mean: float) -> None:
    current = _summary([[0.0]], [[[variance]]])
    reference = _summary([[mean]], [[[variance]]])

    state = compare_summaries(current, reference)["current_states"][0]

    assert state["status"] == "unmatched"
    assert state["candidates"][0]["eligible"] is False
    assert state["candidates"][0]["plausible"] is False


def test_large_opposite_means_preserve_representable_distance() -> None:
    current = _summary([[1e308]], [[[1e308]]])
    reference = _summary([[-1e308]], [[[1e308]]])

    state = compare_summaries(current, reference)["current_states"][0]

    assert state["status"] == "unmatched"
    assert state["candidates"][0]["distance"] == pytest.approx(5e307)


@pytest.mark.parametrize(
    ("current", "reference", "message"),
    [
        (_summary([[0.0], [1.0]]), _summary([[0.0]]), "different k"),
        (
            _summary([[0.0, 1.0]], features=["a", "b"]),
            _summary([[0.0, 1.0]], features=["b", "a"]),
            "ordered feature_names",
        ),
    ],
)
def test_rejects_incompatible_summaries(
    current: dict[str, object], reference: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        compare_summaries(current, reference)


@pytest.mark.parametrize(
    ("covariance", "message"),
    [
        ([[1.0, 0.1], [0.0, 1.0]], "asymmetric"),
        ([[1e12, 10.0], [0.0, 1e-8]], "asymmetric"),
        ([[1.0, 2.0], [2.0, 1.0]], "positive definite"),
        ([[2.0, 2.0], [2.0, 2.0]], "positive definite"),
        ([[1.0, float("nan")], [float("nan"), 1.0]], "finite"),
        ([[1.0, math.inf], [0.0, 1.0]], "finite"),
        ([[1.0, 0.0], [-math.inf, 1.0]], "finite"),
    ],
)
def test_rejects_invalid_covariances(covariance: list[list[float]], message: str) -> None:
    current = _summary([[0.0, 0.0]], [covariance])
    reference = _summary([[0.0, 0.0]])

    with pytest.raises(ValueError, match=message):
        compare_summaries(current, reference)


def test_rejects_malformed_parameter_shapes() -> None:
    current = _summary([[0.0, 1.0]], [[[1.0]]])
    reference = _summary([[0.0, 1.0]])

    with pytest.raises(ValueError, match="state_covariances_native"):
        compare_summaries(current, reference)


def test_rejects_nonfinite_means() -> None:
    with pytest.raises(ValueError, match="must be finite"):
        compare_summaries(_summary([[0.0]]), _summary([[math.inf]]))


def test_tolerates_roundoff_sized_covariance_asymmetry() -> None:
    current = _summary([[0.0, 0.0]], [[[1.0, 0.5], [0.5 + 1e-12, 1.0]]])
    reference = _summary([[0.0, 0.0]])

    assert compare_summaries(current, reference)["current_states"][0]["status"] == "matched"


def test_historical_k4_tiny_covariance_asymmetry_matches_its_symmetric_average() -> None:
    # K4 on 2024-01-09, state 0, principal submatrix for usd_broad_log_level
    # and vix_return_geom_20obs_pct from the published Gold estimate.
    upper, lower = 1.3686036776560824e-08, 1.3686036774206677e-08
    variance_a, variance_b = 0.0014129261346994774, 0.027508314158731947
    midpoint = (upper + lower) / 2
    current = _summary([[0.0, 0.0]], [[[variance_a, upper], [lower, variance_b]]])
    symmetric = _summary([[0.0, 0.0]], [[[variance_a, midpoint], [midpoint, variance_b]]])
    reference = _summary([[0.01, -0.03]], [[[variance_a, 0.0], [0.0, variance_b]]])

    assert compare_summaries(current, reference) == compare_summaries(symmetric, reference)
    assert compare_summaries(reference, current) == compare_summaries(reference, symmetric)
    assert current["state_covariances_native"] == [[[variance_a, upper], [lower, variance_b]]]


@pytest.mark.parametrize(
    ("exponent_a", "exponent_b"), [(0, 0), (-1020, -1020), (700, 700), (1022, -1022)]
)
def test_near_zero_symmetry_allowance_scales_with_both_variances(
    exponent_a: int, exponent_b: int
) -> None:
    variance_a, variance_b = math.ldexp(1.0, exponent_a), math.ldexp(1.0, exponent_b)
    covariance_exponent = (exponent_a + exponent_b) // 2
    roundoff = math.ldexp(2 * math.ulp(1.0), covariance_exponent)
    material = math.ldexp(32 * math.ulp(1.0), covariance_exponent)
    means = [[0.0, 0.0]]
    reference = _summary(means, [[[variance_a, 0.0], [0.0, variance_b]]])
    current = _summary(means, [[[variance_a, roundoff], [-roundoff, variance_b]]])

    state = compare_summaries(current, reference)["current_states"][0]

    assert state["status"] == "matched"
    assert state["candidates"][0]["distance"] == 0.0
    with pytest.raises(ValueError, match="current covariance for state 0 is materially asymmetric"):
        compare_summaries(_summary(means, [[[variance_a, material], [0.0, variance_b]]]), reference)


def test_large_unrelated_variance_cannot_hide_material_asymmetry() -> None:
    current = _summary([[0.0] * 3], [[[1.0, 1e-12, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1e300]]])
    with pytest.raises(ValueError, match="materially asymmetric"):
        compare_summaries(current, _summary([[0.0] * 3]))


def test_overflowing_asymmetry_is_rejected_before_averaging() -> None:
    large = np.finfo(np.float64).max
    current = _summary([[0.0, 0.0]], [[[large, large], [-large, large]]])

    with np.errstate(over="raise"), pytest.raises(ValueError, match="materially asymmetric"):
        compare_summaries(current, _summary([[0.0, 0.0]]))


def test_roundoff_allowance_does_not_admit_singular_symmetric_average() -> None:
    roundoff = 2 * math.ulp(1.0)
    current = _summary(
        [[0.0] * 3], [[[1.0, 1.0, roundoff], [1.0, 1.0, 0.0], [-roundoff, 0.0, 1.0]]]
    )

    with pytest.raises(ValueError, match="not positive definite"):
        compare_summaries(current, _summary([[0.0] * 3]))


def test_feature_tuple_hash_must_match_when_present_on_both_summaries() -> None:
    current = _summary([[0.0]])
    reference = _summary([[0.0]])
    current["feature_tuple_sha256"] = "a" * 64
    reference["feature_tuple_sha256"] = "b" * 64

    with pytest.raises(ValueError, match="feature_tuple_sha256"):
        compare_summaries(current, reference)


def test_feature_tuple_hash_is_optional_on_one_summary() -> None:
    current = _summary([[0.0]])
    reference = _summary([[0.0]])
    current["feature_tuple_sha256"] = "a" * 64

    assert compare_summaries(current, reference)["current_states"][0]["status"] == "matched"


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("distance_threshold", 0.0),
        ("distance_threshold", -1.0),
        ("distance_threshold", math.inf),
        ("distance_threshold", True),
        ("distance_threshold", 10**400),
        ("ambiguity_margin", -0.01),
        ("ambiguity_margin", math.nan),
        ("ambiguity_margin", "0.05"),
    ],
)
def test_rejects_invalid_thresholds(setting: str, value: object) -> None:
    with pytest.raises(ValueError, match=setting):
        compare_summaries(_summary([[0.0]]), _summary([[0.0]]), **{setting: value})


def test_large_finite_threshold_keeps_global_ambiguity_math_finite() -> None:
    summary = _summary([[0.0], [1e155]], [[[1.0]], [[1.0]]])

    result = compare_summaries(summary, summary, distance_threshold=1e308, ambiguity_margin=0.0)

    assert [state["status"] for state in result["current_states"]] == ["matched", "matched"]
    assert result["thresholds"]["eligible_distance_exclusive"] == 1e308


@pytest.mark.parametrize("threshold", [1e16, 1e308])
@pytest.mark.parametrize(
    ("margin", "expected_status"),
    [(0.0, "matched"), (math.nextafter(0.25, 0.0), "matched"), (0.25, "ambiguous")],
)
def test_enormous_threshold_preserves_swap_loss_at_inclusive_margin(
    threshold: float, margin: float, expected_status: str
) -> None:
    summary = _summary([[0.0], [1.0], [2.0], [3.0]])

    result = compare_summaries(
        summary, summary, distance_threshold=threshold, ambiguity_margin=margin
    )

    for local_id, state in enumerate(result["current_states"]):
        assert state["status"] == expected_status
        assert state["unmatched_plausible"] is False
        assert state.get("reference_local_state_id") == (
            local_id if expected_status == "matched" else None
        )
        assert state["candidates"][local_id]["plausible"] is True
        neighbor = local_id + 1 if local_id < 3 else local_id - 1
        assert state["candidates"][neighbor]["distance"] == 0.125
        assert state["candidates"][neighbor]["plausible"] is (expected_status == "ambiguous")


def test_tiny_positive_threshold_with_zero_margin_can_resolve_an_exact_match() -> None:
    summary = _summary([[0.0]])

    result = compare_summaries(
        summary, summary, distance_threshold=math.ulp(0.0), ambiguity_margin=0.0
    )

    assert result["current_states"][0]["status"] == "matched"


def test_tiny_partial_assignment_matches_exhaustive_forcing_oracle() -> None:
    # Rows 0 and 1 compete for references 0 and 1. Row 2 has no eligible edge.
    current = _summary([[0.0], [0.2], [3.0]])
    reference = _summary([[0.1], [-0.1], [10.0]])
    result = compare_summaries(current, reference)
    states = result["current_states"]
    gains = {
        (row, ref): math.log(2.0) - (mean[0] - ref_mean[0]) ** 2 / 8
        for row, mean in enumerate(current["state_means_native"])
        for ref, ref_mean in enumerate(reference["state_means_native"])
    }
    gains = {edge: gain for edge, gain in gains.items() if gain > 0.0}
    k = len(states)

    def assignments(row: int = 0, used: frozenset[int] = frozenset()):
        if row == k:
            yield ()
            return
        yield from ((None, *tail) for tail in assignments(row + 1, used))
        for reference_id in range(k):
            if reference_id in used or (row, reference_id) not in gains:
                continue
            yield from (
                ((reference_id, *tail)) for tail in assignments(row + 1, used | {reference_id})
            )

    all_assignments = list(assignments())

    def gain(assignment: tuple[int | None, ...]) -> float:
        return sum(
            gains[(row, reference_id)]
            for row, reference_id in enumerate(assignment)
            if reference_id is not None
        )

    optimum = max(map(gain, all_assignments))
    for row, state in enumerate(states):
        eligible_ids = {
            reference_id for candidate_row, reference_id in gains if candidate_row == row
        }
        forced_options: list[int | None] = [*sorted(eligible_ids), None]
        for forced in forced_options:
            constrained = [
                assignment for assignment in all_assignments if assignment[row] == forced
            ]
            plausible = optimum - max(map(gain, constrained)) <= 0.05
            if forced is None:
                assert state["unmatched_plausible"] is plausible
            else:
                candidates = {
                    item["reference_local_state_id"]: item for item in state["candidates"]
                }
                assert candidates[forced]["plausible"] is plausible

    assert states[2]["status"] == "unmatched"
