from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from itertools import permutations
from pathlib import Path
from types import MappingProxyType

import pytest

import regime_engine.medallion as medallion
from regime_engine.identity_policy import (
    IdentityEpoch,
    IdentityPolicyRegistry,
    feature_tuple_sha256,
    gold_reference_verifier,
)
from regime_engine.policy import load_feature_policy
from regime_engine.state_identity import map_state_identity

FEATURES = ("volatility", "currency")
FEATURE_HASH = feature_tuple_sha256(FEATURES)
MANIFEST_HASH = "a" * 64
BASE_MEANS = (0.0, 10.0, 20.0, 30.0)


@pytest.fixture
def epoch() -> IdentityEpoch:
    ids = ("low", "moderate", "elevated", "high")
    return IdentityEpoch(
        k=4,
        namespace="k4",
        policy_id="first",
        effective_cutoff_utc=datetime(2025, 1, 8, tzinfo=UTC),
        reference_estimate_id="anchor",
        manifest_sha256=MANIFEST_HASH,
        reference_cutoff_utc=datetime(2025, 1, 1, tzinfo=UTC),
        reference_available_at_utc=datetime(2025, 1, 1, 1, tzinfo=UTC),
        features=FEATURES,
        feature_tuple_sha256=FEATURE_HASH,
        reviewed_at_utc=datetime(2025, 1, 1, 2, tzinfo=UTC),
        approved_at_utc=datetime(2025, 1, 1, 3, tzinfo=UTC),
        distance_threshold=0.7,
        ambiguity_margin=0.05,
        stable_ids=ids,
        labels=tuple(f"{word.capitalize()} volatility" for word in ids),
        feature_profiles=MappingProxyType({word: f"Measured {word} volatility" for word in ids}),
        effective_digest="b" * 64,
    )


def _summary(means=BASE_MEANS, *, as_of_date="2025-01-07", probabilities=(0.1, 0.2, 0.6, 0.1)):
    return {
        "k": len(means),
        "as_of_date": as_of_date,
        "feature_names": list(FEATURES),
        "feature_tuple_sha256": FEATURE_HASH,
        "state_means_native": [[mean, 0.0] for mean in means],
        "state_covariances_native": [[[1.0, 0.0], [0.0, 1.0]] for _ in means],
        "latest_filtered_probabilities": list(probabilities),
        "latest_selected_state": max(range(len(probabilities)), key=probabilities.__getitem__),
    }


@pytest.fixture
def reference():
    return {
        **_summary(as_of_date="2024-12-31"),
        "estimate_id": "anchor",
        "gold_estimate_manifest_sha256": MANIFEST_HASH,
    }


def test_mapping_is_permutation_equivariant_and_does_not_mutate_inputs(epoch, reference) -> None:
    probabilities = (0.1, 0.2, 0.6, 0.1)
    original_reference = deepcopy(reference)
    for order in permutations(range(4)):
        current = _summary(
            [BASE_MEANS[i] for i in order], probabilities=[probabilities[i] for i in order]
        )
        original_current = deepcopy(current)
        result = map_state_identity(current, epoch, reference)
        assert result["latest_selected_local_state_id"] == order.index(2)
        assert result["latest_selected_stable_id"] == "elevated"
        assert result["latest_selected_label"] == "Elevated volatility"
        assert result["policy"]["effective_digest"] == epoch.effective_digest
        assert result["reference"]["manifest_sha256"] == MANIFEST_HASH
        assert result["cutoff_utc"] == "2025-01-08T00:00:00+00:00"
        for local_id, (state, anchor_id) in enumerate(zip(result["states"], order, strict=True)):
            assert state["current_local_state_id"] == local_id
            assert state["reference_local_state_id"] == anchor_id
            assert state["stable_id"] == epoch.stable_ids[anchor_id]
            assert state["label"] == epoch.labels[anchor_id]
            assert state["latest_filtered_probability"] == probabilities[anchor_id]
            assert state["status"] == "matched"
            assert state["distance"] == 0.0
        assert map_state_identity(current, epoch, reference) == result
        json.dumps(result, allow_nan=False)
        assert current == original_current
    assert reference == original_reference


def test_no_applicable_policy_preserves_local_posterior_argmax_and_returns_null_ids() -> None:
    current = _summary(as_of_date="2024-12-24", probabilities=(0.45, 0.45, 0.05, 0.05))
    result = map_state_identity(current, None)

    assert result["latest_selected_local_state_id"] == 0
    assert result["latest_selected_stable_id"] is result["latest_selected_label"] is None
    assert result["policy"] is result["reference"] is None
    for state in result["states"]:
        assert state["status"] == state["reason"] == "no_applicable_policy"
        assert state["stable_id"] is state["label"] is state["distance"] is None
        assert state["candidates"] == []


def test_assignment_ties_are_ambiguous_even_for_high_posterior(epoch, reference) -> None:
    current = _summary((0.0, 0.0, 20.0, 30.0), probabilities=(0.9, 0.04, 0.03, 0.03))
    result = map_state_identity(current, replace(epoch, ambiguity_margin=0.0), reference)

    assert result["latest_selected_local_state_id"] == 0
    assert result["latest_selected_stable_id"] is result["latest_selected_label"] is None
    for state in result["states"][:2]:
        assert state["status"] == "ambiguous"
        assert state["reason"] == "multiple_plausible_assignments"
        assert state["stable_id"] is state["label"] is state["distance"] is None
        assert state["unmatched_plausible"]
        assert state["candidates"][0] == {
            "reference_local_state_id": 0,
            "distance": 0.0,
            "eligible": True,
            "plausible": True,
        }
    assert [state["status"] for state in result["states"][2:]] == ["matched", "matched"]


def test_competing_rows_use_policy_ambiguity_margin(epoch, reference) -> None:
    current = _summary((0.0, 1.0, 20.0, 30.0))
    narrow = map_state_identity(current, epoch, reference)["states"]
    wide = map_state_identity(current, replace(epoch, ambiguity_margin=0.125), reference)["states"]

    assert narrow[0]["stable_id"] == "low"
    assert narrow[1]["status"] == "unmatched"
    assert narrow[1]["reason"] == "no_plausible_reference"
    assert narrow[1]["candidates"][0]["eligible"] is True
    assert narrow[1]["candidates"][0]["plausible"] is False
    assert [state["status"] for state in wide[:2]] == ["ambiguous", "ambiguous"]


def test_gradual_drift_and_skipped_weeks_always_compare_to_fixed_anchor(epoch, reference) -> None:
    later = _summary((3.0, 10.0, 20.0, 30.0), as_of_date="2025-02-11")
    direct = map_state_identity(later, epoch, reference)
    assert direct["states"][0]["status"] == "unmatched"
    assert direct["states"][0]["reason"] == "no_eligible_reference"
    assert direct["states"][0]["candidates"][0]["distance"] == 1.125

    for displacement, period in [(1.0, "2025-01-07"), (2.0, "2025-01-14")]:
        earlier = _summary((displacement, 10.0, 20.0, 30.0), as_of_date=period)
        assert map_state_identity(earlier, epoch, reference)["states"][0]["stable_id"] == "low"
    assert map_state_identity(later, epoch, reference) == direct


def test_policy_distance_threshold_is_exclusive(epoch, reference) -> None:
    current = _summary((1.0, 10.0, 20.0, 30.0))
    boundary = map_state_identity(current, replace(epoch, distance_threshold=0.125), reference)
    above = map_state_identity(current, replace(epoch, distance_threshold=0.25), reference)

    assert boundary["states"][0]["status"] == "unmatched"
    assert boundary["states"][0]["candidates"][0]["distance"] == 0.125
    assert boundary["states"][0]["candidates"][0]["eligible"] is False
    assert above["states"][0]["stable_id"] == "low"
    assert above["states"][0]["distance"] == 0.125


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"k": 5}, "current k"),
        ({"feature_tuple_sha256": None}, "feature_tuple_sha256"),
        ({"feature_tuple_sha256": "0" * 64}, "feature_tuple_sha256"),
        (
            {
                "feature_names": list(reversed(FEATURES)),
                "feature_tuple_sha256": feature_tuple_sha256(tuple(reversed(FEATURES))),
            },
            "ordered feature_names",
        ),
        ({"as_of_date": "invalid"}, "as_of_date"),
        ({"as_of_date": "2024-12-31"}, "not effective"),
        ({"latest_filtered_probabilities": [1.0]}, "normalized probabilities"),
        ({"latest_filtered_probabilities": [0.0, 0.4, float("nan"), 0.6]}, "normalized"),
        ({"latest_selected_state": 1}, "local probability argmax"),
        ({"state_covariances_native": [[[1.0, 1.0], [1.0, 1.0]]] * 4}, "positive definite"),
    ],
)
def test_rejects_invalid_current_summaries(epoch, reference, changes, message) -> None:
    with pytest.raises(ValueError, match=message):
        map_state_identity({**_summary(), **changes}, epoch, reference)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"k": 5}, "reference k"),
        ({"estimate_id": "previous-week"}, "reference estimate_id"),
        ({"gold_estimate_manifest_sha256": None}, "reference manifest SHA256"),
        ({"gold_estimate_manifest_sha256": "0" * 64}, "reference manifest SHA256"),
        ({"as_of_date": "2025-01-14"}, "reference cutoff"),
        ({"feature_tuple_sha256": None}, "reference feature_tuple_sha256"),
        (
            {
                "feature_names": list(reversed(FEATURES)),
                "feature_tuple_sha256": feature_tuple_sha256(tuple(reversed(FEATURES))),
            },
            "reference k, ordered feature_names",
        ),
        ({"state_covariances_native": [[[1.0, 1.0], [1.0, 1.0]]] * 4}, "positive definite"),
    ],
)
def test_rejects_invalid_or_wrong_fixed_reference(epoch, reference, changes, message) -> None:
    with pytest.raises(ValueError, match=message):
        map_state_identity(_summary(), epoch, {**reference, **changes})


@pytest.mark.parametrize("field", ["latest_available_at_utc", "last_observation_utc"])
@pytest.mark.parametrize("role", ["current", "reference"])
@pytest.mark.parametrize("offset", [timedelta(), timedelta(microseconds=1)])
def test_summary_timestamps_must_precede_their_own_cutoff(epoch, reference, field, role, offset):
    current = _summary()
    summary, cutoff = (
        (current, epoch.effective_cutoff_utc)
        if role == "current"
        else (reference, epoch.reference_cutoff_utc)
    )
    summary[field] = (cutoff + offset).astimezone(timezone(timedelta(hours=-5))).isoformat()

    with pytest.raises(ValueError, match=rf"{role} {field} must precede its exclusive cutoff"):
        map_state_identity(current, epoch, reference)


@pytest.mark.parametrize("field", ["latest_available_at_utc", "last_observation_utc"])
@pytest.mark.parametrize("role", ["current", "reference"])
@pytest.mark.parametrize("value", ["invalid", "2024-12-31T23:59:59", None])
def test_summary_timestamps_require_valid_timezone_aware_values(
    epoch, reference, field, role, value
):
    current = _summary()
    summary = current if role == "current" else reference
    summary[field] = value

    with pytest.raises(ValueError, match=rf"{role} {field} must be a timezone-aware timestamp"):
        map_state_identity(current, epoch, reference)


def test_timestamps_before_cutoff_accept_utc_and_equivalent_offsets(epoch, reference) -> None:
    current = {
        **_summary(),
        "latest_available_at_utc": "2025-01-08T00:59:59.999999999+01:00",
        "last_observation_utc": datetime(2025, 1, 7, 23, 59, 59, tzinfo=UTC),
    }
    reference.update(
        latest_available_at_utc="2024-12-31T23:59:59.999999999Z",
        last_observation_utc="2025-01-01T00:59:59+01:00",
    )

    assert map_state_identity(current, epoch, reference)["latest_selected_stable_id"] == "elevated"


def test_current_cutoff_is_validated_without_an_applicable_policy() -> None:
    current = {**_summary(), "latest_available_at_utc": "2025-01-08T00:00:00Z"}

    with pytest.raises(ValueError, match="current latest_available_at_utc.*exclusive cutoff"):
        map_state_identity(current, None)


def test_supplied_reference_cutoff_is_validated_without_an_applicable_policy(reference) -> None:
    reference["last_observation_utc"] = "2025-01-01T00:00:00Z"

    with pytest.raises(ValueError, match="reference last_observation_utc.*exclusive cutoff"):
        map_state_identity(_summary(), None, reference)


def test_active_policy_requires_reference(epoch) -> None:
    with pytest.raises(ValueError, match="upstream-verified reference"):
        map_state_identity(_summary(), epoch)


@pytest.mark.parametrize("k", [4, 5])
def test_maps_epoch_resolved_from_bound_policy_and_verified_reference(k, tmp_path, monkeypatch):
    pinned = load_feature_policy(
        Path(__file__).resolve().parents[1] / "data/engine_eval_feature_policy_v1.json"
    ).feature_sets[k]
    dimension = len(pinned.features)
    covariance = [[float(i == j) for j in range(dimension)] for i in range(dimension)]
    anchor = {
        "k": k,
        "as_of_date": "2024-12-31",
        "estimate_id": "anchor",
        "gold_estimate_manifest_sha256": MANIFEST_HASH,
        "feature_names": list(pinned.features),
        "feature_tuple_sha256": pinned.feature_tuple_sha256,
        "state_means_native": [[10.0 * i] + [0.0] * (dimension - 1) for i in range(k)],
        "state_covariances_native": [covariance] * k,
    }
    monkeypatch.setattr(
        medallion,
        "estimate_manifest_reference",
        lambda *_: {"gold_estimate_manifest_sha256": MANIFEST_HASH},
    )
    monkeypatch.setattr(medallion, "load_verified_model_estimate", lambda *_: (anchor, None))
    row = {
        "k": k,
        "namespace": f"k{k}",
        "policy_id": "test_policy",
        "effective_cutoff_utc": "2025-01-08T00:00:00Z",
        "reviewed_at_utc": "2025-01-01T02:00:00Z",
        "approved_at_utc": "2025-01-01T03:00:00Z",
        "reference": {
            "estimate_id": anchor["estimate_id"],
            "manifest_sha256": MANIFEST_HASH,
            "cutoff_utc": "2025-01-01T00:00:00Z",
            "available_at_utc": "2025-01-01T01:00:00Z",
            "features": anchor["feature_names"],
            "feature_tuple_sha256": anchor["feature_tuple_sha256"],
        },
        "matching_thresholds": {"distance": 0.7, "ambiguity_margin": 0.05},
        "identities": [
            {
                "stable_id": f"anchor_{i}",
                "label": f"Measured profile {i}",
                "feature_profile": f"Profile from reviewed features for state {i}.",
            }
            for i in range(k)
        ],
    }
    registry = IdentityPolicyRegistry.from_document(
        {"schema_version": "regime-identity-policy.v1", "epochs": [row]},
        verifier=gold_reference_verifier(tmp_path),
    )
    resolved = registry.resolve(k, row["effective_cutoff_utc"])
    assert resolved is not None
    current = {
        **anchor,
        "as_of_date": "2025-01-07",
        "state_means_native": list(reversed(anchor["state_means_native"])),
        "latest_filtered_probabilities": [1.0] + [0.0] * (k - 1),
    }

    result = map_state_identity(current, resolved, anchor)

    assert result["policy"]["namespace"] == f"k{k}"
    assert result["latest_selected_stable_id"] == f"anchor_{k - 1}"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("reference_available_at_utc", datetime(2025, 1, 9, tzinfo=UTC)),
        ("reference_available_at_utc", datetime(2024, 12, 31, tzinfo=UTC)),
        ("reviewed_at_utc", datetime(2025, 1, 1, tzinfo=UTC)),
        ("approved_at_utc", datetime(2025, 1, 8, tzinfo=UTC)),
        ("approved_at_utc", datetime(2025, 1, 9, tzinfo=UTC)),
    ],
)
def test_rejects_invalid_epoch_chronology(epoch, reference, field, value) -> None:
    current = _summary(as_of_date="2025-01-14")
    with pytest.raises(ValueError, match="out of order"):
        map_state_identity(current, replace(epoch, **{field: value}), reference)
