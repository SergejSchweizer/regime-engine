from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from itertools import permutations
from pathlib import Path

import pandas as pd
import pytest

from regime_engine.identity_policy import IdentityPolicyRegistry, feature_tuple_sha256
from regime_engine.retrospective_identity import map_retrospective_identity
from regime_engine.state_identity import map_state_identity

TARGET_DIGEST = "a" * 64
SNAPSHOT = "retrospective_current_snapshot"


@pytest.fixture(scope="module")
def registry():
    path = Path(__file__).resolve().parents[1] / "data/regime_identity_policy_v1.json"
    return IdentityPolicyRegistry.load(path, verifier=lambda _: True)


def _summary(epoch, *, order=None, means=None, reference=False):
    k = epoch.k
    dimensions = len(epoch.features)
    order = tuple(range(k)) if order is None else order
    means = tuple(10.0 * i for i in range(k)) if means is None else means
    probabilities = [0.8 if i == 2 else 0.2 / (k - 1) for i in order]
    as_of = (
        (epoch.reference_cutoff_utc.date() - timedelta(days=1)).isoformat()
        if reference
        else "2022-01-04"
    )
    covariance = [[float(i == j) for j in range(dimensions)] for i in range(dimensions)]
    return {
        "k": k,
        "feature_names": list(epoch.features),
        "feature_tuple_sha256": epoch.feature_tuple_sha256,
        "estimate_id": epoch.reference_estimate_id if reference else "historical-target",
        "gold_estimate_manifest_sha256": epoch.manifest_sha256 if reference else TARGET_DIGEST,
        "source_vintage_mode": SNAPSHOT,
        "as_of_date": as_of,
        "observations": k,
        "first_observation_utc": "2020-01-01T00:00:00Z",
        "last_observation_utc": "2021-12-31T00:00:00Z",
        "latest_available_at_utc": f"{as_of}T23:59:59.999999999Z",
        "state_means_native": [[means[i], *([0.0] * (dimensions - 1))] for i in order],
        "state_covariances_native": [deepcopy(covariance) for _ in order],
        "latest_filtered_probabilities": probabilities,
        "latest_selected_state": order.index(2),
    }


def _history(summary):
    k = summary["k"]
    observed = pd.date_range(
        summary["first_observation_utc"], summary["last_observation_utc"], periods=k
    )
    return pd.DataFrame(
        {
            "timestamp_m1": observed,
            "available_at_utc": [*observed[:-1], pd.Timestamp(summary["latest_available_at_utc"])],
            "selected_state": [summary["latest_selected_state"]] * k,
            **{
                f"filtered_probability_state_{i}": [probability] * k
                for i, probability in enumerate(summary["latest_filtered_probabilities"])
            },
        }
    )


def _map(target, epoch, reference, *, current_inference=None, reference_inference=None):
    return map_retrospective_identity(
        target,
        epoch,
        reference,
        current_inference=_history(target) if current_inference is None else current_inference,
        reference_inference=_history(reference)
        if reference_inference is None
        else reference_inference,
    )


@pytest.fixture
def case(registry):
    (epoch,) = registry.epochs_by_k[4]
    return _summary(epoch), epoch, _summary(epoch, reference=True)


@pytest.mark.parametrize("k", [4, 5])
def test_all_local_permutations_preserve_canonical_case_and_provenance(registry, k):
    (epoch,) = registry.epochs_by_k[k]
    reference = _summary(epoch, reference=True)
    original_reference = deepcopy(reference)
    for order in permutations(range(k)):
        target = _summary(epoch, order=order)
        target["state_identity"] = map_state_identity(
            target, registry.resolve(k, "2022-01-05T00:00:00Z")
        )
        original_target = deepcopy(target)
        target_history = _history(target)
        reference_history = _history(reference)
        original_target_history = target_history.copy(deep=True)
        original_reference_history = reference_history.copy(deep=True)
        result = _map(
            target,
            epoch,
            reference,
            current_inference=target_history,
            reference_inference=reference_history,
        )

        assert result["retrospective"] is True
        assert result["source_vintage_mode"] == SNAPSHOT
        assert result["k"] == k
        assert result["feature_tuple_sha256"] == epoch.feature_tuple_sha256
        assert result["target"] == {
            "cutoff_utc": "2022-01-05T00:00:00+00:00",
            "manifest_sha256": TARGET_DIGEST,
        }
        assert result["policy"] == {
            "namespace": f"k{k}",
            "policy_id": epoch.policy_id,
            "effective_cutoff_utc": epoch.effective_cutoff_utc.isoformat(),
            "effective_digest": epoch.effective_digest,
            "thresholds": {
                "eligible_distance_exclusive": epoch.distance_threshold,
                "plausibility_loss_inclusive": epoch.ambiguity_margin,
            },
        }
        assert result["reference"] == {
            "cutoff_utc": "2023-11-29T00:00:00+00:00",
            "available_at_utc": "2026-11-29T15:17:24.725578+00:00",
            "manifest_sha256": epoch.manifest_sha256,
        }
        assert result["latest_selected_local_state_id"] == order.index(2)
        assert result["latest_selected_stable_id"] == epoch.stable_ids[2]
        assert result["latest_selected_label"] == epoch.labels[2]
        for local_id, (state, ref_id) in enumerate(zip(result["states"], order, strict=True)):
            assert state["current_local_state_id"] == local_id
            assert state["reference_local_state_id"] == ref_id
            assert state["stable_id"] == epoch.stable_ids[ref_id]
            assert state["label"] == epoch.labels[ref_id]
            assert state["status"] == "matched"
            assert state["reason"] == "unique_plausible_assignment"
            assert state["distance"] == 0.0
            assert (
                state["latest_filtered_probability"]
                == target["latest_filtered_probabilities"][local_id]
            )
            assert state["candidates"][ref_id]["plausible"] is True
        serialized = json.dumps(result, allow_nan=False)
        assert all(key not in serialized for key in ("estimate_id", "record_sha", "state_identity"))
        assert _map(target, epoch, reference) == result
        assert target == original_target
        pd.testing.assert_frame_equal(target_history, original_target_history)
        pd.testing.assert_frame_equal(reference_history, original_reference_history)
    assert reference == original_reference


@pytest.mark.parametrize("k", [4, 5])
def test_reference_self_maps_and_future_policy_stays_out_of_prospective_identity(registry, k):
    (epoch,) = registry.epochs_by_k[k]
    reference = _summary(epoch, reference=True)
    assert registry.resolve(k, epoch.reference_cutoff_utc) is None
    with pytest.raises(ValueError, match="not effective"):
        map_state_identity(reference, epoch, reference)
    result = _map(reference, epoch, reference)
    assert [state["label"] for state in result["states"]] == list(epoch.labels)
    assert result["target"]["manifest_sha256"] == result["reference"]["manifest_sha256"]
    assert result["target"]["cutoff_utc"] < result["reference"]["available_at_utc"]
    assert map_state_identity(reference, None)["latest_selected_label"] is None


@pytest.mark.parametrize("k", [4, 5])
@pytest.mark.parametrize(
    ("means", "status", "reason", "eligible", "plausible"),
    [
        ((0.0, 0.0), "ambiguous", "multiple_plausible_assignments", True, True),
        ((0.0, 1.0), "unmatched", "no_plausible_reference", True, False),
        ((0.0, 5.0), "unmatched", "no_eligible_reference", False, False),
    ],
)
def test_unresolved_selected_state_gets_literal_unknown(
    registry, k, means, status, reason, eligible, plausible
):
    (epoch,) = registry.epochs_by_k[k]
    reference = _summary(epoch, reference=True)
    target = _summary(epoch, means=(*means, *(10.0 * i for i in range(2, k))))
    target["latest_selected_state"] = 1
    target["latest_filtered_probabilities"] = [float(i == 1) for i in range(k)]

    result = _map(target, epoch, reference)

    assert result["latest_selected_local_state_id"] == 1
    assert result["latest_selected_label"] == "Unknown"
    assert result["latest_selected_stable_id"] is None
    state = result["states"][1]
    assert state["label"] == "Unknown"
    assert state["status"] == status
    assert state["reason"] == reason
    assert state["stable_id"] is state["reference_local_state_id"] is state["distance"] is None
    assert state["unmatched_plausible"] is True
    assert state["candidates"][0]["eligible"] is eligible
    assert state["candidates"][0]["plausible"] is plausible
    assert [item["label"] for item in result["states"][2:]] == list(epoch.labels[2:])


@pytest.mark.parametrize(
    ("role", "field", "value", "message"),
    [
        ("target", "k", True, "summary k"),
        ("target", "k", 5, "target K"),
        ("target", "source_vintage_mode", "historical_pit", "revised current snapshot"),
        ("target", "as_of_date", "20220104", "YYYY-MM-DD"),
        ("target", "gold_estimate_manifest_sha256", "A" * 64, "target manifest"),
        ("target", "gold_estimate_manifest_sha256", None, "target manifest"),
        ("target", "gold_estimate_manifest_sha256", "a" * 63, "target manifest"),
        ("target", "feature_tuple_sha256", "0" * 64, "feature_tuple_sha256"),
        ("target", "observations", 3, "observations"),
        ("target", "observations", True, "observations"),
        ("target", "first_observation_utc", "2021-01-01", "timezone-aware timestamp"),
        ("target", "first_observation_utc", "2020-01-01T00:00:00+00:60", "timezone-aware"),
        ("target", "last_observation_utc", "2022-01-05T00:00:00Z", "exclusive cutoff"),
        ("target", "latest_available_at_utc", "2021-12-30T00:00:00Z", "inference bound"),
        ("target", "latest_filtered_probabilities", [1.0, 0.0], "normalized probabilities"),
        ("target", "latest_filtered_probabilities", [True, 0.0, 0.0, 0.0], "numeric probabilities"),
        ("target", "latest_filtered_probabilities", ["1", 0.0, 0.0, 0.0], "numeric probabilities"),
        ("target", "latest_selected_state", 0, "local probability argmax"),
        ("target", "state_means_native", [], "state_means_native must have shape"),
        ("reference", "feature_tuple_sha256", "", "feature_tuple_sha256"),
        ("reference", "gold_estimate_manifest_sha256", "0" * 64, "reference manifest SHA256"),
        ("reference", "gold_estimate_manifest_sha256", "", "reference manifest"),
        ("reference", "as_of_date", "2024-01-02", "reference cutoff"),
        ("reference", "estimate_id", "other-anchor", "estimate_id differs"),
        ("reference", "latest_available_at_utc", "2023-11-28T23:59:59", "timezone-aware"),
        ("reference", "state_covariances_native", [], "state_covariances_native must have shape"),
    ],
)
def test_rejects_invalid_summary_metadata_arrays_and_counts(case, role, field, value, message):
    target, epoch, reference = case
    target_history, reference_history = _history(target), _history(reference)
    (target if role == "target" else reference)[field] = value
    with pytest.raises(ValueError, match=message):
        _map(
            target,
            epoch,
            reference,
            current_inference=target_history,
            reference_inference=reference_history,
        )


def test_rejects_reordered_feature_tuple_with_valid_hash(case):
    target, epoch, reference = case
    target["feature_names"].reverse()
    target["feature_tuple_sha256"] = feature_tuple_sha256(target["feature_names"])
    with pytest.raises(ValueError, match="ordered feature_names"):
        _map(target, epoch, reference)


def test_rejects_conflicting_target_manifest_provenance(case):
    target, epoch, reference = case
    target["gold_estimate_manifest_sha256"] = reference["gold_estimate_manifest_sha256"]
    with pytest.raises(ValueError, match="inconsistent manifest provenance"):
        _map(target, epoch, reference)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("effective_digest", "b" * 63, "effective_digest"),
        ("manifest_sha256", None, "policy reference manifest"),
        ("distance_threshold", float("nan"), "distance_threshold"),
        ("reference_available_at_utc", datetime(2026, 11, 29), "timezone-aware UTC"),
        (
            "reference_available_at_utc",
            datetime(2026, 11, 29, tzinfo=timezone(timedelta(hours=1))),
            "timezone-aware UTC",
        ),
        ("reference_available_at_utc", datetime(2023, 1, 1, tzinfo=UTC), "out of order"),
        ("stable_ids", ("first",), "K stable IDs and labels"),
        ("stable_ids", ("first",) * 4, "one-to-one"),
        ("labels", ("First", "FIRST", "Third", "Fourth"), "one-to-one"),
        ("labels", ("First", "Second", "Third", "unknown"), "reserved"),
    ],
)
def test_rejects_invalid_epoch_mapping_timestamps_and_digests(case, field, value, message):
    target, epoch, reference = case
    with pytest.raises(ValueError, match=message):
        _map(target, replace(epoch, **{field: value}), reference)


def test_first_local_argmax_is_used_on_probability_ties(case):
    target, epoch, reference = case
    target["latest_filtered_probabilities"] = [0.5, 0.0, 0.5, 0.0]
    target["latest_selected_state"] = 0
    result = _map(target, epoch, reference)
    assert result["latest_selected_local_state_id"] == 0
    assert result["latest_selected_label"] == epoch.labels[0]


def test_pinned_distance_threshold_controls_eligibility(case):
    _, epoch, reference = case
    target = _summary(epoch, means=((8 * 0.695) ** 0.5, 10.0, 20.0, 30.0))
    candidate = _map(target, epoch, reference)["states"][0]["candidates"][0]
    assert candidate["distance"] == pytest.approx(0.695)
    assert candidate["eligible"] is True


@pytest.mark.parametrize("role", ["target", "reference"])
@pytest.mark.parametrize("wrong_argmax", [False, True])
def test_binds_summary_latest_signal_to_verified_history(case, role, wrong_argmax):
    target, epoch, reference = case
    target_history, reference_history = _history(target), _history(reference)
    summary = target if role == "target" else reference
    summary["latest_filtered_probabilities"] = [0.0, 0.0, 1.0, 0.0]
    if wrong_argmax:
        summary.update(latest_filtered_probabilities=[1.0, 0.0, 0.0, 0.0], latest_selected_state=0)
    with pytest.raises(ValueError, match=rf"{role} summary latest signal"):
        _map(
            target,
            epoch,
            reference,
            current_inference=target_history,
            reference_inference=reference_history,
        )


@pytest.mark.parametrize("role", ["target", "reference"])
@pytest.mark.parametrize(
    "field", ["first_observation_utc", "last_observation_utc", "latest_available_at_utc"]
)
def test_requires_every_summary_bound(case, role, field):
    target, epoch, reference = case
    target_history, reference_history = _history(target), _history(reference)
    del (target if role == "target" else reference)[field]
    with pytest.raises(ValueError, match=rf"{role} {field}"):
        _map(
            target,
            epoch,
            reference,
            current_inference=target_history,
            reference_inference=reference_history,
        )


@pytest.mark.parametrize("role", ["target", "reference"])
@pytest.mark.parametrize("column", ["timestamp_m1", "available_at_utc"])
def test_every_history_timestamp_must_precede_its_own_cutoff(case, role, column):
    target, epoch, reference = case
    target_history, reference_history = _history(target), _history(reference)
    if role == "target":
        target_history.loc[0, column] = pd.Timestamp("2022-01-05T00:00:00Z")
    else:
        reference_history.loc[0, column] = pd.Timestamp(epoch.reference_cutoff_utc)
    with pytest.raises(ValueError, match=rf"{role} inference {column}.*exclusive cutoff"):
        _map(
            target,
            epoch,
            reference,
            current_inference=target_history,
            reference_inference=reference_history,
        )


def test_compares_summary_bounds_at_nanosecond_precision(case):
    target, epoch, reference = case
    history = _history(target)
    target["latest_available_at_utc"] = "2022-01-05T00:59:59.999999999+01:00"
    assert _map(target, epoch, reference, current_inference=history)["retrospective"]
    target["latest_available_at_utc"] = "2022-01-05T00:59:59.999999998+01:00"
    with pytest.raises(ValueError, match="latest_available_at_utc differs"):
        _map(target, epoch, reference, current_inference=history)


def test_rejects_availability_one_nanosecond_before_observation(case):
    target, epoch, reference = case
    history = _history(target)
    history["timestamp_m1"] = history["timestamp_m1"].map(lambda value: value.isoformat())
    history["available_at_utc"] = history["available_at_utc"].map(lambda value: value.isoformat())
    history.loc[0, "timestamp_m1"] = "2020-01-01T00:00:00.000000002Z"
    history.loc[0, "available_at_utc"] = "2020-01-01T00:00:00.000000001Z"
    target["first_observation_utc"] = history.loc[0, "timestamp_m1"]
    with pytest.raises(ValueError, match="availability precedes its observation"):
        _map(target, epoch, reference, current_inference=history)


@pytest.mark.parametrize("role", ["target", "reference"])
@pytest.mark.parametrize("field", ["state_means_native", "state_covariances_native"])
@pytest.mark.parametrize("value", [True, "1", 1j])
def test_rejects_values_that_are_not_real_native_numbers(case, role, field, value):
    target, epoch, reference = case
    summary = target if role == "target" else reference
    vector = summary[field][0] if field == "state_means_native" else summary[field][0][0]
    vector[0] = value
    with pytest.raises(ValueError, match=rf"{role} {field}.*real numeric values"):
        _map(target, epoch, reference)


def test_checks_inference_shape_and_optional_summary_count(case):
    target, epoch, reference = case
    history = _history(target)
    del target["observations"]
    assert _map(target, epoch, reference, current_inference=history)["retrospective"]
    with pytest.raises(ValueError, match="required K-state columns"):
        _map(target, epoch, reference, current_inference=history.drop(columns="selected_state"))
    target["observations"] = epoch.k + 1
    with pytest.raises(ValueError, match="observations must match"):
        _map(target, epoch, reference, current_inference=history)
