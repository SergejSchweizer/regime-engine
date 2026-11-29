"""Build a hindsight label overlay for revised current-snapshot estimates."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from functools import partial
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd

from .identity_policy import IdentityEpoch
from .state_identity import _latest_probabilities, _summary_identity
from .state_matching import compare_summaries

_SOURCE_VINTAGE_MODE = "retrospective_current_snapshot"
_UNKNOWN = "Unknown"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_ESTIMATE_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_STABLE_ID = re.compile(r"[a-z][a-z0-9_]{0,63}")
_TIMESTAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,9})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)


def _manifest_digest(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase SHA256 hex digest")
    return value


def _summary_provenance(
    summary: Mapping[str, Any], epoch: IdentityEpoch, role: str
) -> tuple[datetime, str, str]:
    k, features, feature_hash, cutoff = _summary_identity(summary, role)
    if (k, features, feature_hash) != (epoch.k, epoch.features, epoch.feature_tuple_sha256):
        raise ValueError(
            f"{role} K, ordered feature_names, or feature_tuple_sha256 differs from policy"
        )
    as_of_date = summary["as_of_date"]
    if isinstance(as_of_date, str) and as_of_date != date.fromisoformat(as_of_date).isoformat():
        raise ValueError(f"{role} as_of_date must use YYYY-MM-DD")
    if summary.get("source_vintage_mode") != _SOURCE_VINTAGE_MODE:
        raise ValueError(f"{role} source_vintage_mode must identify a revised current snapshot")

    estimate_id = summary.get("estimate_id")
    if not isinstance(estimate_id, str) or not _ESTIMATE_ID.fullmatch(estimate_id):
        raise ValueError(f"{role} estimate_id is invalid")
    digest = _manifest_digest(summary.get("gold_estimate_manifest_sha256"), f"{role} manifest")
    return cutoff, digest, estimate_id


def _timestamp(value: Any, field: str) -> pd.Timestamp:
    try:
        if isinstance(value, datetime) or (isinstance(value, str) and _TIMESTAMP.fullmatch(value)):
            parsed = pd.Timestamp(value)
            if not pd.isna(parsed) and parsed.utcoffset() is not None:
                return parsed.tz_convert("UTC")
    except ValueError, OverflowError:
        pass
    raise ValueError(f"{field} must be an ISO-8601 timezone-aware timestamp")


def _verify_summary_history(
    summary: Mapping[str, Any],
    inference: pd.DataFrame,
    k: int,
    cutoff: datetime,
    role: str,
) -> tuple[list[float], int]:
    columns = [f"filtered_probability_state_{i}" for i in range(k)]
    if (
        not isinstance(inference, pd.DataFrame)
        or inference.empty
        or not inference.columns.is_unique
        or not {"timestamp_m1", "available_at_utc", "selected_state", *columns}.issubset(
            inference.columns
        )
        or sum(str(name).startswith("filtered_probability_state_") for name in inference) != k
    ):
        raise ValueError(f"{role} inference must contain rows and the required K-state columns")
    count = summary.get("observations", len(inference))
    if (
        isinstance(count, bool)
        or not isinstance(count, Integral)
        or count < k
        or count != len(inference)
    ):
        raise ValueError(
            f"{role} observations must match the inference row count and be at least K"
        )

    bounds = {}
    for column in ("timestamp_m1", "available_at_utc"):
        values = inference[column]
        if isinstance(values.dtype, pd.DatetimeTZDtype):
            timestamps = values.dt.tz_convert("UTC")
        else:
            timestamps = values.map(partial(_timestamp, field=f"{role} inference {column}"))
        if timestamps.isna().any() or (timestamps >= cutoff).any():
            raise ValueError(f"{role} inference {column} must precede the exclusive cutoff")
        bounds[column] = timestamps
    observed = bounds["timestamp_m1"]
    available = bounds["available_at_utc"]
    if not observed.is_monotonic_increasing or observed.duplicated().any():
        raise ValueError(f"{role} inference observations must be strictly increasing")
    if (available < observed).any():
        raise ValueError(f"{role} inference availability precedes its observation")
    for field, expected in (
        ("first_observation_utc", observed.min()),
        ("last_observation_utc", observed.max()),
        ("latest_available_at_utc", available.max()),
    ):
        if _timestamp(summary.get(field), f"{role} {field}") != expected:
            raise ValueError(f"{role} {field} differs from the inference bound")

    raw = summary.get("latest_filtered_probabilities")
    if not isinstance(raw, Sequence) or any(
        isinstance(value, bool) or not isinstance(value, Real) for value in raw
    ):
        raise ValueError(
            f"{role} latest_filtered_probabilities must contain K numeric probabilities"
        )
    if "latest_selected_state" not in summary:
        raise ValueError(f"{role} latest_selected_state is required")
    probabilities, selected = _latest_probabilities(summary, k)
    latest_probabilities = [inference[column].iloc[-1] for column in columns]
    latest_selected = inference["selected_state"].iloc[-1]
    if (
        isinstance(latest_selected, bool)
        or not isinstance(latest_selected, Integral)
        or latest_selected != selected
        or any(
            isinstance(value, bool) or not isinstance(value, Real) or value != probability
            for value, probability in zip(latest_probabilities, probabilities, strict=True)
        )
    ):
        raise ValueError(f"{role} summary latest signal differs from its verified inference")
    return probabilities, selected


def _validate_native_numbers(summary: Mapping[str, Any], role: str) -> None:
    for field in ("state_means_native", "state_covariances_native"):
        values = np.asarray(summary.get(field), dtype=object)
        if any(isinstance(value, bool) or not isinstance(value, Real) for value in values.flat):
            raise ValueError(f"{role} {field} must contain only real numeric values")


def _validate_epoch(epoch: IdentityEpoch) -> None:
    if (
        not isinstance(epoch, IdentityEpoch)
        or type(epoch.k) is not int
        or epoch.k not in (4, 5)
        or epoch.namespace != f"k{epoch.k}"
    ):
        raise ValueError("a validated K4 or K5 identity epoch is required")
    _manifest_digest(epoch.manifest_sha256, "policy reference manifest")
    _manifest_digest(epoch.effective_digest, "policy effective_digest")
    instants = (
        epoch.reference_cutoff_utc,
        epoch.reference_available_at_utc,
        epoch.reviewed_at_utc,
        epoch.approved_at_utc,
        epoch.effective_cutoff_utc,
    )
    if any(
        not isinstance(value, datetime) or value.utcoffset() != UTC.utcoffset(value)
        for value in instants
    ):
        raise ValueError("identity epoch timestamps must be timezone-aware UTC")
    cutoff, available, reviewed, approved, effective = instants
    if not cutoff <= available <= reviewed <= approved < effective:
        raise ValueError(
            "identity epoch reference, review, approval, and activation are out of order"
        )

    if len(epoch.stable_ids) != epoch.k or len(epoch.labels) != epoch.k:
        raise ValueError("identity epoch must supply K stable IDs and labels in reference order")
    if any(
        not isinstance(value, str) or not _STABLE_ID.fullmatch(value) for value in epoch.stable_ids
    ):
        raise ValueError("identity epoch has an invalid stable ID")
    if any(
        not isinstance(label, str)
        or not label.isascii()
        or not label.isprintable()
        or not 1 <= len(label) <= 80
        or not label[0].isalpha()
        or len(label.split()) > 10
        for label in epoch.labels
    ):
        raise ValueError("identity epoch labels must be concise English labels")
    labels = {" ".join(label.split()).casefold() for label in epoch.labels}
    if len(set(epoch.stable_ids)) != epoch.k or len(labels) != epoch.k:
        raise ValueError("identity epoch stable IDs and labels must be one-to-one")
    if _UNKNOWN.casefold() in labels:
        raise ValueError("identity epoch label 'Unknown' is reserved for unresolved states")


def map_retrospective_identity(
    current: Mapping[str, Any],
    epoch: IdentityEpoch,
    reference: Mapping[str, Any],
    *,
    current_inference: pd.DataFrame,
    reference_inference: pd.DataFrame,
) -> dict[str, Any]:
    """Return a JSON-ready hindsight overlay in the target's local state order.

    Supply each summary and inference frame from the same manifest-verified
    Gold load, along with a registry-validated epoch.
    The epoch's reviewed reference defines the labels even for targets before
    the reference cutoff or actual availability. This is a revised-snapshot
    interpretation and supplies no historical point-in-time identity.
    """
    _validate_epoch(epoch)
    cutoff, digest, target_id = _summary_provenance(current, epoch, "target")
    ref_cutoff, ref_digest, ref_id = _summary_provenance(reference, epoch, "reference")
    if ref_cutoff != epoch.reference_cutoff_utc or ref_id != epoch.reference_estimate_id:
        raise ValueError("reference cutoff or estimate_id differs from policy")
    if ref_digest != epoch.manifest_sha256:
        raise ValueError("reference manifest SHA256 differs from policy")
    if (target_id == ref_id) != (digest == ref_digest) or (
        digest == ref_digest and cutoff != ref_cutoff
    ):
        raise ValueError("target and reference identify inconsistent manifest provenance")

    probabilities, selected = _verify_summary_history(
        current, current_inference, epoch.k, cutoff, "target"
    )
    _verify_summary_history(reference, reference_inference, epoch.k, ref_cutoff, "reference")
    _validate_native_numbers(current, "target")
    _validate_native_numbers(reference, "reference")
    comparison = compare_summaries(
        current,
        reference,
        distance_threshold=epoch.distance_threshold,
        ambiguity_margin=epoch.ambiguity_margin,
    )

    states = []
    for match, probability in zip(comparison["current_states"], probabilities, strict=True):
        reference_id = match.get("reference_local_state_id")
        candidates = match["candidates"]
        reason = {
            "matched": "unique_plausible_assignment",
            "ambiguous": "multiple_plausible_assignments",
            "unmatched": "no_plausible_reference",
        }[match["status"]]
        if match["status"] == "unmatched" and not any(row["eligible"] for row in candidates):
            reason = "no_eligible_reference"
        states.append(
            {
                **match,
                "reference_local_state_id": reference_id,
                "stable_id": epoch.stable_ids[reference_id] if reference_id is not None else None,
                "label": epoch.labels[reference_id] if reference_id is not None else _UNKNOWN,
                "distance": candidates[reference_id]["distance"]
                if reference_id is not None
                else None,
                "reason": reason,
                "latest_filtered_probability": probability,
            }
        )

    return {
        "schema_version": "regime-retrospective-identity.v1",
        "retrospective": True,
        "source_vintage_mode": _SOURCE_VINTAGE_MODE,
        "k": epoch.k,
        "feature_tuple_sha256": epoch.feature_tuple_sha256,
        "target": {"cutoff_utc": cutoff.isoformat(), "manifest_sha256": digest},
        "policy": {
            "namespace": epoch.namespace,
            "policy_id": epoch.policy_id,
            "effective_cutoff_utc": epoch.effective_cutoff_utc.isoformat(),
            "effective_digest": epoch.effective_digest,
            "thresholds": comparison["thresholds"],
        },
        "reference": {
            "cutoff_utc": ref_cutoff.isoformat(),
            "available_at_utc": epoch.reference_available_at_utc.isoformat(),
            "manifest_sha256": ref_digest,
        },
        "states": states,
        "latest_selected_local_state_id": selected,
        "latest_selected_stable_id": states[selected]["stable_id"],
        "latest_selected_label": states[selected]["label"],
    }
