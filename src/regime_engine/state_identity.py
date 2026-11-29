"""Map estimate-local Gaussian states to a policy's fixed reference."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from numbers import Integral
from typing import Any

import numpy as np

from regime_engine.dates import exclusive_cutoff
from regime_engine.identity_policy import IdentityEpoch, feature_tuple_sha256
from regime_engine.state_matching import _summary_arrays, compare_summaries


def _summary_identity(
    summary: Mapping[str, Any], role: str
) -> tuple[int, tuple[str, ...], str, datetime]:
    if not isinstance(summary, Mapping):
        raise ValueError(f"{role} must be a model summary mapping")
    k = summary.get("k")
    if isinstance(k, bool) or not isinstance(k, Integral) or k <= 0:
        raise ValueError(f"{role} summary k must be a positive integer")
    names = summary.get("feature_names")
    if (
        isinstance(names, (str, bytes))
        or not isinstance(names, Sequence)
        or not names
        or any(not isinstance(name, str) or not name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(f"{role} feature_names must be an ordered sequence of unique strings")
    features = tuple(names)
    feature_hash = feature_tuple_sha256(features)
    if summary.get("feature_tuple_sha256") != feature_hash:
        raise ValueError(f"{role} feature_tuple_sha256 must match ordered feature_names")

    as_of_date = summary.get("as_of_date")
    try:
        if isinstance(as_of_date, str):
            as_of_date = date.fromisoformat(as_of_date)
        if not isinstance(as_of_date, date) or isinstance(as_of_date, datetime):
            raise ValueError
        cutoff = exclusive_cutoff(as_of_date)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{role} as_of_date must specify a valid estimate date") from exc

    for field in ("latest_available_at_utc", "last_observation_utc"):
        if field not in summary:
            continue
        timestamp = summary[field]
        try:
            if isinstance(timestamp, str):
                timestamp = datetime.fromisoformat(timestamp)
            if not isinstance(timestamp, datetime) or timestamp.utcoffset() is None:
                raise ValueError
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{role} {field} must be a timezone-aware timestamp") from exc
        if timestamp >= cutoff:
            raise ValueError(f"{role} {field} must precede its exclusive cutoff")
    return int(k), features, feature_hash, cutoff


def _latest_probabilities(summary: Mapping[str, Any], k: int) -> tuple[list[float], int]:
    try:
        probabilities = np.asarray(summary.get("latest_filtered_probabilities"), dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("latest_filtered_probabilities must contain numeric values") from exc
    if (
        probabilities.shape != (k,)
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < -1e-12)
        or np.any(probabilities > 1.0 + 1e-12)
        or not np.isclose(probabilities.sum(), 1.0, rtol=0.0, atol=1e-8)
    ):
        raise ValueError("latest_filtered_probabilities must contain K normalized probabilities")
    selected = int(probabilities.argmax())
    if "latest_selected_state" in summary:
        recorded = summary["latest_selected_state"]
        if isinstance(recorded, bool) or not isinstance(recorded, Integral) or recorded != selected:
            raise ValueError("latest_selected_state must agree with the local probability argmax")
    return probabilities.tolist(), selected


def map_state_identity(
    current: Mapping[str, Any],
    epoch: IdentityEpoch | None,
    reference: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a JSON-ready identity mapping in current local state order.

    The caller resolves the epoch for the current cutoff and supplies its
    upstream-verified reference. Policy IDs and labels are indexed by reference
    local state ID. A null epoch yields unresolved states without a comparison.
    The latest local selection uses the summary's first-index argmax convention.
    """
    k, features, feature_hash, cutoff = _summary_identity(current, "current")
    policy = None
    anchor = None
    if epoch is None:
        _summary_arrays(current, "current")
        if reference is not None:
            _summary_identity(reference, "reference")
        matches = [
            {
                "current_local_state_id": local_id,
                "status": "no_applicable_policy",
                "candidates": [],
                "unmatched_plausible": None,
            }
            for local_id in range(k)
        ]
    else:
        if epoch.effective_cutoff_utc > cutoff:
            raise ValueError("identity policy is not effective at the current cutoff")
        if not (
            epoch.reference_cutoff_utc
            <= epoch.reference_available_at_utc
            <= epoch.reviewed_at_utc
            <= epoch.approved_at_utc
            < epoch.effective_cutoff_utc
        ):
            raise ValueError(
                "identity policy reference, review, approval, and activation are out of order"
            )
        expected = (epoch.k, epoch.features, epoch.feature_tuple_sha256)
        if (k, features, feature_hash) != expected:
            raise ValueError("current k, ordered feature_names, or feature_tuple_sha256 mismatch")
        if reference is None:
            raise ValueError("an upstream-verified reference summary is required")
        ref_k, ref_features, ref_hash, ref_cutoff = _summary_identity(reference, "reference")
        if (ref_k, ref_features, ref_hash) != expected:
            raise ValueError("reference k, ordered feature_names, or feature_tuple_sha256 mismatch")
        if ref_cutoff != epoch.reference_cutoff_utc:
            raise ValueError("reference cutoff differs from policy")
        if reference.get("estimate_id") != epoch.reference_estimate_id:
            raise ValueError("reference estimate_id differs from policy")
        if reference.get("gold_estimate_manifest_sha256") != epoch.manifest_sha256:
            raise ValueError("reference manifest SHA256 differs from policy")

        comparison = compare_summaries(
            current,
            reference,
            distance_threshold=epoch.distance_threshold,
            ambiguity_margin=epoch.ambiguity_margin,
        )
        matches = comparison["current_states"]
        policy = {
            "namespace": epoch.namespace,
            "policy_id": epoch.policy_id,
            "effective_cutoff_utc": epoch.effective_cutoff_utc.isoformat(),
            "effective_digest": epoch.effective_digest,
            "thresholds": comparison["thresholds"],
        }
        anchor = {
            "estimate_id": epoch.reference_estimate_id,
            "manifest_sha256": epoch.manifest_sha256,
            "cutoff_utc": epoch.reference_cutoff_utc.isoformat(),
            "available_at_utc": epoch.reference_available_at_utc.isoformat(),
        }

    probabilities, selected = _latest_probabilities(current, k)
    states = []
    for match, probability in zip(matches, probabilities, strict=True):
        status = match["status"]
        reference_id = match.get("reference_local_state_id")
        candidates = match["candidates"]
        reason = {
            "matched": "unique_plausible_assignment",
            "ambiguous": "multiple_plausible_assignments",
            "unmatched": "no_plausible_reference",
            "no_applicable_policy": "no_applicable_policy",
        }[status]
        if status == "unmatched" and not any(candidate["eligible"] for candidate in candidates):
            reason = "no_eligible_reference"
        states.append(
            {
                **match,
                "reference_local_state_id": reference_id,
                "stable_id": epoch.stable_ids[reference_id] if reference_id is not None else None,
                "label": epoch.labels[reference_id] if reference_id is not None else None,
                "distance": candidates[reference_id]["distance"]
                if reference_id is not None
                else None,
                "reason": reason,
                "latest_filtered_probability": probability,
            }
        )

    return {
        "schema_version": "regime-state-identity.v1",
        "k": k,
        "cutoff_utc": cutoff.isoformat(),
        "feature_tuple_sha256": feature_hash,
        "policy": policy,
        "reference": anchor,
        "states": states,
        "latest_selected_local_state_id": selected,
        "latest_selected_stable_id": states[selected]["stable_id"],
        "latest_selected_label": states[selected]["label"],
    }
