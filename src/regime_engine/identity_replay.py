"""Replay candidate identity schedules against explicitly pinned weekly Gold estimates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from functools import cache
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from typing import Any

import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from .dates import WEEKDAYS, exclusive_cutoff
from .identity_policy import (
    IdentityEpoch,
    IdentityPolicyRegistry,
    ReferenceEvidence,
    canonical_json,
)
from .medallion import (
    StateIdentityValidationError,
    estimate_manifest_reference,
    load_existing_estimate,
    sha256_file,
)
from .policy import FeaturePolicy, load_feature_policy
from .state_identity import map_state_identity

_INPUT_SCHEMA = "regime-identity-replay-input.v1"
_FEATURE_POLICY = Path(__file__).resolve().parents[2] / "data/engine_eval_feature_policy_v1.json"
_VINTAGE = (
    "Each weekly signal comes from the latest filtered inference of its own pinned weekly fit. "
    "Policy and reference eligibility use the supplied review, approval, and availability times, "
    "which are assertions and are not independently verified. "
    "Current source snapshots contain revised values and cannot reconstruct historical data "
    "vintages or prove when an estimate first became available."
)
_STATUSES = (
    "matched",
    "ambiguous",
    "unmatched",
    "no_applicable_policy",
    "missing",
    "failed",
    "excluded",
)
_FLOORS = ("date_coverage", "all_state_match_rate", "selected_state_match_rate")
_GOLD_ERRORS = (
    OSError,
    RuntimeError,
    ValueError,
    KeyError,
    TypeError,
    AttributeError,
    OverflowError,
)


@dataclass(frozen=True, slots=True)
class EstimatePin:
    week: date
    k: int
    estimate_id: str
    manifest_sha256: str

    def record(self) -> dict[str, Any]:
        return {**asdict(self), "week": self.week.isoformat()}


@dataclass(frozen=True, slots=True)
class Period:
    id: str
    start: date
    end: date

    def weeks(self) -> list[date]:
        return [
            self.start + timedelta(days=n) for n in range(0, (self.end - self.start).days + 1, 7)
        ]


def _object(value: Any, fields: str, name: str) -> dict:
    if not isinstance(value, dict) or set(value) != set(fields.split()):
        raise ValueError(f"{name} must contain exactly {fields}")
    return value


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _indexed(items: Any, key: Any, name: str, *, optional: bool = False) -> dict:
    if not isinstance(items, list) or (not items and not optional):
        raise ValueError(f"{name} must be {'an' if optional else 'a nonempty'} array")
    result = {}
    for item in items:
        entry = key(item)
        if entry in result:
            raise ValueError(f"duplicate {name} key: {entry}")
        result[entry] = item
    return dict(sorted(result.items()))


def _token(value: Any, field: str, pattern: str = r"[A-Za-z0-9_-]{1,128}") -> str:
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(f"invalid {field}")
    return value


def _week(value: Any) -> date:
    parsed = date.fromisoformat(_token(value, "week", r"\d{4}-\d{2}-\d{2}"))
    if parsed.weekday() != WEEKDAYS["tue"]:
        raise ValueError(f"expected a Tuesday: {value}")
    exclusive_cutoff(parsed)
    return parsed


def _k(value: Any) -> int:
    if type(value) is not int or value not in (4, 5):
        raise ValueError("k must be integer 4 or 5")
    return value


def _pin(value: Any) -> EstimatePin:
    row = _object(value, "week k estimate_id manifest_sha256", "estimate pin")
    return EstimatePin(
        _week(row["week"]),
        _k(row["k"]),
        _token(row["estimate_id"], "estimate_id"),
        _token(row["manifest_sha256"], "manifest_sha256", r"[0-9a-f]{64}"),
    )


def _period(value: Any) -> Period:
    row = _object(value, "id start end", "period")
    result = Period(_token(row["id"], "period id"), _week(row["start"]), _week(row["end"]))
    if result.end < result.start:
        raise ValueError(f"period ends before its start: {result.id}")
    return result


def _diagnostic_key(value: Any) -> tuple[str, int, str, date, date]:
    row = _object(value, "case candidate k week reference_week", "diagnostic")
    week, reference = _week(row["week"]), _week(row["reference_week"])
    k = _k(row["k"])
    case = row["case"]
    if case == "reference_drift":
        if (reference.year, week.year) != (2013, 2026):
            raise ValueError("reference_drift requires a 2013 reference and a 2026 target")
    elif case == "covariance_regression":
        if k != 4 or week != date(2024, 1, 9):
            raise ValueError("covariance_regression requires K4 on 2024-01-09")
    else:
        raise ValueError("unknown diagnostic case")
    if reference >= week:
        raise ValueError("diagnostic reference must precede its target")
    return case, k, _token(row["candidate"], "candidate id"), week, reference


def _parse_manifest(document: dict) -> tuple[dict, dict, dict, dict, dict, Any]:
    if not isinstance(document, dict):
        raise ValueError("replay manifest must be a JSON object")
    required = "schema_version estimates periods candidates review_floors diagnostics"
    fields = required + (" verification_policy" if "verification_policy" in document else "")
    root = _object(document, fields, "replay manifest")
    if root["schema_version"] != _INPUT_SCHEMA:
        raise ValueError(f"expected schema_version {_INPUT_SCHEMA}")
    pins = _indexed(
        root["estimates"], lambda row: (_pin(row).week, _pin(row).k), "estimates", optional=True
    )
    pins = {key: _pin(row) for key, row in pins.items()}
    periods = _indexed(root["periods"], lambda row: _period(row).id, "periods")
    periods = {key: _period(row) for key, row in periods.items()}
    floors = _object(root["review_floors"], " ".join(_FLOORS), "review_floors")
    for name, floor in floors.items():
        if type(floor) not in (int, float) or not 0 <= floor <= 1:
            raise ValueError(f"review floor {name} must be numeric in [0, 1]")
    floors = {name: floors[name] for name in _FLOORS}

    def candidate_key(value: Any) -> str:
        row = _object(value, "id policy", "candidate")
        return _token(row["id"], "candidate id")

    def pinned_reference(evidence: ReferenceEvidence) -> bool:
        # Registry construction checks the document and pin association. The Gold
        # loader verifies the referenced files only when this epoch is evaluated.
        week = evidence.cutoff_utc.date() - timedelta(days=1)
        pin = pins.get((week, evidence.k))
        return (
            pin is not None
            and exclusive_cutoff(week) == evidence.cutoff_utc
            and pin.estimate_id == evidence.estimate_id
            and pin.manifest_sha256 == evidence.manifest_sha256
        )

    def registry(policy: dict) -> IdentityPolicyRegistry:
        policy = _object(policy, "schema_version epochs", "identity policy")
        epochs = _indexed(
            policy["epochs"],
            _epoch_sort_key,
            "epochs",
        )
        return IdentityPolicyRegistry.from_document(
            {**policy, "epochs": list(epochs.values())},
            verifier=pinned_reference,
        )

    policies = {}
    for key, row in _indexed(root["candidates"], candidate_key, "candidates").items():
        try:
            policies[key] = registry(row["policy"])
        except ValueError as exc:
            raise ValueError(f"candidate {key}: {exc}") from exc
    verification = registry(root["verification_policy"]) if "verification_policy" in root else None
    diagnostics = _indexed(root["diagnostics"], _diagnostic_key, "diagnostics", optional=True)
    for _, k, candidate, _, _ in diagnostics:
        if candidate not in policies or k not in policies[candidate].epochs_by_k:
            raise ValueError(f"diagnostic references unknown candidate/K: {candidate}/K{k}")
    return pins, periods, policies, floors, diagnostics, verification


def _epoch_sort_key(value: Any) -> tuple[int, str]:
    if not isinstance(value, dict):
        raise ValueError("candidate epochs must be objects")
    return _k(value.get("k")), _token(
        value.get("effective_cutoff_utc"), "effective cutoff", r"[0-9T:.+Z-]{1,32}"
    )


def _diagnostics(pins: dict, policies: dict, explicit: dict) -> dict:
    """Use explicit pairs, or discover an eligible pinned pair for each known case."""
    checks = dict.fromkeys(explicit, "manifest")
    configured = {(case, k, candidate) for case, k, candidate, _, _ in explicit}
    for name, policy in policies.items():
        for k in sorted(policy.epochs_by_k):
            for case, targets in (
                (
                    "reference_drift",
                    (week for week, pin_k in reversed(pins) if pin_k == k and week.year == 2026),
                ),
                ("covariance_regression", (date(2024, 1, 9),) if k == 4 else ()),
            ):
                if (case, k, name) in configured:
                    continue
                for week in targets:
                    epoch = policy.resolve(k, exclusive_cutoff(week))
                    if epoch is None or (week, k) not in pins:
                        continue
                    reference = epoch.reference_cutoff_utc.date() - timedelta(days=1)
                    if case == "reference_drift" and reference.year != 2013:
                        continue
                    checks[case, k, name, week, reference] = "pinned_schedule"
                    break
    return dict(sorted(checks.items()))


def _load_pin(
    root: Path,
    pin: EstimatePin,
    feature_policy: FeaturePolicy,
    context: tuple[IdentityEpoch, dict] | None = None,
) -> dict:
    feature_set = feature_policy.feature_sets[pin.k]
    manifest = estimate_manifest_reference(root, pin.estimate_id)
    if manifest["gold_estimate_manifest_sha256"] != pin.manifest_sha256:
        raise ValueError("Gold manifest SHA256 differs from replay pin")
    options = {"state_identity_context": context} if context is not None else {}
    result = load_existing_estimate(
        root,
        pin.estimate_id,
        {
            "estimate_id": pin.estimate_id,
            "as_of_date": pin.week.isoformat(),
            "k": pin.k,
            "gold_estimate_manifest_sha256": pin.manifest_sha256,
            "feature_tuple_sha256": feature_set.feature_tuple_sha256,
            "feature_policy_sha256": feature_policy.source_sha256,
        },
        **options,
    )
    if result is None:
        raise RuntimeError("Gold manifest disappeared during verification")
    summary, history = result
    if tuple(summary["feature_names"]) != feature_set.features:
        raise ValueError("Gold ordered features differ from the pinned feature policy")
    cutoff = exclusive_cutoff(pin.week)
    for column, summary_field in (
        ("timestamp_m1", "last_observation_utc"),
        ("available_at_utc", "latest_available_at_utc"),
    ):
        timestamps = pd.to_datetime(history[column], utc=True, errors="raise")
        if timestamps.isna().any() or (timestamps >= cutoff).any():
            raise ValueError(f"Gold inference {column} must precede the estimate cutoff")
        timestamp = pd.Timestamp(summary[summary_field])
        if pd.isna(timestamp) or timestamp.tzinfo is None:
            raise ValueError(f"Gold summary {summary_field} must be a timezone-aware timestamp")
        if timestamp >= cutoff:
            raise ValueError(f"Gold summary {summary_field} must precede the estimate cutoff")
        if timestamp != timestamps.max():
            raise ValueError(f"Gold summary {summary_field} differs from inference maximum")
    latest = history.iloc[-1]
    probabilities = [float(latest[f"filtered_probability_state_{i}"]) for i in range(pin.k)]
    if summary["latest_filtered_probabilities"] != probabilities or (
        summary.get("latest_selected_state") != int(latest["selected_state"])
    ):
        raise ValueError("Gold summary latest signal differs from its weekly inference")
    # Keep the parameters and latest signal for reuse without caching expanding histories.
    return {
        key: summary[key]
        for key in (
            "estimate_id",
            "as_of_date",
            "k",
            "gold_estimate_manifest_sha256",
            "feature_names",
            "feature_tuple_sha256",
            "state_means_native",
            "state_covariances_native",
            "latest_filtered_probabilities",
            "latest_selected_state",
            "latest_available_at_utc",
            "last_observation_utc",
            "source_vintage_mode",
            "source_sha256",
            "inference_sha256",
            "state_identity",
        )
        if key in summary
    }


def _epoch_record(epoch: IdentityEpoch, profiles: list[dict] | None) -> dict:
    return {
        "effective_digest": epoch.effective_digest,
        "policy_id": epoch.policy_id,
        "k": epoch.k,
        "namespace": epoch.namespace,
        "reference_estimate_id": epoch.reference_estimate_id,
        "reference_manifest_sha256": epoch.manifest_sha256,
        "reference_cutoff_utc": epoch.reference_cutoff_utc.isoformat(),
        "reference_available_at_utc": epoch.reference_available_at_utc.isoformat(),
        "reviewed_at_utc": epoch.reviewed_at_utc.isoformat(),
        "approved_at_utc": epoch.approved_at_utc.isoformat(),
        "effective_cutoff_utc": epoch.effective_cutoff_utc.isoformat(),
        "features": epoch.features,
        "feature_tuple_sha256": epoch.feature_tuple_sha256,
        "thresholds": {
            "distance_exclusive": epoch.distance_threshold,
            "ambiguity_margin_inclusive": epoch.ambiguity_margin,
        },
        "proposed_identities": [
            {
                "reference_local_state_id": local_id,
                "stable_id": stable,
                "label": label,
                "profile_rationale": epoch.feature_profiles[stable],
                "measured_reference_profile": profiles[local_id] if profiles is not None else None,
            }
            for local_id, (stable, label) in enumerate(
                zip(epoch.stable_ids, epoch.labels, strict=True)
            )
        ],
    }


def _profile(summary: dict, local_id: int) -> dict:
    means = summary["state_means_native"][local_id]
    covariance = summary["state_covariances_native"][local_id]
    return {
        name: {"mean": float(means[i]), "sd": math.sqrt(covariance[i][i])}
        for i, name in enumerate(summary["feature_names"])
    }


def _delta(current: float, reference: float) -> float | None:
    difference = current - reference
    return difference if math.isfinite(difference) else None


def _summary_provenance(summary: dict) -> dict:
    provenance = {
        field: summary.get(field)
        for field in (
            "source_vintage_mode",
            "source_sha256",
            "inference_sha256",
            "feature_tuple_sha256",
        )
    }
    identity = summary.get("state_identity")
    if identity is not None:
        provenance["persisted_identity"] = {
            "policy": identity["policy"],
            "reference": identity["reference"],
        }
    return provenance


def _evaluate(
    week: date,
    k: int,
    policy: IdentityPolicyRegistry,
    pins: dict,
    read: Any,
    profiles: dict,
    *,
    required_reference: date | None = None,
) -> dict:
    cutoff = exclusive_cutoff(week)
    epoch = policy.resolve(k, cutoff)
    pin = pins.get((week, k))
    row: dict[str, Any] = {
        "week": week.isoformat(),
        "cutoff_utc": cutoff.isoformat(),
        "k": k,
        "pin": pin.record() if pin else None,
        "verified_target": False,
        "epoch_digest": epoch.effective_digest if epoch else None,
    }
    if pin is None:
        return {**row, "status": "missing", "reason": "unpinned_target"}
    current, problem = read(pin)
    if current is None:
        status = "missing" if problem["type"] == "FileNotFoundError" else "failed"
        return {**row, "status": status, "reason": "target_gold", "error": problem}
    row |= {
        "verified_target": True,
        "selected_local_state_id": current["latest_selected_state"],
        "latest_filtered_probabilities": current["latest_filtered_probabilities"],
        "target_provenance": _summary_provenance(current),
    }
    if epoch is None:
        return {**row, "status": "excluded", "reason": "no_applicable_policy"}
    reference_week = epoch.reference_cutoff_utc.date() - timedelta(days=1)
    if required_reference is not None and reference_week != required_reference:
        return {**row, "status": "excluded", "reason": "different_effective_reference"}
    if not (
        epoch.reference_cutoff_utc
        <= epoch.reference_available_at_utc
        <= epoch.reviewed_at_utc
        <= epoch.approved_at_utc
        < epoch.effective_cutoff_utc
        <= cutoff
    ):
        return {**row, "status": "excluded", "reason": "reference_or_policy_not_strictly_past"}

    reference_pin = pins[reference_week, k]
    row["reference_pin"] = reference_pin.record()
    reference, problem = read(reference_pin)
    if reference is None:
        return {**row, "status": "failed", "reason": "reference_gold", "error": problem}
    row["reference_provenance"] = _summary_provenance(reference)
    try:
        mapping = map_state_identity(current, epoch, reference)
        states = mapping["states"]
        reference_profiles = profiles.get(epoch.effective_digest)
        if reference_profiles is None:
            reference_profiles = [_profile(reference, i) for i in range(k)]
            profiles[epoch.effective_digest] = reference_profiles
        for state in states:
            ref_id = state["reference_local_state_id"]
            distances = [c["distance"] for c in state["candidates"] if c["distance"] is not None]
            state["nearest_distance"] = min(distances, default=None)
            if ref_id is not None:
                current_profile = _profile(current, state["current_local_state_id"])
                state["feature_drift"] = {
                    name: {
                        "current": measures,
                        "reference": reference_profiles[ref_id][name],
                        **{
                            f"{metric}_delta": _delta(
                                measures[metric], reference_profiles[ref_id][name][metric]
                            )
                            for metric in ("mean", "sd")
                        },
                    }
                    for name, measures in current_profile.items()
                }
    except _GOLD_ERRORS as exc:
        return {
            **row,
            "status": "failed",
            "reason": "identity_mapping",
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
    permutation = [state["reference_local_state_id"] for state in states]
    return {
        **row,
        "status": "evaluated",
        "states": states,
        "selected_local_state_id": mapping["latest_selected_local_state_id"],
        "selected_stable_id": mapping["latest_selected_stable_id"],
        "selected_label": mapping["latest_selected_label"],
        "selected_status": states[mapping["latest_selected_local_state_id"]]["status"],
        "local_to_reference": permutation,
        "complete_local_permutation": all(value is not None for value in permutation),
        "reindexed_matches": sum(
            ref is not None and local != ref for local, ref in enumerate(permutation)
        ),
    }


def _changes(previous: dict | None, row: dict) -> dict:
    result = {"selected_label_switch": None, "local_permutation_change": None}
    if (
        previous is not None
        and previous["status"] == row["status"] == "evaluated"
        and previous["epoch_digest"] == row["epoch_digest"]
        and date.fromisoformat(row["week"]) - date.fromisoformat(previous["week"])
        == timedelta(days=7)
    ):
        if previous["selected_label"] is not None and row["selected_label"] is not None:
            result["selected_label_switch"] = previous["selected_label"] != row["selected_label"]
        if previous["complete_local_permutation"] and row["complete_local_permutation"]:
            result["local_permutation_change"] = (
                previous["local_to_reference"] != row["local_to_reference"]
            )
    return result


def _stats(values: list[float]) -> dict:
    if not values:
        return dict(n=0, min=None, median=None, mean=None, max=None)
    ordered = sorted(values)
    midpoint = mean((ordered[(len(values) - 1) // 2], ordered[len(values) // 2]))
    return dict(n=len(values), min=min(values), median=midpoint, mean=mean(values), max=max(values))


def _state_metrics(counts: Counter, states: list, denominator: int) -> dict:
    return {
        "denominator": denominator,
        "counts": {status: counts[status] for status in _STATUSES},
        "rates": {status: counts[status] / denominator for status in _STATUSES},
        **{
            field: _stats([state[field] for state in states if state[field] is not None])
            for field in ("distance", "nearest_distance")
        },
    }


def _change_metrics(rows: list[dict], key: str) -> dict:
    changes = sum(row[key] is True for row in rows)
    comparable = sum(row[key] is not None for row in rows)
    return {
        "n": changes,
        "comparable_weeks": comparable,
        "rate": changes / comparable if comparable else None,
    }


def _summarize(candidate: str, k: int, period: Period, rows: list[dict], floors: dict) -> dict:
    row_counts = Counter(row["status"] for row in rows)
    selected_counts: Counter = Counter()
    all_counts: Counter = Counter()
    all_states, selected_states = [], []
    drift: dict[str, dict[str, list]] = defaultdict(lambda: {"mean_delta": [], "sd_delta": []})
    for row in rows:
        if row["status"] != "evaluated":
            status = (
                "no_applicable_policy" if row["reason"] == "no_applicable_policy" else row["status"]
            )
            all_counts[status] += k
            selected_counts[status] += 1
            continue
        states = row["states"]
        selected = states[row["selected_local_state_id"]]
        all_states.extend(states)
        selected_states.append(selected)
        all_counts.update(state["status"] for state in states)
        selected_counts[selected["status"]] += 1
        for state in states:
            for name, measures in state.get("feature_drift", {}).items():
                for metric, values in drift[name].items():
                    if (delta := measures[metric]) is not None:
                        values.append(abs(delta))

    expected = len(rows)
    verified = sum(row["verified_target"] for row in rows)
    coverage = {
        "date_coverage": verified / expected,
        "all_state_match_rate": all_counts["matched"] / (expected * k),
        "selected_state_match_rate": selected_counts["matched"] / expected,
    }
    return {
        "candidate": candidate,
        "k": k,
        "period": period.id,
        "start": period.start.isoformat(),
        "end": period.end.isoformat(),
        "expected_dates": expected,
        "verified_dates": verified,
        "date_counts": {s: row_counts[s] for s in ("evaluated", "excluded", "missing", "failed")},
        "non_evaluation_reasons": dict(Counter(row["reason"] for row in rows if "reason" in row)),
        **coverage,
        "all_states": _state_metrics(all_counts, all_states, expected * k),
        "selected_states": _state_metrics(selected_counts, selected_states, expected),
        "complete_local_permutations": sum(
            row.get("complete_local_permutation", False) for row in rows
        ),
        "reindexed_matches": sum(row.get("reindexed_matches", 0) for row in rows),
        **{
            key: _change_metrics(rows, key)
            for key in ("selected_label_switch", "local_permutation_change")
        },
        "absolute_feature_drift": {
            name: {metric: _stats(values) for metric, values in measures.items()}
            for name, measures in drift.items()
        },
        "review_floors_met": {name: coverage[name] >= floor for name, floor in floors.items()},
    }


def _runtime() -> dict:
    source = Path(__file__).resolve().parent
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            name: version(name) for name in ("numpy", "scipy", "pandas", "pyarrow", "threadpoolctl")
        },
        "numeric_libraries": sorted(
            [
                {key: value for key, value in item.items() if key != "filepath"}
                for item in threadpool_info()
            ],
            key=canonical_json,
        ),
        "code_sha256": {
            name: sha256_file(source / name)
            for name in (
                "identity_replay.py",
                "identity_policy.py",
                "state_identity.py",
                "state_matching.py",
                "medallion.py",
                "dates.py",
                "policy.py",
            )
        },
    }


def replay(document: dict, gold_root: Path) -> dict[str, Any]:
    """Build a deterministic report from a parsed replay manifest and local Gold root."""
    pins, periods, policies, floors, diagnostics, verification = _parse_manifest(document)
    supplied_hashes = {
        candidate["id"]: hashlib.sha256(canonical_json(candidate["policy"])).hexdigest()
        for candidate in document["candidates"]
    }
    root = gold_root.resolve()
    feature_policy = load_feature_policy(_FEATURE_POLICY)

    loading: set[EstimatePin] = set()

    @cache
    def read(pin: EstimatePin) -> tuple[dict | None, dict | None]:
        try:
            if pin in loading:
                raise ValueError("circular persisted identity reference")
            loading.add(pin)
            try:
                epoch = (
                    verification.resolve(pin.k, exclusive_cutoff(pin.week))
                    if verification is not None
                    else None
                )
                try:
                    summary = _load_pin(root, pin, feature_policy)
                except StateIdentityValidationError as exc:
                    if "requires a validated epoch and verified reference" not in str(exc):
                        raise
                    if epoch is None:
                        raise ValueError(
                            "active persisted identity requires an applicable verification_policy"
                        ) from exc
                    reference_week = epoch.reference_cutoff_utc.date() - timedelta(days=1)
                    if reference_week >= pin.week:
                        raise ValueError(
                            "persisted identity reference must precede its target"
                        ) from exc
                    reference_pin = pins.get((reference_week, pin.k))
                    if reference_pin is None:
                        raise ValueError(
                            "persisted identity reference has no estimate pin"
                        ) from exc
                    reference, problem = read(reference_pin)
                    if reference is None:
                        raise ValueError(
                            "persisted identity reference verification failed: "
                            f"{problem['message']}"
                        ) from exc
                    summary = _load_pin(root, pin, feature_policy, (epoch, reference))
                if verification is not None and "state_identity" in summary:
                    identity = summary["state_identity"]
                    persisted_policy = identity["policy"]
                    if epoch is None:
                        if persisted_policy is not None or identity["reference"] is not None:
                            raise ValueError(
                                "persisted identity policy differs from verification_policy"
                            )
                    elif (
                        persisted_policy is None
                        or persisted_policy["effective_digest"] != epoch.effective_digest
                        or identity["reference"] is None
                        or identity["reference"]["manifest_sha256"] != epoch.manifest_sha256
                    ):
                        raise ValueError(
                            "persisted identity policy differs from verification_policy"
                        )
                return summary, None
            finally:
                loading.remove(pin)
        except _GOLD_ERRORS as exc:
            return None, {
                "type": type(exc).__name__,
                "message": str(exc).replace(str(root), "<Gold root>"),
            }

    rows, groups, checks = [], [], []
    profiles: dict[str, list[dict]] = {}
    with threadpool_limits(limits=1, user_api="blas"):
        runtime = _runtime()
        for candidate, policy in policies.items():
            for k in sorted(policy.epochs_by_k):
                for period in periods.values():
                    weekly = []
                    for week in period.weeks():
                        row = _evaluate(week, k, policy, pins, read, profiles)
                        row |= _changes(weekly[-1] if weekly else None, row)
                        weekly.append({"candidate": candidate, "period": period.id, **row})
                    groups.append(_summarize(candidate, k, period, weekly, floors))
                    rows.extend(weekly)
        for (case, k, candidate, week, reference_week), source in _diagnostics(
            pins, policies, diagnostics
        ).items():
            check = _evaluate(
                week,
                k,
                policies[candidate],
                pins,
                read,
                profiles,
                required_reference=reference_week,
            )
            checks.append(
                {
                    "case": case,
                    "candidate": candidate,
                    "selection_source": source,
                    "requested_reference_week": reference_week.isoformat(),
                    **check,
                }
            )
        if _runtime()["code_sha256"] != runtime["code_sha256"]:
            raise ValueError("replay code changed during execution; rerun with stable source files")

    schedule = [
        {
            "candidate": name,
            "policy_document_sha256": supplied_hashes[name],
            "normalized_policy_document_sha256": policy.document_sha256,
            "proposed_epochs": [
                _epoch_record(epoch, profiles.get(epoch.effective_digest))
                for k, epochs in sorted(policy.epochs_by_k.items())
                for epoch in epochs
            ],
        }
        for name, policy in policies.items()
    ]
    normalized_inputs = {
        "estimates": [pin.record() for pin in pins.values()],
        "periods": [
            {"id": p.id, "start": p.start.isoformat(), "end": p.end.isoformat()}
            for p in periods.values()
        ],
        "candidate_policy_sha256": {name: p.document_sha256 for name, p in policies.items()},
        "diagnostics": list(diagnostics.values()),
        "review_floors": floors,
        "schema_version": _INPUT_SCHEMA,
    }
    if verification is not None:
        normalized_inputs["verification_policy_sha256"] = verification.document_sha256
    return {
        "schema_version": "regime-identity-replay-report.v1",
        "history_and_vintage": _VINTAGE,
        "provenance": {
            "normalized_manifest_sha256": hashlib.sha256(
                canonical_json(normalized_inputs)
            ).hexdigest(),
            "feature_policy_sha256": feature_policy.source_sha256,
            "verification_policy_document_sha256": (
                hashlib.sha256(canonical_json(document["verification_policy"])).hexdigest()
                if verification is not None
                else None
            ),
            "runtime": runtime,
        },
        "inputs": normalized_inputs,
        "candidate_schedules": schedule,
        "groups": groups,
        "weeks": rows,
        "diagnostics": checks,
    }


def _table_fields(record: dict, prefix: str = "") -> dict:
    result = {}
    for key, value in record.items():
        field = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            result.update(_table_fields(value, field))
        else:
            result[field] = value
    return result


def _markdown(report: dict) -> str:
    lines = [
        "# Identity anchor replay",
        "",
        report["history_and_vintage"],
        "",
        "Candidate epochs and thresholds are proposals for review. Labels describe measured "
        "feature profiles. ETF returns and causal effects require separate evidence.",
        "",
        "## Coverage by candidate, K and period",
        "",
        "| Candidate | K | Period | Expected | Verified | Evaluated | Excluded | Missing | Failed "
        "| All matched | Selected matched | Review floors |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for group in report["groups"]:
        dates = group["date_counts"]
        floors_met = all(group["review_floors_met"].values())
        lines.append(
            f"| {group['candidate']} | {group['k']} | {group['period']} | "
            f"{group['expected_dates']} | {group['verified_dates']} | {dates['evaluated']} | "
            f"{dates['excluded']} | {dates['missing']} | {dates['failed']} | "
            f"{group['all_state_match_rate']:.1%} | {group['selected_state_match_rate']:.1%} | "
            f"{'Met' if floors_met else 'Below floor'} |"
        )
    floors = report["inputs"]["review_floors"]
    lines.extend(
        [
            "",
            "The declared review floors are "
            f"{floors['date_coverage']:.1%} verified dates, "
            f"{floors['all_state_match_rate']:.1%} all-state matches, and "
            f"{floors['selected_state_match_rate']:.1%} selected-state matches. "
            "The match rates include every expected week.",
            "",
            "## Proposed anchor epochs",
            "",
            "| Candidate | K | Reference cutoff (UTC) | Effective cutoff (UTC) | Distance limit "
            "| Ambiguity margin |",
            "| --- | ---: | --- | --- | ---: | ---: |",
        ]
    )
    for candidate in report["candidate_schedules"]:
        for epoch in candidate["proposed_epochs"]:
            thresholds = epoch["thresholds"]
            lines.append(
                f"| {candidate['candidate']} | {epoch['k']} | {epoch['reference_cutoff_utc']} | "
                f"{epoch['effective_cutoff_utc']} | {thresholds['distance_exclusive']} | "
                f"{thresholds['ambiguity_margin_inclusive']} |"
            )
    lines.extend(
        [
            "",
            "The JSON pairs each proposed label with its profile rationale and, where measured, "
            "the reference state's native means and standard deviations.",
            "",
            "## Historical diagnostics",
            "",
        ]
    )
    for check in report["diagnostics"]:
        status = check["status"]
        if status == "evaluated":
            states = check["states"]
            distances = [state["distance"] for state in states if state["distance"] is not None]
            distance_text = (
                f", median assigned distance {_stats(distances)['median']:.6g}" if distances else ""
            )
            status = f"{len(distances)}/{check['k']} states matched{distance_text}"
        else:
            status = f"{status} ({check['reason']})"
        lines.append(
            f"- {check['case']}, {check['candidate']}, K{check['k']}, "
            f"{check['requested_reference_week']} to {check['week']}. {status}."
        )
    if not report["diagnostics"]:
        lines.append("The manifest supplied no historical diagnostic pairs.")
    return "\n".join(lines) + "\n"


def _output_files(output: Path) -> list[Path]:
    files = [output / name for name in ("replay.json", "metrics.csv", "report.md")]
    for path in files:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"output already exists: {path}")
    return files


def _write_outputs(output: Path, report: dict) -> None:
    json_path, csv_path, markdown_path = _output_files(output)
    payload = json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
    table = [_table_fields(group) for group in report["groups"]]
    columns = list(dict.fromkeys(key for row in table for key in row))
    markdown = _markdown(report)
    output.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        with json_path.open("x", encoding="utf-8", newline="\n") as stream:
            created.append(json_path)
            stream.write(payload + "\n")
        with csv_path.open("x", encoding="utf-8", newline="") as stream:
            created.append(csv_path)
            writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        with markdown_path.open("x", encoding="utf-8", newline="\n") as stream:
            created.append(markdown_path)
            stream.write(markdown)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument(
        "--gold-root", required=True, type=Path, help="Medallion root containing gold/"
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        root = args.gold_root.resolve()
        output = args.output_dir.resolve()
        repo_lake = _FEATURE_POLICY.parents[1] / "lake"
        configured_lake = Path(os.environ.get("XDL_MEDALLION_ROOT", str(repo_lake))).expanduser()
        if any(
            output.is_relative_to(path.resolve()) for path in (root, repo_lake, configured_lake)
        ):
            raise ValueError("output directory must be outside the medallion roots")
        _output_files(output)
        raw = args.manifest.read_bytes()
        report = replay(json.loads(raw, object_pairs_hook=_unique_pairs), root)
        report["provenance"]["manifest_file_sha256"] = hashlib.sha256(raw).hexdigest()
        _write_outputs(output, report)
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(2, f"identity replay: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
