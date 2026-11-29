"""Immutable, locally verified identity policies, indexed independently for each K.

Documents use schema ``regime-identity-policy.v1`` and contain an ``epochs``
array. Each epoch is independently canonicalized and hashed, so appending a
future epoch does not alter the digest of an earlier effective policy. No
policy is activated by this module: callers must supply reviewed documents and
must inject a verifier for checking the pinned Gold reference.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .dates import exclusive_cutoff
from .policy import load_feature_policy

_SCHEMA = "regime-identity-policy.v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ID = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_ESTIMATE_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)$")
_FEATURE_POLICY_SHA256 = "affc81f9d1eccde54721600ef1e6ac64f7c62d45c9c3d98d41894d206ca921d6"
_FEATURE_POLICY_PATH = (
    Path(__file__).resolve().parents[2] / "data/engine_eval_feature_policy_v1.json"
)


def canonical_json(value: Any) -> bytes:
    """Encode JSON deterministically for document and feature tuple checksums."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_verified_gold_reference(root: Path, evidence: ReferenceEvidence) -> dict[str, Any] | None:
    """Read the pinned Gold model without resolving the anchor's own identity policy."""
    from .medallion import estimate_manifest_reference, load_verified_model_estimate

    try:
        if (
            not _ESTIMATE_ID.fullmatch(evidence.estimate_id)
            or feature_tuple_sha256(evidence.features) != evidence.feature_tuple_sha256
        ):
            return None
        manifest = estimate_manifest_reference(root, evidence.estimate_id)
        if manifest["gold_estimate_manifest_sha256"] != evidence.manifest_sha256:
            return None
        result = load_verified_model_estimate(
            root,
            evidence.estimate_id,
            {
                "estimate_id": evidence.estimate_id,
                "k": evidence.k,
                "feature_tuple_sha256": evidence.feature_tuple_sha256,
                "feature_policy_sha256": _FEATURE_POLICY_SHA256,
            },
        )
        if result is None:
            return None
        summary, _ = result
        if (
            tuple(summary["feature_names"]) == evidence.features
            and exclusive_cutoff(date.fromisoformat(summary["as_of_date"])) == evidence.cutoff_utc
            and summary["gold_estimate_manifest_sha256"] == evidence.manifest_sha256
        ):
            return summary
    except OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError:
        pass
    return None


def gold_reference_verifier(root: Path) -> ReferenceVerifier:
    """Build a read-only verifier for a registry's pinned Gold model references.

    Reference availability is a separate assertion reviewed and checked by the registry.
    """

    def verify(evidence: ReferenceEvidence) -> bool:
        return load_verified_gold_reference(root, evidence) is not None

    return verify


def feature_tuple_sha256(features: Sequence[str]) -> str:
    return hashlib.sha256(canonical_json(list(features))).hexdigest()


def _utc(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not _TIMESTAMP.fullmatch(value):
        raise ValueError(f"{field} must be an ISO-8601 UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 UTC timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ValueError(f"{field} must be UTC")
    return parsed.astimezone(UTC)


def _text(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or any(unicodedata.category(char).startswith("C") for char in value)
    ):
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _sha(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase SHA256 hex digest")
    return value


@dataclass(frozen=True, slots=True)
class ReferenceEvidence:
    k: int
    estimate_id: str
    manifest_sha256: str
    cutoff_utc: datetime
    available_at_utc: datetime
    features: tuple[str, ...]
    feature_tuple_sha256: str


@dataclass(frozen=True, slots=True)
class IdentityEpoch:
    k: int
    namespace: str
    policy_id: str
    effective_cutoff_utc: datetime
    reference_estimate_id: str
    manifest_sha256: str
    reference_cutoff_utc: datetime
    reference_available_at_utc: datetime
    features: tuple[str, ...]
    feature_tuple_sha256: str
    reviewed_at_utc: datetime
    approved_at_utc: datetime
    distance_threshold: float
    ambiguity_margin: float
    stable_ids: tuple[str, ...]
    labels: tuple[str, ...]
    feature_profiles: Mapping[str, str]
    effective_digest: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "features", tuple(self.features))
        object.__setattr__(self, "stable_ids", tuple(self.stable_ids))
        object.__setattr__(self, "labels", tuple(self.labels))
        object.__setattr__(self, "feature_profiles", MappingProxyType(dict(self.feature_profiles)))


ReferenceVerifier = Callable[[ReferenceEvidence], bool]


@dataclass(frozen=True, slots=True, init=False)
class IdentityPolicyRegistry:
    """Validated policy epochs, stored in immutable per-K namespaces."""

    epochs_by_k: Mapping[int, tuple[IdentityEpoch, ...]]
    document_sha256: str

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        raise TypeError("use IdentityPolicyRegistry.from_document or .load")

    @classmethod
    def from_document(
        cls,
        document: Mapping[str, Any],
        *,
        verifier: ReferenceVerifier,
    ) -> IdentityPolicyRegistry:
        if not callable(verifier):
            raise TypeError("a Gold reference verifier callback is required")
        try:
            document = json.loads(canonical_json(document), object_pairs_hook=_unique_pairs)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("policy document must contain valid JSON values") from exc
        if not isinstance(document, Mapping) or set(document) != {"schema_version", "epochs"}:
            raise ValueError("policy document must contain exactly schema_version and epochs")
        if document["schema_version"] != _SCHEMA:
            raise ValueError(f"schema_version must be {_SCHEMA!r}")
        rows = document["epochs"]
        if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
            raise ValueError("epochs must be an array")
        feature_policy = load_feature_policy(_FEATURE_POLICY_PATH)
        if feature_policy.source_sha256 != _FEATURE_POLICY_SHA256:
            raise ValueError("pinned feature policy checksum mismatch")
        grouped: dict[int, list[IdentityEpoch]] = {}
        seen_policy_ids: set[tuple[int, str]] = set()
        for index, row in enumerate(rows):
            epoch = _parse_epoch(row, index, verifier, feature_policy.feature_sets)
            if (epoch.k, epoch.policy_id) in seen_policy_ids:
                raise ValueError(f"duplicate policy_id for K={epoch.k}: {epoch.policy_id}")
            seen_policy_ids.add((epoch.k, epoch.policy_id))
            epoch_ids: set[str] = set()
            epoch_labels: set[str] = set()
            for identity, label in zip(epoch.stable_ids, epoch.labels, strict=True):
                if identity in epoch_ids:
                    raise ValueError(f"duplicate stable_id for K={epoch.k}: {identity}")
                if label.casefold() in epoch_labels:
                    raise ValueError(f"duplicate label for K={epoch.k}: {label}")
                epoch_ids.add(identity)
                epoch_labels.add(label.casefold())
            grouped.setdefault(epoch.k, []).append(epoch)

        for k, epochs in grouped.items():
            epochs.sort(key=lambda item: item.effective_cutoff_utc)
            cutoffs = [epoch.effective_cutoff_utc for epoch in epochs]
            if len(cutoffs) != len(set(cutoffs)):
                raise ValueError(f"overlapping identity policy epochs for K={k}")
        frozen = MappingProxyType({k: tuple(v) for k, v in grouped.items()})
        doc_hash = hashlib.sha256(canonical_json(document)).hexdigest()
        registry = object.__new__(cls)
        object.__setattr__(registry, "epochs_by_k", frozen)
        object.__setattr__(registry, "document_sha256", doc_hash)
        return registry

    @classmethod
    def load(cls, path: Path, *, verifier: ReferenceVerifier) -> IdentityPolicyRegistry:
        raw = path.read_bytes()
        sidecar = path.with_suffix(".sha256")
        if not sidecar.is_file():
            raise FileNotFoundError(f"Identity policy checksum is missing: {sidecar}")
        words = sidecar.read_text(encoding="utf-8").split()
        if not words or not _SHA256.fullmatch(words[0]):
            raise ValueError("identity policy sidecar must begin with a lowercase SHA256 digest")
        if hashlib.sha256(raw).hexdigest() != words[0]:
            raise ValueError("identity policy file checksum does not match its sidecar")
        try:
            doc = json.loads(raw, object_pairs_hook=_unique_pairs)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("identity policy is not valid UTF-8 JSON") from exc
        return cls.from_document(doc, verifier=verifier)

    def resolve(self, k: int, cutoff: datetime | str) -> IdentityEpoch | None:
        """Return the latest epoch effective at a UTC cutoff, or None before activation."""
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")
        instant = _utc(cutoff, "cutoff") if isinstance(cutoff, str) else cutoff
        if (
            not isinstance(instant, datetime)
            or instant.tzinfo is None
            or instant.utcoffset() != UTC.utcoffset(instant)
        ):
            raise ValueError("cutoff must be timezone-aware UTC")
        found = None
        for epoch in self.epochs_by_k.get(k, ()):
            if epoch.effective_cutoff_utc <= instant:
                found = epoch
            else:
                break
        return found


def _parse_epoch(
    row: Any, index: int, verifier: ReferenceVerifier, feature_sets: Mapping[int, Any]
) -> IdentityEpoch:
    prefix = f"epochs[{index}]"
    required = {
        "k",
        "namespace",
        "policy_id",
        "effective_cutoff_utc",
        "reference",
        "reviewed_at_utc",
        "approved_at_utc",
        "matching_thresholds",
        "identities",
    }
    if not isinstance(row, Mapping) or set(row) != required:
        raise ValueError(f"{prefix} has missing or unknown fields")
    k = row["k"]
    if isinstance(k, bool) or not isinstance(k, int) or k not in (4, 5):
        raise ValueError(f"{prefix}.k must be 4 or 5")
    namespace = _text(row["namespace"], f"{prefix}.namespace")
    if namespace != f"k{k}":
        raise ValueError(f"{prefix}.namespace must be 'k{k}'")
    policy_id = _text(row["policy_id"], f"{prefix}.policy_id")
    effective = _utc(row["effective_cutoff_utc"], f"{prefix}.effective_cutoff_utc")
    reviewed = _utc(row["reviewed_at_utc"], f"{prefix}.reviewed_at_utc")
    approved = _utc(row["approved_at_utc"], f"{prefix}.approved_at_utc")
    reference = row["reference"]
    ref_fields = {
        "estimate_id",
        "manifest_sha256",
        "cutoff_utc",
        "available_at_utc",
        "features",
        "feature_tuple_sha256",
    }
    if not isinstance(reference, Mapping) or set(reference) != ref_fields:
        raise ValueError(f"{prefix}.reference has missing or unknown fields")
    estimate_id = _text(reference["estimate_id"], f"{prefix}.reference.estimate_id")
    if not _ESTIMATE_ID.fullmatch(estimate_id):
        raise ValueError(f"{prefix}.reference.estimate_id is invalid")
    manifest_hash = _sha(reference["manifest_sha256"], f"{prefix}.reference.manifest_sha256")
    ref_cutoff = _utc(reference["cutoff_utc"], f"{prefix}.reference.cutoff_utc")
    available = _utc(reference["available_at_utc"], f"{prefix}.reference.available_at_utc")
    features_value = reference["features"]
    if (
        isinstance(features_value, (str, bytes))
        or not isinstance(features_value, Sequence)
        or not features_value
    ):
        raise ValueError(f"{prefix}.reference.features must be a non-empty ordered array")
    features = tuple(_text(name, f"{prefix}.reference.features") for name in features_value)
    if len(set(features)) != len(features):
        raise ValueError(f"{prefix}.reference.features must be unique")
    feature_hash = _sha(
        reference["feature_tuple_sha256"], f"{prefix}.reference.feature_tuple_sha256"
    )
    if feature_tuple_sha256(features) != feature_hash:
        raise ValueError(f"{prefix} feature tuple checksum mismatch")
    pinned = feature_sets[k]
    if pinned.k != k or features != pinned.features or feature_hash != pinned.feature_tuple_sha256:
        raise ValueError(f"{prefix} K and features do not match the pinned feature policy")
    if not ref_cutoff <= available <= reviewed <= approved < effective:
        raise ValueError(
            f"{prefix} requires cutoff <= availability <= review <= approval < activation"
        )
    thresholds = row["matching_thresholds"]
    if not isinstance(thresholds, Mapping) or set(thresholds) != {"distance", "ambiguity_margin"}:
        raise ValueError(f"{prefix}.matching_thresholds must define distance and ambiguity_margin")
    distance, margin = thresholds["distance"], thresholds["ambiguity_margin"]
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in (distance, margin)):
        raise ValueError(f"{prefix}.matching_thresholds values must be numbers")
    try:
        distance, margin = float(distance), float(margin)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{prefix}.matching_thresholds values are out of range") from exc
    if not (math.isfinite(distance) and distance > 0 and math.isfinite(margin) and margin >= 0):
        raise ValueError(f"{prefix}.matching_thresholds values are out of range")
    identities = row["identities"]
    if (
        isinstance(identities, (str, bytes))
        or not isinstance(identities, Sequence)
        or not identities
    ):
        raise ValueError(f"{prefix}.identities must be a non-empty array")
    ids: list[str] = []
    labels: list[str] = []
    profiles: dict[str, str] = {}
    for j, identity in enumerate(identities):
        if not isinstance(identity, Mapping) or set(identity) != {
            "stable_id",
            "label",
            "feature_profile",
        }:
            raise ValueError(f"{prefix}.identities[{j}] has missing or unknown fields")
        stable_id = _text(identity["stable_id"], f"{prefix}.stable_id")
        if not _ID.fullmatch(stable_id):
            raise ValueError(
                f"{prefix}.stable_id must use lowercase letters, digits or underscores"
            )
        label = _text(identity["label"], f"{prefix}.label")
        profile = _text(identity["feature_profile"], f"{prefix}.feature_profile")
        if (
            len(label) > 80
            or len(label.split()) > 10
            or not label.isascii()
            or not label[0].isalpha()
        ):
            raise ValueError(f"{prefix} labels must be concise English labels")
        if stable_id in ids or " ".join(label.split()).casefold() in {
            " ".join(item.split()).casefold() for item in labels
        }:
            raise ValueError(f"{prefix} has duplicate stable IDs or labels")
        ids.append(stable_id)
        labels.append(label)
        profiles[stable_id] = profile
    if len(ids) != k:
        raise ValueError(f"{prefix} must define exactly K={k} identities")
    evidence = ReferenceEvidence(
        k, estimate_id, manifest_hash, ref_cutoff, available, features, feature_hash
    )
    if verifier(evidence) is not True:
        raise ValueError(f"{prefix} Gold reference verification failed")

    # Construct the digest from exactly the normalized values exposed to callers.
    def timestamp(value: datetime) -> str:
        return value.isoformat(timespec="microseconds").replace("+00:00", "Z")

    epoch_body = {
        "k": k,
        "namespace": namespace,
        "policy_id": policy_id,
        "effective_cutoff_utc": timestamp(effective),
        "reference": {
            "estimate_id": estimate_id,
            "manifest_sha256": manifest_hash,
            "cutoff_utc": timestamp(ref_cutoff),
            "available_at_utc": timestamp(available),
            "features": list(features),
            "feature_tuple_sha256": feature_hash,
        },
        "reviewed_at_utc": timestamp(reviewed),
        "approved_at_utc": timestamp(approved),
        "matching_thresholds": {"distance": distance, "ambiguity_margin": margin},
        "identities": [
            {"stable_id": i, "label": label, "feature_profile": profiles[i]}
            for i, label in zip(ids, labels, strict=True)
        ],
    }
    digest = hashlib.sha256(canonical_json(epoch_body)).hexdigest()
    return IdentityEpoch(
        k,
        namespace,
        policy_id,
        effective,
        estimate_id,
        manifest_hash,
        ref_cutoff,
        available,
        features,
        feature_hash,
        reviewed,
        approved,
        float(distance),
        float(margin),
        tuple(ids),
        tuple(labels),
        MappingProxyType(profiles),
        digest,
    )
