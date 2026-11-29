from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from regime_engine.identity_policy import (
    IdentityPolicyRegistry,
    ReferenceEvidence,
    feature_tuple_sha256,
    gold_reference_verifier,
)
from regime_engine.policy import load_feature_policy


def _epoch(*, k: int = 4, effective: str = "2025-01-01T00:00:00Z", policy_id: str = "v1") -> dict:
    features = list(
        load_feature_policy(
            Path(__file__).resolve().parents[1] / "data/engine_eval_feature_policy_v1.json"
        )
        .feature_sets[k]
        .features
    )
    return {
        "k": k,
        "namespace": f"k{k}",
        "policy_id": policy_id,
        "effective_cutoff_utc": effective,
        "reference": {
            "estimate_id": f"gold-{k}-2024-12-31",
            "manifest_sha256": "a" * 64,
            "cutoff_utc": "2024-12-31T00:00:00Z",
            "available_at_utc": "2024-12-31T01:00:00Z",
            "features": features,
            "feature_tuple_sha256": feature_tuple_sha256(features),
        },
        "reviewed_at_utc": "2024-12-31T02:00:00Z",
        "approved_at_utc": "2024-12-31T03:00:00Z",
        "matching_thresholds": {"distance": 0.7, "ambiguity_margin": 0.05},
        "identities": [
            {
                "stable_id": "anchor_a",
                "label": "High feature A",
                "feature_profile": "Higher feature A; lower feature B.",
            },
            {
                "stable_id": "anchor_b",
                "label": "High feature B",
                "feature_profile": "Higher feature B; lower feature A.",
            },
        ]
        + [
            {
                "stable_id": f"anchor_{i}",
                "label": f"Feature profile {i}",
                "feature_profile": "Measured feature profile.",
            }
            for i in range(2, k)
        ],
    }


def _document(*epochs: dict) -> dict:
    return {"schema_version": "regime-identity-policy.v1", "epochs": list(epochs)}


def _registry(document: dict, verifier=lambda evidence: True) -> IdentityPolicyRegistry:
    return IdentityPolicyRegistry.from_document(document, verifier=verifier)


def test_resolves_by_utc_cutoff_and_separates_k_namespaces() -> None:
    first = _epoch()
    k5 = _epoch(k=5)
    registry = _registry(_document(first, k5))

    assert registry.resolve(4, "2024-12-31T23:59:59Z") is None
    resolved = registry.resolve(4, "2025-01-01T00:00:00Z")
    assert resolved is not None
    assert resolved.namespace == "k4"
    assert registry.resolve(5, datetime(2025, 1, 1, tzinfo=UTC)).namespace == "k5"
    assert registry.resolve(6, "2025-01-01T00:00:00Z") is None


def test_appending_later_epoch_does_not_change_effective_digest() -> None:
    first = _epoch()
    before = _registry(_document(first)).resolve(4, "2025-01-02T00:00:00Z")
    later = _epoch(effective="2026-01-01T00:00:00Z", policy_id="v2")
    later["reference"]["cutoff_utc"] = "2025-12-31T00:00:00Z"
    later["reference"]["available_at_utc"] = "2025-12-31T01:00:00Z"
    later["reference"]["estimate_id"] = "gold-4-2025-12-31"
    later["reviewed_at_utc"] = "2025-12-31T02:00:00Z"
    later["approved_at_utc"] = "2025-12-31T03:00:00Z"
    after = _registry(_document(first, later)).resolve(4, "2025-01-02T00:00:00Z")

    assert before is not None and after is not None
    assert after.effective_digest == before.effective_digest


def test_reference_verifier_receives_pinned_gold_contract() -> None:
    seen = []
    registry = _registry(
        _document(_epoch()), verifier=lambda evidence: seen.append(evidence) or True
    )

    assert registry.resolve(4, "2025-01-01T00:00:00Z") is not None
    assert seen[0].k == 4
    assert seen[0].estimate_id == "gold-4-2024-12-31"
    assert seen[0].manifest_sha256 == "a" * 64
    assert seen[0].feature_tuple_sha256 == feature_tuple_sha256(seen[0].features)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda e: e["reference"].update(feature_tuple_sha256="0" * 64), "feature tuple checksum"),
        (lambda e: e["reference"].update(manifest_sha256="bad"), "lowercase SHA256"),
        (lambda e: e.update(namespace="k3"), "namespace"),
        (lambda e: e.update(approved_at_utc="2025-01-02T00:00:00Z"), "requires cutoff"),
        (lambda e: e["matching_thresholds"].update(distance=-1), "out of range"),
        (lambda e: e["identities"][1].update(stable_id="anchor_a"), "duplicate stable IDs"),
        (
            lambda e: e["identities"][1].update(label="high FEATURE A"),
            "duplicate stable IDs or labels",
        ),
        (
            lambda e: e["reference"].update(cutoff_utc="2025-01-02T00:00:00Z"),
            "requires cutoff",
        ),
    ],
)
def test_rejects_invalid_epoch_contract(mutate, message: str) -> None:
    row = _epoch()
    mutate(row)
    with pytest.raises(ValueError, match=message):
        _registry(_document(row))


def test_rejects_duplicate_activation_and_failed_reference_verification() -> None:
    with pytest.raises(ValueError, match="overlapping"):
        _registry(_document(_epoch(), _epoch(policy_id="v2")))
    with pytest.raises(ValueError, match="Gold reference verification failed"):
        IdentityPolicyRegistry.from_document(_document(_epoch()), verifier=lambda evidence: False)


def test_load_verifies_raw_file_checksum(tmp_path) -> None:
    document = _document(_epoch())
    path = tmp_path / "identity_policy.json"
    raw = json.dumps(document, indent=2).encode()
    path.write_bytes(raw)
    path.with_suffix(".sha256").write_text(
        hashlib.sha256(raw).hexdigest() + "  identity_policy.json\n"
    )

    assert (
        IdentityPolicyRegistry.load(path, verifier=lambda evidence: True).resolve(
            4, "2025-01-02T00:00:00Z"
        )
        is not None
    )
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="does not match"):
        IdentityPolicyRegistry.load(path, verifier=lambda evidence: True)


def test_registry_and_epoch_exposed_data_are_immutable() -> None:
    registry = _registry(_document(_epoch()))
    with pytest.raises(TypeError):
        registry.epochs_by_k[3] = ()
    epoch = registry.resolve(4, "2025-01-02T00:00:00Z")
    assert epoch is not None
    with pytest.raises(TypeError):
        epoch.feature_profiles["anchor_a"] = "changed"


def test_snapshot_survives_callback_mutation() -> None:
    document = _document(_epoch())
    expected = _registry(document).resolve(4, "2025-01-01T00:00:00Z")

    def mutate(evidence):
        document["epochs"][0]["identities"][0]["label"] = "Changed externally"
        return True

    actual = _registry(document, verifier=mutate).resolve(4, "2025-01-01T00:00:00Z")
    assert actual == expected


@pytest.mark.parametrize("field", ["cutoff_utc", "available_at_utc"])
def test_reference_time_order(field) -> None:
    row = _epoch()
    row["reference"][field] = "2025-01-01T00:00:00Z"
    with pytest.raises(ValueError, match="requires cutoff"):
        _registry(_document(row))


@pytest.mark.parametrize("value", ["2025-01-01T00:00:00.0000001Z", "2025-01-01"])
def test_rejects_imprecise_or_non_timestamp_cutoff(value) -> None:
    with pytest.raises(ValueError, match="timestamp"):
        _registry(_document(_epoch(effective=value)))


def test_equal_approval_activation_rejected_and_timestamps_canonicalized() -> None:
    row = _epoch()
    row["approved_at_utc"] = row["effective_cutoff_utc"]
    with pytest.raises(ValueError, match="requires cutoff"):
        _registry(_document(row))
    first = _epoch()
    alternate = _epoch(effective="2025-01-01T00:00:00.000000+00:00")
    assert _registry(_document(first)).resolve(
        4, first["effective_cutoff_utc"]
    ).effective_digest == (
        _registry(_document(alternate)).resolve(4, first["effective_cutoff_utc"]).effective_digest
    )


def test_rejects_unpinned_features_and_unsafe_ids() -> None:
    row = _epoch()
    row["reference"]["features"].reverse()
    row["reference"]["feature_tuple_sha256"] = feature_tuple_sha256(row["reference"]["features"])
    with pytest.raises(ValueError, match="pinned feature"):
        _registry(_document(row))
    row = _epoch()
    row["reference"]["estimate_id"] = "../escape"
    with pytest.raises(ValueError, match="estimate_id is invalid"):
        _registry(_document(row))
    row = _epoch()
    row["identities"][0]["stable_id"] = "A/../B"
    with pytest.raises(ValueError, match="stable_id"):
        _registry(_document(row))


def test_label_normalization_controls_and_symbols() -> None:
    row = _epoch()
    row["identities"][0]["label"] = "USD+ high"
    row["identities"][1]["label"] = "USD- high"
    _registry(_document(row))
    row["identities"][1]["label"] = "usd+   HIGH"
    with pytest.raises(ValueError, match="duplicate"):
        _registry(_document(row))
    row["identities"][1]["label"] = "control\nlabel"
    with pytest.raises(ValueError):
        _registry(_document(row))


def test_duplicate_keys_rejected_and_direct_registry_constructor_blocked(tmp_path) -> None:
    path = tmp_path / "identity_policy.json"
    raw = b'{"schema_version":"regime-identity-policy.v1","epochs":[],"epochs":[]}'
    path.write_bytes(raw)
    path.with_suffix(".sha256").write_text(hashlib.sha256(raw).hexdigest())
    with pytest.raises(ValueError, match="duplicate JSON key"):
        IdentityPolicyRegistry.load(path, verifier=lambda evidence: True)
    with pytest.raises(TypeError, match="use IdentityPolicyRegistry"):
        IdentityPolicyRegistry({}, "a" * 64)


def test_huge_numeric_threshold_rejected() -> None:
    row = _epoch()
    row["matching_thresholds"]["distance"] = 10**400
    with pytest.raises(ValueError, match="out of range"):
        _registry(_document(row))


@pytest.mark.parametrize("matching_policy", [True, False])
def test_real_gold_verifier_checks_manifest_and_summary(
    tmp_path, monkeypatch, matching_policy
) -> None:
    from dataclasses import replace

    import test_medallion_coverage as fixture

    policy_path = Path(__file__).resolve().parents[1] / "data/engine_eval_feature_policy_v1.json"
    policy = load_feature_policy(policy_path)
    features = policy.feature_sets[4].features
    monkeypatch.setattr(fixture, "FEATURES", features)
    original = fixture.write_medallion

    def write_with_hash(*args, **kwargs):
        args = list(args)
        args[4] = policy.source_sha256 if matching_policy else "0" * 64
        model_id, features, _, result = args[9][4]
        args[9] = {4: (model_id, features, feature_tuple_sha256(features), result)}
        return original(*args, **kwargs)

    monkeypatch.setattr(fixture, "write_medallion", write_with_hash)

    fixture._write(tmp_path, "2026-01-02", "estimate-early")
    manifest = tmp_path / "gold/_metadata/regime_engine/estimate_id=estimate-early/manifest.parquet"
    loaded = fixture.load_existing_estimate(
        tmp_path,
        "estimate-early",
        {
            "estimate_id": "estimate-early",
            "k": 4,
            "feature_tuple_sha256": feature_tuple_sha256(features),
        },
    )
    assert loaded is not None
    assert loaded[0]["feature_policy_sha256"] == (
        policy.source_sha256 if matching_policy else "0" * 64
    )
    evidence = ReferenceEvidence(
        4,
        "estimate-early",
        hashlib.sha256(manifest.read_bytes()).hexdigest(),
        datetime(2026, 1, 10, tzinfo=UTC),
        datetime(2026, 1, 10, tzinfo=UTC),
        features,
        feature_tuple_sha256(features),
    )
    verify = gold_reference_verifier(tmp_path)
    assert verify(evidence) is matching_policy
    if not matching_policy:
        return
    assert not verify(replace(evidence, k=5))
    assert not verify(replace(evidence, estimate_id="../escape"))
    assert not verify(replace(evidence, features=tuple(reversed(features))))
    assert not verify(replace(evidence, cutoff_utc=datetime(2026, 1, 9, tzinfo=UTC)))
    manifest.write_bytes(manifest.read_bytes() + b"changed")
    assert not verify(evidence)
