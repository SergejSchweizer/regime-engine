from __future__ import annotations

import hashlib
import json
import logging
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_medallion_coverage import FEATURES, _result, _snapshot
from test_summary_migration import _gold_pair, _seed_legacy_gold

import regime_engine.migration_cli as cli
import regime_engine.summary_migration as migration
from regime_engine.dates import exclusive_cutoff
from regime_engine.identity_policy import (
    IdentityPolicyRegistry,
    ReferenceEvidence,
    gold_reference_verifier,
)
from regime_engine.medallion import (
    load_existing_estimate,
    load_verified_model_estimate,
    sha256_file,
    write_medallion,
)
from regime_engine.policy import load_feature_policy
from regime_engine.publisher import make_records
from regime_engine.state_identity import map_state_identity

_PINNED_FEATURES = Path(__file__).resolve().parents[1] / "data/engine_eval_feature_policy_v1.json"
_ANCHOR_DATE = date(2026, 1, 13)
_FIRST_DATE = date(2026, 1, 20)
_SECOND_DATE = date(2026, 1, 27)


def _write_pair(root, name, as_of, context=None, *, no_policy=False):
    policy = load_feature_policy(_PINNED_FEATURES)
    source = _snapshot()
    values = (
        source.long.pivot(index="timestamp_m1", columns="feature_name", values="value")
        .reindex(columns=FEATURES)
        .dropna()
    )
    base = _result(values)
    models = {}
    source_rows = []
    for k, feature_set in policy.feature_sets.items():
        names = feature_set.features
        renamed_values = values.set_axis(names, axis=1)
        source_rows.append(
            source.long.assign(
                feature_name=source.long.feature_name.replace(
                    dict(zip(FEATURES, names, strict=True))
                )
            )
        )
        means = np.repeat((np.arange(k) * 10.0)[:, None], len(names), axis=1)
        covariances = np.tile(np.eye(len(names)), (k, 1, 1))
        result = replace(
            base,
            values=renamed_values,
            model=SimpleNamespace(
                startprob_=np.full(k, 1 / k),
                transmat_=np.eye(k),
                means_=means,
                covars_=covariances,
            ),
            native_means=means,
            native_covariances=covariances,
            filtered_probabilities=np.full((len(values), k), 1 / k),
            expected_state_share_pct=[100 / k] * k,
            selected_state_share_pct=[100.0] + [0.0] * (k - 1),
        )
        models[k] = (feature_set.model_id, names, feature_set.feature_tuple_sha256, result)
    source = replace(
        source,
        long=pd.concat(source_rows).drop_duplicates(),
        cutoff_exclusive=exclusive_cutoff(as_of),
    )
    ids = {k: f"{name}-k{k}" for k in models}
    options = {}
    if context is not None:
        options = {
            "state_identity_by_k": {4: lambda summary: map_state_identity(summary, *context)},
            "state_identity_context_by_k": {4: context},
        }
    elif no_policy:
        options = {"state_identity_by_k": {4: lambda summary: map_state_identity(summary, None)}}
    write_medallion(
        root,
        name,
        as_of,
        source,
        policy.source_sha256,
        "source",
        "code",
        ids,
        {"estimate_ids": {str(k): key for k, key in ids.items()}, "source_sha256": "source"},
        models,
        persist_bronze=False,
        **options,
    )
    projection = load_verified_model_estimate(root, ids[4], {"estimate_id": ids[4]})
    assert projection is not None
    return projection[0]


def _policy_row(reference, name, effective):
    cutoff = exclusive_cutoff(date.fromisoformat(reference["as_of_date"]))
    return {
        "k": 4,
        "namespace": "k4",
        "policy_id": name,
        "effective_cutoff_utc": exclusive_cutoff(effective).isoformat(),
        "reference": {
            "estimate_id": reference["estimate_id"],
            "manifest_sha256": reference["gold_estimate_manifest_sha256"],
            "cutoff_utc": cutoff.isoformat(),
            "available_at_utc": (cutoff + timedelta(hours=1)).isoformat(),
            "features": reference["feature_names"],
            "feature_tuple_sha256": reference["feature_tuple_sha256"],
        },
        "reviewed_at_utc": (cutoff + timedelta(hours=2)).isoformat(),
        "approved_at_utc": (cutoff + timedelta(hours=3)).isoformat(),
        "matching_thresholds": {"distance": 0.7, "ambiguity_margin": 0.05},
        "identities": [
            {
                "stable_id": f"{name}_{index}",
                "label": f"State {index}",
                "feature_profile": f"Reviewed profile {index}",
            }
            for index in range(4)
        ],
    }


def _policy_file(path, *rows):
    raw = json.dumps({"schema_version": "regime-identity-policy.v1", "epochs": rows}).encode()
    path.write_bytes(raw)
    path.with_suffix(".sha256").write_text(hashlib.sha256(raw).hexdigest())
    return path


@pytest.fixture
def chained_catalog(tmp_path):
    root = tmp_path / "lake"
    anchor = _write_pair(root, "anchor", _ANCHOR_DATE)
    first = _policy_row(anchor, "first", _FIRST_DATE)
    path = _policy_file(tmp_path / "policy.json", first)
    verifier = gold_reference_verifier(root)
    first_epoch = IdentityPolicyRegistry.load(path, verifier=verifier).resolve(
        4, exclusive_cutoff(_FIRST_DATE)
    )
    labeled_anchor = _write_pair(root, "first", _FIRST_DATE, (first_epoch, anchor))
    second = _policy_row(labeled_anchor, "second", _SECOND_DATE)
    _policy_file(path, first, second)
    successor = IdentityPolicyRegistry.load(path, verifier=verifier).resolve(
        4, exclusive_cutoff(_SECOND_DATE)
    )
    _write_pair(root, "second", _SECOND_DATE, (successor, labeled_anchor))
    return root, path, first, second


def test_successor_anchor_verifies_labeled_gold_with_original_pins(chained_catalog):
    root, _, _, second = chained_catalog
    evidence = ReferenceEvidence(
        4,
        second["reference"]["estimate_id"],
        second["reference"]["manifest_sha256"],
        datetime.fromisoformat(second["reference"]["cutoff_utc"]),
        datetime.fromisoformat(second["reference"]["available_at_utc"]),
        tuple(second["reference"]["features"]),
        second["reference"]["feature_tuple_sha256"],
    )
    with pytest.raises(RuntimeError, match="requires a validated epoch"):
        load_existing_estimate(root, evidence.estimate_id, {"estimate_id": evidence.estimate_id})

    verify = gold_reference_verifier(root)
    assert verify(evidence)
    assert not verify(replace(evidence, k=5))
    assert not verify(replace(evidence, manifest_sha256="0" * 64))
    assert not verify(replace(evidence, cutoff_utc=evidence.cutoff_utc - timedelta(days=1)))
    assert not verify(replace(evidence, features=tuple(reversed(evidence.features))))
    manifest = pd.read_parquet(
        root / f"gold/_metadata/regime_engine/estimate_id={evidence.estimate_id}/manifest.parquet"
    )
    artifact = root / manifest.loc[manifest["artifact_type"] == "serialized_model", "path"].item()
    artifact.write_bytes(artifact.read_bytes() + b"corrupted artifact")
    assert not verify(evidence)


def _published_rows(gold):
    rows = {4: [], 5: []}
    for k, estimates in gold.items():
        for estimate_id, model in estimates.items():
            cutoff = date.fromisoformat(model.summary["as_of_date"])
            payload = make_records(
                model.summary,
                model.inference,
                cutoff,
                state_identity_context=model.state_identity_context,
            )[0][1]
            rows[k].append(
                migration.PublishedRow(
                    estimate_id,
                    None,
                    cutoff,
                    "summary",
                    None,
                    None,
                    json.dumps(payload),
                    datetime.combine(cutoff, datetime.min.time(), tzinfo=UTC),
                )
            )
    return rows


def _mock_database(monkeypatch, root, path, rows, *, apply=False):
    settings = SimpleNamespace(
        medallion_dir=root,
        identity_policy_path=path,
        destination_schema="regime_engine",
        destination=SimpleNamespace(database="isolated-fixture"),
        log_dir=root.parent,
    )
    monkeypatch.setattr(migration, "_connect_database", lambda _: nullcontext())
    monkeypatch.setattr(
        migration,
        "_read_database_rows",
        lambda *_args, **kwargs: migration.DatabaseSnapshot(
            rows,
            {4: "a" * 64, 5: "b" * 64},
            migration.PreflightSession("isolated-fixture", 1, 1) if apply else None,
            date_keyed_schema="verify_session" in kwargs,
        ),
    )
    return settings


def test_mixed_catalog_apply_preserves_labels_and_passes_verified_context(
    chained_catalog,
    monkeypatch,
):
    root, path, _, _ = chained_catalog
    legacy, rows, _ = _gold_pair()
    _seed_legacy_gold(root, legacy, rows)
    policy = migration._GoldIdentityPolicy.load(root, path)
    gold = migration._load_gold(root, identity_policy=policy)
    assert gold[4]["estimate-k4"].state_identity_context is None
    assert "state_identity" not in gold[4]["estimate-k4"].summary
    assert gold[4]["first-k4"].state_identity_context[0].policy_id == "first"
    assert gold[4]["second-k4"].state_identity_context[0].policy_id == "second"
    assert gold[5]["second-k5"].state_identity_context is None

    # Verify real Gold conversion and SQL staging locally, with the DB transaction mocked.
    rows = _published_rows(
        {
            k: {
                key: value
                for key, value in models.items()
                if key.startswith(("anchor", "first", "second"))
            }
            for k, models in gold.items()
        }
    )
    settings = _mock_database(monkeypatch, root, path, rows, apply=True)
    monkeypatch.setattr(migration, "_write_preflight_archive", lambda *_: root / "archive")
    scripts = []

    @contextmanager
    def transaction(*_):
        yield SimpleNamespace(write=scripts.append)

    monkeypatch.setattr(migration, "_admin_transaction", transaction)
    outcome = migration.run_summary_migration(
        settings, apply=True, admin_container="isolated-fixture", logger=logging.getLogger()
    )
    assert outcome == migration.MigrationSummary(6, 6, 0, 3, 3, True)
    assert "first_0" in scripts[0] and "second_0" in scripts[0]
    migrated = migration._load_gold(root, identity_policy=policy)
    for key in ("first-k4", "second-k4"):
        assert migrated[4][key].summary["state_identity"] == gold[4][key].summary["state_identity"]
    assert "state_identity" not in migrated[4]["estimate-k4"].summary


@pytest.mark.parametrize("active", [False, True])
def test_apply_checks_no_policy_identity_against_registry(tmp_path, monkeypatch, active):
    root = tmp_path / "lake"
    anchor = _write_pair(root, "anchor", _ANCHOR_DATE)
    _write_pair(root, "current", _FIRST_DATE, no_policy=True)
    effective_date = _FIRST_DATE if active else _SECOND_DATE
    path = _policy_file(tmp_path / "policy.json", _policy_row(anchor, "first", effective_date))
    gold = migration._load_gold(root)
    rows = _published_rows(gold)
    settings = _mock_database(monkeypatch, root, path, rows, apply=True)
    archives = []
    monkeypatch.setattr(migration, "_write_preflight_archive", lambda *_: archives.append(True))
    scripts = []

    @contextmanager
    def transaction(*_):
        yield SimpleNamespace(write=scripts.append)

    monkeypatch.setattr(migration, "_admin_transaction", transaction)
    before = {item: sha256_file(item) for item in root.rglob("manifest.parquet")}
    if active:
        with pytest.raises(RuntimeError, match="effective_digest differs"):
            migration.run_summary_migration(
                settings, apply=True, admin_container="isolated-fixture", logger=logging.getLogger()
            )
        assert not archives and not scripts
        assert {item: sha256_file(item) for item in before} == before
    else:
        result = migration.run_summary_migration(
            settings, apply=True, admin_container="isolated-fixture", logger=logging.getLogger()
        )
        assert result == migration.MigrationSummary(4, 4, 0, 2, 2, True)
        assert archives and len(scripts) == 1
        assert "no_applicable_policy" in scripts[0]
        policy = migration._GoldIdentityPolicy.load(root, path)
        migrated = migration._load_gold(root, identity_policy=policy)
        assert migrated[4]["current-k4"].summary["state_identity"]["policy"] is None


def test_apply_requires_registry_for_selected_no_policy_identity(tmp_path, monkeypatch):
    root = tmp_path / "lake"
    _write_pair(root, "current", _FIRST_DATE, no_policy=True)
    rows = _published_rows(migration._load_gold(root))
    settings = _mock_database(monkeypatch, root, None, rows, apply=True)

    def unexpected(*_, **__):
        pytest.fail("apply reached writes without a registry")

    monkeypatch.setattr(migration, "_write_preflight_archive", unexpected)
    monkeypatch.setattr(migration, "_admin_transaction", unexpected)
    with pytest.raises(RuntimeError, match="REGIME_IDENTITY_POLICY_PATH"):
        migration.run_summary_migration(
            settings, apply=True, admin_container="isolated-fixture", logger=logging.getLogger()
        )


@pytest.mark.parametrize("old_published", [False, True])
@pytest.mark.parametrize("old_active", [False, True])
def test_apply_selects_current_pair_with_superseded_identity(
    tmp_path, monkeypatch, old_published, old_active
):
    root = tmp_path / "lake"
    anchor = _write_pair(root, "anchor", _ANCHOR_DATE)
    first = _policy_row(anchor, "first", _FIRST_DATE)
    second = _policy_row(anchor, "second", _SECOND_DATE)
    path = _policy_file(tmp_path / "policy.json", first)
    registry = IdentityPolicyRegistry.load(path, verifier=gold_reference_verifier(root))
    first_epoch = registry.resolve(4, exclusive_cutoff(_SECOND_DATE))
    if old_active:
        _write_pair(root, "old", _SECOND_DATE, (first_epoch, anchor))
    else:
        _write_pair(root, "old", _SECOND_DATE, no_policy=True)
    _policy_file(path, first, second)
    registry = IdentityPolicyRegistry.load(path, verifier=gold_reference_verifier(root))
    current_epoch = registry.resolve(4, exclusive_cutoff(_SECOND_DATE))
    _write_pair(root, "new", _SECOND_DATE, (current_epoch, anchor))
    policy = migration._GoldIdentityPolicy.load(root, path)
    gold = migration._load_gold(root, identity_policy=policy)
    if old_active:
        assert gold[4]["old-k4"].state_identity_context[0].policy_id == "first"
    selected = _published_rows({k: {f"new-k{k}": gold[k][f"new-k{k}"]} for k in (4, 5)})
    rows = {k: list(selected[k]) for k in (4, 5)}
    if old_published:
        previous = _published_rows({k: {f"old-k{k}": gold[k][f"old-k{k}"]} for k in (4, 5)})
        for k in (4, 5):
            rows[k].insert(
                0,
                replace(
                    previous[k][0], published_at=previous[k][0].published_at - timedelta(hours=1)
                ),
            )
    settings = _mock_database(monkeypatch, root, path, rows, apply=True)
    monkeypatch.setattr(
        migration,
        "_read_database_rows",
        lambda *_args, **kwargs: migration.DatabaseSnapshot(
            selected if "verify_session" in kwargs else rows,
            {4: "a" * 64, 5: "b" * 64},
            migration.PreflightSession("isolated-fixture", 1, 1),
            date_keyed_schema="verify_session" in kwargs,
        ),
    )
    monkeypatch.setattr(migration, "_write_preflight_archive", lambda *_: root / "archive")
    scripts = []

    @contextmanager
    def transaction(*_):
        yield SimpleNamespace(write=scripts.append)

    monkeypatch.setattr(migration, "_admin_transaction", transaction)
    result = migration.run_summary_migration(
        settings, apply=True, admin_container="isolated-fixture", logger=logging.getLogger()
    )
    assert result == migration.MigrationSummary(2, 2, 0, 1, 1, True)
    assert "second_0" in scripts[0]
    assert "old-k4" not in scripts[0]


@pytest.mark.parametrize(
    "case",
    [
        "new_published",
        "old_published",
        "corrupt_old",
        "run_conflict",
        "empty_completed_conflict",
        "empty_completed_safe",
    ],
)
def test_apply_with_same_activation_policy_revision(tmp_path, monkeypatch, case):
    root = tmp_path / "lake"
    anchor = _write_pair(root, "anchor", _ANCHOR_DATE)
    original = _policy_row(anchor, "first", _FIRST_DATE)
    path = _policy_file(tmp_path / "policy.json", original)
    registry = IdentityPolicyRegistry.load(path, verifier=gold_reference_verifier(root))
    old_epoch = registry.resolve(4, exclusive_cutoff(_FIRST_DATE))
    _write_pair(root, "old", _FIRST_DATE, (old_epoch, anchor))
    old_policy = migration._GoldIdentityPolicy.load(root, path)
    old_gold = migration._load_gold(root, identity_policy=old_policy)
    old_rows = _published_rows({k: {f"old-k{k}": old_gold[k][f"old-k{k}"]} for k in (4, 5)})
    revised = _policy_row(anchor, "corrected", _FIRST_DATE)
    _policy_file(path, revised)
    registry = IdentityPolicyRegistry.load(path, verifier=gold_reference_verifier(root))
    new_epoch = registry.resolve(4, exclusive_cutoff(_FIRST_DATE))
    _write_pair(root, "new", _FIRST_DATE, (new_epoch, anchor))
    legacy, legacy_rows, _ = _gold_pair()
    legacy_manifests = _seed_legacy_gold(root, legacy, legacy_rows)
    policy = migration._GoldIdentityPolicy.load(root, path)
    gold = migration._load_gold(root, identity_policy=policy, allow_unverified_identity=True)
    assert gold[4]["old-k4"].identity_error is not None
    assert "state_identity" not in gold[4]["old-k4"].summary
    selected = _published_rows({k: {f"new-k{k}": gold[k][f"new-k{k}"]} for k in (4, 5)})
    rows = old_rows if case == "old_published" else selected
    settings = _mock_database(monkeypatch, root, path, rows, apply=True)
    archives = []
    monkeypatch.setattr(
        migration, "_write_preflight_archive", lambda *_: archives.append(True) or root / "archive"
    )
    scripts = []

    @contextmanager
    def transaction(*_):
        yield SimpleNamespace(write=scripts.append)

    monkeypatch.setattr(migration, "_admin_transaction", transaction)
    old_manifest = root / "gold/_metadata/regime_engine/estimate_id=old-k4/manifest.parquet"
    before = sha256_file(old_manifest)
    if case == "corrupt_old":
        manifest = pd.read_parquet(old_manifest)
        artifact = (
            root / manifest.loc[manifest["artifact_type"] == "serialized_model", "path"].item()
        )
        artifact.write_bytes(artifact.read_bytes() + b"corrupt")
    if case in {"run_conflict", "empty_completed_conflict", "empty_completed_safe"}:
        run_path = root / "gold/_metadata/regime_engine/run_id=old/run.json"
        metadata = json.loads(run_path.read_bytes())
        if case == "run_conflict":
            metadata["estimate_ids"]["5"] = "estimate-k5"
        else:
            metadata["completed_ks"] = []
            if case == "empty_completed_conflict":
                metadata["estimate_ids"] = {}
                run_manifest_path = run_path.with_name("manifest.parquet")
                run_manifest = pd.read_parquet(run_manifest_path)
                legacy_record = run_manifest.iloc[[0]].copy()
                legacy_record["estimate_id"] = "estimate-k5"
                legacy_record["k"] = 5
                pd.concat([run_manifest, legacy_record]).to_parquet(run_manifest_path, index=False)
        run_path.write_text(json.dumps(metadata))
    before_manifests = {item: sha256_file(item) for item in root.rglob("manifest.parquet")}
    if case not in {"new_published", "empty_completed_safe"}:
        match = "unavailable historical identity policy" if "conflict" in case else None
        with pytest.raises(RuntimeError, match=match):
            migration.run_summary_migration(
                settings, apply=True, admin_container="isolated-fixture", logger=logging.getLogger()
            )
        assert not archives and not scripts
        assert {item: sha256_file(item) for item in before_manifests} == before_manifests
    else:
        result = migration.run_summary_migration(
            settings, apply=True, admin_container="isolated-fixture", logger=logging.getLogger()
        )
        assert result == migration.MigrationSummary(2, 2, 0, 1, 1, True)
        assert "corrected_0" in scripts[0]
        assert "old-k4" not in scripts[0]
        assert all(
            set(pd.read_parquet(path)["record_type"]) == {"summary"} for path in legacy_manifests
        )
    assert sha256_file(old_manifest) == before


@pytest.mark.parametrize("fault", ["missing", "wrong_digest", "future"])
def test_unavailable_or_wrong_policy_fails_closed(chained_catalog, monkeypatch, fault):
    root, path, first, second = chained_catalog
    original_policy = migration._GoldIdentityPolicy.load(root, path)
    rows = _published_rows(migration._load_gold(root, identity_policy=original_policy))
    if fault == "missing":
        path, message = None, "REGIME_IDENTITY_POLICY_PATH"
    elif fault == "wrong_digest":
        first["identities"][0]["label"] = "Different label"
        _policy_file(path, first, second)
        message = "effective_digest differs"
    else:
        first["effective_cutoff_utc"] = _SECOND_DATE.isoformat() + "T00:00:00Z"
        _policy_file(path, first, second)
        message = "No effective identity policy"
    settings = _mock_database(monkeypatch, root, path, rows, apply=True)

    def unexpected(*_, **__):
        pytest.fail("apply reached writes with unverified Gold")

    monkeypatch.setattr(migration, "_write_preflight_archive", unexpected)
    monkeypatch.setattr(migration, "_admin_transaction", unexpected)
    before = {item: sha256_file(item) for item in root.rglob("manifest.parquet")}
    with pytest.raises(RuntimeError, match=message):
        migration.run_summary_migration(
            settings, apply=True, admin_container="isolated-fixture", logger=logging.getLogger()
        )
    assert {item: sha256_file(item) for item in before} == before


def test_apply_fails_before_archiving_if_conversion_would_change_pinned_anchor(
    tmp_path, monkeypatch
):
    root = tmp_path / "lake"
    legacy, rows, _ = _gold_pair()
    feature_policy = load_feature_policy(_PINNED_FEATURES)
    feature_set = feature_policy.feature_sets[4]
    estimate = legacy[4]["estimate-k4"]
    features = {
        "feature_names": list(feature_set.features),
        "feature_policy_sha256": feature_policy.source_sha256,
        "feature_tuple_sha256": feature_set.feature_tuple_sha256,
    }
    legacy[4]["estimate-k4"] = replace(
        estimate,
        summary=estimate.summary | features,
        inference=estimate.inference.assign(
            **dict.fromkeys(feature_set.features, estimate.inference["feature"])
        ),
    )
    row = rows[4][0]
    rows[4][0] = replace(row, payload=json.dumps(json.loads(row.payload) | features))
    manifests = _seed_legacy_gold(root, legacy, rows)
    reference, _ = load_verified_model_estimate(root, "estimate-k4", {"k": 4})
    path = _policy_file(
        tmp_path / "policy.json", _policy_row(reference, "legacy", date(2026, 12, 1))
    )
    settings = _mock_database(monkeypatch, root, path, {4: [], 5: []}, apply=True)

    def unexpected(*_, **__):
        pytest.fail("apply reached writes with a pinned legacy manifest")

    monkeypatch.setattr(migration, "_write_preflight_archive", unexpected)
    monkeypatch.setattr(migration, "_admin_transaction", unexpected)
    before = [sha256_file(manifest) for manifest in manifests]
    with pytest.raises(RuntimeError, match="conversion would change pinned reference"):
        migration.run_summary_migration(
            settings, apply=True, admin_container="isolated-fixture", logger=logging.getLogger()
        )
    assert [sha256_file(manifest) for manifest in manifests] == before


def test_cli_default_verifies_legacy_without_changes(tmp_path, monkeypatch, capsys):
    root = tmp_path / "lake"
    legacy, rows, _ = _gold_pair()
    _seed_legacy_gold(root, legacy, rows)
    settings = _mock_database(monkeypatch, root, None, rows)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "configure_logging", lambda *_: logging.getLogger())
    monkeypatch.setattr(sys, "argv", ["regime-summary-migrate"])

    before = {item: sha256_file(item) for item in root.rglob("*") if item.is_file()}
    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out) == {
        "estimates": 2,
        "rows": 6,
        "state_rows": 4,
        "k4_estimates": 1,
        "k5_estimates": 1,
        "already_summary_only": False,
    }
    assert {item: sha256_file(item) for item in root.rglob("*") if item.is_file()} == before
