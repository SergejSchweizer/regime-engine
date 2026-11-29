from __future__ import annotations

import csv
import fcntl
import gzip
import json
import logging
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pandas as pd
import psycopg
import pytest
from psycopg import sql

import regime_engine.migration_cli as migration_cli
import regime_engine.summary_migration as migration
from regime_engine.config import DatabaseSettings
from regime_engine.locking import compute_lock
from regime_engine.medallion import (
    _json_value,
    content_sha256,
    inference_history,
    load_existing_estimate,
    sha256_file,
)
from regime_engine.publisher import make_records, publish_models


def _states(k: int = 4) -> pd.DataFrame:
    timestamps = pd.to_datetime(["2026-11-17", "2026-11-18"], utc=True)
    probabilities = np.full((2, k), 0.2 / (k - 1), dtype=float)
    probabilities[0, 0] = 0.8
    probabilities[1, 1] = 0.8
    return pd.DataFrame(
        {
            "timestamp_m1": timestamps,
            "available_at_utc": timestamps + pd.Timedelta(days=1),
            "feature": [0.1, 0.2],
            **{
                f"filtered_probability_state_{state}": probabilities[:, state] for state in range(k)
            },
            "selected_state": [0, 1],
            "confidence": probabilities.max(axis=1),
            "entropy": -np.sum(probabilities * np.log(probabilities), axis=1),
            "predictive_log_likelihood": [-1.2, -0.7],
        }
    )


def _gold_pair(suffix: str = ""):
    output = {4: {}, 5: {}}
    state_rows = {4: [], 5: []}
    legacy_rows = {4: [], 5: []}
    for k in (4, 5):
        estimate_id = f"estimate-k{k}{suffix}"
        states = _states(k)
        summary = {
            "estimate_id": estimate_id,
            "estimate_ids": {"4": f"estimate-k4{suffix}", "5": f"estimate-k5{suffix}"},
            "as_of_date": "2026-11-24",
            "k": k,
            "model_id": f"model-k{k}",
            "feature_names": ["feature"],
            "feature_tuple_sha256": f"tuple-{k}",
            "feature_policy_sha256": "policy-hash",
            "source_sha256": "shared-source",
            "code_sha256": "code-hash",
            "model_config_sha256": "config-hash",
            "observations": len(states),
            "train_log_likelihood": -2.4,
            "gold_estimate_manifest_path": (
                f"gold/_metadata/regime_engine/estimate_id={estimate_id}/manifest.parquet"
            ),
            "gold_estimate_manifest_sha256": "a" * 64,
        }
        inference = inference_history(states)
        summary["inference"] = inference
        summary["inference_sha256"] = inference["sha256"]
        output[k][estimate_id] = migration.GoldEstimate(summary, states)
        now = datetime(2026, 11, 27, tzinfo=UTC)
        header = {
            key: value
            for key, value in summary.items()
            if key not in {"inference", "inference_sha256"}
        } | {"record_type": "summary"}
        legacy_rows[k].append(
            migration.PublishedRow(
                estimate_id,
                0,
                date(2026, 11, 24),
                "summary",
                None,
                content_sha256(header),
                json.dumps(header),
                now,
            )
        )
        for index, observation in enumerate(states.to_dict(orient="records"), 1):
            payload = {"record_type": "state", **_json_value(observation)}
            legacy_rows[k].append(
                migration.PublishedRow(
                    estimate_id,
                    index,
                    date(2026, 11, 24),
                    "state",
                    observation["timestamp_m1"].to_pydatetime(),
                    content_sha256(payload),
                    json.dumps(payload),
                    now,
                )
            )
        full_summary_payload = {**summary, "record_type": "summary"}
        state_rows[k] = [
            migration.PublishedRow(
                estimate_id,
                0,
                date(2026, 11, 24),
                "summary",
                None,
                content_sha256(full_summary_payload),
                json.dumps(full_summary_payload),
                now,
            )
        ]
    return output, legacy_rows, state_rows


def test_verify_published_state_rows_against_gold_and_prepare_one_summary() -> None:
    gold, legacy, _ = _gold_pair()

    staged, row_count, is_summary_only = migration._verify_published_rows(gold, legacy)

    assert row_count == 6
    assert not is_summary_only
    assert set(staged[4]) == {"estimate-k4"}
    assert len(staged[4]["estimate-k4"][0]["inference"]["observations"]) == 2


def test_verify_existing_summary_rows_and_reject_corrupt_or_mixed_history() -> None:
    gold, legacy, summary_rows = _gold_pair()
    staged, row_count, is_summary_only = migration._verify_published_rows(gold, summary_rows)
    assert row_count == 2 and is_summary_only
    assert (
        staged[5]["estimate-k5"][0]["inference"]["schema_version"] == "regime-inference-summary.v1"
    )

    mixed = {4: summary_rows[4], 5: legacy[5]}
    with pytest.raises(RuntimeError, match="partially migrated mixture"):
        migration._verify_published_rows(gold, mixed)


def test_verify_rejects_both_members_when_all_state_rows_are_missing() -> None:
    gold, legacy, _ = _gold_pair()
    missing_history = {k: [legacy[k][0]] for k in (4, 5)}
    with pytest.raises(RuntimeError, match="summary-only row differs from Gold"):
        migration._verify_published_rows(gold, missing_history)


def test_verify_published_rows_rejects_database_estimate_missing_from_gold() -> None:
    gold, rows, _ = _gold_pair()
    unknown = rows[4][0]
    rows[4][0] = migration.PublishedRow(**{**unknown.__dict__, "estimate_id": "unknown-estimate"})
    with pytest.raises(RuntimeError, match="missing from Gold"):
        migration._verify_published_rows(gold, rows)


@pytest.mark.parametrize("summary_only", [False, True])
def test_verify_rejects_individually_valid_rows_from_different_pairs(summary_only) -> None:
    gold, legacy, summaries = _gold_pair()
    other_gold, other_legacy, other_summaries = _gold_pair("-other")
    rows = summaries if summary_only else legacy
    other_rows = other_summaries if summary_only else other_legacy
    migration._verify_published_rows(gold, rows)
    migration._verify_published_rows(other_gold, other_rows)
    combined_gold = {k: gold[k] | other_gold[k] for k in (4, 5)}

    with pytest.raises(RuntimeError, match="K4/K5 pair IDs"):
        migration._verify_published_rows(combined_gold, {4: rows[4], 5: other_rows[5]})


def test_migration_selects_latest_complete_pair_per_date_after_validating_all_rows() -> None:
    gold_a, _, summaries_a = _gold_pair("-old")
    gold_b, _, summaries_b = _gold_pair("-new")
    gold = {k: gold_a[k] | gold_b[k] for k in (4, 5)}
    staged = {}
    for k in (4, 5):
        staged[k] = {}
        for estimate_id, _row in (
            (f"estimate-k{k}-old", summaries_a[k][0]),
            (f"estimate-k{k}-new", summaries_b[k][0]),
        ):
            estimate = gold[k][estimate_id]
            payload = make_records(estimate.summary, estimate.inference, date(2026, 11, 24))[0][1]
            published_at = datetime(2026, 11, 26 if "old" in estimate_id else 27, tzinfo=UTC)
            staged[k][estimate_id] = (payload, content_sha256(payload), published_at)

    selected = migration._select_latest_pairs_per_date(gold, staged)

    assert set(selected[4]) == {"estimate-k4-new"}
    assert set(selected[5]) == {"estimate-k5-new"}


def test_migration_fails_closed_when_latest_pair_timestamps_tie() -> None:
    gold_a, _, summaries_a = _gold_pair("-old")
    gold_b, _, summaries_b = _gold_pair("-new")
    gold = {k: gold_a[k] | gold_b[k] for k in (4, 5)}
    staged = {4: {}, 5: {}}
    tied = datetime(2026, 11, 27, tzinfo=UTC)
    for k in (4, 5):
        for suffix in ("old", "new"):
            estimate_id = f"estimate-k{k}-{suffix}"
            estimate = gold[k][estimate_id]
            payload = make_records(estimate.summary, estimate.inference, date(2026, 11, 24))[0][1]
            staged[k][estimate_id] = (payload, content_sha256(payload), tied)

    with pytest.raises(RuntimeError, match="Tied latest verified"):
        migration._select_latest_pairs_per_date(gold, staged)


def test_date_keyed_migration_contract_has_only_three_columns_and_utc_primary_key() -> None:
    migration_sql = (
        Path(__file__).resolve().parents[1] / "migrations/007_date_keyed_summary_tables.sql"
    ).read_text()
    assert "ARRAY['as_of_date','payload','published_at']" in migration_sql
    assert "PRIMARY KEY (as_of_date)" in migration_sql
    assert "AT TIME ZONE ''UTC''" in migration_sql
    assert "DROP COLUMN estimate_id" in migration_sql
    assert "DROP COLUMN record_sha256" in migration_sql
    assert "DROP COLUMN record_type" in migration_sql


def test_admin_script_stages_summaries_without_creating_database_archive_tables() -> None:
    gold, _, _ = _gold_pair()
    staged = {}
    for k in (4, 5):
        item = gold[k][f"estimate-k{k}"]
        expected = make_records(item.summary, item.inference, date(2026, 11, 24))[0]
        staged[k] = {
            f"estimate-k{k}": (
                expected[1],
                content_sha256(expected[1]),
                datetime(2026, 11, 27, tzinfo=UTC),
            )
        }

    script = migration.build_admin_migration_script("regime_engine", staged, gold)

    assert "COMMIT;" in script
    assert "COPY summary_stage(" in script
    assert "\\.\nALTER TABLE regime_engine.k4 DROP CONSTRAINT" in script
    assert "CREATE TABLE regime_engine_archive" not in script
    assert "k4_before_summary_only_v1" not in script
    assert "k5_before_summary_only_v1" not in script
    assert "k4_summary_integrity" in script and "k5_summary_integrity" in script
    assert script.index("COPY summary_stage(") < script.index("DELETE FROM regime_engine.k4")
    assert staged[4]["estimate-k4"][0]["inference"]["observations"][0]["timestamp_m1"]
    with pytest.raises(ValueError, match="Unsafe PostgreSQL identifier"):
        migration.build_admin_migration_script("regime_engine;drop", staged, gold)


def test_csv_stage_quotes_nested_payload_without_changing_json() -> None:
    payload = {"record_type": "summary", "note": 'a,b\nquoted "value"'}
    encoded = migration._csv_row(
        4, "estimate", "2026-11-24", "a" * 64, payload, datetime(2026, 11, 27, tzinfo=UTC)
    )
    row = next(csv.reader([encoded]))
    assert row[0:4] == ["4", "estimate", "2026-11-24", "a" * 64]
    assert json.loads(row[4]) == payload


def test_load_gold_reads_only_verified_estimate_manifests(tmp_path: Path, monkeypatch) -> None:
    catalog = tmp_path / "gold/_metadata/regime_engine/estimate_id=estimate-k4"
    catalog.mkdir(parents=True)
    (catalog / "manifest.parquet").touch()
    item = migration.GoldEstimate({"k": 4}, _states(4))
    monkeypatch.setattr(
        migration, "load_existing_estimate", lambda *_: (item.summary, item.inference)
    )

    loaded = migration._load_gold(tmp_path)[4]["estimate-k4"]
    assert loaded.summary == item.summary
    pd.testing.assert_frame_equal(loaded.inference, item.inference)


def test_migration_connection_disables_statement_timeout_for_its_session_only(
    tmp_path: Path, monkeypatch
) -> None:
    captured = {}
    monkeypatch.setattr(migration, "read_password", lambda _path: "secret")
    monkeypatch.setattr(
        migration.psycopg,
        "connect",
        lambda **kwargs: captured.update(kwargs) or object(),
    )
    settings = DatabaseSettings("db", 5432, "regimes", "writer", tmp_path / "secret")

    migration._connect_database(settings)

    assert captured["options"] == "-c statement_timeout=0"
    assert captured["application_name"] == "regime-engine-summary-migration-preflight"


def test_admin_cutover_timeout_override_is_transaction_local() -> None:
    session = migration.PreflightSession("destination", 123, 456)
    snapshot = migration.DatabaseSnapshot({4: [], 5: []}, {4: "a" * 64, 5: "b" * 64})
    sql_text = migration._admin_preflight_sql("regime_engine", session, snapshot, cutover=True)
    assert "SET LOCAL statement_timeout = 0" in sql_text
    assert "ALTER ROLE" not in sql_text
    assert "ALTER SYSTEM" not in sql_text


@pytest.mark.parametrize(
    ("index", "field"),
    [
        (0, "train_log_likelihood"),
        (1, "predictive_log_likelihood"),
        (0, "record_sha256"),
        (1, "record_sha256"),
        (0, "gold_estimate_manifest_sha256"),
        (1, "selected_state"),
    ],
)
def test_apply_rejects_legacy_payload_or_hash_mutation_before_writes(
    monkeypatch, tmp_path: Path, index: int, field: str
) -> None:
    gold, rows, _ = _gold_pair()
    row = rows[4][index]
    payload = json.loads(row.payload)
    if field == "record_sha256":
        rows[4][index] = replace(row, record_sha256="b" * 64)
    else:
        payload[field] = True if field == "selected_state" else 0
        # Even a payload with a recomputed hash must agree with verified Gold.
        rows[4][index] = replace(
            row, payload=json.dumps(payload), record_sha256=content_sha256(payload)
        )
    settings = _mock_preflight(monkeypatch, tmp_path, gold, rows)
    monkeypatch.setattr(migration, "_admin_transaction", _unexpected_write)
    monkeypatch.setattr(migration, "migrate_gold_summaries", _unexpected_write)

    with pytest.raises(RuntimeError, match="differs from Gold"):
        migration.run_summary_migration(
            settings, apply=True, admin_container="postgres", logger=logging.getLogger()
        )


def test_verify_payload_preserves_jsonb_number_precision() -> None:
    assert migration._payload_matches('{"n": 0.0000001}', {"n": 1e-7})
    assert not migration._payload_matches('{"n": 0.100000000000000001}', {"n": 0.1})
    assert not migration._payload_matches('{"n": true}', {"n": 1})


@pytest.mark.parametrize("partner_present", [False, True])
def test_apply_rejects_incomplete_cutoff_pairs_before_writes(
    monkeypatch, tmp_path: Path, partner_present: bool
) -> None:
    gold, rows, _ = _gold_pair()
    rows[5] = (
        [replace(row, published_at=row.published_at + timedelta(seconds=1)) for row in rows[5]]
        if partner_present
        else []
    )
    settings = _mock_preflight(monkeypatch, tmp_path, gold, rows)
    monkeypatch.setattr(migration, "_admin_transaction", _unexpected_write)
    monkeypatch.setattr(migration, "migrate_gold_summaries", _unexpected_write)

    with pytest.raises(RuntimeError, match="incomplete K4/K5 cutoff pairs"):
        migration.run_summary_migration(
            settings, apply=True, admin_container="postgres", logger=logging.getLogger()
        )


def _unexpected_write(*_args, **_kwargs):
    pytest.fail("Migration attempted a write")


def _mock_preflight(monkeypatch, root, gold, rows):
    @contextmanager
    def connect(_):
        yield object()

    def read_database(*_, bind_database=None):
        session = migration.PreflightSession(bind_database, 123, 456) if bind_database else None
        return migration.DatabaseSnapshot(rows, {4: "a" * 64, 5: "b" * 64}, session)

    monkeypatch.setattr(migration, "_connect_database", connect)
    monkeypatch.setattr(migration, "_load_gold", lambda _: gold)
    monkeypatch.setattr(migration, "_read_database_rows", read_database)
    monkeypatch.setattr(
        migration,
        "_write_preflight_archive",
        lambda *_: root.parent / "preflight-row-archive.jsonl.gz",
    )
    return SimpleNamespace(
        medallion_dir=root,
        destination_schema="regime_engine",
        destination=SimpleNamespace(database="destination"),
    )


def test_dry_run_uses_verified_rows_without_writes(monkeypatch, tmp_path: Path) -> None:
    gold, rows, _ = _gold_pair()
    settings = _mock_preflight(monkeypatch, tmp_path, gold, rows)
    monkeypatch.setattr(migration, "_bind_preflight_session", _unexpected_write)
    monkeypatch.setattr(migration, "_admin_transaction", _unexpected_write)
    monkeypatch.setattr(migration, "migrate_gold_summaries", _unexpected_write)

    outcome = migration.run_summary_migration(
        settings, apply=False, admin_container="postgres", logger=logging.getLogger()
    )

    assert outcome == migration.MigrationSummary(2, 6, 4, 1, 1, False)
    assert not (tmp_path / "lake-locks").exists()


def test_preflight_row_archive_is_private_and_readback_verified(
    monkeypatch, tmp_path: Path
) -> None:
    _, rows, _ = _gold_pair()
    home = tmp_path / "private-home"
    root = tmp_path / "lake"
    snapshot = migration.DatabaseSnapshot(rows, {4: "a" * 64, 5: "b" * 64})
    monkeypatch.setattr(Path, "home", classmethod(lambda _: home))

    archive = migration._write_preflight_archive(root, "destination", "regime_engine", snapshot)

    expected = [migration._serialized_published_row(k, row) for k in (4, 5) for row in rows[k]]
    with gzip.open(archive, "rt", encoding="utf-8") as stream:
        assert [json.loads(line) for line in stream] == expected
    manifest = json.loads(archive.with_suffix(archive.suffix + ".json").read_text())
    assert manifest["tables"] == {
        "k4": {"rows": len(rows[4]), "sha256": "a" * 64},
        "k5": {"rows": len(rows[5]), "sha256": "b" * 64},
    }
    assert not archive.is_relative_to(root)
    assert archive.stat().st_mode & 0o077 == 0
    assert archive.parent.stat().st_mode & 0o077 == 0


def test_preflight_archive_syncs_installed_archive_and_manifest_directory(
    monkeypatch, tmp_path: Path
) -> None:
    _, rows, _ = _gold_pair()
    home = tmp_path / "private-home"
    root = tmp_path / "lake"
    snapshot = migration.DatabaseSnapshot(rows, {4: "a" * 64, 5: "b" * 64})
    monkeypatch.setattr(Path, "home", classmethod(lambda _: home))
    original_fsync = migration.os.fsync
    synced_directory_contents: list[tuple[Path, Path]] = []

    def checking_fsync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            synced_dir = Path(os.readlink(f"/proc/self/fd/{fd}"))
            archive_files = list(synced_dir.glob("legacy-rows-*.jsonl.gz"))
            assert len(archive_files) == 1
            archive = archive_files[0]
            manifest = archive.with_suffix(archive.suffix + ".json")
            manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
            assert manifest_data["archive_sha256"] == migration.sha256_file(archive)
            synced_directory_contents.append((archive, manifest))
        original_fsync(fd)

    monkeypatch.setattr(migration.os, "fsync", checking_fsync)

    archive = migration._write_preflight_archive(root, "destination", "regime_engine", snapshot)

    assert synced_directory_contents == [(archive, archive.with_suffix(archive.suffix + ".json"))]


def test_preflight_refuses_to_report_summary_only_while_archive_schema_exists(
    monkeypatch, tmp_path: Path
) -> None:
    gold, rows, _ = _gold_pair()
    settings = _mock_preflight(monkeypatch, tmp_path, gold, rows)
    read_database = migration._read_database_rows

    def with_archive_schema(*args, **kwargs):
        return replace(read_database(*args, **kwargs), archive_schema_exists=True)

    monkeypatch.setattr(migration, "_read_database_rows", with_archive_schema)

    with pytest.raises(RuntimeError, match="regime_engine_archive schema still contains"):
        migration.run_summary_migration(
            settings, apply=False, admin_container="postgres", logger=logging.getLogger()
        )


def test_apply_waits_for_compute_lock_and_holds_it_through_verification(
    monkeypatch, tmp_path: Path
) -> None:
    gold, rows, summaries = _gold_pair()
    settings = _mock_preflight(monkeypatch, tmp_path, gold, rows)
    lock_attempted = threading.Event()
    preflight_started = threading.Event()
    observations = []

    @contextmanager
    def observed_lock(root):
        lock_attempted.set()
        with compute_lock(root):
            yield

    def assert_locked(stage):
        path = tmp_path / "lake-locks" / "regime-engine-compute.lock"
        with path.open("rb") as stream, pytest.raises(BlockingIOError):
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        observations.append(stage)

    def load_gold(_):
        assert_locked("Gold check")
        preflight_started.set()
        return gold

    snapshots = iter([rows, summaries])

    def read_database(*_, bind_database=None, verify_session=None):
        assert_locked("database check")
        session = migration.PreflightSession(bind_database, 123, 456) if bind_database else None
        if session is None:
            assert verify_session == migration.PreflightSession("destination", 123, 456)
        return migration.DatabaseSnapshot(next(snapshots), {4: "a" * 64, 5: "b" * 64}, session)

    @contextmanager
    def admin(*_):
        assert_locked("admin preflight")
        yield SimpleNamespace(write=lambda _: assert_locked("admin cutover"))

    monkeypatch.setattr(migration, "compute_lock", observed_lock)
    monkeypatch.setattr(migration, "_load_gold", load_gold)
    monkeypatch.setattr(migration, "_read_database_rows", read_database)
    monkeypatch.setattr(migration, "_admin_transaction", admin)
    monkeypatch.setattr(migration, "migrate_gold_summaries", lambda _: assert_locked("conversion"))

    with ThreadPoolExecutor(max_workers=1) as executor:
        with compute_lock(tmp_path):
            future = executor.submit(
                migration.run_summary_migration,
                settings,
                apply=True,
                admin_container="postgres",
                logger=logging.getLogger(),
            )
            assert lock_attempted.wait(timeout=5)
            assert not preflight_started.wait(timeout=0.05)
        assert future.result(timeout=5) == migration.MigrationSummary(2, 2, 0, 1, 1, True)

    assert observations == [
        "Gold check",
        "database check",
        "admin preflight",
        "conversion",
        "Gold check",
        "admin cutover",
        "database check",
    ]


@pytest.fixture
def postgres_targets(tmp_path: Path, monkeypatch):
    pg_config = shutil.which("pg_config")
    if pg_config is None or os.geteuid() == 0:
        pytest.skip("Requires local PostgreSQL server tools and a non-root user")
    bindir = Path(subprocess.check_output([pg_config, "--bindir"], text=True).strip())
    if any(not (bindir / command).is_file() for command in ("initdb", "pg_ctl", "psql")):
        pytest.skip("Requires local PostgreSQL server tools")

    monkeypatch.delenv("PGHOSTADDR", raising=False)
    monkeypatch.delenv("PGSERVICE", raising=False)

    def start(data, socket):
        subprocess.run(
            [
                bindir / "initdb",
                "-D",
                data,
                "-U",
                "postgres",
                "-A",
                "trust",
                "--no-locale",
                "-E",
                "UTF8",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [
                bindir / "pg_ctl",
                "-D",
                data,
                "-l",
                data / "server.log",
                "-o",
                f"-c listen_addresses='' -k {socket}",
                "-w",
                "start",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    with tempfile.TemporaryDirectory(prefix="summary-test-pg-") as sockets:
        socket_dir = Path(sockets)
        clusters = {}
        try:
            for name in ("expected", "other"):
                socket = socket_dir / name
                socket.mkdir()
                data = tmp_path / name
                start(data, socket)
                clusters[name] = (data, socket)
                with psycopg.connect(
                    host=str(socket),
                    port=5432,
                    user="postgres",
                    dbname="postgres",
                    autocommit=True,
                ) as admin:
                    admin.execute("CREATE ROLE regime_writer LOGIN")
                    admin.execute("CREATE DATABASE destination")
            bin_dir = tmp_path / "bin"
            bin_dir.mkdir()
            docker = bin_dir / "docker"
            docker.write_text(
                "#!/bin/sh\n"
                '[ "$1" = exec ] && [ "$2" = -i ] && [ "$3" = -- ] || exit 2\n'
                'export PGHOST="$SUMMARY_TEST_POSTGRES_SOCKETS/$4" PGPORT=5432\n'
                "shift 4\n"
                'exec "$@"\n'
            )
            docker.chmod(0o700)
            monkeypatch.setenv("SUMMARY_TEST_POSTGRES_SOCKETS", sockets)
            monkeypatch.setenv(
                "PATH", os.pathsep.join([str(bin_dir), str(bindir), os.environ["PATH"]])
            )
            yield {name: str(socket) for name, (_, socket) in clusters.items()}
        finally:
            for data, _ in clusters.values():
                subprocess.run(
                    [bindir / "pg_ctl", "-D", data, "-m", "immediate", "-w", "stop"],
                    check=True,
                    capture_output=True,
                    text=True,
                )


def _seed_legacy_gold(root, gold, rows):
    manifests = []
    for k, estimates in gold.items():
        for estimate_id, item in estimates.items():
            estimate_dir = root / "gold" / f"dataset_id={estimate_id}"
            estimate_dir.mkdir(parents=True)
            summary_index = next(
                index
                for index, row in enumerate(rows[k])
                if row.estimate_id == estimate_id and row.record_type == "summary"
            )
            summary_row = rows[k][summary_index]
            payload = json.loads(summary_row.payload)
            manifest_path = root / payload["gold_estimate_manifest_path"]
            manifest_path.parent.mkdir(parents=True)

            legacy_summary = {
                key: value
                for key, value in payload.items()
                if key
                not in {
                    "gold_estimate_manifest_path",
                    "gold_estimate_manifest_sha256",
                    "record_type",
                }
            }
            (estimate_dir / "params.json").write_text(json.dumps(legacy_summary))
            pd.DataFrame([legacy_summary]).to_parquet(estimate_dir / "params.parquet")
            item.inference.to_parquet(estimate_dir / "timeline.parquet")
            pd.DataFrame({"horizon": [1]}).to_parquet(estimate_dir / "forecast.parquet")
            (estimate_dir / "model.joblib").write_bytes(b"synthetic model")
            artifacts = [
                ("model_parameters_json", "params.json", "regime-model-summary-json.v1"),
                ("model_parameters", "params.parquet", "regime-model-summary.v1"),
                ("state_timeline", "timeline.parquet", "filtered-state-timeline.v1"),
                ("forecast", "forecast.parquet", "regime-forecast-moments.v1"),
                ("serialized_model", "model.joblib", "hmmlearn-gaussian-hmm.v1"),
            ]
            records = []
            for role, name, version in artifacts:
                artifact = estimate_dir / name
                records.append(
                    {
                        "estimate_id": estimate_id,
                        "k": k,
                        "source_sha256": item.summary["source_sha256"],
                        "feature_tuple_sha256": item.summary["feature_tuple_sha256"],
                        "record_type": role,
                        "path": artifact.relative_to(root).as_posix(),
                        "sha256": sha256_file(artifact),
                        "size_bytes": artifact.stat().st_size,
                        "row_count": len(item.inference) if role == "state_timeline" else 1,
                        "schema_version": version,
                    }
                )
            pd.DataFrame(records).to_parquet(manifest_path, index=False)
            payload["gold_estimate_manifest_sha256"] = sha256_file(manifest_path)
            rows[k][summary_index] = replace(
                summary_row, record_sha256=content_sha256(payload), payload=json.dumps(payload)
            )
            manifests.append(manifest_path)
    return manifests


def _seed_run(root: Path, run_id: str = "run-pair") -> Path:
    directory = root / "gold/_metadata/regime_engine" / f"run_id={run_id}"
    directory.mkdir(parents=True)
    (directory / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "as_of_date": "2026-11-24",
                "estimate_ids": {"4": "estimate-k4", "5": "estimate-k5"},
                "source_sha256": "shared-source",
                "completed_ks": [4, 5],
                "lineage": {
                    "feature_tuple_sha256_by_k": {"4": "tuple-4", "5": "tuple-5"},
                    "feature_policy_sha256": "policy-hash",
                    "code_sha256": "code-hash",
                    "model_config_sha256": "config-hash",
                },
            }
        )
    )
    return directory


def _publisher_gold_pair(root: Path, suffix: str, **updates):
    gold, rows, _ = _gold_pair(suffix)
    for k in (4, 5):
        estimate_id = f"estimate-k{k}{suffix}"
        gold[k][estimate_id] = replace(
            gold[k][estimate_id], summary={**gold[k][estimate_id].summary, **updates}
        )
        payload = json.loads(rows[k][0].payload)
        payload.update(updates)
        rows[k][0] = replace(rows[k][0], payload=json.dumps(payload))
    _seed_legacy_gold(root, gold, rows)
    run_path = _seed_run(root, f"run-pair{suffix}") / "run.json"
    run = json.loads(run_path.read_text())
    run["estimate_ids"] = {str(k): f"estimate-k{k}{suffix}" for k in (4, 5)}
    run_path.write_text(json.dumps(run))
    models = {
        k: load_existing_estimate(
            root, f"estimate-k{k}{suffix}", {"estimate_id": f"estimate-k{k}{suffix}"}
        )
        for k in (4, 5)
    }
    assert all(value is not None for value in models.values())
    return models


def test_legacy_pair_is_resolved_from_verified_run_lineage(tmp_path: Path) -> None:
    gold, rows, _ = _gold_pair()
    for k in (4, 5):
        payload = json.loads(rows[k][0].payload)
        del payload["estimate_ids"]
        rows[k][0] = replace(
            rows[k][0], record_sha256=content_sha256(payload), payload=json.dumps(payload)
        )
    _seed_legacy_gold(tmp_path, gold, rows)
    run_path = _seed_run(tmp_path) / "run.json"

    for migrated in (False, True):
        if migrated:
            migration.migrate_gold_summaries(tmp_path)
        loaded = migration._load_gold(tmp_path)
        assert migration._verify_published_rows(loaded, rows)[1:] == (6, False)

    metadata = json.loads(run_path.read_text())
    metadata["lineage"]["feature_tuple_sha256_by_k"]["5"] = "wrong-feature-tuple"
    run_path.write_text(json.dumps(metadata))
    with pytest.raises(RuntimeError, match="K4/K5 pair IDs differ"):
        migration._verify_published_rows(migration._load_gold(tmp_path), rows)


def _local_admin(host):
    return psycopg.connect(host=host, port=5432, user="postgres", dbname="destination")


def _seed_postgres(host, rows):
    sql_path = Path(__file__).resolve().parents[1] / "migrations" / "001_regime_engine.sql"
    with _local_admin(host) as admin:
        admin.execute(sql_path.read_text())
        for k, estimates in rows.items():
            for row in estimates:
                admin.execute(
                    f"INSERT INTO regime_engine.k{k} VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s)",
                    (
                        row.estimate_id,
                        row.row_index,
                        row.as_of_date,
                        row.record_type,
                        row.observation_ts,
                        row.record_sha256,
                        row.payload,
                        row.published_at,
                    ),
                )


def test_populated_006_compact_table_cutover_selects_newest_pair_and_is_idempotent(
    postgres_targets, tmp_path: Path
) -> None:
    gold_old, _, _ = _gold_pair("-old")
    gold_new, _, _ = _gold_pair("-new")
    gold = {k: gold_old[k] | gold_new[k] for k in (4, 5)}
    rows = {4: [], 5: []}
    for suffix, vintage, published_at in (
        ("old", gold_old, datetime(2026, 11, 27, tzinfo=UTC)),
        ("new", gold_new, datetime(2026, 11, 28, tzinfo=UTC)),
    ):
        for k in (4, 5):
            estimate_id = f"estimate-k{k}-{suffix}"
            summary = vintage[k][estimate_id].summary
            payload = {**summary, "record_type": "summary"}
            rows[k].append(
                migration.PublishedRow(
                    estimate_id,
                    0,
                    date(2026, 11, 24),
                    "summary",
                    None,
                    content_sha256(payload),
                    json.dumps(payload),
                    published_at,
                )
            )
    lake = tmp_path / "lake"
    _seed_legacy_gold(lake, gold, rows)
    host = postgres_targets["expected"]
    _seed_postgres(host, rows)
    migration_root = Path(__file__).resolve().parents[1] / "migrations"
    with _local_admin(host) as admin:
        admin.execute((migration_root / "005_summary_only_publication.sql").read_text())
        admin.execute((migration_root / "006_compact_summary_table.sql").read_text())
        columns = admin.execute(
            "SELECT attname::text FROM pg_attribute WHERE attrelid='regime_engine.k4'::regclass "
            "AND attnum>0 AND NOT attisdropped ORDER BY attnum"
        ).fetchall()
        assert [row[0] for row in columns] == [
            "estimate_id",
            "as_of_date",
            "record_type",
            "record_sha256",
            "payload",
            "published_at",
        ]

    password = tmp_path / "password"
    password.write_text("unused by local cluster")
    password.chmod(0o600)
    settings = SimpleNamespace(
        medallion_dir=lake,
        destination_schema="regime_engine",
        destination=DatabaseSettings(host, 5432, "destination", "regime_writer", password),
    )
    expected = migration.MigrationSummary(2, 2, 0, 1, 1, True)
    assert (
        migration.run_summary_migration(
            settings, apply=True, admin_container="expected", logger=logging.getLogger()
        )
        == expected
    )
    with _local_admin(host) as admin:
        snapshot = migration._read_database_rows(admin, "regime_engine")
        assert snapshot.date_keyed_schema
        for k in (4, 5):
            assert len(snapshot.rows[k]) == 1
            assert snapshot.rows[k][0].estimate_id == f"estimate-k{k}-new"
            assert snapshot.rows[k][0].as_of_date == date(2026, 11, 24)
    assert (
        migration.run_summary_migration(
            settings, apply=True, admin_container="expected", logger=logging.getLogger()
        )
        == expected
    )


def test_compact_table_migration_is_idempotent_and_keeps_date_index(postgres_targets) -> None:
    host = postgres_targets["expected"]
    migration_sql = (
        Path(__file__).resolve().parents[1] / "migrations" / "006_compact_summary_table.sql"
    ).read_text()
    inference_hash = "a" * 64
    payload = json.dumps(
        {
            "record_type": "summary",
            "observations": 1,
            "inference_sha256": inference_hash,
            "inference": {
                "schema_version": "regime-inference-summary.v1",
                "sha256": inference_hash,
                "observations": [{"timestamp_m1": "2026-11-24T00:00:00+00:00"}],
            },
        }
    )
    with _local_admin(host) as admin:
        admin.execute(
            Path(__file__)
            .resolve()
            .parents[1]
            .joinpath("migrations/001_regime_engine.sql")
            .read_text()
        )
        for k in (4, 5):
            admin.execute(
                f"INSERT INTO regime_engine.k{k} "
                "(estimate_id,row_index,as_of_date,record_type,record_sha256,payload) "
                "VALUES (%s,0,%s,'summary',%s,%s::jsonb)",
                (f"compact-k{k}", date(2026, 11, 24), inference_hash, payload),
            )
        admin.execute(migration_sql)
        admin.execute(migration_sql)
        snapshot = migration._read_database_rows(admin, "regime_engine")
        assert snapshot.compact_schema
        assert snapshot.rows[4][0].row_index is None
        assert snapshot.rows[5][0].observation_ts is None
        assert len(snapshot.table_digests[4]) == 64
        for k in (4, 5):
            columns = admin.execute(
                "SELECT attname FROM pg_attribute WHERE attrelid=%s::regclass "
                "AND attnum>0 AND NOT attisdropped ORDER BY attnum",
                (f"regime_engine.k{k}",),
            ).fetchall()
            assert [column[0] for column in columns] == [
                "estimate_id",
                "as_of_date",
                "record_type",
                "record_sha256",
                "payload",
                "published_at",
            ]
            indexes = admin.execute(
                "SELECT indexname FROM pg_indexes "
                "WHERE schemaname='regime_engine' AND tablename=%s",
                (f"k{k}",),
            ).fetchall()
            assert f"k{k}_as_of_date_idx" in {index[0] for index in indexes}
            assert not any("observation_ts" in index[0] for index in indexes)


def test_standalone_007_refuses_populated_compact_tables(postgres_targets) -> None:
    host = postgres_targets["expected"]
    migration_root = Path(__file__).resolve().parents[1] / "migrations"
    with _local_admin(host) as admin:
        admin.execute((migration_root / "001_regime_engine.sql").read_text())
        admin.execute((migration_root / "005_summary_only_publication.sql").read_text())
        admin.execute((migration_root / "006_compact_summary_table.sql").read_text())
        for k in (4, 5):
            admin.execute(
                f"INSERT INTO regime_engine.k{k} "
                "(estimate_id,as_of_date,record_type,record_sha256,payload,published_at) "
                "VALUES (%s,%s,'summary',%s,%s::jsonb,now())",
                (
                    f"populated-k{k}",
                    date(2026, 11, 24),
                    "a" * 64,
                    _compact_payload(),
                ),
            )
        admin.commit()
        with pytest.raises(psycopg.errors.RaiseException, match="checksum-verified CLI cutover"):
            admin.execute((migration_root / "007_date_keyed_summary_tables.sql").read_text())
        admin.rollback()
    with _local_admin(host) as admin:
        columns = admin.execute(
            "SELECT attname::text FROM pg_attribute WHERE attrelid='regime_engine.k4'::regclass "
            "AND attnum>0 AND NOT attisdropped ORDER BY attnum"
        ).fetchall()
        assert [row[0] for row in columns] == [
            "estimate_id",
            "as_of_date",
            "record_type",
            "record_sha256",
            "payload",
            "published_at",
        ]
        assert admin.execute("SELECT count(*) FROM regime_engine.k4").fetchone() == (1,)


@pytest.mark.parametrize(
    "defect",
    [
        "wrong_date_index",
        "descending_date_index",
        "partial_date_index",
        "nullable_published_at",
        "null_published_at",
        "wrong_published_at_type",
    ],
)
def test_compact_table_migration_rejects_invalid_indexes_or_publication_times(
    postgres_targets, defect: str
) -> None:
    host = postgres_targets["expected"]
    migration_root = Path(__file__).resolve().parents[1] / "migrations"
    migration_sql = (migration_root / "006_compact_summary_table.sql").read_text()
    with _local_admin(host) as admin:
        admin.execute((migration_root / "001_regime_engine.sql").read_text())
        if defect == "wrong_date_index":
            admin.execute("DROP INDEX regime_engine.k4_as_of_date_idx")
            admin.execute("CREATE INDEX k4_as_of_date_idx ON regime_engine.k4 (record_type)")
        elif defect == "partial_date_index":
            admin.execute("DROP INDEX regime_engine.k4_as_of_date_idx")
            admin.execute(
                "CREATE INDEX k4_as_of_date_idx ON regime_engine.k4 (as_of_date) "
                "WHERE record_type = 'summary'"
            )
        elif defect == "descending_date_index":
            admin.execute("DROP INDEX regime_engine.k4_as_of_date_idx")
            admin.execute("CREATE INDEX k4_as_of_date_idx ON regime_engine.k4 (as_of_date DESC)")
        elif defect == "nullable_published_at":
            admin.execute("ALTER TABLE regime_engine.k4 ALTER COLUMN published_at DROP NOT NULL")
        elif defect == "wrong_published_at_type":
            admin.execute("ALTER TABLE regime_engine.k4 ALTER COLUMN published_at DROP DEFAULT")
            admin.execute(
                "ALTER TABLE regime_engine.k4 ALTER COLUMN published_at TYPE text "
                "USING published_at::text"
            )
        else:
            admin.execute("ALTER TABLE regime_engine.k4 ALTER COLUMN published_at DROP NOT NULL")
            admin.execute(
                "INSERT INTO regime_engine.k4 "
                "(estimate_id,row_index,as_of_date,record_type,record_sha256,payload,published_at) "
                "VALUES ('null-published',0,%s,'summary',%s,%s::jsonb,NULL)",
                (date(2026, 11, 24), "a" * 64, _compact_payload()),
            )
        admin.commit()

        message = {
            "wrong_date_index": "Unexpected definition.*as_of_date_idx",
            "descending_date_index": "Unexpected definition.*as_of_date_idx",
            "partial_date_index": "Unexpected definition.*as_of_date_idx",
            "nullable_published_at": "published_at must be NOT NULL",
            "null_published_at": "published_at (must be NOT NULL|cannot contain nulls)",
            "wrong_published_at_type": "published_at must be NOT NULL timestamptz",
        }[defect]
        with pytest.raises(psycopg.errors.RaiseException, match=message):
            admin.execute(migration_sql)
        admin.rollback()


@pytest.mark.parametrize("dependency", ["custom_check", "custom_index"])
def test_compact_table_migration_rejects_unexpected_column_dependencies(
    postgres_targets, dependency: str
) -> None:
    host = postgres_targets["expected"]
    migration_sql = (
        Path(__file__).resolve().parents[1] / "migrations" / "006_compact_summary_table.sql"
    ).read_text()
    with _local_admin(host) as admin:
        admin.execute(
            Path(__file__)
            .resolve()
            .parents[1]
            .joinpath("migrations/001_regime_engine.sql")
            .read_text()
        )
        for k in (4, 5):
            admin.execute(
                f"INSERT INTO regime_engine.k{k} "
                "(estimate_id,row_index,as_of_date,record_type,record_sha256,payload) "
                "VALUES (%s,0,%s,'summary',%s,%s::jsonb)",
                (f"dependency-k{k}", date(2026, 11, 24), "a" * 64, _compact_payload()),
            )
        if dependency == "custom_check":
            admin.execute(
                "ALTER TABLE regime_engine.k4 ADD CONSTRAINT custom_row_index_check "
                "CHECK (row_index >= 0)"
            )
        else:
            admin.execute(
                "CREATE INDEX custom_observation_date_idx "
                "ON regime_engine.k4 (observation_ts, as_of_date)"
            )
        admin.commit()

        with pytest.raises(psycopg.errors.RaiseException, match="Unexpected"):
            admin.execute(migration_sql)
        admin.rollback()
        columns = admin.execute(
            "SELECT attname FROM pg_attribute WHERE attrelid='regime_engine.k4'::regclass "
            "AND attnum>0 AND NOT attisdropped ORDER BY attnum"
        ).fetchall()
        assert "row_index" in {column[0] for column in columns}
        assert admin.execute("SELECT count(*) FROM regime_engine.k4").fetchone() == (1,)


def test_compact_table_migration_rejects_modified_recognized_check_before_cutover(
    postgres_targets,
) -> None:
    host = postgres_targets["expected"]
    migration_root = Path(__file__).resolve().parents[1] / "migrations"
    migration_sql = (migration_root / "006_compact_summary_table.sql").read_text()
    with _local_admin(host) as admin:
        admin.execute((migration_root / "001_regime_engine.sql").read_text())
        admin.execute((migration_root / "005_summary_only_publication.sql").read_text())
        admin.execute("ALTER TABLE regime_engine.k4 DROP CONSTRAINT k4_check")
        admin.execute(
            "ALTER TABLE regime_engine.k4 ADD CONSTRAINT k4_check CHECK ("
            "((record_type = 'summary' AND row_index = 0 AND observation_ts IS NULL) OR "
            "(record_type = 'state' AND row_index > 0 AND observation_ts IS NOT NULL)) "
            "AND published_at > timestamptz '2000-01-01')"
        )
        admin.commit()
        before = admin.execute(
            "SELECT pg_get_constraintdef(oid, true) FROM pg_constraint "
            "WHERE conrelid='regime_engine.k4'::regclass AND conname='k4_check'"
        ).fetchone()[0]

        with pytest.raises(
            psycopg.errors.RaiseException,
            match="Unexpected check constraint definitions.*k4",
        ):
            admin.execute(migration_sql)
        admin.rollback()

        after = admin.execute(
            "SELECT pg_get_constraintdef(oid, true) FROM pg_constraint "
            "WHERE conrelid='regime_engine.k4'::regclass AND conname='k4_check'"
        ).fetchone()[0]
        columns = admin.execute(
            "SELECT attname FROM pg_attribute WHERE attrelid='regime_engine.k4'::regclass "
            "AND attnum>0 AND NOT attisdropped ORDER BY attnum"
        ).fetchall()
        assert after == before
        assert "row_index" in {column[0] for column in columns}


def test_compact_table_migration_refuses_existing_state_archive(postgres_targets) -> None:
    host = postgres_targets["expected"]
    migration_sql = (
        Path(__file__).resolve().parents[1] / "migrations" / "006_compact_summary_table.sql"
    ).read_text()
    with _local_admin(host) as admin:
        admin.execute(
            Path(__file__)
            .resolve()
            .parents[1]
            .joinpath("migrations/001_regime_engine.sql")
            .read_text()
        )
        admin.execute("CREATE SCHEMA regime_engine_archive")
        admin.execute(
            "CREATE TABLE regime_engine_archive.k4_before_summary_only_v1 "
            "(record_type text NOT NULL)"
        )
        admin.execute(
            "INSERT INTO regime_engine_archive.k4_before_summary_only_v1 VALUES ('state')"
        )
        admin.commit()
        with pytest.raises(
            psycopg.errors.RaiseException, match="archive schema must be exported and retired"
        ):
            admin.execute(migration_sql)
        admin.rollback()
        assert admin.execute(
            "SELECT record_type FROM regime_engine_archive.k4_before_summary_only_v1"
        ).fetchone() == ("state",)
        assert admin.execute(
            "SELECT attname FROM pg_attribute WHERE attrelid='regime_engine.k4'::regclass "
            "AND attname='row_index' AND NOT attisdropped"
        ).fetchone() == ("row_index",)


@pytest.mark.parametrize(
    "defect",
    [
        "missing_primary_key",
        "extra_column",
        "wrong_date_index",
        "descending_date_index",
        "partial_date_index",
        "nullable_published_at",
        "null_published_at",
        "wrong_published_at_type",
    ],
)
def test_preflight_rejects_invalid_compact_table_shape(
    postgres_targets, tmp_path: Path, monkeypatch, defect: str
) -> None:
    host = postgres_targets["expected"]
    migration_root = Path(__file__).resolve().parents[1] / "migrations"
    with _local_admin(host) as admin:
        admin.execute((migration_root / "001_regime_engine.sql").read_text())
        admin.execute((migration_root / "005_summary_only_publication.sql").read_text())
        admin.execute((migration_root / "006_compact_summary_table.sql").read_text())
        if defect == "missing_primary_key":
            admin.execute("ALTER TABLE regime_engine.k4 DROP CONSTRAINT k4_pkey")
        elif defect == "extra_column":
            admin.execute("ALTER TABLE regime_engine.k4 ADD COLUMN unexpected text")
        elif defect == "wrong_date_index":
            admin.execute("DROP INDEX regime_engine.k4_as_of_date_idx")
            admin.execute("CREATE INDEX k4_as_of_date_idx ON regime_engine.k4 (record_type)")
        elif defect == "partial_date_index":
            admin.execute("DROP INDEX regime_engine.k4_as_of_date_idx")
            admin.execute(
                "CREATE INDEX k4_as_of_date_idx ON regime_engine.k4 (as_of_date) "
                "WHERE record_type = 'summary'"
            )
        elif defect == "descending_date_index":
            admin.execute("DROP INDEX regime_engine.k4_as_of_date_idx")
            admin.execute("CREATE INDEX k4_as_of_date_idx ON regime_engine.k4 (as_of_date DESC)")
        elif defect in {"nullable_published_at", "null_published_at"}:
            admin.execute("ALTER TABLE regime_engine.k4 ALTER COLUMN published_at DROP NOT NULL")
            if defect == "null_published_at":
                admin.execute(
                    "INSERT INTO regime_engine.k4 "
                    "(estimate_id,as_of_date,record_type,record_sha256,payload,published_at) "
                    "VALUES ('null-published',%s,'summary',%s,%s::jsonb,NULL)",
                    (date(2026, 11, 24), "a" * 64, _compact_payload()),
                )
        elif defect == "wrong_published_at_type":
            admin.execute("ALTER TABLE regime_engine.k4 ALTER COLUMN published_at DROP DEFAULT")
            admin.execute(
                "ALTER TABLE regime_engine.k4 ALTER COLUMN published_at TYPE text "
                "USING published_at::text"
            )
        admin.commit()

    password = tmp_path / "password"
    password.write_text("unused by local cluster")
    password.chmod(0o600)
    settings = SimpleNamespace(
        medallion_dir=tmp_path / "lake",
        destination_schema="regime_engine",
        destination=DatabaseSettings(host, 5432, "destination", "regime_writer", password),
    )
    monkeypatch.setattr(migration, "_load_gold", lambda _: {4: {}, 5: {}})

    with pytest.raises(
        RuntimeError,
        match=(
            "unexpected|missing primary key|NOT NULL|null published_at|index definition|timestamptz"
        ),
    ):
        migration.run_summary_migration(
            settings, apply=False, admin_container="expected", logger=logging.getLogger()
        )


def _compact_payload() -> str:
    digest = "a" * 64
    return json.dumps(
        {
            "record_type": "summary",
            "observations": 1,
            "inference_sha256": digest,
            "inference": {
                "schema_version": "regime-inference-summary.v1",
                "sha256": digest,
                "observations": [{"timestamp_m1": "2026-11-24T00:00:00+00:00"}],
            },
        }
    )


@pytest.mark.parametrize(
    "scenario", ["mismatched", "changed", "rollback", "suppressed", "interrupted", "success"]
)
def test_apply_postgres_destination_guard_and_atomic_cutover(
    postgres_targets, monkeypatch, tmp_path: Path, scenario: str
) -> None:
    gold, rows, _ = _gold_pair()
    target = postgres_targets["expected"]
    other = postgres_targets["other"]
    lake = tmp_path / "lake"
    manifests = _seed_legacy_gold(lake, gold, rows)
    receipt_path = _seed_run(lake) / "publication.json"
    old_receipt = b'{"status":"published","rows_per_table":{"4":3,"5":3}}'
    receipt_path.write_bytes(old_receipt)
    failure_receipt = _seed_run(lake, "failed-run") / "publication.json"
    failure_receipt.write_bytes(old_receipt.replace(b"published", b"publication_failed"))
    original_manifests = [sha256_file(path) for path in manifests]
    _seed_postgres(target, rows)
    _seed_postgres(other, rows)

    password = tmp_path / "password"
    password.write_text("unused by local cluster")
    password.chmod(0o600)
    db = DatabaseSettings(target, 5432, "destination", "regime_writer", password)
    settings = SimpleNamespace(
        medallion_dir=lake, destination_schema="regime_engine", destination=db
    )

    def snapshot(host):
        with _local_admin(host) as admin:
            return migration._read_database_rows(admin, "regime_engine")

    before_other = snapshot(other)
    if scenario == "rollback":
        with _local_admin(target) as admin:
            admin.execute(
                "ALTER TABLE regime_engine.k5 ADD CONSTRAINT reject_inference "
                "CHECK (NOT (payload ? 'inference'))"
            )
    elif scenario == "suppressed":
        with _local_admin(target) as admin:
            admin.execute("""
                CREATE FUNCTION regime_engine.suppress_k5_insert() RETURNS trigger
                LANGUAGE plpgsql AS $$ BEGIN RETURN NULL; END $$;
                CREATE TRIGGER suppress_k5 BEFORE INSERT ON regime_engine.k5
                FOR EACH ROW EXECUTE FUNCTION regime_engine.suppress_k5_insert();
            """)
    before_target = snapshot(target)
    if scenario == "changed":
        admin_transaction = migration._admin_transaction

        @contextmanager
        def change_rows_then_run(*args):
            with _local_admin(target) as admin:
                admin.execute(
                    "UPDATE regime_engine.k4 SET record_sha256 = repeat('c', 64) "
                    "WHERE row_index = 1"
                )
            with admin_transaction(*args) as stream:
                yield stream

        monkeypatch.setattr(migration, "_admin_transaction", change_rows_then_run)

    def apply():
        return migration.run_summary_migration(
            settings,
            apply=True,
            admin_container="other" if scenario == "mismatched" else "expected",
            logger=logging.getLogger(),
        )

    if scenario == "interrupted":
        read_database = migration._read_database_rows

        def interrupted_readback(*args, **kwargs):
            if kwargs.get("verify_session") is not None:
                raise RuntimeError("interrupted final readback")
            return read_database(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(migration, "_read_database_rows", interrupted_readback)
            with pytest.raises(RuntimeError, match="interrupted final readback"):
                apply()
        assert receipt_path.read_bytes() == old_receipt
        assert all(len(records) == 1 for records in snapshot(target).rows.values())

    if scenario in {"success", "interrupted"}:
        assert apply() == migration.MigrationSummary(2, 2, 0, 1, 1, True)
        assert [sha256_file(path) for path in manifests] != original_manifests
        with _local_admin(target) as admin:
            assert admin.execute(
                "SELECT to_regclass('regime_engine_archive.k4_before_summary_only_v1'), "
                "to_regclass('regime_engine_archive.k5_before_summary_only_v1')"
            ).fetchone() == (None, None)
        assert apply() == migration.MigrationSummary(2, 2, 0, 1, 1, True)
    else:
        with pytest.raises(RuntimeError) as caught:
            apply()
        diagnostics = "\n".join(caught.value.__notes__)
        if scenario == "mismatched":
            assert "target does not match read-only preflight" in diagnostics
        elif scenario == "changed":
            assert "K4 publication rows changed" in diagnostics
        elif scenario == "suppressed":
            assert "K5 final row count differs from verified staging" in diagnostics
        else:
            assert "violates check constraint" in diagnostics
        assert receipt_path.read_bytes() == old_receipt
        if scenario not in {"rollback", "suppressed"}:
            assert [sha256_file(path) for path in manifests] == original_manifests
            assert not (tmp_path / ".regime-engine-archive").exists()
        after = snapshot(target)
        if scenario == "changed":
            before_target.rows[4][1] = replace(before_target.rows[4][1], record_sha256="c" * 64)
        assert after.rows == before_target.rows
        with _local_admin(target) as admin:
            assert admin.execute("SELECT to_regnamespace('regime_engine_archive')").fetchone() == (
                None,
            )
    if scenario in {"rollback", "suppressed"}:
        with _local_admin(target) as admin:
            if scenario == "rollback":
                admin.execute("ALTER TABLE regime_engine.k5 DROP CONSTRAINT reject_inference")
            else:
                admin.execute("DROP TRIGGER suppress_k5 ON regime_engine.k5")
                admin.execute("DROP FUNCTION regime_engine.suppress_k5_insert()")
        # PostgreSQL retained the legacy rows. The retry must verify them against
        # the archive and publish the summaries for the already-converted Gold.
        assert [sha256_file(path) for path in manifests] != original_manifests
        assert apply() == migration.MigrationSummary(2, 2, 0, 1, 1, True)
    if scenario in {"rollback", "suppressed", "interrupted", "success"}:
        assert json.loads(receipt_path.read_bytes())["rows_per_table"] == {"4": 1, "5": 1}
        archived = list(migration._external_archive_root(lake).rglob("run_id=run-pair/*.json"))
        assert [path.read_bytes() for path in archived] == [old_receipt]
    assert json.loads(failure_receipt.read_bytes())["rows_per_table"] == {"4": 3, "5": 3}
    assert snapshot(other) == before_other
    with _local_admin(other) as admin:
        assert admin.execute("SELECT to_regnamespace('regime_engine_archive')").fetchone() == (
            None,
        )


def test_legacy_cutover_rejects_cascade_foreign_key_without_deleting_data(
    postgres_targets, tmp_path: Path, monkeypatch
) -> None:
    gold, rows, _ = _gold_pair()
    host = postgres_targets["expected"]
    lake = tmp_path / "lake"
    manifests = _seed_legacy_gold(lake, gold, rows)
    _seed_postgres(host, rows)
    with _local_admin(host) as admin:
        admin.execute(
            "CREATE TABLE regime_engine.dependent_rows "
            "(estimate_id text NOT NULL, row_index integer NOT NULL, "
            "FOREIGN KEY (estimate_id,row_index) "
            "REFERENCES regime_engine.k4(estimate_id,row_index) ON DELETE CASCADE)"
        )
        admin.execute("INSERT INTO regime_engine.dependent_rows VALUES ('estimate-k4',0)")
        admin.commit()
        before = migration._read_database_rows(admin, "regime_engine")
    original_manifests = [sha256_file(path) for path in manifests]
    monkeypatch.setattr(
        migration,
        "_write_preflight_archive",
        lambda *_: tmp_path / "legacy-row-export.jsonl.gz",
    )
    password = tmp_path / "password"
    password.write_text("unused by local cluster")
    password.chmod(0o600)
    settings = SimpleNamespace(
        medallion_dir=lake,
        destination_schema="regime_engine",
        destination=DatabaseSettings(host, 5432, "destination", "regime_writer", password),
    )

    with pytest.raises(RuntimeError) as caught:
        migration.run_summary_migration(
            settings, apply=True, admin_container="expected", logger=logging.getLogger()
        )

    assert "inbound foreign keys" in "\n".join(caught.value.__notes__)
    with _local_admin(host) as admin:
        after = migration._read_database_rows(admin, "regime_engine")
        assert admin.execute("SELECT count(*) FROM regime_engine.dependent_rows").fetchone() == (1,)
    assert after.rows == before.rows
    assert [sha256_file(path) for path in manifests] == original_manifests


def test_fresh_009_publisher_upserts_stable_ids_and_cli_verifies(
    postgres_targets, tmp_path: Path, monkeypatch
) -> None:
    host = postgres_targets["expected"]
    migration_root = Path(__file__).resolve().parents[1] / "migrations"
    with _local_admin(host) as admin:
        admin.autocommit = True
        admin.execute("CREATE DATABASE regime_engine")
    with psycopg.connect(
        host=host, port=5432, user="postgres", dbname="regime_engine", autocommit=True
    ) as admin:
        for path in sorted(migration_root.glob("00[1-9]_*.sql")):
            admin.execute(path.read_text())
        admin.autocommit = False
        empty_snapshot = migration._read_database_rows(admin, "regime_engine")
        assert empty_snapshot.date_keyed_schema
        assert empty_snapshot.rows == {4: [], 5: []}
        for k in (4, 5):
            assert admin.execute(
                f"SELECT last_value,is_called FROM regime_engine.k{k}_id_seq"
            ).fetchone() == (1, False)

    password = tmp_path / "password"
    password.write_text("unused by local cluster")
    password.chmod(0o600)
    destination = DatabaseSettings(host, 5432, "regime_engine", "regime_writer", password)
    lake = tmp_path / "lake"
    models = _publisher_gold_pair(lake, "-old")
    replacement = _publisher_gold_pair(lake, "-new", publication_test_revision=2)

    def active_rows():
        with psycopg.connect(
            host=host, port=5432, user="regime_writer", dbname="regime_engine"
        ) as reader:
            return {
                k: reader.execute(
                    f"SELECT id,as_of_date,payload,published_at FROM regime_engine.k{k}"
                ).fetchall()
                for k in (4, 5)
            }

    cutoff = date(2026, 11, 24)
    publish_models(destination, "regime_engine", cutoff, models, medallion_dir=lake)
    first = active_rows()
    publish_models(destination, "regime_engine", cutoff, replacement, medallion_dir=lake)
    second = active_rows()
    for k in (4, 5):
        ((previous_id, _, _, previous_published_at),) = first[k]
        ((row_id, as_of, payload, published_at),) = second[k]
        assert row_id == previous_id == 1
        assert as_of == datetime(2026, 11, 24, tzinfo=UTC)
        assert published_at > previous_published_at
        assert payload["publication_test_revision"] == 2
        assert not {"estimate_id", "estimate_ids", "record_sha256", "record_type"} & payload.keys()

    gold = {
        k: {replacement[k][0]["estimate_id"]: migration.GoldEstimate(*replacement[k])}
        for k in (4, 5)
    }
    monkeypatch.setattr(migration, "_load_gold", lambda _: gold)
    monkeypatch.setattr(
        migration_cli,
        "get_settings",
        lambda: SimpleNamespace(
            log_dir=tmp_path,
            medallion_dir=tmp_path / "lake",
            destination_schema="regime_engine",
            destination=destination,
        ),
    )
    monkeypatch.setattr(migration_cli, "configure_logging", lambda *_: logging.getLogger())
    for args in ([], ["--apply"]):
        monkeypatch.setattr(sys, "argv", ["regime-summary-migrate", *args])
        assert migration_cli.main() == 0
    assert active_rows() == second


def test_runtime_role_can_verify_sequences_without_sequence_usage(postgres_targets) -> None:
    host = postgres_targets["expected"]
    with _local_admin(host) as admin:
        _install_007(admin)
        admin.execute(_identity_migration_sql())
        admin.execute("GRANT SELECT ON regime_engine.k4, regime_engine.k5 TO regime_writer")

    with psycopg.connect(
        host=host, port=5432, user="regime_writer", dbname="destination"
    ) as reader:
        snapshot = migration._read_database_rows(reader, "regime_engine")
        assert snapshot.rows == {4: [], 5: []}
        for k in (4, 5):
            assert reader.execute(
                "SELECT has_sequence_privilege('regime_writer', %s, 'SELECT'), "
                "has_sequence_privilege('regime_writer', %s, 'USAGE'), "
                "has_sequence_privilege('regime_writer', %s, 'UPDATE')",
                (f"regime_engine.k{k}_id_seq",) * 3,
            ).fetchone() == (True, False, False)

    with psycopg.connect(
        host=host,
        port=5432,
        user="regime_writer",
        dbname="destination",
        autocommit=True,
    ) as writer:
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match="permission denied"):
            writer.execute("SELECT nextval('regime_engine.k4_id_seq')")
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match="permission denied"):
            writer.execute("SELECT setval('regime_engine.k4_id_seq',1)")


def test_008_revokes_sequence_privileges_from_default_acl(postgres_targets) -> None:
    host = postgres_targets["expected"]
    with _local_admin(host) as admin:
        _install_007(admin)
        admin.execute(
            "ALTER DEFAULT PRIVILEGES IN SCHEMA regime_engine "
            "GRANT ALL ON SEQUENCES TO regime_writer"
        )
        admin.execute(_identity_migration_sql())

    with _local_admin(host) as admin:
        for k in (4, 5):
            assert admin.execute(
                "SELECT has_sequence_privilege('regime_writer', %s, 'SELECT'), "
                "has_sequence_privilege('regime_writer', %s, 'USAGE'), "
                "has_sequence_privilege('regime_writer', %s, 'UPDATE')",
                (f"regime_engine.k{k}_id_seq",) * 3,
            ).fetchone() == (True, False, False)


def test_008_fails_closed_for_inherited_sequence_usage(postgres_targets) -> None:
    host = postgres_targets["expected"]
    with _local_admin(host) as admin:
        _install_007(admin)
        admin.execute(_identity_migration_sql())
        admin.execute("CREATE ROLE regime_sequence_user NOLOGIN")
        admin.execute("GRANT USAGE ON SEQUENCE regime_engine.k4_id_seq TO regime_sequence_user")
        admin.execute("GRANT regime_sequence_user TO regime_writer")

    with (
        _local_admin(host) as admin,
        pytest.raises(psycopg.errors.RaiseException, match="must have only SELECT"),
    ):
        admin.execute(_identity_migration_sql())


def test_cli_verifies_identity_sequence_with_quoted_catalog_name(postgres_targets) -> None:
    host = postgres_targets["expected"]
    with _local_admin(host) as admin:
        _install_007(admin)
        admin.execute(_identity_migration_sql())
        admin.execute('ALTER SEQUENCE regime_engine.k4_id_seq RENAME TO "k4 identity sequence"')

    with _local_admin(host) as admin:
        snapshot = migration._read_database_rows(admin, "regime_engine")
        assert snapshot.date_keyed_schema
        assert snapshot.rows == {4: [], 5: []}


def test_runtime_role_verification_rejects_rls_and_disables_row_filtering(
    postgres_targets,
) -> None:
    host = postgres_targets["expected"]
    with _local_admin(host) as admin:
        _install_007(admin)
        admin.execute(_identity_migration_sql())
        admin.execute("GRANT SELECT ON regime_engine.k4, regime_engine.k5 TO regime_writer")
        admin.execute("ALTER TABLE regime_engine.k4 ENABLE ROW LEVEL SECURITY")
        admin.execute("CREATE POLICY hide_k4 ON regime_engine.k4 USING (false)")

    with psycopg.connect(
        host=host, port=5432, user="regime_writer", dbname="destination"
    ) as reader:
        with pytest.raises(RuntimeError, match="row-level security enabled"):
            migration._read_database_rows(reader, "regime_engine")
        assert reader.execute("SHOW row_security").fetchone() == ("off",)
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match="row-level security"):
            reader.execute("SELECT count(*) FROM regime_engine.k4").fetchone()


@pytest.mark.parametrize("layout", ["007", "008", "009"])
def test_active_schema_rejects_cross_schema_inbound_foreign_keys(
    postgres_targets, layout: str
) -> None:
    host = postgres_targets["expected"]
    with _local_admin(host) as admin:
        _install_007(admin)
        if layout in ("008", "009"):
            admin.execute(_identity_migration_sql())
        if layout == "009":
            admin.execute(_id_first_migration_sql())
        admin.execute("CREATE SCHEMA referencing_schema")
        admin.execute(
            "CREATE TABLE referencing_schema.k4_reference (as_of_date timestamptz "
            "REFERENCES regime_engine.k4(as_of_date))"
        )

    with (
        _local_admin(host) as admin,
        pytest.raises(RuntimeError, match="inbound foreign keys"),
    ):
        migration._read_database_rows(admin, "regime_engine")
    if layout == "007":
        with _local_admin(host) as admin:
            assert admin.execute(
                "SELECT array_agg(attname::text ORDER BY attnum) FROM pg_attribute "
                "WHERE attrelid='regime_engine.k4'::regclass AND attnum>0 AND NOT attisdropped"
            ).fetchone() == (["as_of_date", "payload", "published_at"],)
    elif layout == "008":
        with (
            _local_admin(host) as admin,
            pytest.raises(psycopg.errors.RaiseException, match="inbound foreign keys"),
        ):
            admin.execute(_identity_migration_sql())
    else:
        with (
            _local_admin(host) as admin,
            pytest.raises(psycopg.errors.RaiseException, match="inbound foreign keys"),
        ):
            admin.execute(_id_first_migration_sql())


def test_cli_rejects_extra_table_in_007_active_schema(postgres_targets) -> None:
    host = postgres_targets["expected"]
    with _local_admin(host) as admin:
        _install_007(admin)
        admin.execute("CREATE TABLE regime_engine.extra_table (id bigint PRIMARY KEY)")
    with (
        _local_admin(host) as admin,
        pytest.raises(RuntimeError, match="must contain exactly the K4 and K5 tables"),
    ):
        migration._read_database_rows(admin, "regime_engine")


def _identity_migration_sql() -> str:
    migrations = Path(__file__).resolve().parents[1] / "migrations"
    return (migrations / "008_local_summary_ids.sql").read_text()


def _id_first_migration_sql() -> str:
    migrations = Path(__file__).resolve().parents[1] / "migrations"
    return (migrations / "009_id_first_summary_columns.sql").read_text()


def _install_007(admin) -> None:
    migration_root = Path(__file__).resolve().parents[1] / "migrations"
    for name in (
        "001_regime_engine.sql",
        "005_summary_only_publication.sql",
        "006_compact_summary_table.sql",
        "007_date_keyed_summary_tables.sql",
    ):
        admin.execute((migration_root / name).read_text())


def _id_first_upgrade_state(admin, k: int):
    table = f"regime_engine.k{k}"
    sequence = admin.execute("SELECT pg_get_serial_sequence(%s, 'id')", (table,)).fetchone()[0]
    return (
        admin.execute(
            f"SELECT id,as_of_date,payload,published_at FROM {table} ORDER BY id"
        ).fetchall(),
        admin.execute(f"SELECT last_value,is_called FROM {sequence}").fetchone(),
        admin.execute(
            "SELECT relowner, ARRAY(SELECT acl::text FROM unnest(relacl) AS acl ORDER BY 1) "
            "FROM pg_class WHERE oid IN (%s::regclass, %s::regclass) ORDER BY relkind",
            (table, sequence),
        ).fetchall(),
        admin.execute(
            "SELECT attname::text, attacl::text FROM pg_attribute "
            "WHERE attrelid=%s::regclass AND attacl IS NOT NULL ORDER BY attname",
            (table,),
        ).fetchall(),
        admin.execute(
            "SELECT ARRAY(SELECT acl::text FROM unnest(typacl) AS acl ORDER BY 1) "
            "FROM pg_type WHERE typrelid=%s::regclass",
            (table,),
        ).fetchone(),
        admin.execute(
            "SELECT conname::text,pg_get_constraintdef(oid),convalidated FROM pg_constraint "
            "WHERE conrelid=%s::regclass AND contype <> 'n' ORDER BY conname",
            (table,),
        ).fetchall(),
    )


def test_009_preserves_rows_sequence_state_and_acl(postgres_targets) -> None:
    host = postgres_targets["expected"]
    gold, _, _ = _gold_pair()
    day = date(2026, 11, 24)
    with _local_admin(host) as admin:
        _install_007(admin)
        admin.execute(_identity_migration_sql())
        admin.execute("CREATE ROLE regime_reader LOGIN")
        admin.execute("CREATE ROLE column_reader")
        admin.execute("GRANT USAGE ON SCHEMA regime_engine TO regime_reader")
        admin.execute("GRANT SELECT ON regime_engine.k4, regime_engine.k5 TO regime_reader")
        admin.execute("GRANT SELECT (payload) ON regime_engine.k4 TO column_reader")
        admin.execute('ALTER SEQUENCE regime_engine.k5_id_seq RENAME TO "k5 identity seq"')
        # Replacement objects should not pick up privileges from changed defaults.
        admin.execute("ALTER DEFAULT PRIVILEGES GRANT DELETE ON TABLES TO regime_reader")
        admin.execute("ALTER DEFAULT PRIVILEGES GRANT USAGE ON SEQUENCES TO regime_writer")
        for k, row_id in ((4, 11), (5, 13)):
            estimate = gold[k][f"estimate-k{k}"]
            payload = make_records(estimate.summary, estimate.inference, day)[0][1]
            admin.execute(
                f"INSERT INTO regime_engine.k{k} (id,as_of_date,payload,published_at) "
                "OVERRIDING SYSTEM VALUE VALUES (%s,%s,%s::jsonb,%s)",
                (
                    row_id,
                    datetime(2026, 11, 24, tzinfo=UTC),
                    json.dumps(payload),
                    datetime(2026, 11, 25, 3, 12, tzinfo=UTC),
                ),
            )
        admin.execute("SELECT setval('regime_engine.k4_id_seq', 28, true)")
        admin.execute("""SELECT setval('regime_engine."k5 identity seq"', 42, false)""")
        admin.commit()
        before = {k: _id_first_upgrade_state(admin, k) for k in (4, 5)}
        admin.commit()

        for _ in range(2):
            admin.execute(_id_first_migration_sql())
            for k in (4, 5):
                assert _id_first_upgrade_state(admin, k) == before[k]
                assert admin.execute(
                    "SELECT column_name, ordinal_position FROM information_schema.columns "
                    "WHERE table_schema='regime_engine' AND table_name=%s "
                    "ORDER BY ordinal_position",
                    (f"k{k}",),
                ).fetchall() == [
                    ("id", 1),
                    ("as_of_date", 2),
                    ("payload", 3),
                    ("published_at", 4),
                ]
            admin.commit()
        assert admin.execute(
            "SELECT pg_get_serial_sequence('regime_engine.k5', 'id')"
        ).fetchone() == ('regime_engine."k5 identity seq"',)
        assert admin.execute("SELECT nextval('regime_engine.k4_id_seq')").fetchone() == (29,)
        assert admin.execute(
            """SELECT nextval('regime_engine."k5 identity seq"')"""
        ).fetchone() == (42,)

    with psycopg.connect(
        host=host, port=5432, dbname="destination", user="regime_reader"
    ) as reader:
        assert reader.execute("SELECT id FROM regime_engine.k4").fetchone() == (11,)
        assert reader.execute("SELECT id FROM regime_engine.k5").fetchone() == (13,)
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            reader.execute("DELETE FROM regime_engine.k4")
        reader.rollback()


def test_009_locks_sequence_before_capturing_position(postgres_targets) -> None:
    host = postgres_targets["expected"]
    with _local_admin(host) as admin:
        _install_007(admin)
        admin.execute(_identity_migration_sql())

    def apply():
        with _local_admin(host) as admin:
            admin.execute(_id_first_migration_sql())

    with ThreadPoolExecutor(max_workers=1) as executor, _local_admin(host) as holder:
        assert holder.execute("SELECT nextval('regime_engine.k4_id_seq')").fetchone() == (1,)
        cutover = executor.submit(apply)
        deadline = monotonic() + 10
        while not holder.execute(
            "SELECT EXISTS (SELECT 1 FROM pg_locks "
            "WHERE relation='regime_engine.k4_id_seq'::regclass AND NOT granted)"
        ).fetchone()[0]:
            assert not cutover.done() and monotonic() < deadline
            sleep(0.02)
        assert holder.execute("SELECT nextval('regime_engine.k4_id_seq')").fetchone() == (2,)
        holder.commit()
        cutover.result(timeout=10)
        assert holder.execute(
            "SELECT last_value,is_called FROM regime_engine.k4_id_seq"
        ).fetchone() == (2, True)


def test_009_preserves_type_system_column_and_delegated_acl(postgres_targets) -> None:
    with _local_admin(postgres_targets["expected"]) as admin:
        _install_007(admin)
        admin.execute(_identity_migration_sql())
        admin.execute("""
            CREATE ROLE first_grantor;
            CREATE ROLE second_grantor;
            CREATE ROLE acl_reader;
            GRANT USAGE ON SCHEMA regime_engine TO first_grantor, second_grantor;
            REVOKE USAGE ON TYPE regime_engine.k4 FROM PUBLIC;
            GRANT USAGE ON TYPE regime_engine.k4 TO first_grantor WITH GRANT OPTION;
            GRANT SELECT (ctid) ON regime_engine.k4 TO first_grantor WITH GRANT OPTION;
            GRANT SELECT ON SEQUENCE regime_engine.k4_id_seq TO first_grantor WITH GRANT OPTION;
            GRANT SELECT ON regime_engine.k5 TO first_grantor WITH GRANT OPTION;
            GRANT UPDATE ON regime_engine.k5 TO second_grantor WITH GRANT OPTION;
            SET LOCAL ROLE first_grantor;
            GRANT USAGE ON TYPE regime_engine.k4 TO second_grantor WITH GRANT OPTION;
            GRANT SELECT (ctid) ON regime_engine.k4 TO second_grantor WITH GRANT OPTION;
            GRANT SELECT ON SEQUENCE regime_engine.k4_id_seq TO acl_reader;
            GRANT SELECT ON regime_engine.k5 TO second_grantor WITH GRANT OPTION;
            SET LOCAL ROLE second_grantor;
            GRANT USAGE ON TYPE regime_engine.k4 TO acl_reader;
            GRANT SELECT (ctid) ON regime_engine.k4 TO acl_reader;
            GRANT SELECT, UPDATE ON regime_engine.k5 TO acl_reader;
            RESET ROLE;
        """)
        before = {k: _id_first_upgrade_state(admin, k) for k in (4, 5)}
        admin.commit()
        admin.execute(_id_first_migration_sql())
        assert {k: _id_first_upgrade_state(admin, k) for k in (4, 5)} == before
        assert admin.execute(
            "SELECT has_type_privilege('acl_reader', 'regime_engine.k4', 'USAGE'), "
            "has_type_privilege('regime_writer', 'regime_engine.k4', 'USAGE'), "
            "has_column_privilege('acl_reader', 'regime_engine.k4', 'ctid', 'SELECT')"
        ).fetchone() == (True, False, True)


def test_009_rejects_unreplayable_grantor_without_schema_usage(postgres_targets) -> None:
    with _local_admin(postgres_targets["expected"]) as admin:
        _install_007(admin)
        admin.execute(_identity_migration_sql())
        admin.execute("""
            CREATE ROLE temporary_grantor;
            CREATE ROLE acl_reader;
            GRANT USAGE ON SCHEMA regime_engine TO temporary_grantor;
            GRANT SELECT ON regime_engine.k5 TO temporary_grantor WITH GRANT OPTION;
            SET LOCAL ROLE temporary_grantor;
            GRANT SELECT ON regime_engine.k5 TO acl_reader;
            RESET ROLE;
            REVOKE USAGE ON SCHEMA regime_engine FROM temporary_grantor;
        """)
        before = {k: _id_first_upgrade_state(admin, k) for k in (4, 5)}
        admin.commit()
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match="regime_engine"):
            admin.execute(_id_first_migration_sql())
        admin.rollback()
        assert {k: _id_first_upgrade_state(admin, k) for k in (4, 5)} == before


def _assert_009_rejects_metadata(admin, message: str) -> None:
    object_ids = (
        "SELECT relname, oid FROM pg_class WHERE relnamespace='regime_engine'::regnamespace "
        "ORDER BY relname"
    )
    before = admin.execute(object_ids).fetchall()
    admin.commit()
    with pytest.raises(psycopg.errors.RaiseException, match=message):
        admin.execute(_id_first_migration_sql())
    admin.rollback()
    assert admin.execute(object_ids).fetchall() == before


@pytest.mark.parametrize(
    ("ddl", "message"),
    [
        ("CREATE POLICY dormant ON regime_engine.k5 USING (false)", "without RLS"),
        (
            "ALTER TABLE regime_engine.k5 SET (toast.autovacuum_enabled=false)",
            "custom TOAST options",
        ),
        ("COMMENT ON TABLE regime_engine.k5 IS 'table comment'", "object comments"),
        ("COMMENT ON COLUMN regime_engine.k5.payload IS 'column comment'", "object comments"),
        ("COMMENT ON TYPE regime_engine.k5 IS 'row type comment'", "object comments"),
        ("COMMENT ON SEQUENCE regime_engine.k5_id_seq IS 'sequence comment'", "object comments"),
        ("COMMENT ON INDEX regime_engine.k5_pkey IS 'index comment'", "object comments"),
        (
            "COMMENT ON CONSTRAINT k5_summary_integrity ON regime_engine.k5 IS 'check comment'",
            "object comments",
        ),
    ],
)
def test_009_rejects_unsupported_metadata(postgres_targets, ddl: str, message: str) -> None:
    with _local_admin(postgres_targets["expected"]) as admin:
        _install_007(admin)
        admin.execute(_identity_migration_sql())
        admin.execute(ddl)
        _assert_009_rejects_metadata(admin, message)
        if message == "without RLS":
            admin.commit()
            with pytest.raises(RuntimeError, match="policies stored"):
                migration._read_database_rows(admin, "regime_engine")


def test_009_rejects_membership_in_disabled_subscription(postgres_targets) -> None:
    publisher_host = postgres_targets["other"]
    with _local_admin(publisher_host) as publisher:
        _install_007(publisher)
        publisher.execute("CREATE PUBLICATION summary_updates FOR TABLE regime_engine.k5")

    with _local_admin(postgres_targets["expected"]) as admin:
        _install_007(admin)
        admin.execute(_identity_migration_sql())
        upstream = psycopg.conninfo.make_conninfo(
            host=publisher_host, port=5432, dbname="destination", user="postgres", connect_timeout=5
        )
        admin.execute(
            sql.SQL(
                "CREATE SUBSCRIPTION summary_sub CONNECTION {} PUBLICATION summary_updates "
                "WITH (enabled=false, create_slot=false, copy_data=false, slot_name=NONE)"
            ).format(sql.Literal(upstream))
        )
        membership = (
            "SELECT subenabled, srrelid, srsubstate FROM pg_subscription_rel "
            "JOIN pg_subscription ON oid=srsubid WHERE srrelid='regime_engine.k5'::regclass"
        )
        before = admin.execute(membership).fetchone()
        assert before is not None and before[0] is False
        _assert_009_rejects_metadata(admin, "logical replication subscriber membership")
        assert admin.execute(membership).fetchone() == before


@pytest.mark.parametrize("target", ["sequence_column", "toast_relation", "toast_column"])
def test_009_rejects_unsupported_internal_acls(postgres_targets, target: str) -> None:
    with _local_admin(postgres_targets["expected"]) as admin:
        _install_007(admin)
        admin.execute(_identity_migration_sql())
        admin.execute("CREATE ROLE metadata_reader")
        relation, column, message = {
            "sequence_column": ("regime_engine.k5_id_seq", "last_value", "sequence column ACLs"),
            "toast_relation": (None, None, "TOAST relation or column ACLs"),
            "toast_column": (None, "chunk_data", "TOAST relation or column ACLs"),
        }[target]
        if relation is None:
            relation = admin.execute(
                "SELECT reltoastrelid::regclass::text FROM pg_class "
                "WHERE oid='regime_engine.k5'::regclass"
            ).fetchone()[0]
        if column is None:
            admin.execute(f"GRANT SELECT ON TABLE {relation} TO metadata_reader")
            query = "SELECT relacl::text FROM pg_class WHERE oid=%s::regclass"
            params = (relation,)
        else:
            admin.execute(
                sql.SQL(
                    "GRANT SELECT ({}) ON TABLE {} TO metadata_reader WITH GRANT OPTION"
                ).format(sql.Identifier(column), sql.SQL(relation))
            )
            query = (
                "SELECT attacl::text FROM pg_attribute WHERE attrelid=%s::regclass AND attname=%s"
            )
            params = (relation, column)
        before = admin.execute(query, params).fetchone()
        assert before is not None and "metadata_reader=" in before[0]
        _assert_009_rejects_metadata(admin, message)
        assert admin.execute(query, params).fetchone() == before


def test_009_rejects_constraint_index_in_custom_tablespace(
    postgres_targets, tmp_path: Path
) -> None:
    directory = tmp_path / "custom-tablespace"
    directory.mkdir()
    with _local_admin(postgres_targets["expected"]) as admin:
        admin.autocommit = True
        admin.execute(
            sql.SQL("CREATE TABLESPACE summary_indexes LOCATION {}").format(
                sql.Literal(str(directory))
            )
        )
        admin.autocommit = False
        _install_007(admin)
        admin.execute(_identity_migration_sql())
        admin.execute("ALTER INDEX regime_engine.k5_as_of_date_key SET TABLESPACE summary_indexes")
        tablespace = (
            "SELECT spcname::text FROM pg_class c JOIN pg_tablespace s ON s.oid=c.reltablespace "
            "WHERE c.oid='regime_engine.k5_as_of_date_key'::regclass"
        )
        assert admin.execute(tablespace).fetchone() == ("summary_indexes",)
        _assert_009_rejects_metadata(admin, "non-default index tablespaces")
        assert admin.execute(tablespace).fetchone() == ("summary_indexes",)


def test_009_rejects_automatic_extension_dependency_on_index(postgres_targets) -> None:
    with _local_admin(postgres_targets["expected"]) as admin:
        _install_007(admin)
        admin.execute(_identity_migration_sql())
        admin.execute("ALTER INDEX regime_engine.k5_pkey DEPENDS ON EXTENSION plpgsql")
        dependency = (
            "SELECT objid, refobjid FROM pg_depend JOIN pg_extension ON oid=refobjid "
            "WHERE classid='pg_class'::regclass AND objid='regime_engine.k5_pkey'::regclass "
            "AND refclassid='pg_extension'::regclass AND deptype='x' AND extname='plpgsql'"
        )
        before = admin.execute(dependency).fetchone()
        assert before is not None
        _assert_009_rejects_metadata(admin, "automatic extension dependencies")
        assert admin.execute(dependency).fetchone() == before


@pytest.mark.parametrize(
    ("upgraded", "ddl"),
    [
        (False, "REVOKE SELECT ON SEQUENCE regime_engine.k5_id_seq FROM regime_writer"),
        (True, "GRANT USAGE ON SEQUENCE regime_engine.k5_id_seq TO PUBLIC"),
        (
            True,
            "GRANT SELECT ON SEQUENCE regime_engine.k5_id_seq TO regime_writer WITH GRANT OPTION",
        ),
        (
            False,
            "CREATE ROLE sequence_updater; GRANT sequence_updater TO regime_writer; "
            "GRANT UPDATE ON SEQUENCE regime_engine.k5_id_seq TO sequence_updater",
        ),
    ],
)
def test_009_and_cli_reject_bad_effective_writer_sequence_acl(
    postgres_targets, upgraded: bool, ddl: str
) -> None:
    with _local_admin(postgres_targets["expected"]) as admin:
        _install_007(admin)
        admin.execute(_identity_migration_sql())
        if upgraded:
            admin.execute(_id_first_migration_sql())
        admin.execute(ddl)
        admin.commit()
        with pytest.raises(
            psycopg.errors.RaiseException, match="regime_writer must have only SELECT"
        ):
            admin.execute(_id_first_migration_sql())
        admin.rollback()
        with pytest.raises(RuntimeError, match="regime_writer must have only SELECT"):
            migration._read_database_rows(admin, "regime_engine")


def test_009_and_cli_reject_dropped_column_before_id(postgres_targets) -> None:
    with _local_admin(postgres_targets["expected"]) as admin:
        _install_007(admin)
        admin.execute(_identity_migration_sql())
        admin.execute(_id_first_migration_sql())
        admin.execute("""
            ALTER TABLE regime_engine.k5 RENAME TO old_k5;
            CREATE TABLE regime_engine.k5 (
                discarded boolean, LIKE regime_engine.old_k5 INCLUDING ALL
            );
            ALTER TABLE regime_engine.k5 DROP COLUMN discarded;
            DROP TABLE regime_engine.old_k5;
        """)
        admin.commit()
        assert admin.execute(
            "SELECT attnum FROM pg_attribute WHERE attrelid='regime_engine.k5'::regclass "
            "AND attname='id'"
        ).fetchone() == (2,)
        admin.commit()
        with pytest.raises(psycopg.errors.RaiseException, match="physical column positions"):
            admin.execute(_id_first_migration_sql())
        admin.rollback()
        with pytest.raises(RuntimeError, match="physical column positions"):
            migration._read_database_rows(admin, "regime_engine")


def test_009_k5_dependency_rolls_back_both_tables_and_sequences(postgres_targets) -> None:
    host = postgres_targets["expected"]
    with _local_admin(host) as admin:
        _install_007(admin)
        admin.execute(_identity_migration_sql())
        admin.execute("SELECT setval('regime_engine.k4_id_seq', 29, true)")
        admin.execute("CREATE VIEW public.k5_dependency AS SELECT payload FROM regime_engine.k5")
        admin.commit()
        object_ids = (
            "SELECT relname, oid FROM pg_class WHERE relnamespace='regime_engine'::regnamespace "
            "ORDER BY relname"
        )
        prior_ids = admin.execute(object_ids).fetchall()
        before = {k: _id_first_upgrade_state(admin, k) for k in (4, 5)}
        admin.commit()
        with pytest.raises(psycopg.errors.DependentObjectsStillExist, match="k5_dependency"):
            admin.execute(_id_first_migration_sql())
        admin.rollback()
        assert admin.execute(object_ids).fetchall() == prior_ids
        assert {k: _id_first_upgrade_state(admin, k) for k in (4, 5)} == before
        assert admin.execute("SELECT * FROM public.k5_dependency").fetchall() == []


def test_009_and_cli_reject_a_mixed_008_009_pair(postgres_targets) -> None:
    host = postgres_targets["expected"]
    with _local_admin(host) as admin:
        _install_007(admin)
        admin.execute(_identity_migration_sql())
        admin.execute(_id_first_migration_sql())
        admin.execute("ALTER TABLE regime_engine.k5 DROP COLUMN id")
        admin.execute(
            "ALTER TABLE regime_engine.k5 ADD COLUMN id bigint GENERATED ALWAYS AS IDENTITY, "
            "ADD CONSTRAINT k5_pkey PRIMARY KEY (id)"
        )
        admin.execute("GRANT SELECT ON SEQUENCE regime_engine.k5_id_seq TO regime_writer")
        admin.commit()
        with pytest.raises(psycopg.errors.RaiseException, match="mixed across migrations 008/009"):
            admin.execute(_id_first_migration_sql())
        admin.rollback()
        with pytest.raises(RuntimeError, match="mixed across migrations 007/008/009"):
            migration._read_database_rows(admin, "regime_engine")


def test_008_backfills_each_populated_table_and_reruns_without_rekeying(postgres_targets) -> None:
    host = postgres_targets["expected"]
    gold, _, _ = _gold_pair()
    with _local_admin(host) as admin:
        _install_007(admin)
        for k in (4, 5):
            estimate = gold[k][f"estimate-k{k}"]
            payload = make_records(estimate.summary, estimate.inference, date(2026, 11, 24))[0][1]
            admin.execute(
                f"INSERT INTO regime_engine.k{k} (as_of_date,payload,published_at) "
                "SELECT (date '2010-01-05' + 7 * n)::timestamp AT TIME ZONE 'UTC', "
                "%s::jsonb, '2026-11-28T02:00:00Z'::timestamptz FROM generate_series(0,881) g(n)",
                (json.dumps(payload),),
            )

        def rows(columns):
            return {
                k: admin.execute(
                    f"SELECT {columns} FROM regime_engine.k{k} ORDER BY as_of_date"
                ).fetchall()
                for k in (4, 5)
            }

        original = rows("as_of_date,payload,published_at")
        admin.execute(_identity_migration_sql())
        migrated = rows("as_of_date,payload,published_at,id")
        admin.execute(_identity_migration_sql())
        assert rows("as_of_date,payload,published_at,id") == migrated
        for k in (4, 5):
            assert [row[:3] for row in migrated[k]] == original[k]
            assert sorted(row[3] for row in migrated[k]) == list(range(1, 883))
            assert admin.execute(
                f"INSERT INTO regime_engine.k{k} (as_of_date,payload) "
                f"SELECT '2026-12-01T00:00:00Z',payload FROM regime_engine.k{k} LIMIT 1 "
                "RETURNING id"
            ).fetchone() == (883,)


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        (
            "ALTER TABLE regime_engine.k4 ADD COLUMN id bigint GENERATED ALWAYS AS IDENTITY, "
            "DROP CONSTRAINT k4_pkey, ADD PRIMARY KEY (id), ADD UNIQUE (as_of_date)",
            "mixed",
        ),
        (
            "ALTER TABLE regime_engine.k4 ALTER COLUMN id SET GENERATED BY DEFAULT",
            "column",
        ),
        (
            "ALTER TABLE regime_engine.k4 DROP CONSTRAINT k4_as_of_date_key, "
            "ADD UNIQUE (as_of_date) DEFERRABLE",
            "constraint",
        ),
        (
            "ALTER TABLE regime_engine.k4 ALTER COLUMN id SET INCREMENT BY 2",
            "sequence",
        ),
        (
            "ALTER TABLE regime_engine.k4 DROP CONSTRAINT k4_summary_integrity, "
            "ADD CONSTRAINT k4_summary_integrity CHECK (payload IS NOT NULL)",
            "constraint",
        ),
    ],
)
def test_008_rerun_and_preflight_reject_malformed_or_mixed_layouts(
    postgres_targets, defect: str, message: str
) -> None:
    host = postgres_targets["expected"]
    with _local_admin(host) as admin:
        _install_007(admin)
        if message != "mixed":
            admin.execute(_identity_migration_sql())
        admin.execute(defect)
        if message == "mixed":
            admin.execute("GRANT SELECT ON SEQUENCE regime_engine.k4_id_seq TO regime_writer")
    with (
        _local_admin(host) as admin,
        pytest.raises(RuntimeError, match=message),
    ):
        migration._read_database_rows(admin, "regime_engine")
    with (
        _local_admin(host) as admin,
        pytest.raises(psycopg.errors.RaiseException, match=message),
    ):
        admin.execute(_identity_migration_sql())
    with _local_admin(host) as admin:
        assert admin.execute(
            "SELECT pg_get_serial_sequence('regime_engine.k5', 'id')"
            if message != "mixed"
            else "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
            "WHERE conrelid='regime_engine.k5'::regclass AND contype='p'"
        ).fetchone() == (
            "regime_engine.k5_id_seq" if message != "mixed" else "PRIMARY KEY (as_of_date)",
        )


def test_008_failure_during_k5_ddl_rolls_back_k4(postgres_targets) -> None:
    host = postgres_targets["expected"]
    with _local_admin(host) as admin:
        _install_007(admin)
        # Occupy the index name that the K5 unique constraint would create.
        admin.execute("CREATE VIEW regime_engine.k5_as_of_date_key AS SELECT 1 AS n")
    with (
        _local_admin(host) as admin,
        pytest.raises(psycopg.errors.DuplicateTable, match="k5_as_of_date_key"),
    ):
        admin.execute(_identity_migration_sql())
    with _local_admin(host) as admin:
        assert migration._read_database_rows(admin, "regime_engine").date_keyed_schema
        assert admin.execute(
            "SELECT to_regclass('regime_engine.k4_id_seq'), to_regclass('regime_engine.k5_id_seq')"
        ).fetchone() == (None, None)


def test_008_rejects_row_level_security(postgres_targets) -> None:
    host = postgres_targets["expected"]
    with _local_admin(host) as admin:
        _install_007(admin)
        admin.execute("ALTER TABLE regime_engine.k4 ENABLE ROW LEVEL SECURITY")
    with (
        _local_admin(host) as admin,
        pytest.raises(psycopg.errors.RaiseException, match="row-level security"),
    ):
        admin.execute(_identity_migration_sql())
    with _local_admin(host) as admin:
        assert admin.execute("SELECT to_regclass('regime_engine.k4_id_seq')").fetchone() == (None,)


def test_008_rejects_cross_schema_inbound_foreign_key(postgres_targets) -> None:
    host = postgres_targets["expected"]
    with _local_admin(host) as admin:
        _install_007(admin)
        admin.execute("CREATE SCHEMA referencing_schema")
        admin.execute(
            "CREATE TABLE referencing_schema.k4_reference (as_of_date timestamptz "
            "REFERENCES regime_engine.k4(as_of_date))"
        )
    with (
        _local_admin(host) as admin,
        pytest.raises(psycopg.errors.RaiseException, match="inbound foreign keys"),
    ):
        admin.execute(_identity_migration_sql())
    with _local_admin(host) as admin:
        assert admin.execute("SELECT to_regclass('regime_engine.k4_id_seq')").fetchone() == (None,)


def test_008_and_cli_reject_identity_sequence_restarted_below_max_id(postgres_targets) -> None:
    host = postgres_targets["expected"]
    gold, _, _ = _gold_pair()
    with _local_admin(host) as admin:
        _install_007(admin)
        estimate = gold[4]["estimate-k4"]
        payload = make_records(estimate.summary, estimate.inference, date(2026, 11, 24))[0][1]
        for day in (24, 25, 26):
            admin.execute(
                "INSERT INTO regime_engine.k4 (as_of_date,payload) "
                "VALUES (%s::date::timestamp AT TIME ZONE 'UTC',%s::jsonb)",
                (date(2026, 11, day), json.dumps(payload)),
            )
        admin.execute(_identity_migration_sql())

    sequence_cases = (
        (1, True, r"not above max\(id\) 3"),
        (3, False, r"not above max\(id\) 3"),
        (2**63 - 1, True, "exhausted or out of range"),
    )
    for last_value, is_called, error_message in sequence_cases:
        with _local_admin(host) as admin:
            admin.execute("SELECT setval('regime_engine.k4_id_seq',%s,%s)", (last_value, is_called))
            sequence_before = admin.execute(
                "SELECT last_value,is_called FROM regime_engine.k4_id_seq"
            ).fetchone()

        with (
            _local_admin(host) as admin,
            pytest.raises(RuntimeError, match=error_message),
        ):
            migration._read_database_rows(admin, "regime_engine")
        with (
            _local_admin(host) as admin,
            pytest.raises(psycopg.errors.RaiseException, match=error_message),
        ):
            admin.execute(_identity_migration_sql())
        with _local_admin(host) as admin:
            assert (
                admin.execute("SELECT last_value,is_called FROM regime_engine.k4_id_seq").fetchone()
                == sequence_before
            )


def test_identity_sequence_with_deleted_max_id_and_gaps_remains_valid(postgres_targets) -> None:
    host = postgres_targets["expected"]
    gold, _, _ = _gold_pair()
    with _local_admin(host) as admin:
        _install_007(admin)
        estimate = gold[4]["estimate-k4"]
        payload = make_records(estimate.summary, estimate.inference, date(2026, 11, 24))[0][1]
        for day in (24, 25, 26):
            admin.execute(
                "INSERT INTO regime_engine.k4 (as_of_date,payload) "
                "VALUES (%s::date::timestamp AT TIME ZONE 'UTC',%s::jsonb)",
                (date(2026, 11, day), json.dumps(payload)),
            )
        admin.execute(_identity_migration_sql())
        admin.execute("DELETE FROM regime_engine.k4 WHERE id=3")
        admin.commit()
        snapshot = migration._read_database_rows(admin, "regime_engine")
        assert len(snapshot.rows[4]) == 2
        assert admin.execute(
            "SELECT last_value,is_called FROM regime_engine.k4_id_seq"
        ).fetchone() == (
            3,
            True,
        )


def test_date_keyed_preflight_rejects_weak_same_named_integrity_constraint(
    postgres_targets,
) -> None:
    host = postgres_targets["expected"]
    migration_root = Path(__file__).resolve().parents[1] / "migrations"
    with _local_admin(host) as admin:
        for migration_name in (
            "001_regime_engine.sql",
            "005_summary_only_publication.sql",
            "006_compact_summary_table.sql",
            "007_date_keyed_summary_tables.sql",
        ):
            admin.execute((migration_root / migration_name).read_text())
        admin.execute("ALTER TABLE regime_engine.k4 DROP CONSTRAINT k4_summary_integrity")
        admin.execute(
            "ALTER TABLE regime_engine.k4 ADD CONSTRAINT k4_summary_integrity "
            "CHECK (payload IS NOT NULL)"
        )
    with (
        _local_admin(host) as admin,
        pytest.raises(RuntimeError, match="invalid date/inference constraints"),
    ):
        migration._read_database_rows(admin, "regime_engine")


def test_publisher_k5_suppressing_trigger_rolls_back_k4_update(
    postgres_targets, tmp_path: Path
) -> None:
    host = postgres_targets["expected"]
    migration_root = Path(__file__).resolve().parents[1] / "migrations"
    with _local_admin(host) as admin:
        admin.execute((migration_root / "001_regime_engine.sql").read_text())
        admin.execute((migration_root / "005_summary_only_publication.sql").read_text())
        admin.execute((migration_root / "006_compact_summary_table.sql").read_text())
        admin.execute((migration_root / "007_date_keyed_summary_tables.sql").read_text())
    password = tmp_path / "password"
    password.write_text("unused by local cluster")
    password.chmod(0o600)
    destination = DatabaseSettings(host, 5432, "destination", "regime_writer", password)
    lake = tmp_path / "lake"
    models = _publisher_gold_pair(lake, "-old")
    changed = _publisher_gold_pair(lake, "-new", rollback_probe=True)
    day = date(2026, 11, 24)
    publish_models(destination, "regime_engine", day, models, medallion_dir=lake)
    with _local_admin(host) as admin:
        before = {
            k: admin.execute(
                f"SELECT payload,published_at FROM regime_engine.k{k} WHERE as_of_date=%s",
                (datetime(2026, 11, 24, tzinfo=UTC),),
            ).fetchone()
            for k in (4, 5)
        }
        admin.execute("""
            CREATE FUNCTION regime_engine.suppress_k5_insert() RETURNS trigger
            LANGUAGE plpgsql AS $$ BEGIN RETURN NULL; END $$;
            CREATE TRIGGER suppress_k5 BEFORE INSERT ON regime_engine.k5
            FOR EACH ROW EXECUTE FUNCTION regime_engine.suppress_k5_insert();
        """)
    with pytest.raises(RuntimeError, match="K=5 publication readback"):
        publish_models(destination, "regime_engine", day, changed, medallion_dir=lake)
    with _local_admin(host) as admin:
        after = {
            k: admin.execute(
                f"SELECT payload,published_at FROM regime_engine.k{k} WHERE as_of_date=%s",
                (datetime(2026, 11, 24, tzinfo=UTC),),
            ).fetchone()
            for k in (4, 5)
        }
        assert after == before
        admin.execute("DROP TRIGGER suppress_k5 ON regime_engine.k5")
        admin.execute("DROP FUNCTION regime_engine.suppress_k5_insert()")


@pytest.mark.parametrize("constraint", ["missing", "weak", "unvalidated", "exact"])
def test_apply_checks_constraints_on_existing_summary_rows(
    postgres_targets, tmp_path: Path, constraint: str
) -> None:
    gold, legacy, summaries = _gold_pair()
    lake = tmp_path / "lake"
    _seed_legacy_gold(lake, gold, legacy)
    migration.migrate_gold_summaries(lake)
    loaded = migration._load_gold(lake)
    for k in (4, 5):
        summary = loaded[k][f"estimate-k{k}"]
        row = summaries[k][0]
        legacy_payload = {**summary.summary, "record_type": "summary"}
        summaries[k][0] = replace(
            row, payload=json.dumps(legacy_payload), record_sha256=content_sha256(legacy_payload)
        )
    host = postgres_targets["expected"]
    _seed_postgres(host, summaries)
    with _local_admin(host) as admin:
        if constraint == "weak":
            admin.execute(
                "ALTER TABLE regime_engine.k4 ADD CONSTRAINT k4_summary_only CHECK (true)"
            )
        elif constraint == "unvalidated":
            admin.execute(
                migration._constraint_sql("regime_engine.k4", 4).rstrip(";") + " NOT VALID"
            )
        elif constraint == "exact":
            sql_path = (
                Path(__file__).resolve().parents[1] / "migrations/005_summary_only_publication.sql"
            )
            admin.execute(sql_path.read_text())
    password = tmp_path / "password"
    password.write_text("unused by local cluster")
    password.chmod(0o600)
    settings = SimpleNamespace(
        medallion_dir=lake,
        destination_schema="regime_engine",
        destination=DatabaseSettings(host, 5432, "destination", "regime_writer", password),
    )

    def apply():
        return migration.run_summary_migration(
            settings, apply=True, admin_container="expected", logger=logging.getLogger()
        )

    if constraint in {"weak", "unvalidated"}:
        with pytest.raises(RuntimeError, match="preflight failed") as caught:
            apply()
        assert "Invalid summary-only constraint regime_engine.k4.k4_summary_only" in "\n".join(
            caught.value.__notes__
        )
        return

    assert apply() == migration.MigrationSummary(2, 2, 0, 1, 1, True)
    for k in (4, 5):
        with (
            _local_admin(host) as admin,
            pytest.raises(psycopg.errors.CheckViolation, match=f"k{k}_summary_integrity"),
        ):
            admin.execute(
                f"INSERT INTO regime_engine.k{k} (as_of_date, payload, published_at) "
                "VALUES ('2026-11-25 00:00:00+00', '{}'::jsonb, now())"
            )


def test_migration_cli_logs_and_runs_summary_migration(monkeypatch, capsys, tmp_path: Path) -> None:
    settings = SimpleNamespace(log_dir=tmp_path)
    logger = logging.getLogger("migration-cli-test")
    monkeypatch.setattr(migration_cli, "get_settings", lambda: settings)
    monkeypatch.setattr(migration_cli, "configure_logging", lambda *_: logger)
    monkeypatch.setattr(
        migration_cli,
        "run_summary_migration",
        lambda *_args, **kwargs: migration.MigrationSummary(2, 2, 0, 1, 1, True),
    )
    monkeypatch.setattr(sys, "argv", ["regime-summary-migrate", "--apply"])

    assert migration_cli.main() == 0
    assert '"already_summary_only": true' in capsys.readouterr().out


def _runtime_migration_settings(tmp_path, host):
    password = tmp_path / "password"
    password.write_text("isolated cluster")
    password.chmod(0o600)
    return SimpleNamespace(
        medallion_dir=tmp_path / "lake",
        destination_schema="regime_engine",
        destination=DatabaseSettings(host, 5432, "destination", "regime_writer", password),
    )


def _seed_date_keyed_pair(host, root, estimate_ids):
    cutoff = date(2026, 11, 24)
    with _local_admin(host) as admin:
        _install_007(admin)
        for k in (4, 5):
            model = load_existing_estimate(root, estimate_ids[k], {"estimate_id": estimate_ids[k]})
            assert model is not None
            [(_, payload)] = make_records(*model, cutoff)
            admin.execute(
                f"INSERT INTO regime_engine.k{k} (as_of_date, payload, published_at) "
                "VALUES (%s::date::timestamp AT TIME ZONE 'UTC', %s::jsonb, %s)",
                (cutoff, json.dumps(payload), datetime(2026, 11, 27, tzinfo=UTC)),
            )


def test_migration_rejects_conflicting_runtime_candidates_before_receipt_repair(
    postgres_targets, tmp_path, monkeypatch
):
    root = tmp_path / "lake"
    gold, rows, _ = _gold_pair()
    _seed_legacy_gold(root, gold, rows)
    original = _seed_run(root)
    sibling = _seed_run(root, "conflicting-runtime")
    for directory, version in ((original, "3.14"), (sibling, "3.15")):
        path = directory / "run.json"
        record = json.loads(path.read_text())
        record["lineage"]["python_version"] = version
        path.write_text(json.dumps(record))
    receipt = original / "publication.json"
    receipt.write_text(json.dumps({"status": "published", "rows_per_table": {"4": 3, "5": 3}}))
    host = postgres_targets["expected"]
    _seed_date_keyed_pair(host, root, {k: f"estimate-k{k}" for k in (4, 5)})
    settings = _runtime_migration_settings(tmp_path, host)
    catalog = root / "gold/_metadata/regime_engine"
    before_files = {
        p.relative_to(catalog): p.read_bytes() for p in catalog.rglob("*") if p.is_file()
    }
    with _local_admin(host) as admin:
        before_rows = migration._read_database_rows(admin, "regime_engine").rows
    monkeypatch.setattr(
        migration, "write_publication_receipt", lambda *args, **kwargs: pytest.fail("receipt write")
    )
    monkeypatch.setattr(
        migration, "_write_preflight_archive", lambda *args, **kwargs: pytest.fail("archive write")
    )

    for apply in (False, True):
        with pytest.raises(RuntimeError, match="inconsistent runtime_versions"):
            migration.run_summary_migration(
                settings, apply=apply, admin_container="expected", logger=logging.getLogger()
            )
        with _local_admin(host) as admin:
            assert migration._read_database_rows(admin, "regime_engine").rows == before_rows
        assert {
            p.relative_to(catalog): p.read_bytes() for p in catalog.rglob("*") if p.is_file()
        } == before_files
    assert not migration._external_archive_root(root).exists()


def test_migration_resolves_legacy_scalar_runtime_from_run_map(postgres_targets, tmp_path):
    root = tmp_path / "lake"
    gold, rows, _ = _gold_pair()
    for k in (4, 5):
        record = rows[k][0]
        payload = json.loads(record.payload)
        payload.pop("estimate_ids")
        payload["python_version"] = "3.15"
        rows[k][0] = replace(record, payload=json.dumps(payload))
    _seed_legacy_gold(root, gold, rows)
    run_path = _seed_run(root) / "run.json"
    run = json.loads(run_path.read_text())
    run["lineage"]["runtime_versions"] = {"python": "3.15"}
    run_path.write_text(json.dumps(run))
    loaded = migration._load_gold(root)
    assert all("estimate_ids" not in loaded[k][f"estimate-k{k}"].summary for k in (4, 5))
    assert migration._verify_published_rows(loaded, rows)[1:] == (6, False)
    invalid = json.loads(run_path.read_text())
    invalid["lineage"]["runtime_versions"]["python"] = "3.14"
    run_path.write_text(json.dumps(invalid))
    with pytest.raises(RuntimeError, match="pair IDs differ"):
        migration._verify_published_rows(migration._load_gold(root), rows)
    invalid = json.loads(json.dumps(run))
    invalid["estimate_ids"]["5"] = "wrong-partner"
    run_path.write_text(json.dumps(invalid))
    with pytest.raises(RuntimeError, match="pair IDs differ"):
        migration._verify_published_rows(migration._load_gold(root), rows)
    run_path.write_text(json.dumps(run))
    params = root / "gold/dataset_id=estimate-k4/params.json"
    original_params = params.read_bytes()
    params.write_bytes(original_params + b" ")
    try:
        with pytest.raises(RuntimeError, match="checksum"):
            migration._load_gold(root)
    finally:
        params.write_bytes(original_params)
    host = postgres_targets["expected"]
    _seed_date_keyed_pair(host, root, {k: f"estimate-k{k}" for k in (4, 5)})
    receipt = run_path.with_name("publication.json")
    receipt.write_text(json.dumps({"status": "published", "rows_per_table": {"4": 3, "5": 3}}))
    settings = _runtime_migration_settings(tmp_path, host)

    dry = migration.run_summary_migration(
        settings, apply=False, admin_container="expected", logger=logging.getLogger()
    )
    assert dry == migration.MigrationSummary(2, 2, 0, 1, 1, True)
    applied = migration.run_summary_migration(
        settings, apply=True, admin_container="expected", logger=logging.getLogger()
    )
    assert applied == dry
    assert json.loads(receipt.read_text())["rows_per_table"] == {"4": 1, "5": 1}


def test_runtime_candidate_check_is_scoped_to_selected_publication(tmp_path):
    root = tmp_path / "lake"
    snapshots = {}
    for suffix in ("-old", "-new"):
        gold, rows, _ = _gold_pair(suffix)
        _seed_legacy_gold(root, gold, rows)
        run_path = _seed_run(root, f"run{suffix}") / "run.json"
        run = json.loads(run_path.read_text())
        run["estimate_ids"] = {str(k): f"estimate-k{k}{suffix}" for k in (4, 5)}
        if suffix == "-old":
            run["lineage"]["python_version"] = "3.14"
        run_path.write_text(json.dumps(run))
        snapshots[suffix] = rows
    old = json.loads((root / "gold/_metadata/regime_engine/run_id=run-old/run.json").read_text())
    old["run_id"] = "run-old-sibling"
    old["lineage"]["python_version"] = "3.15"
    sibling = root / "gold/_metadata/regime_engine/run_id=run-old-sibling"
    sibling.mkdir()
    (sibling / "run.json").write_text(json.dumps(old))
    rows = {
        k: snapshots["-old"][k]
        + [
            replace(row, published_at=datetime(2026, 11, 28, tzinfo=UTC))
            for row in snapshots["-new"][k]
        ]
        for k in (4, 5)
    }
    gold = migration._load_gold(root)
    staged, _, _ = migration._verify_published_rows(gold, rows)
    with pytest.raises(RuntimeError, match="inconsistent runtime_versions"):
        migration._validate_published_pair_candidates(
            root, gold, migration._publication_pairs(gold, staged)
        )
    selected = migration._select_latest_pairs_per_date(gold, staged)
    assert set(selected[4]) == {"estimate-k4-new"}
    migration._validate_published_pair_candidates(
        root, gold, migration._publication_pairs(gold, selected)
    )


@pytest.mark.parametrize(
    "defect",
    [
        "run_cutoff",
        "run_pair",
        "run_id",
        "receipt_cutoff",
        "receipt_pair",
        "receipt_run_id",
        "missing_run",
    ],
)
def test_selected_receipt_rejects_conflicting_directory_binding_before_any_write(
    tmp_path, monkeypatch, defect
):
    root = tmp_path / "lake"
    pair = {"4": "estimate-k4", "5": "estimate-k5"}
    pairs = {(pair["4"], pair["5"]): "2026-11-24"}
    first = _seed_run(root, "a-valid")
    (first / "publication.json").write_text(
        json.dumps({"status": "published", "rows_per_table": {"4": 3, "5": 3}})
    )
    directory = _seed_run(root, "z-stale")
    run_path = directory / "run.json"
    run = json.loads(run_path.read_text())
    receipt = {
        "status": "published",
        "run_id": "z-stale",
        "estimate_ids": pair.copy(),
        "as_of_date": "2026-11-24",
        "rows_per_table": {"4": 3, "5": 3},
    }
    if defect == "run_cutoff":
        run["as_of_date"] = "2026-12-01"
    elif defect == "run_pair":
        run["estimate_ids"]["5"] = "other-k5"
    elif defect == "run_id":
        run["run_id"] = "other"
    elif defect == "receipt_cutoff":
        receipt["as_of_date"] = "2026-12-01"
    elif defect == "receipt_pair":
        receipt["estimate_ids"]["5"] = "other-k5"
    elif defect == "receipt_run_id":
        receipt["run_id"] = "other"
    if defect == "missing_run":
        run_path.unlink()
    else:
        run_path.write_text(json.dumps(run))
    (directory / "publication.json").write_text(json.dumps(receipt))
    catalog = root / "gold/_metadata/regime_engine"
    before = {p.relative_to(catalog): p.read_bytes() for p in catalog.rglob("*") if p.is_file()}
    monkeypatch.setattr(migration, "_archive_gold_file", lambda *args: pytest.fail("archive write"))
    monkeypatch.setattr(
        migration, "write_publication_receipt", lambda *args: pytest.fail("receipt write")
    )
    with pytest.raises(RuntimeError, match="receipt"):
        migration._reconcile_publication_receipts(root, pairs)
    assert {
        p.relative_to(catalog): p.read_bytes() for p in catalog.rglob("*") if p.is_file()
    } == before


@pytest.mark.parametrize("defect", ["stale_cutoff", "foreign_run_claim"])
def test_migration_rejects_receipt_bound_to_another_cutoff_before_repair(
    postgres_targets, tmp_path, monkeypatch, defect
):
    root = tmp_path / "lake"
    gold, rows, _ = _gold_pair()
    _seed_legacy_gold(root, gold, rows)
    valid = _seed_run(root, "a-valid")
    (valid / "publication.json").write_text(
        json.dumps({"status": "published", "rows_per_table": {"4": 3, "5": 3}})
    )
    stale = _seed_run(root, "z-stale")
    path = stale / "run.json"
    record = json.loads(path.read_text())
    record["as_of_date"] = "2026-12-01"
    if defect == "foreign_run_claim":
        record["estimate_ids"] = {"4": "foreign-k4", "5": "foreign-k5"}
        record["as_of_date"] = "2026-11-24"
    path.write_text(json.dumps(record))
    (stale / "publication.json").write_text(
        json.dumps(
            {
                "status": "published",
                "estimate_ids": (
                    None
                    if defect == "foreign_run_claim"
                    else {"4": "estimate-k4", "5": "estimate-k5"}
                ),
                "run_id": "a-valid" if defect == "foreign_run_claim" else "z-stale",
                "as_of_date": "2026-11-24",
                "rows_per_table": {"4": 3, "5": 3},
            }
        )
    )
    host = postgres_targets["expected"]
    _seed_date_keyed_pair(host, root, {k: f"estimate-k{k}" for k in (4, 5)})
    settings = _runtime_migration_settings(tmp_path, host)
    catalog = root / "gold/_metadata/regime_engine"
    before = {p.relative_to(catalog): p.read_bytes() for p in catalog.rglob("*") if p.is_file()}
    with _local_admin(host) as admin:
        rows = migration._read_database_rows(admin, "regime_engine").rows
    monkeypatch.setattr(
        migration, "write_publication_receipt", lambda *args: pytest.fail("receipt write")
    )
    for apply in (False, True):
        with pytest.raises(RuntimeError, match="receipt.*contradicts"):
            migration.run_summary_migration(
                settings, apply=apply, admin_container="expected", logger=logging.getLogger()
            )
        with _local_admin(host) as admin:
            assert migration._read_database_rows(admin, "regime_engine").rows == rows
        assert {
            p.relative_to(catalog): p.read_bytes() for p in catalog.rglob("*") if p.is_file()
        } == before
    assert not migration._external_archive_root(root).exists()


@pytest.mark.parametrize("missing_k", [(4, 5), (4,), (5,)])
def test_migration_accepts_verified_run_only_code_hash_and_rejects_conflicts(
    postgres_targets, tmp_path, missing_k
):
    root = tmp_path / "lake"
    gold, rows, _ = _gold_pair()
    for k in missing_k:
        row = rows[k][0]
        payload = json.loads(row.payload)
        payload.pop("code_sha256")
        payload.pop("estimate_ids")
        rows[k][0] = replace(row, payload=json.dumps(payload))
    _seed_legacy_gold(root, gold, rows)
    run_path = _seed_run(root) / "run.json"
    run = json.loads(run_path.read_text())
    run["code_sha256"] = run["lineage"].pop("code_sha256")
    run_path.write_text(json.dumps(run))
    loaded = migration._load_gold(root)
    assert migration._verify_published_rows(loaded, rows)[1:] == (6, False)
    host = postgres_targets["expected"]
    _seed_date_keyed_pair(host, root, {k: f"estimate-k{k}" for k in (4, 5)})
    receipt = run_path.with_name("publication.json")
    receipt.write_text(json.dumps({"status": "published", "rows_per_table": {"4": 3, "5": 3}}))
    sibling = _seed_run(root, "conflicting-code")
    sibling_path = sibling / "run.json"
    conflict = json.loads(sibling_path.read_text())
    conflict["lineage"].pop("code_sha256")
    conflict["code_sha256"] = "wrong-code"
    sibling_path.write_text(json.dumps(conflict))
    settings = _runtime_migration_settings(tmp_path, host)
    catalog = root / "gold/_metadata/regime_engine"
    before = {p.relative_to(catalog): p.read_bytes() for p in catalog.rglob("*") if p.is_file()}
    with _local_admin(host) as admin:
        before_rows = migration._read_database_rows(admin, "regime_engine").rows
    with pytest.raises(RuntimeError, match="inconsistent code_sha256"):
        migration.run_summary_migration(
            settings, apply=True, admin_container="expected", logger=logging.getLogger()
        )
    with _local_admin(host) as admin:
        assert migration._read_database_rows(admin, "regime_engine").rows == before_rows
    assert {
        p.relative_to(catalog): p.read_bytes() for p in catalog.rglob("*") if p.is_file()
    } == before
    assert json.loads(receipt.read_text())["rows_per_table"] == {"4": 3, "5": 3}
    conflict["code_sha256"] = run["code_sha256"]
    sibling_path.write_text(json.dumps(conflict))
    result = migration.run_summary_migration(
        settings, apply=True, admin_container="expected", logger=logging.getLogger()
    )
    assert result == migration.MigrationSummary(2, 2, 0, 1, 1, True)
    assert json.loads(receipt.read_text())["rows_per_table"] == {"4": 1, "5": 1}


@pytest.mark.parametrize("null_fields", [False, True])
def test_selected_receipt_accepts_omitted_legacy_fields(tmp_path, null_fields):
    root = tmp_path / "lake"
    directory = _seed_run(root)
    receipt = {"status": "published", "rows_per_table": {"4": 3, "5": 3}}
    if null_fields:
        receipt.update(run_id=None, estimate_ids=None, as_of_date=None)
    (directory / "publication.json").write_text(json.dumps(receipt))
    pairs = {("estimate-k4", "estimate-k5"): "2026-11-24"}
    selected = migration._selected_publication_receipts(root, pairs)
    assert len(selected) == 1 and selected[0][1] == "run-pair"


def test_receipt_index_scopes_malformed_evidence_to_selected_pair(tmp_path):
    root = tmp_path / "lake"
    active = _seed_run(root, "active")
    (active / "publication.json").write_text(json.dumps({"status": "published"}))
    unrelated = _seed_run(root, "unrelated")
    run_path = unrelated / "run.json"
    run = json.loads(run_path.read_text())
    run["estimate_ids"] = {"4": "other-k4", "5": "other-k5"}
    run_path.write_text(json.dumps(run))
    (unrelated / "publication.json").write_text("{")
    pairs = {("estimate-k4", "estimate-k5"): "2026-11-24"}
    assert len(migration._selected_publication_receipts(root, pairs)) == 1
    (active / "publication.json").write_text("{")
    with pytest.raises(RuntimeError, match="receipt.*invalid"):
        migration._selected_publication_receipts(root, pairs)
