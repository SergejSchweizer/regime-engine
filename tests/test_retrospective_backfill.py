from __future__ import annotations

import gzip
import json
import logging
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
import pytest
from psycopg.types.json import Jsonb
from test_summary_migration import _gold_pair, _seed_legacy_gold, _states
from test_summary_migration import postgres_targets as postgres_targets

from regime_engine import retrospective_backfill as backfill
from regime_engine import summary_migration as migration
from regime_engine.config import DatabaseSettings, get_settings
from regime_engine.identity_policy import canonical_json
from regime_engine.medallion import inference_history, load_existing_estimate, sha256_file
from regime_engine.publisher import (
    _has_gold_pair_lineage,
    _validate_matching_run_candidates,
    _validate_run_pair_metadata,
    make_records,
)

_POLICY_PATH = Path(__file__).resolve().parents[1] / "data/regime_identity_policy_v1.json"
_AS_OF = ("2023-11-21", "2023-11-28")
_LATER = "2023-12-05"
_START, _END = map(date.fromisoformat, _AS_OF)
_CLI_BOUNDS = ["--start-date", _AS_OF[0], "--end-date", _AS_OF[1]]
_FIELD = "retrospective_state_identity"
_RUNTIME_VERSIONS = {"python": "3.15", "numpy": "2.3"}


@pytest.fixture(scope="module")
def gold(tmp_path_factory):
    source = tmp_path_factory.mktemp("retrospective-gold")
    root = source / "lake"
    document = json.loads(_POLICY_PATH.read_bytes())
    feature_policy_digest = sha256_file(
        _POLICY_PATH.with_name("engine_eval_feature_policy_v1.json")
    )
    payloads = {}
    for index, week in enumerate((*_AS_OF, _LATER)):
        suffix = f"-{index}"
        models, rows, _ = _gold_pair(suffix=suffix)
        estimate_ids = {str(k): f"estimate-k{k}{suffix}" for k in (4, 5)}
        feature_hashes = {}
        for k, epoch in zip((4, 5), document["epochs"], strict=True):
            pin = epoch["reference"]
            feature_hashes[str(k)] = pin["feature_tuple_sha256"]
            features = pin["features"]
            estimate_id = estimate_ids[str(k)]
            model = models[k][estimate_id]
            stamps = pd.date_range(
                end=pd.Timestamp(week, tz="UTC") - pd.Timedelta(days=1), periods=5
            )
            states = pd.concat([_states(k).iloc[[-1]]] * len(stamps), ignore_index=True)
            states["timestamp_m1"] = stamps
            states["available_at_utc"] = stamps + pd.Timedelta(days=1)
            for feature in features:
                states[feature] = states["feature"]
            states = states.drop(columns="feature")
            history = inference_history(states)
            means = np.zeros((k, len(features)))
            means[:, 0] = np.arange(k) * 10
            if index == 0 and k == 5:
                means[1, 0] = 100
            summary = {
                **model.summary,
                "as_of_date": week,
                "observations": len(states),
                "feature_names": features,
                "feature_tuple_sha256": pin["feature_tuple_sha256"],
                "feature_policy_sha256": feature_policy_digest,
                "first_observation_utc": stamps[0].isoformat(),
                "last_observation_utc": stamps[-1].isoformat(),
                "latest_available_at_utc": states["available_at_utc"].max().isoformat(),
                "latest_filtered_probabilities": [
                    float(states[f"filtered_probability_state_{i}"].iloc[-1]) for i in range(k)
                ],
                "latest_selected_state": 1,
                "source_vintage_mode": "retrospective_current_snapshot",
                "state_means_native": means.tolist(),
                "state_covariances_native": [np.eye(len(features)).tolist() for _ in range(k)],
                "inference": history,
                "inference_sha256": history["sha256"],
            }
            if index == 0:
                summary["runtime_versions"] = _RUNTIME_VERSIONS
            models[k][estimate_id] = replace(model, summary=summary, inference=states)
            rows[k][:] = [replace(rows[k][0], payload=json.dumps(summary))]
        manifests = _seed_legacy_gold(root, models, rows)
        for k, manifest, epoch in zip((4, 5), manifests, document["epochs"], strict=True):
            estimate_id = estimate_ids[str(k)]
            [(_, payload)] = make_records(
                *load_existing_estimate(root, estimate_id, {"estimate_id": estimate_id}),
                date.fromisoformat(week),
            )
            payloads[week, k] = payload
            if index == 1:
                epoch["reference"].update(
                    estimate_id=estimate_id, manifest_sha256=sha256_file(manifest)
                )
        run_id = f"test-run-{index}"
        run_dir = root / "gold/_metadata/regime_engine" / f"run_id={run_id}"
        run_dir.mkdir()
        run = {
            "run_id": run_id,
            "as_of_date": week,
            "completed_ks": [4, 5],
            "source_sha256": "shared-source",
            "estimate_ids": estimate_ids,
            "lineage": {
                "estimate_ids": estimate_ids,
                "source_sha256": "shared-source",
                "feature_policy_sha256": feature_policy_digest,
                "code_sha256": "code-hash",
                "model_config_sha256": "config-hash",
                "feature_tuple_sha256_by_k": feature_hashes,
            },
        }
        if index == 0:
            run["lineage"]["runtime_versions"] = _RUNTIME_VERSIONS
        (run_dir / "run.json").write_bytes(canonical_json(run))
        (run_dir / "publication.json").write_bytes(
            canonical_json(
                {
                    "status": "published",
                    "as_of_date": week,
                    "estimate_ids": estimate_ids,
                    "rows_per_table": {"4": 1, "5": 1},
                }
            )
        )
    policy = source / "identity.json"
    policy.write_bytes(canonical_json(document))
    policy.with_suffix(".sha256").write_text(sha256_file(policy))
    return source, payloads


@pytest.fixture
def seeded(tmp_path, postgres_targets, gold):
    source, payloads = gold
    for child in source.iterdir():
        dest = tmp_path / child.name
        if child.is_dir():
            shutil.copytree(child, dest)
        else:
            shutil.copyfile(child, dest)
    password = tmp_path / "password"
    password.write_text("disposable")
    password.chmod(0o600)
    db = DatabaseSettings(
        postgres_targets["expected"], 5432, "destination", "regime_writer", password
    )
    settings = replace(
        get_settings(),
        destination=db,
        destination_schema="regime_engine",
        medallion_dir=tmp_path / "lake",
        identity_policy_path=tmp_path / "identity.json",
    )
    with _admin(settings) as connection:
        connection.execute("CREATE SCHEMA regime_engine")
        connection.execute("GRANT USAGE ON SCHEMA regime_engine TO regime_writer")
        for k in (4, 5):
            connection.execute(
                f"CREATE TABLE regime_engine.k{k} ("
                "id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,"
                "as_of_date timestamptz NOT NULL UNIQUE, payload jsonb NOT NULL,"
                "published_at timestamptz NOT NULL)"
            )
            connection.execute(f"GRANT SELECT, UPDATE ON regime_engine.k{k} TO regime_writer")
            for week in _AS_OF:
                connection.execute(
                    f"INSERT INTO regime_engine.k{k} (as_of_date, payload, published_at)"
                    "VALUES (%s::date::timestamptz, %s, '2026-11-28 16:21:32.034891+00')",
                    (week, Jsonb(payloads[week, k])),
                )
    return settings


def _admin(settings):
    return psycopg.connect(
        host=settings.destination.host,
        hostaddr="",
        port=settings.destination.port,
        dbname=settings.destination.database,
        user="postgres",
        autocommit=True,
        options="-c timezone=UTC",
    )


def _rows(settings):
    with _admin(settings) as connection:
        return {
            k: connection.execute(
                f"SELECT id, as_of_date, published_at, payload::text, xmin::text "
                f"FROM regime_engine.k{k} ORDER BY id"
            ).fetchall()
            for k in (4, 5)
        }


def _run(settings, **kwargs):
    return backfill.run_retrospective_backfill(settings, start_date=_START, end_date=_END, **kwargs)


def _apply(settings, tmp_path):
    return _run(settings, apply=True, archive_dir=tmp_path / "archive")


def test_dry_run_apply_and_guarded_rollback(seeded, tmp_path):
    before = _rows(seeded)
    dry_run = _run(seeded)
    assert (dry_run.k4_rows, dry_run.k5_rows, dry_run.k4_changes, dry_run.k5_changes) == (
        2,
        2,
        2,
        2,
    )
    assert _rows(seeded) == before
    directory = tmp_path / "archive"
    result = _run(
        seeded,
        apply=True,
        archive_dir=directory,
        expected_plan_sha256=dry_run.plan_sha256,
    )
    assert result.plan_sha256 == dry_run.plan_sha256
    path = Path(result.archive)
    assert directory.stat().st_mode & 0o777 == 0o700
    assert path.stat().st_mode & 0o777 == 0o600
    assert sha256_file(path) == result.archive_sha256
    with gzip.open(path, "rb") as archive:
        records = [json.loads(line) for line in archive]
    assert len(records) == 5
    after = _rows(seeded)
    for k in (4, 5):
        for offset, row in enumerate(after[k]):
            original = before[k][offset]
            assert row[:3] == original[:3]
            payload = json.loads(row[3])
            overlay = payload.pop(_FIELD)
            assert payload == json.loads(original[3])
            assert "state_identity" not in payload
            assert "estimate_id" not in json.dumps(overlay) and "record_sha" not in json.dumps(
                overlay
            )
            archived = records[1 + offset * 2 + (k - 4)]
            assert archived["base_payload"] == original[3]
            assert json.loads(archived["row"]["annotation"]) == overlay
            assert (
                overlay["retrospective"]
                and overlay["target"]["cutoff_utc"] < (overlay["reference"]["available_at_utc"])
            )
            if k == 5 and offset == 0:
                assert overlay["latest_selected_label"] == "Unknown"
                assert overlay["latest_selected_stable_id"] is None
    again = _run(
        seeded,
        apply=True,
        archive_dir=directory,
        expected_plan_sha256=dry_run.plan_sha256,
    )
    assert (again.k4_changes, again.k5_changes, again.archive) == (0, 0, None)
    assert again.plan_sha256 == dry_run.plan_sha256
    assert set(directory.iterdir()) == {path, Path(result.recovery_receipt)}
    assert _rows(seeded) == after
    rolled_back = backfill.rollback_retrospective_backfill(
        seeded,
        path,
        archive_sha256=result.archive_sha256,
    )
    assert (rolled_back.k4_changes, rolled_back.k5_changes) == (2, 2)
    restored = _rows(seeded)
    assert all([row[:4] for row in restored[k]] == [row[:4] for row in before[k]] for k in (4, 5))
    again = backfill.rollback_retrospective_backfill(
        seeded, path, archive_sha256=result.archive_sha256
    )
    assert (again.k4_changes, again.k5_changes) == (0, 0)
    assert _rows(seeded) == restored


def test_k5_failure_rolls_back_k4_and_archive_can_verify_before_image(seeded, tmp_path):
    before = _rows(seeded)
    with _admin(seeded) as connection:
        connection.execute(f"ALTER TABLE regime_engine.k5 ADD CHECK (NOT (payload ? '{_FIELD}'))")
    with pytest.raises(psycopg.errors.CheckViolation) as error:
        _apply(seeded, tmp_path)
    (path,) = (tmp_path / "archive").glob("*.jsonl.gz")
    assert str(path) in error.value.__notes__[0]
    assert _rows(seeded) == before
    result = backfill.rollback_retrospective_backfill(
        seeded, path, archive_sha256=sha256_file(path)
    )
    assert (result.k4_changes, result.k5_changes) == (0, 0)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            "UPDATE regime_engine.k4 SET payload = jsonb_set(payload,"
            "'{inference,observations,0,confidence}', '0.25') WHERE id=1",
            "base payload differs",
        ),
        (
            "UPDATE regime_engine.k4 SET published_at = published_at + interval '1 second' "
            "WHERE id=1",
            "mismatched publication time",
        ),
        ("DELETE FROM regime_engine.k5 WHERE id=1", "missing pair"),
        (
            "UPDATE regime_engine.k4 SET payload = jsonb_set(payload, '{state_identity}', "
            """'{"policy":{"effective_digest":"future"}}'::jsonb) WHERE id=1""",
            "invalid prospective policy pin",
        ),
        (
            "UPDATE regime_engine.k4 SET payload = jsonb_set(payload,"
            "'{retrospective_state_identity}', 'null') WHERE id=1",
            "one-sided retrospective overlay",
        ),
    ],
)
def test_rejects_tampered_or_unpaired_database(seeded, tmp_path, mutation, message):
    with _admin(seeded) as connection:
        connection.execute(mutation)
    before = _rows(seeded)
    with pytest.raises(RuntimeError, match=message):
        _apply(seeded, tmp_path)
    assert _rows(seeded) == before
    assert not list((tmp_path / "archive").iterdir())


@pytest.mark.parametrize("change", ["rewrite", "insert_pair", "substitute_pair"])
def test_rejects_writer_change_after_staging(seeded, tmp_path, monkeypatch, change):
    read = backfill._read_archive

    def race(*args, **kwargs):
        saved = read(*args, **kwargs)
        with _admin(seeded) as connection:
            if change == "rewrite":
                connection.execute("UPDATE regime_engine.k5 SET payload=payload WHERE id=2")
            elif change == "insert_pair":
                for k in (4, 5):
                    connection.execute(
                        f"INSERT INTO regime_engine.k{k} (as_of_date, payload, published_at) "
                        "VALUES ('2024-01-02', '{}', '2026-11-28')"
                    )
            else:
                for k in (4, 5):
                    connection.execute(
                        f"UPDATE regime_engine.k{k} SET as_of_date='2024-01-02' WHERE id=2"
                    )
        return saved

    monkeypatch.setattr(backfill, "_read_archive", race)
    message = "rows changed after verification" if change == "rewrite" else "authorized Tuesday"
    with pytest.raises(RuntimeError, match=message):
        _apply(seeded, tmp_path)
    assert all(_FIELD not in row[3] for table in _rows(seeded).values() for row in table)


def test_rollback_refuses_altered_state_and_archive(seeded, tmp_path):
    result = _apply(seeded, tmp_path)
    archive = Path(result.archive)
    with _admin(seeded) as connection:
        connection.execute(
            "UPDATE regime_engine.k4 SET payload=payload || '{\"extra\":1}' WHERE id=1"
        )
    with pytest.raises(RuntimeError, match="rows differ"):
        backfill.rollback_retrospective_backfill(
            seeded, archive, archive_sha256=result.archive_sha256
        )
    assert all(_FIELD in row[3] for table in _rows(seeded).values() for row in table)
    with archive.open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(RuntimeError, match="Archive checksum mismatch"):
        backfill.rollback_retrospective_backfill(
            seeded, archive, archive_sha256=result.archive_sha256
        )


def test_permissions_and_readonly_dry_run(seeded, tmp_path):
    with _admin(seeded) as connection:
        connection.execute("REVOKE UPDATE ON regime_engine.k4, regime_engine.k5 FROM regime_writer")
    assert _run(seeded).k5_changes == 2
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        _apply(seeded, tmp_path)
    directory = tmp_path / "open"
    directory.mkdir(mode=0o755)
    with pytest.raises(PermissionError, match="0700"):
        _run(seeded, apply=True, archive_dir=directory)


@pytest.mark.parametrize("which", ["reference", "target", "lineage", "policy"])
def test_rejects_unverified_gold_or_policy(seeded, tmp_path, which):
    root = seeded.medallion_dir
    if which in {"reference", "target"}:
        index = 1 if which == "reference" else 0
        path = root / "gold" / f"dataset_id=estimate-k5-{index}" / "model.joblib"
        path.write_bytes(b"tampered")
    elif which == "lineage":
        path = root / "gold/_metadata/regime_engine/run_id=test-run-0/run.json"
        record = json.loads(path.read_bytes())
        record["lineage"]["estimate_ids"]["5"] = "unrelated"
        path.write_bytes(canonical_json(record))
    else:
        seeded.identity_policy_path.write_bytes(b"{}")
    before = _rows(seeded)
    with pytest.raises((RuntimeError, ValueError), match="checksum|verification failed|lineage"):
        _apply(seeded, tmp_path)
    assert _rows(seeded) == before


def test_rollback_k5_failure_preserves_both_overlays(seeded, tmp_path):
    result = _apply(seeded, tmp_path)
    after = _rows(seeded)
    with _admin(seeded) as connection:
        connection.execute(f"ALTER TABLE regime_engine.k5 ADD CHECK (payload ? '{_FIELD}')")
    with pytest.raises(psycopg.errors.CheckViolation):
        backfill.rollback_retrospective_backfill(
            seeded,
            Path(result.archive),
            archive_sha256=result.archive_sha256,
        )
    assert _rows(seeded) == after


def test_dry_run_plan_binding_rejects_row_identity_drift(seeded, tmp_path):
    dry_run = _run(seeded)
    with _admin(seeded) as connection:
        connection.execute("UPDATE regime_engine.k4 SET id=DEFAULT WHERE id=2")
    before = _rows(seeded)
    directory = tmp_path / "archive"
    with pytest.raises(RuntimeError, match="expected plan checksum"):
        _run(
            seeded,
            apply=True,
            archive_dir=directory,
            expected_plan_sha256=dry_run.plan_sha256,
        )
    assert _rows(seeded) == before
    assert not list(directory.iterdir())


@pytest.fixture
def isolated_cli_logging(monkeypatch):
    package_logger = logging.getLogger("regime_engine")
    monkeypatch.setattr(package_logger, "handlers", [])
    monkeypatch.setattr(package_logger, "propagate", False)
    logger = backfill._LOGGER
    handlers = [logging.NullHandler()]
    monkeypatch.setattr(logger, "handlers", handlers)
    monkeypatch.setattr(logger, "propagate", True)
    monkeypatch.setattr(logger, "disabled", True)
    previous_level = logger.level
    logger.setLevel(logging.WARNING)
    try:
        yield
        assert logger.handlers is handlers
        assert logger.level == logging.WARNING
        assert logger.propagate
        assert logger.disabled
        assert package_logger.handlers == []
        assert not package_logger.propagate
    finally:
        logger.setLevel(previous_level)


def test_cli_defaults_to_readonly_verification(seeded, monkeypatch, capsys, isolated_cli_logging):
    before = _rows(seeded)
    monkeypatch.setattr(backfill, "get_settings", lambda: seeded)
    assert backfill.main(_CLI_BOUNDS) == 0
    captured = capsys.readouterr()
    output = json.loads(captured.out)
    assert (output["mode"], output["k4_changes"], output["k5_changes"]) == ("dry-run", 2, 2)
    assert (output["start_date"], output["end_date"]) == _AS_OF
    messages = [line.partition(" INFO ")[2] for line in captured.err.splitlines()]
    assert "Scanning PostgreSQL and verifying K4/K5 pairs" in messages
    assert any(message.startswith("Verified pairs=1 ") for message in messages)
    assert "Verification complete pairs=2" in messages
    assert _rows(seeded) == before


def test_streaming_timeout_override_is_connection_scoped(seeded, monkeypatch):
    monkeypatch.delenv("PGOPTIONS", raising=False)
    with _admin(seeded) as admin:
        admin.execute(
            "ALTER ROLE regime_writer IN DATABASE destination SET statement_timeout = '50ms'"
        )

    def assert_default_timeout():
        db = seeded.destination
        with psycopg.connect(
            host=db.host,
            hostaddr="",
            port=db.port,
            dbname=db.database,
            user=db.user,
            autocommit=True,
        ) as ordinary:
            assert ordinary.execute("SHOW statement_timeout").fetchone() == ("50ms",)
            with pytest.raises(psycopg.errors.QueryCanceled):
                ordinary.execute("SELECT pg_sleep(0.2)")

    scan = backfill._scan

    def delayed_scan(connection, schema, *, digest_only, bounds=None):
        assert connection.execute("SHOW statement_timeout").fetchone() == ("0",)
        with connection.cursor(name="slow_regression_fetch") as cursor:
            cursor.execute("SELECT 1 FROM pg_sleep(0.2)")
            assert cursor.fetchone() == (1,)
        yield from scan(connection, schema, digest_only=digest_only, bounds=bounds)

    assert_default_timeout()
    before = _rows(seeded)
    monkeypatch.setattr(backfill, "_scan", delayed_scan)
    assert _run(seeded).k4_rows == 2
    assert_default_timeout()
    assert _rows(seeded) == before


def test_cli_omits_sensitive_failure_details(monkeypatch, capsys, isolated_cli_logging):
    monkeypatch.setattr(backfill, "get_settings", lambda: None)

    def fail(*args, **kwargs):
        error = psycopg.errors.CheckViolation("private-row-payload")
        error.add_note("private-failure-note")
        raise error from ValueError("private-connection-secret")

    monkeypatch.setattr(backfill, "run_retrospective_backfill", fail)
    records = []

    def collect(record):
        records.append(record)
        return True

    monkeypatch.setattr(backfill._LOGGER, "filters", [collect])
    assert backfill.main(_CLI_BOUNDS) == 1
    captured = capsys.readouterr()
    expected = "Retrospective backfill failed error=CheckViolation sqlstate=23514"
    assert captured.out == ""
    assert [record.getMessage() for record in records] == [expected]
    assert all(record.exc_info is None for record in records)
    assert [line.partition(" ERROR ")[2] for line in captured.err.splitlines()] == [expected]


@pytest.mark.parametrize("import_order", ["module-before-config", "config-before-module"])
def test_cli_logging_survives_dictconfig_in_both_import_orders(import_order):
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import logging.config
import sys

before = sys.argv[1] == "module-before-config"
if before:
    from regime_engine import retrospective_backfill as backfill

logging.config.dictConfig({
    "version": 1,
    "disable_existing_loggers": True,
    "root": {"level": "WARNING", "handlers": []},
})

if not before:
    from regime_engine import retrospective_backfill as backfill

assert backfill._LOGGER.disabled is before

def fail(*args, **kwargs):
    backfill._LOGGER.info("Verification progress")
    raise RuntimeError("private-row-payload")

backfill.get_settings = lambda: None
backfill.run_retrospective_backfill = fail
assert backfill.main(sys.argv[2:]) == 1
assert backfill._LOGGER.disabled is before
            """,
            import_order,
            *_CLI_BOUNDS,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert completed.stdout == ""
    lines = completed.stderr.splitlines()
    assert len(lines) == 2
    progress, failure = lines
    assert progress.partition(" INFO ")[2] == "Verification progress"
    assert failure.partition(" ERROR ")[2] == (
        "Retrospective backfill failed error=RuntimeError sqlstate=unavailable"
    )


@pytest.mark.parametrize("change", ["both_missing", "same_count", "extra"])
def test_rejects_every_deviation_from_authorized_dates(seeded, change):
    with _admin(seeded) as connection:
        for k in (4, 5):
            if change == "both_missing":
                connection.execute(f"DELETE FROM regime_engine.k{k} WHERE id=2")
            elif change == "same_count":
                connection.execute(
                    f"UPDATE regime_engine.k{k} SET as_of_date='2023-12-05' WHERE id=2"
                )
            else:
                connection.execute(
                    f"INSERT INTO regime_engine.k{k} (as_of_date, payload, published_at)"
                    " VALUES ('2023-12-05', '{}', '2026-11-28')"
                )
    with pytest.raises(RuntimeError, match="authorized Tuesday cohort"):
        _run(seeded)


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--start-date", _AS_OF[0]],
        ["--start-date", "2023-11-20", "--end-date", _AS_OF[1]],
        ["--start-date", _AS_OF[1], "--end-date", _AS_OF[0]],
    ],
)
def test_cli_requires_authorized_tuesday_bounds(args, monkeypatch):
    def unexpected_settings():
        pytest.fail("Invalid bounds must fail before loading destination settings")

    monkeypatch.setattr(backfill, "get_settings", unexpected_settings)
    with pytest.raises(SystemExit) as error:
        backfill.main(args)
    assert error.value.code == 2


def _rollback(settings, result):
    return backfill.rollback_retrospective_backfill(
        settings, Path(result.archive), archive_sha256=result.archive_sha256
    )


def test_stale_archive_cannot_undo_later_identical_apply(seeded, tmp_path):
    first = _apply(seeded, tmp_path)
    assert _rollback(seeded, first).k4_changes == 2
    assert _rollback(seeded, first).k4_changes == 0
    later = _apply(seeded, tmp_path)
    assert later.plan_sha256 == first.plan_sha256
    assert (
        json.loads(Path(first.recovery_receipt).read_bytes())["apply_xid"]
        != json.loads(Path(later.recovery_receipt).read_bytes())["apply_xid"]
    )
    after = _rows(seeded)
    with pytest.raises(RuntimeError, match="rows differ from the archived"):
        _rollback(seeded, first)
    assert _rows(seeded) == after
    assert _rollback(seeded, later).k4_changes == 2


def test_noop_apply_rechecks_locked_snapshot(seeded, tmp_path, monkeypatch):
    _apply(seeded, tmp_path)
    begin = backfill._begin_write

    def race(connection, schema):
        with _admin(seeded) as other:
            other.execute("UPDATE regime_engine.k4 SET payload=payload WHERE id=2")
        begin(connection, schema)

    monkeypatch.setattr(backfill, "_begin_write", race)
    with pytest.raises(RuntimeError, match="rows changed after verification"):
        _apply(seeded, tmp_path)
    assert len(list((tmp_path / "archive").iterdir())) == 2


@pytest.mark.parametrize("preexisting_lock", [False, True])
def test_dry_run_does_not_write_lake_lock(seeded, preexisting_lock, monkeypatch):
    directory = seeded.medallion_dir / "lake-locks"
    path = directory / "regime-engine-compute.lock"
    if preexisting_lock:
        directory.mkdir(mode=0o755)
        path.write_bytes(b"keep")
        path.chmod(0o640)
        before = [(item.stat().st_mode, item.stat().st_ctime_ns) for item in (directory, path)]
    calls = []
    flock = backfill.fcntl.flock

    def record_lock(fd, operation):
        calls.append(operation)
        flock(fd, operation)

    monkeypatch.setattr(backfill.fcntl, "flock", record_lock)
    _run(seeded)
    assert calls == ([backfill.fcntl.LOCK_SH] if preexisting_lock else [])
    if preexisting_lock:
        assert before == [
            (item.stat().st_mode, item.stat().st_ctime_ns) for item in (directory, path)
        ]
        assert path.read_bytes() == b"keep"
    else:
        assert not directory.exists()


@pytest.mark.parametrize("legacy_per_k", [False, True])
def test_gold_manifest_source_binding(seeded, legacy_per_k):
    root = seeded.medallion_dir
    estimate_id = "estimate-k5-0"
    manifest_path = (
        root / f"gold/_metadata/regime_engine/estimate_id={estimate_id}/manifest.parquet"
    )
    manifest = pd.read_parquet(manifest_path)
    if legacy_per_k:
        params = root / f"gold/dataset_id={estimate_id}/params.json"
        summary = json.loads(params.read_bytes())
        summary["source_sha256"] = "legacy-per-k"
        params.write_bytes(canonical_json(summary))
        selected = manifest["record_type"] == "model_parameters_json"
        manifest.loc[selected, "sha256"] = sha256_file(params)
        manifest.loc[selected, "size_bytes"] = params.stat().st_size
        run_path = root / "gold/_metadata/regime_engine/run_id=test-run-0/run.json"
        run = json.loads(run_path.read_bytes())
        run["lineage"]["source_sha256_by_k"] = {"5": "legacy-per-k"}
        run_path.write_bytes(canonical_json(run))
    else:
        manifest["source_sha256"] = "wrong-manifest-source"
    manifest.to_parquet(manifest_path, index=False)
    with _admin(seeded) as connection:
        connection.execute(
            "UPDATE regime_engine.k5 SET payload=jsonb_set(payload,"
            " '{gold_estimate_manifest_sha256}', to_jsonb(%s::text)) WHERE id=1",
            (sha256_file(manifest_path),),
        )
        if legacy_per_k:
            connection.execute(
                "UPDATE regime_engine.k5 SET payload=jsonb_set(payload,"
                """ '{source_sha256}', '"legacy-per-k"'::jsonb) WHERE id=1"""
            )
    if legacy_per_k:
        assert _run(seeded).k5_changes == 2
    else:
        with pytest.raises(RuntimeError, match="manifest identity mismatch for source_sha256"):
            _run(seeded)


def test_recovery_receipt_precedes_writes_and_binds_transaction(seeded, tmp_path, monkeypatch):
    directory = tmp_path / "archive"
    begin = backfill._begin_write
    write = backfill._write_changes

    def check_begin(connection, schema):
        (archive,) = directory.glob("*.jsonl.gz")
        receipt = backfill._receipt_path(archive)
        assert receipt.stat().st_mode & 0o777 == 0o600
        assert json.loads(receipt.read_bytes()) == {
            "archive_sha256": sha256_file(archive),
            "apply_xid": None,
        }
        begin(connection, schema)

    def check_write(connection, *args, **kwargs):
        (archive,) = directory.glob("*.jsonl.gz")
        receipt = backfill._receipt_path(archive)
        xid = connection.execute("SELECT pg_current_xact_id()::text").fetchone()[0]
        assert json.loads(receipt.read_bytes()) == {
            "archive_sha256": sha256_file(archive),
            "apply_xid": xid,
        }
        write(connection, *args, **kwargs)

    monkeypatch.setattr(backfill, "_begin_write", check_begin)
    monkeypatch.setattr(backfill, "_write_changes", check_write)
    result = _apply(seeded, tmp_path)
    after = _rows(seeded)
    receipt_path = Path(result.recovery_receipt)
    receipt = json.loads(receipt_path.read_bytes())
    with _admin(seeded) as connection:
        assert connection.execute(
            "SELECT pg_xact_status(%s::xid8)", (receipt["apply_xid"],)
        ).fetchone() == ("committed",)
    receipt["archive_sha256"] = "0" * 64
    receipt_path.write_bytes(canonical_json(receipt))
    with pytest.raises(RuntimeError, match="receipt does not match"):
        _rollback(seeded, result)
    assert _rows(seeded) == after


def test_rollback_preserves_pair_published_after_apply(seeded, tmp_path, gold):
    original = _rows(seeded)
    result = _apply(seeded, tmp_path)
    _, payloads = gold
    with _admin(seeded) as connection, connection.transaction():
        for k in (4, 5):
            connection.execute(
                f"INSERT INTO regime_engine.k{k} (as_of_date, payload, published_at)"
                " VALUES (%s::date::timestamptz, %s, '2026-11-28 16:21:32.034891+00')",
                (_LATER, Jsonb(payloads[_LATER, k])),
            )
    advanced = _rows(seeded)

    with pytest.raises(RuntimeError, match="authorized Tuesday cohort"):
        _apply(seeded, tmp_path)
    assert _rows(seeded) == advanced

    rollback = _rollback(seeded, result)
    assert (rollback.k4_changes, rollback.k5_changes) == (2, 2)
    restored = _rows(seeded)
    for k in (4, 5):
        assert [row[:4] for row in restored[k][:-1]] == [row[:4] for row in original[k]]
        assert restored[k][-1] == advanced[k][-1]
    assert _rollback(seeded, result).k4_changes == 0
    assert _rows(seeded) == restored


@pytest.mark.parametrize("location", ["run", "lineage"])
def test_backfill_and_publisher_reject_null_run_identity_digests(seeded, tmp_path, location):
    root = seeded.medallion_dir
    run_path = root / "gold/_metadata/regime_engine/run_id=test-run-0/run.json"
    run = json.loads(run_path.read_bytes())
    target = run if location == "run" else run["lineage"]
    target["state_identity_effective_digests"] = None
    run_path.write_bytes(canonical_json(run))
    estimate_ids = {int(k): value for k, value in run["estimate_ids"].items()}
    summaries = {
        k: load_existing_estimate(root, estimate_id, {"estimate_id": estimate_id})[0]
        for k, estimate_id in estimate_ids.items()
    }
    assert not _has_gold_pair_lineage(root, estimate_ids, summaries, _START)
    before = _rows(seeded)
    with pytest.raises(RuntimeError, match="inconsistent.*lineage"):
        _apply(seeded, tmp_path)
    assert _rows(seeded) == before
    assert not list((tmp_path / "archive").iterdir())


@pytest.mark.parametrize("candidate_status", ["published", "receiptless", "partial"])
def test_conflicting_identity_candidate_rejects_dry_run_and_apply(
    seeded, tmp_path, monkeypatch, candidate_status
):
    root = seeded.medallion_dir
    original = root / "gold/_metadata/regime_engine/run_id=test-run-0"
    run = json.loads((original / "run.json").read_bytes())
    run["run_id"] = "conflicting-identity"
    run["state_identity_effective_digests"] = ["a" * 64, "b" * 64]
    duplicate = original.with_name("run_id=conflicting-identity")
    duplicate.mkdir()
    if candidate_status == "published":
        shutil.copyfile(original / "publication.json", duplicate / "publication.json")
    elif candidate_status == "partial":
        run["completed_ks"] = [4]
    (duplicate / "run.json").write_bytes(canonical_json(run))
    ids = run["estimate_ids"]
    summaries = [
        load_existing_estimate(root, ids[str(k)], {"estimate_id": ids[str(k)]})[0] for k in (4, 5)
    ]
    with pytest.raises(RuntimeError, match="inconsistent.*lineage"):
        _validate_matching_run_candidates(root, _START, ids, summaries, None, None)

    def unexpected_write(*args, **kwargs):
        pytest.fail("Conflicting candidates must be rejected before the write transaction")

    monkeypatch.setattr(backfill, "_begin_write", unexpected_write)
    before = _rows(seeded)
    with pytest.raises(RuntimeError, match="inconsistent.*lineage"):
        _run(seeded)
    assert _rows(seeded) == before
    assert not (root / "lake-locks").exists()
    with pytest.raises(RuntimeError, match="inconsistent.*lineage"):
        _apply(seeded, tmp_path)
    assert _rows(seeded) == before
    assert not list((tmp_path / "archive").iterdir())


@pytest.mark.parametrize("location", ["run", "lineage", "duplicate-lineage", "receiptless"])
def test_backfill_and_publisher_reject_unmirrored_null_generation_before_write(
    seeded, tmp_path, monkeypatch, location
):
    root = seeded.medallion_dir
    run_path = root / "gold/_metadata/regime_engine/run_id=test-run-0/run.json"
    run = json.loads(run_path.read_bytes())
    if location in {"duplicate-lineage", "receiptless"}:
        run["run_id"] = "zz-duplicate-run"
        duplicate = run_path.parent.with_name(f"run_id={run['run_id']}")
        duplicate.mkdir()
        if location == "duplicate-lineage":
            shutil.copyfile(run_path.with_name("publication.json"), duplicate / "publication.json")
        else:
            # Publisher treats these omitted legacy fields as the completed pair.
            del run["completed_ks"]
            del run["lineage"]["estimate_ids"]
        run_path = duplicate / "run.json"
    target = run if location == "run" else run["lineage"]
    target["computation_generation"] = None
    run_path.write_bytes(canonical_json(run))
    estimate_ids = {int(k): value for k, value in run["estimate_ids"].items()}
    summaries = {
        k: load_existing_estimate(root, estimate_id, {"estimate_id": estimate_id})[0]
        for k, estimate_id in estimate_ids.items()
    }
    assert all("computation_generation" not in summary for summary in summaries.values())
    message = "inconsistent computation_generation"
    with pytest.raises(RuntimeError, match=message):
        _has_gold_pair_lineage(root, estimate_ids, summaries, _START)

    def unexpected_write(*args, **kwargs):
        pytest.fail("Inconsistent generation must be rejected during staging")

    monkeypatch.setattr(backfill, "_begin_write", unexpected_write)
    before = _rows(seeded)
    with pytest.raises(RuntimeError, match=message):
        _apply(seeded, tmp_path)
    assert _rows(seeded) == before
    assert not list((tmp_path / "archive").iterdir())


@pytest.mark.parametrize("status", [None, "publication_failed"])
def test_backfill_requires_published_receipt_for_valid_run(seeded, tmp_path, status):
    root = seeded.medallion_dir
    run = root / "gold/_metadata/regime_engine/run_id=test-run-0"
    receipt = run / "publication.json"
    if status is None:
        receipt.unlink()
    else:
        record = json.loads(receipt.read_bytes())
        record["status"] = status
        receipt.write_bytes(canonical_json(record))
    estimate_ids = {
        int(k): value
        for k, value in json.loads((run / "run.json").read_bytes())["estimate_ids"].items()
    }
    summaries = {
        k: load_existing_estimate(root, estimate_id, {"estimate_id": estimate_id})[0]
        for k, estimate_id in estimate_ids.items()
    }
    assert _has_gold_pair_lineage(root, estimate_ids, summaries, _START)
    before = _rows(seeded)
    with pytest.raises(RuntimeError, match="No consistent published Gold K4/K5 lineage"):
        _apply(seeded, tmp_path)
    assert _rows(seeded) == before
    assert not list((tmp_path / "archive").iterdir())


@pytest.mark.parametrize("other_valid_receipt", [False, True])
def test_receipt_naming_another_run_rejects_backfill_before_writes(
    seeded, tmp_path, monkeypatch, other_valid_receipt
):
    root = seeded.medallion_dir
    catalog = root / "gold/_metadata/regime_engine"
    original = catalog / "run_id=test-run-0"
    receipt_path = original / "publication.json"
    receipt = json.loads(receipt_path.read_bytes())
    wrong_run_id = "other-run"
    if other_valid_receipt:
        duplicate = catalog / f"run_id={wrong_run_id}"
        duplicate.mkdir()
        run = json.loads((original / "run.json").read_bytes())
        run["run_id"] = wrong_run_id
        (duplicate / "run.json").write_bytes(canonical_json(run))
        (duplicate / "publication.json").write_bytes(
            canonical_json({**receipt, "run_id": wrong_run_id})
        )
    conflicting_receipt = canonical_json({**receipt, "run_id": wrong_run_id})
    receipt_path.write_bytes(conflicting_receipt)

    def unexpected_write(*args, **kwargs):
        pytest.fail("An inconsistent receipt must be rejected during staging")

    monkeypatch.setattr(backfill, "_begin_write", unexpected_write)
    before = _rows(seeded)
    with pytest.raises(RuntimeError, match="receipt"):
        _run(seeded)
    assert _rows(seeded) == before
    assert receipt_path.read_bytes() == conflicting_receipt
    assert not (root / "lake-locks").exists()
    with pytest.raises(RuntimeError, match="receipt"):
        _apply(seeded, tmp_path)
    assert _rows(seeded) == before
    assert receipt_path.read_bytes() == conflicting_receipt
    assert not list((tmp_path / "archive").iterdir())


def test_legacy_receipt_with_null_identity_is_bound_to_its_run(seeded, tmp_path):
    root = seeded.medallion_dir
    path = root / "gold/_metadata/regime_engine/run_id=test-run-0/publication.json"
    receipt = json.loads(path.read_bytes())
    receipt.update(run_id=None, estimate_ids=None, as_of_date=None)
    original = canonical_json(receipt)
    path.write_bytes(original)
    before = _rows(seeded)
    dry_run = _run(seeded)
    assert (dry_run.k4_changes, dry_run.k5_changes) == (2, 2)
    assert _rows(seeded) == before
    assert not (root / "lake-locks").exists()
    applied = _apply(seeded, tmp_path)
    assert applied.plan_sha256 == dry_run.plan_sha256
    assert (applied.k4_changes, applied.k5_changes) == (2, 2)
    assert path.read_bytes() == original


@pytest.mark.parametrize("operator", ["backfill", "migration"])
@pytest.mark.parametrize("named_run_has_receipt", [True, False])
def test_foreign_receipt_naming_selected_run_rejects_before_writes(
    seeded, tmp_path, monkeypatch, operator, named_run_has_receipt
):
    root = seeded.medallion_dir
    catalog = root / "gold/_metadata/regime_engine"
    active = catalog / "run_id=test-run-0"
    foreign = catalog / "run_id=test-run-2"
    active_run = json.loads((active / "run.json").read_bytes())
    foreign_run = json.loads((foreign / "run.json").read_bytes())
    assert foreign_run["estimate_ids"] != active_run["estimate_ids"]
    assert foreign_run["as_of_date"] == _LATER
    active_receipt = active / "publication.json"
    original_active_receipt = active_receipt.read_bytes()
    evidence_receipt = active_receipt
    if not named_run_has_receipt:
        alternate_id = "other-valid-run"
        alternate = catalog / f"run_id={alternate_id}"
        alternate.mkdir()
        (alternate / "run.json").write_bytes(canonical_json({**active_run, "run_id": alternate_id}))
        evidence_receipt = alternate / "publication.json"
        active_receipt.rename(evidence_receipt)
    foreign_receipt = foreign / "publication.json"
    receipt = json.loads(foreign_receipt.read_bytes())
    receipt.update(run_id=active_run["run_id"], estimate_ids=None, as_of_date=None)
    conflicting_receipt = canonical_json(receipt)
    foreign_receipt.write_bytes(conflicting_receipt)
    before = _rows(seeded)

    def unexpected_write(*args, **kwargs):
        pytest.fail("A contradictory receipt must be rejected before writes")

    message = "receipt.*contradicts"
    if operator == "migration":
        monkeypatch.setattr(migration, "_archive_gold_file", unexpected_write)
        monkeypatch.setattr(migration, "write_publication_receipt", unexpected_write)
        pair = tuple(active_run["estimate_ids"][str(k)] for k in (4, 5))
        with pytest.raises(RuntimeError, match=message):
            migration._reconcile_publication_receipts(root, {pair: _START.isoformat()})
    else:
        monkeypatch.setattr(backfill, "_begin_write", unexpected_write)
        with pytest.raises(RuntimeError, match=message):
            _run(seeded)
        assert not (root / "lake-locks").exists()
        with pytest.raises(RuntimeError, match=message):
            _apply(seeded, tmp_path)
        assert not list((tmp_path / "archive").iterdir())

    assert _rows(seeded) == before
    assert active_receipt.exists() is named_run_has_receipt
    assert evidence_receipt.read_bytes() == original_active_receipt
    assert foreign_receipt.read_bytes() == conflicting_receipt


@pytest.mark.parametrize("receiptless_duplicate", [False, True])
def test_conflicting_run_feature_tuple_rejects_dry_run_and_apply(
    seeded, tmp_path, monkeypatch, receiptless_duplicate
):
    root = seeded.medallion_dir
    run_path = root / "gold/_metadata/regime_engine/run_id=test-run-0/run.json"
    run = json.loads(run_path.read_bytes())
    if receiptless_duplicate:
        run["run_id"] = "duplicate-conflicting-feature-tuple"
        duplicate = run_path.parent.with_name(f"run_id={run['run_id']}")
        duplicate.mkdir()
        run_path = duplicate / "run.json"
    nested_hashes = run["lineage"]["feature_tuple_sha256_by_k"]
    run["feature_tuple_sha256_by_k"] = {**nested_hashes, "5": "0" * 64}
    run_path.write_bytes(canonical_json(run))
    estimate_ids = {int(k): value for k, value in run["estimate_ids"].items()}
    summaries = {
        k: load_existing_estimate(root, estimate_id, {"estimate_id": estimate_id})[0]
        for k, estimate_id in estimate_ids.items()
    }
    message = "inconsistent feature_tuple_sha256_by_k"
    with pytest.raises(RuntimeError, match=message):
        _has_gold_pair_lineage(root, estimate_ids, summaries, _START)

    def unexpected_write(*args, **kwargs):
        pytest.fail("Conflicting hashes must be rejected before the write transaction")

    monkeypatch.setattr(backfill, "_begin_write", unexpected_write)
    before = _rows(seeded)
    with pytest.raises(RuntimeError, match=message):
        _run(seeded)
    assert _rows(seeded) == before
    assert not (root / "lake-locks").exists()
    with pytest.raises(RuntimeError, match=message):
        _apply(seeded, tmp_path)
    assert _rows(seeded) == before
    assert not list((tmp_path / "archive").iterdir())


def test_shared_generation_validator_respects_presence_and_value():
    field = "computation_generation"
    assert _validate_run_pair_metadata({}, {}, ({}, {}))
    for value in (None, "generation"):
        generation = {field: value}
        assert _validate_run_pair_metadata({}, generation, (generation, generation))
        assert _validate_run_pair_metadata(generation, generation, (generation, generation))
        for run, lineage, summaries in (
            ({}, {}, (generation, generation)),
            ({}, generation, (generation, {})),
            ({field: "other"}, generation, (generation, generation)),
            ({}, generation, (generation, {field: "other"})),
        ):
            with pytest.raises(RuntimeError, match="inconsistent computation_generation"):
                _validate_run_pair_metadata(run, lineage, summaries)


@pytest.mark.parametrize("receiptless_duplicate", [False, True])
@pytest.mark.parametrize("location", ["run", "lineage"])
@pytest.mark.parametrize("declaration", ["runtime_versions", "python_version"])
def test_conflicting_runtime_versions_reject_dry_run_and_apply(
    seeded, tmp_path, monkeypatch, receiptless_duplicate, location, declaration
):
    catalog = seeded.medallion_dir / "gold/_metadata/regime_engine"
    path = catalog / "run_id=test-run-0/run.json"
    run = json.loads(path.read_bytes())
    if receiptless_duplicate:
        run["run_id"] = "conflicting-runtime"
        path = catalog / "run_id=conflicting-runtime/run.json"
        path.parent.mkdir()
    target = run if location == "run" else run["lineage"]
    if declaration == "python_version":
        target["python_version"] = "3.14"
        assert run["lineage"]["runtime_versions"]["python"] == _RUNTIME_VERSIONS["python"]
    else:
        target["runtime_versions"] = {**_RUNTIME_VERSIONS, "python": "3.14"}
    path.write_bytes(canonical_json(run))

    def unexpected_write(*args, **kwargs):
        pytest.fail("Conflicting runtime versions must be rejected during staging")

    monkeypatch.setattr(backfill, "_begin_write", unexpected_write)
    before = _rows(seeded)
    assert all(json.loads(before[k][0][3])["runtime_versions"] == _RUNTIME_VERSIONS for k in (4, 5))
    message = (
        r"inconsistent (?:runtime_versions|python_version)"
        if declaration == "python_version"
        else "inconsistent runtime_versions"
    )
    with pytest.raises(RuntimeError, match=message):
        _run(seeded)
    assert _rows(seeded) == before
    assert not (seeded.medallion_dir / "lake-locks").exists()
    with pytest.raises(RuntimeError, match=message):
        _apply(seeded, tmp_path)
    assert _rows(seeded) == before
    assert not list((tmp_path / "archive").iterdir())


def _replace_seed_runtime_metadata(settings, k, **metadata):
    root = settings.medallion_dir
    estimate_id = f"estimate-k{k}-0"
    catalog = root / "gold/_metadata/regime_engine"
    manifest_path = catalog / f"estimate_id={estimate_id}/manifest.parquet"
    manifest = pd.read_parquet(manifest_path)
    params = root / f"gold/dataset_id={estimate_id}/params.json"
    summary = json.loads(params.read_bytes())
    summary.pop("runtime_versions", None)
    summary.pop("python_version", None)
    summary.update(metadata)
    params.write_bytes(canonical_json(summary))
    parameters = params.with_suffix(".parquet")
    pd.DataFrame([summary]).to_parquet(parameters)
    for artifact in (params, parameters):
        selected = manifest["path"] == artifact.relative_to(root).as_posix()
        manifest.loc[selected, "sha256"] = sha256_file(artifact)
        manifest.loc[selected, "size_bytes"] = artifact.stat().st_size
    manifest.to_parquet(manifest_path, index=False)
    verified = load_existing_estimate(
        root,
        estimate_id,
        {
            "estimate_id": estimate_id,
            "gold_estimate_manifest_sha256": sha256_file(manifest_path),
        },
    )
    [(_, payload)] = make_records(*verified, _START)
    with _admin(settings) as connection:
        connection.execute(
            f"UPDATE regime_engine.k{k} SET payload=%s WHERE id=1", (Jsonb(payload),)
        )


@pytest.mark.parametrize("omission", ["field", "component"])
def test_gold_runtime_conflict_rejects_before_write_when_run_omits_declaration(
    seeded, tmp_path, monkeypatch, omission
):
    _replace_seed_runtime_metadata(
        seeded, 5, runtime_versions={**_RUNTIME_VERSIONS, "python": "3.14"}
    )
    root = seeded.medallion_dir
    catalog = root / "gold/_metadata/regime_engine"
    run_path = catalog / "run_id=test-run-0/run.json"
    run = json.loads(run_path.read_bytes())
    if omission == "field":
        del run["lineage"]["runtime_versions"]
        assert all("runtime_versions" not in record for record in (run, run["lineage"]))
    else:
        del run["lineage"]["runtime_versions"]["python"]
        assert all(
            "python" not in record.get("runtime_versions", {}) for record in (run, run["lineage"])
        )
    run_path.write_bytes(canonical_json(run))

    def unexpected_write(*args, **kwargs):
        pytest.fail("Conflicting Gold runtime versions must be rejected during staging")

    monkeypatch.setattr(backfill, "_begin_write", unexpected_write)
    before = _rows(seeded)
    assert [json.loads(before[k][0][3])["runtime_versions"] for k in (4, 5)] == [
        _RUNTIME_VERSIONS,
        {**_RUNTIME_VERSIONS, "python": "3.14"},
    ]
    message = "inconsistent runtime_versions"
    with pytest.raises(RuntimeError, match=message):
        _run(seeded)
    assert _rows(seeded) == before
    assert not (root / "lake-locks").exists()
    with pytest.raises(RuntimeError, match=message):
        _apply(seeded, tmp_path)
    assert _rows(seeded) == before
    assert not list((tmp_path / "archive").iterdir())


@pytest.mark.parametrize("duplicate_has_receipt", [False, True])
def test_candidate_runtime_conflict_when_gold_omits_versions(
    seeded, tmp_path, monkeypatch, duplicate_has_receipt
):
    root = seeded.medallion_dir
    catalog = root / "gold/_metadata/regime_engine"
    original = catalog / "run_id=test-run-1"
    run = json.loads((original / "run.json").read_bytes())
    run["lineage"]["python_version"] = "3.15"
    (original / "run.json").write_bytes(canonical_json(run))
    before = _rows(seeded)
    assert all(
        json.loads(before[k][1][3]).keys().isdisjoint({"runtime_versions", "python_version"})
        for k in (4, 5)
    )
    # A legacy scalar claim is valid in isolation when Gold omits the component.
    assert _run(seeded).k4_changes == 2
    run["run_id"] = "conflicting-legacy-runtime"
    run["lineage"]["python_version"] = "3.14"
    duplicate = catalog / "run_id=conflicting-legacy-runtime"
    duplicate.mkdir()
    (duplicate / "run.json").write_bytes(canonical_json(run))
    if duplicate_has_receipt:
        shutil.copyfile(original / "publication.json", duplicate / "publication.json")

    def unexpected_write(*args, **kwargs):
        pytest.fail("Conflicting candidates must be rejected during staging")

    monkeypatch.setattr(backfill, "_begin_write", unexpected_write)
    with pytest.raises(RuntimeError, match="inconsistent runtime_versions"):
        _run(seeded)
    assert _rows(seeded) == before
    assert not (root / "lake-locks").exists()
    with pytest.raises(RuntimeError, match="inconsistent runtime_versions"):
        _apply(seeded, tmp_path)
    assert _rows(seeded) == before
    assert not list((tmp_path / "archive").iterdir())


def test_scalar_gold_runtime_is_compatible_with_mapped_run(seeded, tmp_path):
    version = _RUNTIME_VERSIONS["python"]
    for k in (4, 5):
        _replace_seed_runtime_metadata(seeded, k, python_version=version)
    run_path = seeded.medallion_dir / "gold/_metadata/regime_engine/run_id=test-run-0/run.json"
    run = json.loads(run_path.read_bytes())
    run["lineage"]["runtime_versions"] = {"python": version}
    run_path.write_bytes(canonical_json(run))
    before = _rows(seeded)
    for k in (4, 5):
        payload = json.loads(before[k][0][3])
        assert payload["python_version"] == version
        assert "runtime_versions" not in payload
    dry_run = _run(seeded)
    assert (dry_run.k4_changes, dry_run.k5_changes) == (2, 2)
    assert _rows(seeded) == before
    applied = _apply(seeded, tmp_path)
    assert applied.plan_sha256 == dry_run.plan_sha256
    assert (applied.k4_changes, applied.k5_changes) == (2, 2)


def test_legacy_runtime_omission_is_accepted(seeded, tmp_path):
    catalog = seeded.medallion_dir / "gold/_metadata/regime_engine"
    original = catalog / "run_id=test-run-0/run.json"
    run = json.loads(original.read_bytes())
    # A legacy top-level declaration can cover just the versions it records.
    run["runtime_versions"] = {"python": _RUNTIME_VERSIONS["python"]}
    run["lineage"]["python_version"] = _RUNTIME_VERSIONS["python"]
    original.write_bytes(canonical_json(run))
    run["run_id"] = "legacy-runtime-omitted"
    del run["runtime_versions"]
    del run["lineage"]["runtime_versions"]
    del run["lineage"]["python_version"]
    duplicate = catalog / "run_id=legacy-runtime-omitted"
    duplicate.mkdir()
    (duplicate / "run.json").write_bytes(canonical_json(run))
    # The second date also has legacy summaries and a published run that omit the field.
    second = json.loads((catalog / "run_id=test-run-1/run.json").read_bytes())
    assert all(
        record.keys().isdisjoint({"runtime_versions", "python_version"})
        for record in (second, second["lineage"])
    )
    before = _rows(seeded)
    assert all(
        json.loads(before[k][1][3]).keys().isdisjoint({"runtime_versions", "python_version"})
        for k in (4, 5)
    )
    dry_run = _run(seeded)
    assert (dry_run.k4_changes, dry_run.k5_changes) == (2, 2)
    assert _rows(seeded) == before
    applied = _apply(seeded, tmp_path)
    assert applied.plan_sha256 == dry_run.plan_sha256
    assert (applied.k4_changes, applied.k5_changes) == (2, 2)


@pytest.mark.parametrize("defect", ["wrong_run_id", "stale_run_cutoff", "foreign_run_claim"])
def test_receipt_binding_rejects_conflicts_before_labeling(seeded, tmp_path, defect):
    catalog = seeded.medallion_dir / "gold/_metadata/regime_engine"
    source = catalog / "run_id=test-run-0"
    receipt_path = source / "publication.json"
    receipt = json.loads(receipt_path.read_text())
    if defect == "wrong_run_id":
        receipt["run_id"] = "different-run"
        receipt_path.write_bytes(canonical_json(receipt))
    else:
        sibling = catalog / "run_id=stale-receipt"
        sibling.mkdir()
        run = json.loads((source / "run.json").read_text())
        run["run_id"] = "stale-receipt"
        run["as_of_date"] = _LATER
        if defect == "foreign_run_claim":
            run["estimate_ids"] = {"4": "foreign-k4", "5": "foreign-k5"}
            run["as_of_date"] = _AS_OF[0]
        (sibling / "run.json").write_bytes(canonical_json(run))
        receipt["run_id"] = "test-run-0" if defect == "foreign_run_claim" else "stale-receipt"
        if defect == "foreign_run_claim":
            receipt["estimate_ids"] = None
        (sibling / "publication.json").write_bytes(canonical_json(receipt))
    before = _rows(seeded)
    files = {p.relative_to(catalog): p.read_bytes() for p in catalog.rglob("*") if p.is_file()}
    for apply in (False, True):
        with pytest.raises(RuntimeError, match="receipt.*contradicts"):
            _run(seeded, **({"apply": True, "archive_dir": tmp_path / "archive"} if apply else {}))
        assert _rows(seeded) == before
        assert {
            p.relative_to(catalog): p.read_bytes() for p in catalog.rglob("*") if p.is_file()
        } == files
    assert not list((tmp_path / "archive").iterdir())


def test_receipt_binding_accepts_null_legacy_fields(seeded, tmp_path):
    receipt_path = (
        seeded.medallion_dir / "gold/_metadata/regime_engine/run_id=test-run-0/publication.json"
    )
    receipt = json.loads(receipt_path.read_text())
    receipt.update(run_id=None, as_of_date=None, estimate_ids=None)
    receipt_path.write_bytes(canonical_json(receipt))
    dry = _run(seeded)
    assert (dry.k4_changes, dry.k5_changes) == (2, 2)
    applied = _apply(seeded, tmp_path)
    assert applied.plan_sha256 == dry.plan_sha256
    assert (applied.k4_changes, applied.k5_changes) == (2, 2)
