from __future__ import annotations

import gzip
import importlib.util
import logging
import os
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import psycopg
import pytest

from regime_engine import config, dates, locking, logging_config, source
from regime_engine.config import DatabaseSettings
from regime_engine.source import SourceSnapshot

CLI_PATH = Path(__file__).resolve().parents[1] / "compute_regimes.py"
_SPEC = importlib.util.spec_from_file_location("compute_regimes", CLI_PATH)
assert _SPEC is not None and _SPEC.loader is not None
cli = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cli)


def test_settings_defaults_and_environment_paths(monkeypatch, tmp_path):
    for key in (
        "MACRO_DB_HOST",
        "MACRO_DB_PORT",
        "MACRO_DB_NAME",
        "MACRO_DB_USER",
        "MACRO_DB_PASSWORD_FILE",
        "REGIME_DB_HOST",
        "REGIME_DB_PORT",
        "REGIME_DB_NAME",
        "REGIME_DB_USER",
        "REGIME_DB_PASSWORD_FILE",
        "MACRO_DB_SCHEMA",
        "MACRO_DB_RELATION",
        "REGIME_DB_SCHEMA",
        "REGIME_FEATURE_POLICY",
        "XDL_MEDALLION_ROOT",
        "REGIME_LOG_DIR",
        "REGIME_MAX_SOURCE_AGE_DAYS",
    ):
        monkeypatch.delenv(key, raising=False)
    defaults = config.get_settings()
    assert (defaults.source.host, defaults.source.port, defaults.source.database) == (
        "10.10.1.3",
        5432,
        "macro_loader",
    )
    assert defaults.source.user == "macro_reader"
    assert (defaults.destination.host, defaults.destination.port) == ("10.10.1.3", 5432)
    assert defaults.destination.database == "regime_engine"
    assert defaults.destination.user == "regime_writer"
    assert defaults.source_schema == "macro_loader"
    assert defaults.source_relation == "macro_features"
    assert defaults.destination_schema == "regime_engine"
    assert defaults.policy_path == config.REPO_ROOT / "data/engine_eval_feature_policy_v1.json"
    assert defaults.medallion_dir == config.REPO_ROOT / "lake"
    assert defaults.log_dir == config.REPO_ROOT / ".logs"
    assert defaults.max_source_age_days == 7
    assert defaults.training_start_date.isoformat() == "2006-01-01"

    (tmp_path / "home").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    custom = tmp_path / "custom" / "secret"
    monkeypatch.setenv("MACRO_DB_HOST", "source.example")
    monkeypatch.setenv("MACRO_DB_PORT", "6432")
    monkeypatch.setenv("REGIME_DB_PORT", "7432")
    monkeypatch.setenv("REGIME_DB_NAME", "custom_db")
    monkeypatch.setenv("REGIME_DB_PASSWORD_FILE", "~/secret")
    monkeypatch.setenv("MACRO_DB_SCHEMA", "other_schema")
    monkeypatch.setenv("MACRO_DB_RELATION", "other_relation")
    monkeypatch.setenv("REGIME_DB_SCHEMA", "target_schema")
    monkeypatch.setenv("REGIME_FEATURE_POLICY", str(custom))
    monkeypatch.setenv("XDL_MEDALLION_ROOT", "~/lake")
    monkeypatch.setenv("REGIME_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("REGIME_MAX_SOURCE_AGE_DAYS", "12")
    monkeypatch.setenv("REGIME_TRAINING_START_DATE", "2008-03-04")
    settings = config.get_settings()
    assert settings.source.host == "source.example" and settings.source.port == 6432
    assert settings.destination.port == 7432
    assert settings.destination.database == "custom_db"
    assert settings.destination.password_file == tmp_path / "home" / "secret"
    assert settings.source_schema == "other_schema" and settings.source_relation == "other_relation"
    assert settings.destination_schema == "target_schema"
    assert settings.policy_path == config.REPO_ROOT / "data/engine_eval_feature_policy_v1.json"
    assert settings.medallion_dir == tmp_path / "home" / "lake"
    assert settings.log_dir == (tmp_path / "logs").resolve()
    assert settings.max_source_age_days == 12
    assert settings.training_start_date.isoformat() == "2008-03-04"


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("MACRO_DB_PORT", "bad", "must be an integer"),
        ("REGIME_DB_PORT", "0", "must be positive"),
        ("REGIME_MAX_SOURCE_AGE_DAYS", "-1", "must be positive"),
        ("REGIME_TRAINING_START_DATE", "2006/01/01", "ISO date"),
    ],
)
def test_settings_reject_invalid_positive_integers(monkeypatch, name, value, message):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=message):
        config.get_settings()


def test_read_password_checks_existence_permissions_and_content(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="missing"):
        config.read_password(missing)
    empty = tmp_path / "empty"
    empty.write_text("\r\n", encoding="utf-8")
    empty.chmod(0o600)
    with pytest.raises(ValueError, match="empty"):
        config.read_password(empty)
    secret = tmp_path / "secret"
    secret.write_text("token\r\n", encoding="utf-8")
    secret.chmod(0o600)
    assert config.read_password(secret) == "token"
    if os.name == "posix":
        secret.chmod(0o640)
        with pytest.raises(PermissionError, match="0600"):
            config.read_password(secret)


def test_dates_weekday_normalization_and_closed_day_behavior():
    now = datetime(2026, 11, 24, 9, tzinfo=UTC)
    assert dates.latest_closed_weekday(" TUESday ", now) == date(2026, 11, 17)
    assert dates.latest_closed_weekday("fri", datetime(2026, 11, 26, 23, tzinfo=UTC)) == date(
        2026, 11, 20
    )
    with pytest.raises(ValueError, match="Unknown weekday"):
        dates.latest_closed_weekday("noday", now)
    with pytest.raises(ValueError, match="timezone-aware"):
        dates.latest_closed_weekday("tue", datetime(2026, 11, 24))
    assert dates.exclusive_cutoff(date(2026, 11, 24)) == datetime(2026, 11, 25, tzinfo=UTC)
    dates.validate_closed_tuesday(date(2026, 11, 24), datetime(2026, 11, 25, tzinfo=UTC))
    with pytest.raises(ValueError, match="must be a Tuesday"):
        dates.validate_closed_tuesday(date(2026, 11, 25), datetime(2026, 11, 26, tzinfo=UTC))
    with pytest.raises(ValueError, match="not closed"):
        dates.validate_closed_tuesday(date(2026, 12, 1), datetime(2026, 12, 1, 23, tzinfo=UTC))


def test_compute_lock_sets_permissions_and_unlocks_even_when_body_raises(tmp_path, monkeypatch):
    lock_inodes = []

    def record_flock(descriptor, operation):
        lock_inodes.append(os.fstat(descriptor).st_ino)

    flock = Mock(side_effect=record_flock)
    monkeypatch.setattr(locking.fcntl, "flock", flock)
    with pytest.raises(RuntimeError, match="body"):
        with locking.compute_lock(tmp_path):
            lock_dir = tmp_path / "lake-locks"
            lock_path = lock_dir / "regime-engine-compute.lock"
            assert lock_dir.is_dir() and lock_path.is_file()
            if os.name == "posix":
                assert lock_dir.stat().st_mode & 0o777 == 0o700
                assert lock_path.stat().st_mode & 0o777 == 0o600
            raise RuntimeError("body")
    assert [call.args[1] for call in flock.call_args_list] == [
        locking.fcntl.LOCK_EX,
        locking.fcntl.LOCK_UN,
    ]
    with locking.compute_lock(tmp_path):
        assert lock_path.is_file()
    assert len(set(lock_inodes)) == 1


def test_compute_lock_is_under_shared_medallion_root(tmp_path, monkeypatch):
    monkeypatch.setattr(locking.fcntl, "flock", Mock())
    medallion_root = tmp_path / "shared-lake"
    log_dirs = (tmp_path / "logs-a", tmp_path / "logs-b")
    for log_dir in log_dirs:
        log_dir.mkdir()
        with locking.compute_lock(medallion_root):
            assert (medallion_root / "lake-locks" / "regime-engine-compute.lock").is_file()
            assert not (log_dir / "lake-locks").exists()


def test_archive_logs_compresses_deletes_and_ignores_unrecognized_files(tmp_path):
    now = datetime(2026, 11, 26, tzinfo=UTC)
    compress = tmp_path / "regime-engine.log.2026-11-01"
    delete = tmp_path / "regime-engine-k4.log.2026-08-01.gz"
    recent = tmp_path / "regime-engine-k5.log.2026-11-20"
    bad = tmp_path / "regime-engine-k6.log.2026-10-01"
    compress.write_bytes(b"archive payload")
    delete.write_bytes(b"old")
    recent.write_text("recent", encoding="utf-8")
    bad.write_text("bad name", encoding="utf-8")
    logging_config.archive_logs(tmp_path, now)
    archive = Path(f"{compress}.gz")
    assert not compress.exists() and gzip.decompress(archive.read_bytes()) == b"archive payload"
    if os.name == "posix":
        assert archive.stat().st_mode & 0o777 == 0o600
    assert not delete.exists()
    assert recent.read_text(encoding="utf-8") == "recent"
    assert bad.read_text(encoding="utf-8") == "bad name"


def test_archive_logs_covers_all_stems_and_aged_inactive_base(tmp_path):
    now = datetime(2026, 11, 26, tzinfo=UTC)
    old_rotated = [
        tmp_path / f"{stem}.log.2026-11-01"
        for stem in ("regime-engine", "regime-engine-k4", "regime-engine-k5")
    ]
    for path in old_rotated:
        path.write_bytes(path.name.encode())
    inactive_base = tmp_path / "regime-engine-k4.log"
    inactive_base.write_bytes(b"inactive base")
    old_timestamp = datetime(2026, 10, 1, tzinfo=UTC).timestamp()
    os.utime(inactive_base, (old_timestamp, old_timestamp))
    active_base = tmp_path / "regime-engine-k5.log"
    active_base.write_bytes(b"active base")
    os.utime(active_base, (old_timestamp, old_timestamp))

    logging_config.archive_logs(tmp_path, now, log_stem="regime-engine-k5")

    for path in old_rotated:
        archive = Path(f"{path}.gz")
        assert not path.exists() and gzip.decompress(archive.read_bytes()) == path.name.encode()
    inactive_archive = tmp_path / "regime-engine-k4.log.2026-10-01.gz"
    assert not inactive_base.exists()
    assert gzip.decompress(inactive_archive.read_bytes()) == b"inactive base"
    assert active_base.read_bytes() == b"active base"
    if os.name == "posix":
        assert inactive_archive.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("segment_suffix", ["", ".2026-11-01"], ids=["inactive-base", "rotated"])
def test_archive_logs_preserves_source_and_existing_same_date_archive(tmp_path, segment_suffix):
    now = datetime(2026, 11, 26, tzinfo=UTC)
    segment = tmp_path / f"regime-engine-k4.log{segment_suffix}"
    segment.write_bytes(b"original segment")
    timestamp = datetime(2026, 11, 1, tzinfo=UTC).timestamp()
    os.utime(segment, (timestamp, timestamp))
    archive = tmp_path / "regime-engine-k4.log.2026-11-01.gz"
    existing = gzip.compress(b"existing archive", mtime=0)
    archive.write_bytes(existing)

    logging_config.archive_logs(tmp_path, now, log_stem="regime-engine-k5")

    distinct_archive = tmp_path / "regime-engine-k4.log.2026-11-01.1.gz"
    assert not segment.exists()
    assert archive.read_bytes() == existing
    assert gzip.decompress(distinct_archive.read_bytes()) == b"original segment"


def test_archive_logs_publishes_same_date_segments_and_expires_both(tmp_path):
    archive_date = datetime(2026, 10, 1, tzinfo=UTC)
    base = tmp_path / "regime-engine-k4.log"
    rotated = tmp_path / "regime-engine-k4.log.2026-10-01"
    base.write_bytes(b"inactive base segment")
    rotated.write_bytes(b"rotated segment")
    timestamp = archive_date.timestamp()
    os.utime(base, (timestamp, timestamp))

    logging_config.archive_logs(
        tmp_path,
        datetime(2026, 11, 1, tzinfo=UTC),
        log_stem="regime-engine-k5",
    )

    first_archive = tmp_path / "regime-engine-k4.log.2026-10-01.gz"
    second_archive = tmp_path / "regime-engine-k4.log.2026-10-01.1.gz"
    assert not base.exists() and not rotated.exists()
    assert gzip.decompress(first_archive.read_bytes()) == b"inactive base segment"
    assert gzip.decompress(second_archive.read_bytes()) == b"rotated segment"

    logging_config.archive_logs(
        tmp_path,
        datetime(2027, 1, 21, tzinfo=UTC),
        log_stem="regime-engine-k5",
    )

    assert not first_archive.exists()
    assert not second_archive.exists()


@pytest.mark.parametrize("segment_suffix", ["", ".2026-11-01"], ids=["inactive-base", "rotated"])
def test_archive_logs_recovers_from_interrupted_write(tmp_path, monkeypatch, segment_suffix):
    now = datetime(2026, 11, 26, tzinfo=UTC)
    segment = tmp_path / f"regime-engine-k4.log{segment_suffix}"
    payload = b"complete segment"
    segment.write_bytes(payload)
    timestamp = datetime(2026, 11, 1, tzinfo=UTC).timestamp()
    os.utime(segment, (timestamp, timestamp))
    archive = tmp_path / "regime-engine-k4.log.2026-11-01.gz"

    def interrupt_copy(source, target):
        target.write(source.read(4))
        target.flush()
        assert not archive.exists()
        raise OSError("interrupted archive write")

    with monkeypatch.context() as patch:
        patch.setattr(logging_config.shutil, "copyfileobj", interrupt_copy)
        with pytest.raises(OSError, match="interrupted archive write"):
            logging_config.archive_logs(tmp_path, now, log_stem="regime-engine-k5")

    assert segment.read_bytes() == payload
    assert set(tmp_path.iterdir()) == {segment, tmp_path / ".regime-engine-retention.lock"}

    logging_config.archive_logs(tmp_path, now, log_stem="regime-engine-k5")

    assert gzip.decompress(archive.read_bytes()) == payload
    assert not segment.exists()


def test_retention_maintenance_uses_one_private_shared_lock(tmp_path, monkeypatch):
    lock_inodes = []

    def record_flock(descriptor, operation):
        lock_inodes.append((os.fstat(descriptor).st_ino, operation))

    monkeypatch.setattr(logging_config.fcntl, "flock", record_flock)
    logging_config.archive_logs(tmp_path, log_stem="regime-engine")
    logging_config.archive_logs(tmp_path, log_stem="regime-engine-k4")
    lock_path = tmp_path / ".regime-engine-retention.lock"
    assert lock_path.is_file()
    assert [operation for _, operation in lock_inodes] == [
        logging_config.fcntl.LOCK_EX,
        logging_config.fcntl.LOCK_UN,
        logging_config.fcntl.LOCK_EX,
        logging_config.fcntl.LOCK_UN,
    ]
    assert len({inode for inode, _ in lock_inodes}) == 1
    if os.name == "posix":
        assert lock_path.stat().st_mode & 0o777 == 0o600


def test_configure_logging_creates_private_files_and_forwards_component_logs(tmp_path):
    logger = logging_config.configure_logging(tmp_path, "regime-engine-k4.log")
    try:
        log_file = tmp_path / "regime-engine-k4.log"
        assert log_file.is_file()
        if os.name == "posix":
            assert tmp_path.stat().st_mode & 0o777 == 0o700
            assert log_file.stat().st_mode & 0o777 == 0o600
        assert len(logger.handlers) == 2
        component = logging.getLogger("hmmlearn")
        component.info("model ready")
        logger.handlers[0].flush()
        assert "component_log logger=hmmlearn message=model ready" in log_file.read_text()
        with pytest.raises(ValueError, match="Unsupported log file name"):
            logging_config.configure_logging(tmp_path, "other.log")
    finally:
        for handler in logger.handlers:
            handler.close()
        logger.handlers.clear()
        component = logging.getLogger("hmmlearn")
        for handler in component.handlers:
            handler.close()
        component.handlers.clear()


def test_timed_handler_rollover_reapplies_permissions_and_archives(tmp_path, monkeypatch):
    handler = logging_config.GzipTimedRotatingFileHandler(tmp_path / "regime-engine.log")
    calls = []
    monkeypatch.setattr(
        logging.handlers.TimedRotatingFileHandler, "doRollover", lambda self: calls.append("roll")
    )
    monkeypatch.setattr(
        logging_config, "archive_logs", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    try:
        handler.doRollover()
        assert calls[0] == "roll"
        assert calls[1][0][0] == Path(handler.baseFilename).parent
        assert calls[1][1]["log_stem"] == "regime-engine"
        if os.name == "posix":
            assert Path(handler.baseFilename).stat().st_mode & 0o777 == 0o600
    finally:
        handler.close()


def _source_frame(rows):
    frame = pd.DataFrame(
        rows, columns=["timestamp_m1", "available_at_utc", "feature_name", "value"]
    )
    frame["timestamp_m1"] = pd.to_datetime(frame["timestamp_m1"], utc=True)
    frame["available_at_utc"] = pd.to_datetime(frame["available_at_utc"], utc=True)
    return frame


def _snapshot(frame):
    latest = frame["available_at_utc"].max().to_pydatetime()
    return SourceSnapshot(frame, datetime(2026, 1, 10, tzinfo=UTC), len(frame), latest)


def test_snapshot_as_of_rejects_naive_empty_and_conflicting_rows():
    rows = _source_frame(
        [
            ("2026-01-01", "2026-01-02", "x", 1.0),
            ("2026-01-01", "2026-01-03", "x", 2.0),
            ("2026-01-01", "2026-01-02", "y", 3.0),
        ]
    )
    result = source.snapshot_as_of(_snapshot(rows), datetime(2026, 1, 4, tzinfo=UTC))
    assert result.fetched_rows == 3
    assert result.long.loc[result.long.feature_name == "x", "value"].item() == 2.0
    with pytest.raises(ValueError, match="timezone-aware"):
        source.snapshot_as_of(_snapshot(rows), datetime(2026, 1, 4))
    with pytest.raises(ValueError, match="No source features"):
        source.snapshot_as_of(_snapshot(rows), datetime(2025, 12, 31, tzinfo=UTC))
    conflicting = _source_frame(
        [
            ("2026-01-01", "2026-01-02", "x", 1.0),
            ("2026-01-01", "2026-01-02", "x", 9.0),
        ]
    )
    with pytest.raises(ValueError, match="Conflicting source revisions"):
        source.snapshot_as_of(_snapshot(conflicting), datetime(2026, 1, 4, tzinfo=UTC))


def test_pivot_handles_duplicates_nonfinite_empty_and_feature_order():
    frame = _source_frame(
        [
            ("2026-01-01", "2026-01-02", "a", 1.0),
            ("2026-01-01", "2026-01-03", "a", 2.0),
            ("2026-01-01", "2026-01-02", "b", 3.0),
            ("2026-01-02", "2026-01-03", "a", float("inf")),
            ("2026-01-02", "2026-01-03", "b", 4.0),
        ]
    )
    values, availability = source.pivot_complete_features(_snapshot(frame), ("b", "a"))
    assert list(values.columns) == ["b", "a"]
    assert values.iloc[0].tolist() == [3.0, 2.0]
    assert len(availability) == 1
    with pytest.raises(ValueError, match="No complete observations"):
        source.pivot_complete_features(_snapshot(frame.iloc[0:0]), ("a", "b"))


def test_fetch_source_snapshot_success_empty_db_error_and_identifier_validation(
    tmp_path, monkeypatch
):
    password = tmp_path / "password"
    password.write_text("secret\n", encoding="utf-8")
    password.chmod(0o600)
    settings = DatabaseSettings("db.example", 5432, "macro", "reader", password)
    cutoff = datetime(2026, 1, 5, tzinfo=UTC)
    rows = [(datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 2, tzinfo=UTC), "x", "1.25")]
    conn = Mock()
    conn.execute.return_value.fetchall.return_value = rows
    connection_cm = Mock()
    connection_cm.__enter__ = Mock(return_value=conn)
    connection_cm.__exit__ = Mock(return_value=False)
    connect = Mock(return_value=connection_cm)
    monkeypatch.setattr(source.psycopg, "connect", connect)
    result = source.fetch_source_snapshot(
        settings, "macro_loader", "macro_features", ("x",), cutoff
    )
    assert result.fetched_rows == 1 and result.long.value.item() == 1.25
    assert connect.call_args.kwargs["password"] == "secret"
    assert conn.execute.call_count == 4
    assert conn.commit.called

    conn.execute.return_value.fetchall.return_value = []
    with pytest.raises(ValueError, match="No source features"):
        source.fetch_source_snapshot(settings, "macro_loader", "macro_features", ("x",), cutoff)
    with pytest.raises(ValueError, match="Unsafe PostgreSQL identifier"):
        source.fetch_source_snapshot(settings, "bad;schema", "relation", ("x",), cutoff)
    with pytest.raises(ValueError, match="timezone-aware"):
        source.fetch_source_snapshot(settings, "schema", "relation", ("x",), datetime(2026, 1, 5))
    monkeypatch.setattr(
        source.psycopg, "connect", Mock(side_effect=psycopg.OperationalError("offline"))
    )
    with pytest.raises(psycopg.OperationalError, match="offline"):
        source.fetch_source_snapshot(settings, "schema", "relation", ("x",), cutoff)


def _prepare_cli(monkeypatch, argv):
    monkeypatch.setattr("sys.argv", ["compute_regimes", *argv])
    monkeypatch.setattr(cli, "get_settings", lambda: SimpleNamespace(log_dir=Path("unused")))
    monkeypatch.setattr(cli, "configure_logging", lambda *args: logging.getLogger("cli-test"))


def test_cli_as_of_and_tuesday_backfill_dispatch_and_success_status(monkeypatch, capsys):
    _prepare_cli(
        monkeypatch,
        [
            "--as-of-date",
            "2026-11-24",
            "--k",
            "4",
            "--dry-run",
            "--allow-stale-source",
            "--cpus",
            "2",
        ],
    )
    compute = Mock(return_value={"computed": True})
    monkeypatch.setattr(cli, "run_compute", compute)
    assert cli.main() == 0
    assert '"computed": true' in capsys.readouterr().out
    assert compute.call_args.args[1:3] == (date(2026, 11, 24), 2)
    assert compute.call_args.kwargs["selected_k"] == 4
    assert compute.call_args.kwargs["dry_run"] is True
    assert compute.call_args.kwargs["allow_stale_source"] is True

    _prepare_cli(
        monkeypatch, ["--start-date", "2026-11-03", "--end-date", "2026-11-24", "--k", "5"]
    )
    backfill = Mock(return_value={"failed_cutoffs": 0})
    monkeypatch.setattr(cli, "run_tuesday_backfill", backfill)
    assert cli.main() == 0
    assert backfill.call_args.args[1:4] == (
        date(2026, 11, 3),
        date(2026, 11, 24),
        cli.available_cpu_count(),
    )
    assert backfill.call_args.kwargs["selected_k"] == 5


def test_cli_retry_errors_and_exit_status(monkeypatch, capsys):
    _prepare_cli(monkeypatch, ["--retry-run-id", "run-123"])
    retry = Mock(return_value={"published": True})
    monkeypatch.setattr(cli, "retry_publication", retry)
    assert cli.main() == 0
    assert retry.call_args.args[1] == "run-123"
    capsys.readouterr()

    _prepare_cli(monkeypatch, ["--as-of-date", "2026-11-24"])
    monkeypatch.setattr(cli, "run_compute", Mock(return_value={"failed_cutoffs": 1}))
    assert cli.main() == 1
    capsys.readouterr()

    _prepare_cli(monkeypatch, ["--as-of-date", "2026-11-24"])
    logger = Mock()
    monkeypatch.setattr(cli, "configure_logging", lambda *args: logger)
    monkeypatch.setattr(cli, "run_compute", Mock(side_effect=RuntimeError("failed")))
    assert cli.main() == 1
    logger.exception.assert_called_once()


def test_cli_invalid_combinations_and_non_tuesday_backfill(monkeypatch):
    _prepare_cli(monkeypatch, ["--dry-run", "--retry-run-id", "id"])
    with pytest.raises(SystemExit, match="cannot be used together"):
        cli.main()
    _prepare_cli(monkeypatch, ["--cpus", "0"])
    with pytest.raises(SystemExit):
        cli.main()
    _prepare_cli(monkeypatch, ["--compute-day-of-week", "mon"])
    monkeypatch.setattr(cli, "run_tuesday_backfill", Mock())
    assert cli.main() == 1


def test_cli_tuesday_date_parser_and_invalid_weekday():
    assert cli.parse_tuesday_date("2026-11-24") == date(2026, 11, 24)
    with pytest.raises(cli.argparse.ArgumentTypeError, match="Invalid isoformat"):
        cli.parse_tuesday_date("not-a-date")
    with pytest.raises(cli.argparse.ArgumentTypeError, match="must be a Tuesday"):
        cli.parse_tuesday_date("2026-11-25")
