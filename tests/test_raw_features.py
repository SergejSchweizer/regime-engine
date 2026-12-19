from __future__ import annotations

import json
import os
import shutil
import subprocess
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from math import exp, log
from pathlib import Path
from statistics import stdev
from tempfile import TemporaryDirectory

import psycopg
import pytest
from psycopg import sql
from psycopg.rows import dict_row

from regime_engine.raw_features import fetch_raw_feature_rows

BASE = datetime(2026, 1, 5, tzinfo=UTC)
DAY = timedelta(days=1)
CUTOFF = BASE + 150 * DAY
SCHEMA = 'Raw Snapshot "Fixture"'
COLUMNS = {
    "vstoxx": "indexvalue",
    "usd_broad": "indexvalue",
    "vix": "close",
    "move": "close",
    "vix1y": "close",
}


@pytest.fixture(scope="module")
def postgres():
    pg_config = shutil.which("pg_config")
    if pg_config is None or os.geteuid() == 0:
        pytest.skip("Disposable PostgreSQL requires local server binaries and a non-root user")
    bindir = Path(subprocess.check_output([pg_config, "--bindir"], text=True).strip())
    if not all((bindir / name).is_file() for name in ("initdb", "pg_ctl", "postgres")):
        pytest.skip("Disposable PostgreSQL requires local server binaries")

    env = {key: value for key, value in os.environ.items() if not key.startswith("PG")}
    with TemporaryDirectory(prefix="regime-pg-", dir="/tmp") as directory:
        data = Path(directory) / "data"

        def run(binary, *args):
            subprocess.run(
                [bindir / binary, *args], env=env, check=True, capture_output=True, text=True
            )

        run(
            "initdb",
            "-D",
            data,
            "-A",
            "trust",
            "-U",
            "raw_feature_test",
            "--no-locale",
            "--encoding=UTF8",
        )
        try:
            run(
                "pg_ctl",
                "-D",
                data,
                "-l",
                Path(directory) / "server.log",
                "-w",
                "-o",
                f"-F -h '' -k {directory} -p 5432",
                "start",
            )
            yield (
                {
                    "host": directory,
                    "port": 5432,
                    "user": "raw_feature_test",
                    "dbname": "postgres",
                    "connect_timeout": 5,
                },
                data,
            )
        finally:
            if (data / "postmaster.pid").exists():
                run("pg_ctl", "-D", data, "-w", "-m", "immediate", "stop")


def relation(series):
    return sql.Identifier(SCHEMA, f"macro_raw_{series}")


@pytest.fixture
def writer(postgres):
    conninfo, data = postgres
    with psycopg.connect(**conninfo, autocommit=True) as conn:
        assert conn.execute("SHOW data_directory").fetchone() == (str(data),)
        schema = sql.Identifier(SCHEMA)
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
        try:
            for series, column in COLUMNS.items():
                conn.execute(
                    sql.SQL("""
                    CREATE TABLE {} (
                        timestamp_m1 timestamptz PRIMARY KEY,
                        available_at_utc timestamptz NOT NULL,
                        {} double precision,
                        open double precision DEFAULT 9999
                    )
                """).format(relation(series), sql.Identifier(column))
                )
            yield conn
        finally:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))


@contextmanager
def reader(postgres):
    conninfo, _ = postgres
    with psycopg.connect(**conninfo, row_factory=dict_row) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        yield conn


def insert(writer, series, rows):
    with writer.cursor() as cursor:
        cursor.executemany(
            sql.SQL(
                "INSERT INTO {} (timestamp_m1, available_at_utc, {}) VALUES (%s, %s, %s)"
            ).format(relation(series), sql.Identifier(COLUMNS[series])),
            rows,
        )


def read(postgres, names, cutoff=CUTOFF):
    with reader(postgres) as conn:
        return fetch_raw_feature_rows(conn, SCHEMA, names, cutoff)


def test_pinned_features_against_hand_math_on_sparse_series(postgres, writer):
    policy_path = (
        Path(__file__).resolve().parents[1] / "data" / "engine_eval_feature_policy_v1.json"
    )
    policy = json.loads(policy_path.read_text())
    pinned = tuple(
        {name for spec in policy["fixed_feature_sets"].values() for name in spec["features"]}
    )
    levels = {
        "vstoxx": [30 - i * 0.4 for i in range(26)],
        "usd_broad": [120 - i * 0.25 for i in range(26)],
        "move": [105 + (i % 5) * 2 + i * 0.6 for i in range(26)],
        "vix": [15 + i * 0.7 + (i % 3) for i in range(26)],
        "vix1y": [26 + i * 0.12 + (i % 4) ** 2 for i in range(26)],
    }
    expected = {}
    for offset, (series, values) in enumerate(levels.items()):
        observations = []
        returns = [log(current / previous) for previous, current in pairwise(values)]
        for i, value in enumerate(values):
            timestamp = BASE + (3 * i + i // 4) * DAY + timedelta(hours=offset)
            available_at = timestamp + (offset + 1) * DAY
            observations.append((timestamp, available_at, value))
            if i % 2:
                # A physically stored gap must not advance any lag or rolling frame.
                observations.append((timestamp + DAY, available_at + DAY, None))
            match series:
                case "vstoxx":
                    features = {
                        "vstoxx_log_level": log(value),
                        "vstoxx_delta_1obs": value - values[i - 1] if i >= 1 else None,
                    }
                case "usd_broad":
                    features = {
                        "usd_broad_log_level": log(value),
                        "usd_broad_delta_20obs": value - values[i - 20] if i >= 20 else None,
                    }
                case "move":
                    features = {
                        "move_log_return_5obs": log(value / values[i - 5]) if i >= 5 else None
                    }
                case "vix":
                    features = {
                        "vix_return_geom_20obs_pct": exp(sum(returns[i - 20 : i])) - 1
                        if i >= 20
                        else None,
                    }
                case "vix1y":
                    features = {
                        "vix1y_volatility_5obs": stdev(returns[i - 5 : i]) if i >= 5 else None,
                    }
            for name, result in features.items():
                expected[timestamp, available_at, name] = result
        insert(writer, series, reversed(observations))

    rows = read(postgres, pinned)
    assert len(rows) == len(expected)
    assert rows == sorted(rows, key=lambda row: (row[0], row[2]))
    for timestamp, available_at, name, actual in rows:
        value = expected[timestamp, available_at, name]
        if value is None:
            assert actual is None
        else:
            assert actual == pytest.approx(value, rel=1e-13, abs=1e-14)


def test_nonpositive_log_endpoints_and_complete_windows(postgres, writer):
    for series in ("vix", "vix1y", "move"):
        insert(
            writer,
            series,
            [(BASE + i * DAY, BASE + (i + 1) * DAY, 0 if i == 22 else i + 10) for i in range(45)],
        )
    insert(writer, "vstoxx", [(BASE, BASE + DAY, -2.0), (BASE + DAY, BASE + 2 * DAY, 1.0)])
    names = (
        "vix_return_geom_20obs_pct",
        "vix1y_volatility_5obs",
        "move_log_return_5obs",
        "vstoxx_log_level",
        "vstoxx_delta_1obs",
    )
    rows = read(postgres, names)
    values = {(name, (timestamp - BASE).days): value for timestamp, _, name, value in rows}

    for name, window in zip(names[:2], (20, 5), strict=True):
        assert values[name, 21] is not None
        assert all(values[name, i] is None for i in range(22, 23 + window))
        assert values[name, 23 + window] is not None
    assert values["move_log_return_5obs", 22] is None
    assert values["move_log_return_5obs", 27] is None
    assert values["move_log_return_5obs", 23] == pytest.approx(log(33 / 28))
    assert values["vstoxx_log_level", 0] is None
    assert values["vstoxx_log_level", 1] == 0.0
    assert values["vstoxx_delta_1obs", 1] == 3.0


def test_cutoffs_are_exclusive_and_latest_batch_filters_to_direct_read(postgres, writer):
    cutoff = BASE + 8 * DAY
    names = ("move_log_return_5obs", "vstoxx_delta_1obs")
    insert(writer, "move", [(BASE + i * DAY, BASE + (i + 2) * DAY, 10.0 + i) for i in range(8)])
    insert(
        writer,
        "vstoxx",
        [
            (BASE, BASE + DAY, 20.0),
            (BASE + 2 * DAY, BASE + 3 * DAY, 15.0),
            (cutoff, BASE + 4 * DAY, 5.0),
        ],
    )
    latest = read(postgres, names)
    direct = read(postgres, names, cutoff)
    assert direct == [row for row in latest if row[0] < cutoff and row[1] < cutoff]
    assert len(latest) - len(direct) == 3
    assert [row for row in direct if row[3] is not None] == [
        (BASE + 2 * DAY, BASE + 3 * DAY, names[1], -5.0),
        (BASE + 5 * DAY, BASE + 7 * DAY, names[0], pytest.approx(log(15 / 10))),
    ]


def test_hidden_older_observation_with_later_availability_fails(postgres, writer):
    cutoff = BASE + 4 * DAY
    insert(
        writer,
        "vstoxx",
        [
            (BASE, cutoff + DAY, 12.0),
            (BASE + DAY, cutoff - DAY, 20.0),
        ],
    )
    with pytest.raises(ValueError, match="macro_raw_vstoxx: decreasing available_at_utc"):
        read(postgres, ("vstoxx_log_level",), cutoff)


def test_equal_availability_is_valid_and_null_raw_rows_are_excluded_from_audit(postgres, writer):
    insert(
        writer,
        "vstoxx",
        [
            (BASE, BASE + 4 * DAY, 12.0),
            (BASE + DAY, BASE + 8 * DAY, None),
            (BASE + 2 * DAY, BASE + 4 * DAY, 20.0),
        ],
    )
    assert read(postgres, ("vstoxx_delta_1obs",)) == [
        (BASE, BASE + 4 * DAY, "vstoxx_delta_1obs", None),
        (BASE + 2 * DAY, BASE + 4 * DAY, "vstoxx_delta_1obs", 8.0),
    ]


def test_generated_next_weekday_availability_shares_the_weekend_boundary(postgres, writer):
    table = relation("vstoxx")
    writer.execute(sql.SQL("ALTER TABLE {} DROP COLUMN available_at_utc").format(table))
    writer.execute(
        sql.SQL("""
            ALTER TABLE {} ADD COLUMN available_at_utc timestamptz GENERATED ALWAYS AS (
                (
                    (timestamp_m1 AT TIME ZONE 'UTC')::date
                    + CASE EXTRACT(ISODOW FROM timestamp_m1 AT TIME ZONE 'UTC')::integer
                        WHEN 5 THEN 3 WHEN 6 THEN 2 WHEN 7 THEN 1 ELSE 1
                      END
                )::timestamp AT TIME ZONE 'UTC'
            ) STORED NOT NULL
        """).format(table)
    )
    with writer.cursor() as cursor:
        cursor.executemany(
            sql.SQL("INSERT INTO {} (timestamp_m1, indexvalue) VALUES (%s, %s)").format(table),
            [(BASE + i * DAY, 10.0 + i) for i in range(3, 7)],
        )
    monday = BASE + 7 * DAY
    names = ("vstoxx_log_level",)
    assert [row[0] for row in read(postgres, names, monday)] == [BASE + 3 * DAY]
    monday_rows = read(postgres, names, monday + timedelta(microseconds=1))[1:]
    assert [(timestamp, available_at) for timestamp, available_at, _, _ in monday_rows] == [
        (BASE + i * DAY, monday) for i in range(4, 7)
    ]


def test_fetch_preserves_callers_read_only_repeatable_read_transaction(postgres, writer):
    name = "vstoxx_log_level"
    insert(writer, "vstoxx", [(BASE, BASE + DAY, 10.0)])
    with reader(postgres) as conn:
        assert conn.execute("SHOW transaction_read_only").fetchone() == {
            "transaction_read_only": "on",
        }
        assert conn.execute("SHOW transaction_isolation").fetchone() == {
            "transaction_isolation": "repeatable read",
        }
        first = fetch_raw_feature_rows(conn, SCHEMA, (name,), CUTOFF)
        insert(writer, "vstoxx", [(BASE + DAY, BASE + 2 * DAY, 15.0)])
        assert fetch_raw_feature_rows(conn, SCHEMA, (name,), CUTOFF) == first
    assert len(read(postgres, (name,))) == 2


@pytest.mark.parametrize("level", [float("nan"), float("inf"), float("-inf")])
def test_rejects_nonfinite_eligible_levels_only(postgres, writer, level):
    name = "vstoxx_log_level"
    cutoff = BASE + 3 * DAY
    insert(
        writer,
        "vstoxx",
        [
            (BASE, BASE + DAY, 10.0),
            (BASE + DAY, cutoff, level),
            (cutoff, cutoff + DAY, level),
        ],
    )
    assert read(postgres, (name,), cutoff) == [(BASE, BASE + DAY, name, pytest.approx(log(10)))]
    with pytest.raises(ValueError, match="macro_raw_vstoxx: nonfinite raw value"):
        read(postgres, (name,))


def test_reports_arithmetic_overflow_from_finite_input(postgres, writer):
    insert(writer, "vstoxx", [(BASE, BASE + DAY, -1e308), (BASE + DAY, BASE + 2 * DAY, 1e308)])
    with pytest.raises(ValueError, match="Raw feature arithmetic out of range.*macro_raw_vstoxx"):
        read(postgres, ("vstoxx_delta_1obs",))


@pytest.mark.parametrize(
    ("ddl", "observation", "message"),
    [
        (
            "ALTER COLUMN available_at_utc DROP NOT NULL",
            (BASE + DAY, None, 2.0),
            "invalid available_at_utc",
        ),
        (
            "DROP CONSTRAINT macro_raw_vstoxx_pkey",
            (BASE, BASE + DAY, 2.0),
            "duplicate timestamp_m1",
        ),
        ("DROP CONSTRAINT macro_raw_vstoxx_pkey", (None, BASE + DAY, 2.0), "invalid timestamp_m1"),
    ],
)
def test_rejects_invalid_timestamp_metadata(postgres, writer, ddl, observation, message):
    writer.execute(sql.SQL("ALTER TABLE {} {}").format(relation("vstoxx"), sql.SQL(ddl)))
    if observation[0] is None:
        writer.execute(
            sql.SQL("ALTER TABLE {} ALTER timestamp_m1 DROP NOT NULL").format(relation("vstoxx"))
        )
    insert(writer, "vstoxx", [(BASE, BASE + DAY, 1.0), observation])
    with pytest.raises(ValueError, match=message):
        read(postgres, ("vstoxx_log_level",))


@pytest.mark.parametrize("drop", ("table", "column"))
def test_missing_raw_schema_reports_the_requested_feature(postgres, writer, drop):
    if drop == "table":
        writer.execute(sql.SQL("DROP TABLE {}").format(relation("usd_broad")))
    else:
        writer.execute(
            sql.SQL("ALTER TABLE {} DROP COLUMN indexvalue").format(relation("usd_broad"))
        )
    with pytest.raises(ValueError, match="usd_broad_log_level.*macro_raw_usd_broad.*indexvalue"):
        read(postgres, ("usd_broad_log_level",))


def test_absent_features_are_explicit_even_if_another_feature_exists(postgres, writer):
    insert(writer, "vstoxx", [(BASE, BASE + DAY, 12.0)])
    with pytest.raises(ValueError, match="vstoxx_delta_1obs"):
        read(postgres, ("vstoxx_log_level", "vstoxx_delta_1obs"))
    with pytest.raises(ValueError, match="usd_broad_log_level"):
        read(postgres, ("vstoxx_log_level", "usd_broad_log_level"))


def test_validates_inputs_before_querying():
    no_connection = object()
    with pytest.raises(ValueError, match="Unsupported raw features: unavailable"):
        fetch_raw_feature_rows(no_connection, SCHEMA, ("vstoxx_log_level", "unavailable"), CUTOFF)
    with pytest.raises(ValueError, match="timezone-aware"):
        fetch_raw_feature_rows(
            no_connection, SCHEMA, ("vstoxx_log_level",), CUTOFF.replace(tzinfo=None)
        )
