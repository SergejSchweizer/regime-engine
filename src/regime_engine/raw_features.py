"""Derive the pinned K4/K5 features from macro-loader raw PostgreSQL series."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from math import isfinite

import psycopg
from psycopg import sql
from psycopg.rows import tuple_row

type RawFeatureRow = tuple[datetime, datetime, str, float | None]

_DAILY_LOG_RETURN = """
    SELECT *,
           CASE WHEN level > 0 AND previous_level > 0
                THEN ln(level / previous_level) END AS daily_log_return
    FROM (
        SELECT *, lag(level) OVER (ORDER BY timestamp_m1) AS previous_level
        FROM eligible
    ) AS lagged
"""

_LOG_LEVEL = "CASE WHEN level > 0 THEN ln(level) END"
_SERIES = {
    "vstoxx": (
        "indexvalue",
        {
            "vstoxx_log_level": _LOG_LEVEL,
            "vstoxx_delta_1obs": "level - lag(level) OVER ordered",
        },
    ),
    "usd_broad": (
        "indexvalue",
        {
            "usd_broad_log_level": _LOG_LEVEL,
            "usd_broad_delta_20obs": "level - lag(level, 20) OVER ordered",
        },
    ),
    "move": (
        "close",
        {
            "move_log_return_5obs": """
                CASE WHEN level > 0 AND lag(level, 5) OVER ordered > 0
                     THEN ln(level / lag(level, 5) OVER ordered) END
            """,
        },
    ),
    "vix": (
        "close",
        {
            "vix_return_geom_20obs_pct": """
                CASE WHEN count(daily_log_return) OVER complete_window = 20
                     THEN exp(sum(daily_log_return) OVER complete_window) - 1.0 END
            """,
        },
    ),
    "vix1y": (
        "close",
        {
            "vix1y_volatility_5obs": """
                CASE WHEN count(daily_log_return) OVER complete_window = 5
                     THEN stddev_samp(daily_log_return) OVER complete_window END
            """,
        },
    ),
}
_RETURN_WINDOWS = {"vix": 20, "vix1y": 5}
_FEATURE_NAMES = frozenset(name for _, features in _SERIES.values() for name in features)

# Audit availability before the availability cutoff is applied. A delayed older
# observation could otherwise disappear before a later one and change its lags
# when an earlier snapshot is obtained by filtering a newer batch.
_AUDIT_SERIES = sql.SQL("""
    WITH ordered AS (
        SELECT timestamp_m1, available_at_utc, {column} AS level,
               lag(timestamp_m1) OVER ordered AS previous_timestamp,
               lag(available_at_utc) OVER ordered AS previous_availability
        FROM {relation}
        WHERE {column} IS NOT NULL AND (timestamp_m1 < %(cutoff)s OR timestamp_m1 IS NULL)
        WINDOW ordered AS (ORDER BY timestamp_m1)
    ), audited AS (
        SELECT CASE
            WHEN timestamp_m1 IS NULL OR NOT isfinite(timestamp_m1) THEN 'invalid timestamp_m1'
            WHEN timestamp_m1 = previous_timestamp THEN 'duplicate timestamp_m1'
            WHEN available_at_utc IS NULL OR NOT isfinite(available_at_utc)
                THEN 'invalid available_at_utc'
            WHEN available_at_utc < previous_availability THEN 'decreasing available_at_utc'
            WHEN available_at_utc < %(cutoff)s
                 AND level IN ('NaN'::float8, 'Infinity'::float8, '-Infinity'::float8)
                THEN 'nonfinite raw value'
        END AS problem
        FROM ordered
    )
    SELECT problem FROM audited WHERE problem IS NOT NULL LIMIT 1
""")

_DERIVE_SERIES = sql.SQL("""
    WITH eligible AS (
        SELECT timestamp_m1, available_at_utc, {column}::double precision AS level
        FROM {relation}
        WHERE {column} IS NOT NULL
          AND timestamp_m1 < %(cutoff)s AND available_at_utc < %(cutoff)s
    )
    {returns}
    SELECT timestamp_m1, available_at_utc, {expressions}
    FROM {source}
    WINDOW ordered AS (ORDER BY timestamp_m1) {return_window}
    ORDER BY timestamp_m1
""")


def fetch_raw_feature_rows(
    conn: psycopg.Connection,
    schema: str,
    feature_names: Sequence[str],
    cutoff: datetime,
) -> list[RawFeatureRow]:
    """Fetch long-form feature rows using the caller's read-only repeatable-read transaction.

    Null raw rows are skipped before counting observations. An eligible observation
    with insufficient history or an invalid log endpoint has a null feature value.
    Availability is the current observation's availability because the audit
    guarantees every preceding dependency was available by then. Rows are ordered
    by observation timestamp and feature name. Every requested feature must have
    at least one usable value before the cutoff.
    """
    if cutoff.utcoffset() is None:
        raise ValueError("Raw feature cutoff must be timezone-aware")
    requested = set(feature_names)
    unsupported = requested - _FEATURE_NAMES
    if unsupported:
        raise ValueError(f"Unsupported raw features: {', '.join(sorted(unsupported))}")

    result: list[RawFeatureRow] = []
    present: set[str] = set()
    cutoffs = {"cutoff": cutoff}
    with conn.cursor(row_factory=tuple_row) as cursor:
        for series, (column, features) in _SERIES.items():
            selected = [name for name in features if name in requested]
            if not selected:
                continue
            table = f"macro_raw_{series}"
            identifiers = {
                "relation": sql.Identifier(schema, table),
                "column": sql.Identifier(column),
            }
            window = _RETURN_WINDOWS.get(series)
            query = _DERIVE_SERIES.format(
                **identifiers,
                returns=sql.SQL(", returns AS ({})").format(sql.SQL(_DAILY_LOG_RETURN))
                if window is not None
                else sql.SQL(""),
                expressions=sql.SQL(", ").join(sql.SQL(features[name]) for name in selected),
                source=sql.Identifier("returns" if window is not None else "eligible"),
                return_window=sql.SQL(", complete_window AS (ordered ROWS {} PRECEDING)").format(
                    sql.Literal(window - 1)
                )
                if window is not None
                else sql.SQL(""),
            )
            try:
                problem = cursor.execute(_AUDIT_SERIES.format(**identifiers), cutoffs).fetchone()
                if problem is not None:
                    raise ValueError(f"Invalid raw series {schema}.{table}: {problem[0]}")
                rows = cursor.execute(query, cutoffs).fetchall()
            except (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn) as exc:
                raise ValueError(
                    f"Raw features {', '.join(selected)} require "
                    f"{schema}.{table} with timestamp_m1, available_at_utc, and {column}"
                ) from exc
            except psycopg.errors.NumericValueOutOfRange as exc:
                raise ValueError(
                    f"Raw feature arithmetic out of range in {schema}.{table}"
                ) from exc

            for timestamp, available_at, *values in rows:
                for name, value in zip(selected, values, strict=True):
                    if value is not None:
                        if not isfinite(value):
                            raise ValueError(f"Nonfinite raw feature {name} at {timestamp}")
                        present.add(name)
                    result.append((timestamp, available_at, name, value))
    absent = requested - present
    if absent:
        raise ValueError(
            f"No usable raw feature values before {cutoff.isoformat()}: {', '.join(sorted(absent))}"
        )
    return sorted(result, key=lambda row: (row[0], row[2]))
