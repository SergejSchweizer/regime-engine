from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
import psycopg
from psycopg import sql

from .config import RAW_FEATURE_SOURCE, DatabaseSettings, read_password
from .raw_features import fetch_raw_feature_rows

_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]*$")
LEGACY_FEATURE_SOURCE = "macro_loader.macro_features"


def _safe_identifier(value: str) -> sql.Identifier:
    if not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"Unsafe PostgreSQL identifier: {value!r}")
    return sql.Identifier(value)


@dataclass(frozen=True)
class SourceSnapshot:
    long: pd.DataFrame
    cutoff_exclusive: datetime
    fetched_rows: int
    latest_available_at: datetime
    source_relation: str = LEGACY_FEATURE_SOURCE


def snapshot_as_of(source: SourceSnapshot, cutoff: datetime) -> SourceSnapshot:
    """Resolve latest feature revisions using only values available before cutoff."""
    if cutoff.tzinfo is None:
        raise ValueError("Source cutoff must be timezone-aware")
    eligible = source.long.loc[
        (source.long["available_at_utc"] < cutoff) & (source.long["timestamp_m1"] < cutoff)
    ].copy()
    if eligible.empty:
        raise ValueError(f"No source features were available before {cutoff.isoformat()}")
    key = ["timestamp_m1", "feature_name", "available_at_utc"]
    conflicting = eligible.groupby(key, dropna=False)["value"].nunique(dropna=False)
    if (conflicting > 1).any():
        raise ValueError("Conflicting source revisions share the same timestamp and available_at")
    resolved = (
        eligible.sort_values(
            ["timestamp_m1", "feature_name", "available_at_utc"],
            ascending=[True, True, False],
            kind="stable",
        )
        .drop_duplicates(subset=["timestamp_m1", "feature_name"], keep="first")
        .sort_values(["timestamp_m1", "feature_name"], kind="stable")
        .reset_index(drop=True)
    )
    return SourceSnapshot(
        long=resolved,
        cutoff_exclusive=cutoff,
        fetched_rows=len(eligible),
        latest_available_at=resolved["available_at_utc"].max().to_pydatetime(),
        source_relation=source.source_relation,
    )


def fetch_source_snapshot(
    settings: DatabaseSettings,
    schema: str,
    relation: str,
    feature_names: tuple[str, ...],
    cutoff: datetime,
) -> SourceSnapshot:
    if cutoff.tzinfo is None:
        raise ValueError("Source cutoff must be timezone-aware")
    schema_identifier = _safe_identifier(schema)
    relation_identifier = _safe_identifier(relation)
    query = sql.SQL(
        """
        SELECT timestamp_m1, available_at_utc, feature_name, value
        FROM {}.{}
        WHERE feature_name = ANY(%s)
          AND available_at_utc < %s
          AND timestamp_m1 < %s
        ORDER BY timestamp_m1, feature_name, available_at_utc DESC
        """
    ).format(schema_identifier, relation_identifier)
    password = read_password(settings.password_file)
    conninfo = {
        "host": settings.host,
        "port": settings.port,
        "dbname": settings.database,
        "user": settings.user,
        "password": password,
        "sslmode": "disable",
        "connect_timeout": 10,
        "application_name": "regime-engine-compute",
    }
    with psycopg.connect(**conninfo, autocommit=False) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        conn.execute("SET LOCAL lock_timeout = '2min'")
        conn.execute("SET LOCAL statement_timeout = '30min'")
        if relation == RAW_FEATURE_SOURCE:
            rows = fetch_raw_feature_rows(conn, schema, feature_names, cutoff)
        else:
            rows = conn.execute(query, (list(feature_names), cutoff, cutoff)).fetchall()
        conn.commit()
    frame = pd.DataFrame.from_records(
        rows,
        columns=["timestamp_m1", "available_at_utc", "feature_name", "value"],
    )
    if frame.empty:
        raise ValueError("No source features were available before the requested cutoff")
    for column in ("timestamp_m1", "available_at_utc"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.sort_values(
        ["timestamp_m1", "feature_name", "available_at_utc"], kind="stable"
    ).reset_index(drop=True)
    latest = frame["available_at_utc"].max().to_pydatetime()
    raw = SourceSnapshot(
        long=frame.reset_index(drop=True),
        cutoff_exclusive=cutoff,
        fetched_rows=len(frame),
        latest_available_at=latest,
        source_relation=f"{schema}.{relation}",
    )
    return raw


def pivot_complete_features(
    snapshot: SourceSnapshot,
    feature_names: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.Series]:
    long = snapshot.long.loc[snapshot.long["feature_name"].isin(feature_names)].copy()
    long = long.sort_values(
        ["timestamp_m1", "feature_name", "available_at_utc"],
        ascending=[True, True, False],
        kind="stable",
    ).drop_duplicates(subset=["timestamp_m1", "feature_name"], keep="first")
    values = long.pivot(index="timestamp_m1", columns="feature_name", values="value")
    values = values.reindex(columns=list(feature_names)).sort_index()
    available = long.groupby("timestamp_m1", sort=True)["available_at_utc"].max()
    complete = values.notna().all(axis=1) & np.isfinite(values.to_numpy(dtype=np.float64)).all(
        axis=1
    )
    values = values.loc[complete].astype("float64")
    available = available.reindex(values.index)
    if values.empty:
        raise ValueError("No complete observations remain for this K feature set")
    return values, available
