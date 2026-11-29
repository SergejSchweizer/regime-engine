"""Capture active row provenance and build the explicitly simulated replay input."""

import argparse
import json
import re
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import psycopg

from regime_engine.config import get_settings, read_password
from regime_engine.dates import exclusive_cutoff
from regime_engine.medallion import _gold_artifact_path, sha256_file

START = date(2024, 1, 2)
END = date(2026, 11, 24)
ANCHORS = (
    "2013-11-26",
    "2023-11-28",
    "2024-01-02",
    "2025-06-24",
    "2025-12-30",
    "2026-03-31",
    "2026-06-30",
    "2026-09-29",
    "2026-11-24",
)
PERIODS = [
    {"id": "2024", "start": "2024-01-02", "end": "2024-12-31"},
    {"id": "2025", "start": "2025-01-07", "end": "2025-12-30"},
    {"id": "2026_through_nov24", "start": "2026-01-06", "end": END.isoformat()},
]
FLOORS = {
    "date_coverage": 1.0,
    "all_state_match_rate": 0.90,
    "selected_state_match_rate": 0.90,
}
MANIFEST_PATH = re.compile(
    r"gold/_metadata/regime_engine/estimate_id=([0-9a-f]{64})/manifest\.parquet"
)
ROW_SQL = """
SELECT id,
       as_of_date::date::text AS week,
       as_of_date = date_trunc('day', as_of_date) AS utc_midnight,
       published_at::text,
       payload->>'as_of_date' AS payload_week,
       (payload->>'k')::integer AS k,
       payload->>'gold_estimate_manifest_path' AS manifest_path,
       payload->>'gold_estimate_manifest_sha256' AS manifest_sha256,
       payload->>'inference_sha256' AS inference_sha256,
       payload->>'source_vintage_mode' AS source_vintage_mode,
       payload->>'source_sha256' AS source_sha256,
       payload->>'feature_tuple_sha256' AS feature_tuple_sha256,
       payload->>'latest_available_at_utc' AS latest_source_available_at_utc,
       (payload->>'latest_selected_state')::integer AS latest_selected_state,
       payload ? 'state_identity' AS has_state_identity
FROM {table}
WHERE (as_of_date >= %s::date AND as_of_date < %s::date + 1)
   OR as_of_date = ANY(%s::date[])
ORDER BY as_of_date
"""


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def snapshot():
    from psycopg import sql
    from psycopg.rows import dict_row

    settings = get_settings()
    db = settings.destination
    with psycopg.connect(
        host=db.host,
        port=db.port,
        dbname=db.database,
        user=db.user,
        password=read_password(db.password_file),
        sslmode="disable",
        connect_timeout=10,
        application_name="re018-rollout-evidence",
        autocommit=True,
        row_factory=dict_row,
        options="-c default_transaction_read_only=on -c timezone=UTC",
    ) as conn:
        conn.execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        meta = conn.execute("""
            SELECT transaction_timestamp()::text AS captured_at_utc,
                   current_setting('transaction_read_only') AS read_only,
                   current_setting('transaction_isolation') AS isolation,
                   current_setting('TimeZone') AS timezone,
                   current_setting('server_version') AS server_version
        """).fetchone()
        if meta["read_only"] != "on" or meta["timezone"] != "UTC":
            raise RuntimeError("Expected a UTC read-only transaction")
        rows = []
        counts = {}
        for k in (4, 5):
            table = sql.Identifier(settings.destination_schema, f"k{k}")
            counts[k] = conn.execute(
                sql.SQL("""
                SELECT count(*) AS rows, min(as_of_date)::date::text AS first,
                       max(as_of_date)::date::text AS last,
                       count(*) FILTER (WHERE payload ? 'state_identity') AS identity_fields
                FROM {}
            """).format(table)
            ).fetchone()
            for row in conn.execute(
                sql.SQL(ROW_SQL).format(table=table),
                (START, END, [date.fromisoformat(week) for week in ANCHORS]),
            ):
                rows.append({"table_k": k, **row})
        conn.execute("COMMIT")
    return {"transaction": meta, "table_counts": counts, "rows": rows}


def file_time(path):
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()


def inspect_anchors(root, rows):
    evidence = []
    profiles = {}
    for row in rows:
        if row["week"] not in ANCHORS:
            continue
        match = MANIFEST_PATH.fullmatch(row["manifest_path"])
        if match is None or match[1] != row["estimate_id"]:
            raise ValueError("Anchor manifest path differs from estimate ID")
        metadata_root = (root / "gold" / "_metadata" / "regime_engine").resolve()
        if not metadata_root.is_relative_to((root / "gold").resolve()):
            raise ValueError("Gold metadata directory escapes Gold root")
        manifest_path = (root / row["manifest_path"]).resolve()
        expected_manifest = metadata_root / f"estimate_id={row['estimate_id']}" / "manifest.parquet"
        if manifest_path != expected_manifest:
            raise ValueError("Gold manifest path escapes its estimate directory")
        if sha256_file(manifest_path) != row["manifest_sha256"]:
            raise ValueError(f"Anchor manifest digest differs from PostgreSQL: {manifest_path}")
        manifest = pd.read_parquet(manifest_path)
        artifact = manifest.loc[manifest["artifact_type"] == "model_parameters_json"].iloc[0]
        gold_root = (root / "gold").resolve()
        estimate_root = (gold_root / f"dataset_id={row['estimate_id']}").resolve()
        if estimate_root == gold_root or not estimate_root.is_relative_to(gold_root):
            raise ValueError("Gold estimate directory escapes Gold root")
        source_path = _gold_artifact_path(root, row["estimate_id"], str(artifact["path"]))
        if sha256_file(source_path) != artifact["sha256"]:
            raise ValueError(f"Anchor summary digest differs from Gold manifest: {source_path}")
        summary = json.loads(source_path.read_bytes())
        cutoff = exclusive_cutoff(date.fromisoformat(row["week"]))
        if (
            summary["estimate_id"] != row["estimate_id"]
            or summary["as_of_date"] != row["week"]
            or summary["k"] != row["k"]
            or summary["inference_sha256"] != row["inference_sha256"]
            or "state_identity" in summary
        ):
            raise ValueError(f"Anchor provenance mismatch: {manifest_path}")
        run_id = str(artifact["run_id"])
        if not re.fullmatch(r"[0-9a-f]{64}", run_id):
            raise ValueError("Invalid Gold run ID")
        receipt = (metadata_root / f"run_id={run_id}" / "publication.json").resolve()
        if receipt != metadata_root / f"run_id={run_id}" / "publication.json":
            raise ValueError("Gold receipt path escapes its run directory")
        data = json.loads(receipt.read_bytes()) if receipt.is_file() else {}
        if datetime.fromisoformat(row["published_at"]) < cutoff:
            raise ValueError(f"Active publication timestamp precedes cutoff: {manifest_path}")
        evidence.append(
            {
                "week": row["week"],
                "k": row["k"],
                "estimate_id": row["estimate_id"],
                "cutoff_utc": cutoff.isoformat(),
                "published_at_utc": row["published_at"],
                "db_observed_at_utc": row["db_observed_at_utc"],
                "manifest_checked_at_utc": datetime.now(UTC).isoformat(),
                "manifest_path": row["manifest_path"],
                "manifest_sha256": row["manifest_sha256"],
                "manifest_mtime_utc": file_time(manifest_path),
                "summary_mtime_utc": file_time(source_path),
                "run_id": run_id,
                "receipt_sha256": sha256_file(receipt) if data else None,
                "receipt_mtime_utc": file_time(receipt) if data else None,
                "receipt_status": data.get("status"),
                "receipt_has_exact_estimate_id": data.get("estimate_ids", {}).get(str(row["k"]))
                == row["estimate_id"],
                "receipt_timestamp_fields": {
                    key: val for key, val in data.items() if key.endswith(("_at", "_utc"))
                },
                "feature_names": summary["feature_names"],
                "feature_tuple_sha256": summary["feature_tuple_sha256"],
                "state_means_native": summary["state_means_native"],
                "state_sd_native": [
                    [cov[i][i] ** 0.5 for i in range(len(summary["feature_names"]))]
                    for cov in summary["state_covariances_native"]
                ],
            }
        )
        profiles[row["week"], row["k"]] = summary
    return evidence, profiles


def candidate(week, profiles, distance=0.7):
    suffix = "" if distance == 0.7 else f"_d{round(distance * 100):02}"
    name = f"ref_{week.replace('-', '')}{suffix}"
    cutoff = exclusive_cutoff(date.fromisoformat(week))
    epochs = []
    for k in (4, 5):
        summary = profiles[week, k]
        names = summary["feature_names"]
        ranking = sorted(range(k), key=lambda i: summary["state_means_native"][i][0])
        rank_labels = (
            ["Lowest", "Lower", "Higher", "Highest"]
            if k == 4
            else ["Lowest", "Lower", "Middle", "Higher", "Highest"]
        )
        identities = []
        for i, means in enumerate(summary["state_means_native"]):
            rank = ranking.index(i)
            label = f"{rank_labels[rank]} VSTOXX"
            native = ", ".join(
                f"{key}={value:.8g}" for key, value in zip(names, means, strict=True)
            )
            identities.append(
                {
                    "stable_id": f"vstoxx_rank_{rank + 1}",
                    "label": label,
                    "feature_profile": (
                        f"Native means {native}. VSTOXX log-level mean rank {rank + 1} of {k}."
                    ),
                }
            )
        epochs.append(
            {
                "k": k,
                "namespace": f"k{k}",
                "policy_id": f"simulation_{name}",
                "effective_cutoff_utc": (cutoff + timedelta(weeks=1)).isoformat(),
                "reference": {
                    "estimate_id": summary["estimate_id"],
                    "manifest_sha256": summary["pin_sha256"],
                    "cutoff_utc": cutoff.isoformat(),
                    "available_at_utc": (cutoff + timedelta(hours=1)).isoformat(),
                    "features": names,
                    "feature_tuple_sha256": summary["feature_tuple_sha256"],
                },
                "reviewed_at_utc": (cutoff + timedelta(hours=2)).isoformat(),
                "approved_at_utc": (cutoff + timedelta(hours=3)).isoformat(),
                "matching_thresholds": {"distance": distance, "ambiguity_margin": 0.05},
                "identities": identities,
            }
        )
    return {"id": name, "policy": {"schema_version": "regime-identity-policy.v1", "epochs": epochs}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = snapshot()
    write_json(args.out / "postgres-snapshot.json", data)
    rows = data["rows"]
    counts = Counter((row["week"], row["table_k"]) for row in rows)
    if any(n != 1 for n in counts.values()):
        raise ValueError("Duplicate active Tuesday/K")
    issues = []
    valid = []
    for row in rows:
        week, k = row["week"], row["table_k"]
        match = MANIFEST_PATH.fullmatch(row["manifest_path"] or "")
        if (
            not match
            or not row["utc_midnight"]
            or date.fromisoformat(week).weekday() != 1
            or row["payload_week"] != week
            or row["k"] != k
            or not re.fullmatch("[0-9a-f]{64}", row["manifest_sha256"] or "")
            or not row["published_at"]
        ):
            issues.append({"week": week, "k": k, "issue": "invalid_active_row_header"})
            continue
        if row["has_state_identity"]:
            raise ValueError(f"Supply the actual verification schedule for {week} K{k}")
        valid.append(
            {
                **row,
                "estimate_id": match[1],
                "db_observed_at_utc": data["transaction"]["captured_at_utc"],
            }
        )
    write_json(args.out / "capture-issues.json", issues)
    if issues:
        raise ValueError("Invalid active row headers; see capture-issues.json")
    evidence, profiles = inspect_anchors(args.gold_root, valid)
    for record in evidence:
        profiles[record["week"], record["k"]]["pin_sha256"] = record["manifest_sha256"]
    write_json(args.out / "anchor-availability.json", evidence)
    write_json(
        args.out / "replay-input.json",
        {
            "schema_version": "regime-identity-replay-input.v1",
            "estimates": [
                {key: row[key] for key in ("week", "k", "estimate_id", "manifest_sha256")}
                for row in sorted(valid, key=lambda row: (row["week"], row["k"]))
            ],
            "periods": PERIODS,
            "review_floors": FLOORS,
            "diagnostics": [],
            "candidates": [candidate(week, profiles) for week in ANCHORS]
            + [
                candidate(week, profiles, distance)
                for week in (
                    "2023-11-28",
                    "2024-01-02",
                    "2025-12-30",
                    "2026-03-31",
                    "2026-06-30",
                    "2026-09-29",
                )
                for distance in (0.60, 0.85)
            ],
        },
    )


if __name__ == "__main__":
    main()
