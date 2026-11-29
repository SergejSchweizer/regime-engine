"""Verify, archive, and backfill the hindsight overlay on active K4/K5 summaries."""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import logging
import os
import re
import stat
import tempfile
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, time, timedelta
from itertools import zip_longest
from pathlib import Path
from time import monotonic
from typing import Any, BinaryIO

import pandas as pd
import psycopg
from psycopg import sql

from .config import Settings, get_settings, read_password
from .dates import exclusive_cutoff
from .identity_policy import canonical_json
from .locking import compute_lock
from .medallion import load_existing_estimate
from .publisher import (
    RETROSPECTIVE_IDENTITY_KEY,
    VerifiedIdentityPolicy,
    _canonical_json,
    _decode_jsonb,
    _gold_pair_sources_from_runs,
    _id,
    _index_publication_receipts,
    _selected_publication_receipts,
    _validate_run_hashes,
    _validate_run_pair_metadata,
    make_records,
)
from .retrospective_identity import map_retrospective_identity

_KS = (4, 5)
_LOGGER = logging.getLogger("regime_engine.retrospective_backfill")
_PROGRESS_INTERVAL_SECONDS = 15
_OVERLAY = sql.Literal(RETROSPECTIVE_IDENTITY_KEY)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MANIFEST = re.compile(
    r"gold/_metadata/regime_engine/estimate_id=([A-Za-z0-9_-]{1,128})/manifest\.parquet"
)
_ARCHIVE_FORMAT = "regime-retrospective-backfill.v2"
_FORBIDDEN_OVERLAY_FIELDS = {
    "estimate_id",
    "estimate_ids",
    "record_sha",
    "record_sha256",
    "target_estimate_id",
    "reference_estimate_id",
}


@dataclass(frozen=True)
class BackfillResult:
    mode: str
    k4_rows: int
    k5_rows: int
    k4_changes: int
    k5_changes: int
    plan_sha256: str
    start_date: str
    end_date: str
    archive: str | None = None
    archive_sha256: str | None = None
    recovery_receipt: str | None = None


@dataclass(frozen=True)
class _Cohort:
    start: date
    end: date

    def __post_init__(self) -> None:
        if (
            type(self.start) is not date
            or type(self.end) is not date
            or (self.start.weekday() != 1 or self.end.weekday() != 1 or self.start > self.end)
        ):
            raise ValueError("Backfill requires an ordered start and end Tuesday")

    def dates(self) -> Iterator[date]:
        for week in range((self.end - self.start).days // 7 + 1):
            yield self.start + timedelta(weeks=week)


@dataclass(frozen=True)
class _Row:
    id: int
    as_of: datetime
    published_at: datetime
    xmin: str
    base: str
    overlay: str | None


@dataclass(frozen=True)
class _Change:
    k: int
    id: int
    as_of: str
    published_at: str
    xmin: str
    base_sha256: str
    before: str | None
    annotation: str

    @property
    def after(self) -> str:
        return self.before if self.before is not None else self.annotation


def _sha(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _table(schema: str, k: int) -> sql.Composed:
    return sql.SQL("{}.{}").format(_id(schema), _id(f"k{k}"))


def _connect(settings: Settings) -> psycopg.Connection:
    db = settings.destination
    return psycopg.connect(
        host=db.host,
        hostaddr="",
        port=db.port,
        dbname=db.database,
        user=db.user,
        password=read_password(db.password_file),
        sslmode="disable",
        connect_timeout=10,
        application_name="regime-engine-retrospective-backfill",
        # Long cursor reads need their own timeout setting. Keep role defaults intact.
        options="-c statement_timeout=0",
        autocommit=True,
    )


def _configure(connection: psycopg.Connection) -> None:
    connection.execute("SET LOCAL search_path = pg_catalog, pg_temp")
    connection.execute("SET LOCAL TIME ZONE 'UTC'")
    connection.execute("SET LOCAL row_security = off")
    connection.execute("SET LOCAL lock_timeout = '30s'")


@contextmanager
def _dry_run_lock(root: Path) -> Iterator[None]:
    # Join the compute lock when present without creating it or changing its mode.
    path = root / "lake-locks" / "regime-engine-compute.lock"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        yield
        return
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise RuntimeError("Compute lock is not a regular file")
        _LOGGER.info("Waiting for existing compute lock mode=dry-run")
        fcntl.flock(fd, fcntl.LOCK_SH)
        yield
    finally:
        os.close(fd)


def _target(connection: psycopg.Connection, settings: Settings) -> dict[str, Any]:
    schema = settings.destination_schema
    database, database_oid = connection.execute(
        "SELECT datname::text, oid::bigint FROM pg_database WHERE datname=current_database()"
    ).fetchone()
    if database != settings.destination.database:
        raise RuntimeError("Connected to the wrong PostgreSQL database")
    relations = []
    for k in _KS:
        oid, safe = connection.execute(
            """SELECT c.oid::bigint, c.relkind = 'r' AND NOT c.relispartition
                    AND NOT c.relrowsecurity AND NOT c.relhasrules
                    AND NOT EXISTS (SELECT FROM pg_inherits
                                    WHERE c.oid IN (inhrelid, inhparent))
                    AND NOT EXISTS (SELECT FROM pg_trigger
                                    WHERE tgrelid=c.oid AND tgenabled <> 'D')
               FROM pg_class c WHERE c.oid=%s::regclass""",
            (_table(schema, k).as_string(connection),),
        ).fetchone()
        columns = connection.execute(
            """SELECT attname::text, atttypid::regtype::text, attnotnull
               FROM pg_attribute WHERE attrelid=%s AND attnum>0 AND NOT attisdropped""",
            (oid,),
        ).fetchall()
        keys = connection.execute(
            """SELECT contype::text, pg_get_constraintdef(oid)
               FROM pg_constraint WHERE conrelid=%s AND contype IN ('p', 'u') AND convalidated""",
            (oid,),
        ).fetchall()
        if (
            not safe
            or set(columns)
            != {
                ("id", "bigint", True),
                ("as_of_date", "timestamp with time zone", True),
                ("published_at", "timestamp with time zone", True),
                ("payload", "jsonb", True),
            }
            or not {("p", "PRIMARY KEY (id)"), ("u", "UNIQUE (as_of_date)")}.issubset(keys)
        ):
            raise RuntimeError(f"K{k} is not a safe active summary table")
        relations.append(oid)
    return {
        "endpoint": [settings.destination.host, settings.destination.port],
        "database": database,
        "database_oid": database_oid,
        "schema": schema,
        "relation_oids": relations,
    }


def _begin_write(connection: psycopg.Connection, schema: str) -> None:
    connection.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED, READ WRITE")
    _configure(connection)
    connection.execute("SET LOCAL synchronous_commit = on")
    # This excludes writers and another backfill even if they use a different lake root.
    connection.execute(
        sql.SQL("LOCK TABLE ONLY {}, ONLY {} IN SHARE ROW EXCLUSIVE MODE").format(
            _table(schema, 4), _table(schema, 5)
        )
    )


def _scan(
    connection: psycopg.Connection,
    schema: str,
    *,
    digest_only: bool,
    bounds: _Cohort | None = None,
) -> Iterator[tuple[_Row, _Row]]:
    columns = []
    for alias in ("a", "b"):
        name = sql.Identifier(alias)
        base = sql.SQL("({}.payload - {})::text").format(name, _OVERLAY)
        if digest_only:
            base = sql.SQL("encode(sha256(convert_to({}, 'UTF8')), 'hex')").format(base)
        columns.append(
            sql.SQL(
                "{a}.id, {a}.as_of_date, {a}.published_at, {a}.xmin::text, {base}, "
                "({a}.payload -> {overlay})::text"
            ).format(a=name, base=base, overlay=_OVERLAY)
        )
    query = sql.SQL("SELECT {}, {} FROM ONLY {} a FULL JOIN ONLY {} b USING (as_of_date)").format(
        *columns, _table(schema, 4), _table(schema, 5)
    )
    params = ()
    if bounds is not None:
        query += sql.SQL(
            " WHERE COALESCE(a.as_of_date, b.as_of_date) >= %s"
            " AND COALESCE(a.as_of_date, b.as_of_date) < %s"
        )
        params = (datetime.combine(bounds.start, time.min, UTC), exclusive_cutoff(bounds.end))
    query += sql.SQL(" ORDER BY COALESCE(a.as_of_date, b.as_of_date)")
    with connection.cursor(name="retrospective_scan") as cursor:
        cursor.itersize = 8
        cursor.execute(query, params)
        for raw in cursor:
            if raw[0] is None or raw[6] is None or raw[2] != raw[8]:
                raise RuntimeError(
                    f"K4/K5 missing pair or mismatched publication time: {raw[1] or raw[7]}"
                )
            left, right = _Row(*raw[:6]), _Row(*raw[6:])
            cutoff = left.as_of.date()
            if (
                left.as_of != datetime.combine(cutoff, time.min, UTC)
                or (left.published_at < exclusive_cutoff(cutoff))
                or min(left.id, right.id) < 1
            ):
                raise RuntimeError(f"Invalid PostgreSQL row ID or timestamp for {cutoff}")
            yield left, right


def _cohort_pairs(
    connection: psycopg.Connection,
    schema: str,
    cohort: _Cohort,
    *,
    digest_only: bool,
    archive_only: bool = False,
) -> Iterator[tuple[_Row, _Row]]:
    with closing(
        _scan(connection, schema, digest_only=digest_only, bounds=cohort if archive_only else None)
    ) as pairs:
        for expected, pair in zip_longest(cohort.dates(), pairs):
            if expected is None or pair is None or pair[0].as_of.date() != expected:
                raise RuntimeError("PostgreSQL dates differ from the authorized Tuesday cohort")
            if (pair[0].overlay is None) != (pair[1].overlay is None):
                raise RuntimeError("K4/K5 pair has a one-sided retrospective overlay")
            yield pair


@dataclass(frozen=True)
class _RunEvidence:
    metadata: dict[str, Any]
    published: bool
    valid_claim: bool


def _index_gold_runs(root: Path) -> dict[tuple[str, str, str], list[_RunEvidence]]:
    runs = defaultdict(list)
    catalog = root / "gold" / "_metadata" / "regime_engine"
    for path in catalog.glob("run_id=*/run.json"):
        try:
            run = json.loads(path.read_bytes())
        except OSError, ValueError:
            continue
        if not isinstance(run, dict):
            continue
        ids = run.get("estimate_ids")
        cutoff = run.get("as_of_date")
        if (
            not isinstance(ids, dict)
            or ids.keys() != {"4", "5"}
            or not all(isinstance(value, str) for value in ids.values())
            or not isinstance(cutoff, str)
        ):
            continue
        # Keep incomplete claims in the index. A claim can be ignored only when
        # it refers to a different pair or date, as in the publisher's check.
        lineage = run.get("lineage")
        completed = run.get("completed_ks", list(_KS))
        valid_claim = (
            run.get("run_id") == path.parent.name.removeprefix("run_id=")
            and isinstance(lineage, dict)
            and lineage.get("estimate_ids", ids) == ids
            and isinstance(completed, list)
            and all(type(k) is int for k in completed)
            and sorted(completed) == list(_KS)
        )
        try:
            receipt = json.loads(path.with_name("publication.json").read_bytes())
        except OSError, ValueError:
            receipt = None
        published = (
            isinstance(receipt, dict)
            and receipt.get("status") == "published"
            and receipt.get("estimate_ids") in (None, ids)
            and receipt.get("as_of_date") in (None, cutoff)
            and receipt.get("run_id") in (None, path.parent.name.removeprefix("run_id="))
            and receipt.get("rows_per_table") == {"4": 1, "5": 1}
        )
        runs[ids["4"], ids["5"], cutoff].append(_RunEvidence(run, published, valid_claim))
    return runs


def _verify_lineage(
    candidates: Sequence[_RunEvidence],
    summaries: list[dict[str, Any]],
) -> None:
    found_consistent = False
    runtime_evidence: dict[str, str] = {}
    code_evidence: dict[str, str] = {}
    for candidate in candidates:
        run = candidate.metadata
        lineage = run["lineage"]
        # Missing receipts limit evidence without skipping candidate validation.
        _validate_run_hashes(
            run, summaries, runtime_evidence=runtime_evidence, code_evidence=code_evidence
        )
        if not _validate_run_pair_metadata(run, lineage, summaries):
            raise RuntimeError("Matching published run has inconsistent identity lineage")
        if not candidate.published:
            continue
        ids = run["estimate_ids"]
        if ids["4"] == ids["5"]:
            continue
        source = run.get("source_sha256") or lineage.get("source_sha256")
        source_by_k = lineage.get("source_sha256_by_k", {})
        features_by_k = lineage.get("feature_tuple_sha256_by_k", {})
        if (
            not isinstance(source, str)
            or not source
            or (
                "source_sha256" in run
                and "source_sha256" in lineage
                and run["source_sha256"] != lineage["source_sha256"]
            )
            or not isinstance(source_by_k, dict)
            or not isinstance(features_by_k, dict)
        ):
            continue
        # Descriptive fields keep their legacy fallback from lineage to run metadata.
        # Ordered identity pins and generation use the publisher's presence checks above.
        shared = (
            "feature_policy_sha256",
            "model_config_sha256",
        )
        if all(
            model.get("estimate_ids", ids) == ids
            and model["as_of_date"] == run["as_of_date"]
            and model.get("source_sha256") in {source, source_by_k.get(str(k))}
            and features_by_k.get(str(k)) == model["feature_tuple_sha256"]
            and all(
                model.get(key) == lineage.get(key, run.get(key))
                and (key not in run or run[key] == model.get(key))
                for key in shared
            )
            for k, model in zip(_KS, summaries, strict=True)
        ):
            found_consistent = True
    if not found_consistent:
        raise RuntimeError(
            f"No consistent published Gold K4/K5 lineage for {summaries[0]['as_of_date']}"
        )


def _base_and_manifest(row: _Row, k: int) -> tuple[dict[str, Any], re.Match[str]]:
    base = _decode_jsonb(row.base)
    if not isinstance(base, dict):
        raise RuntimeError(f"K{k} {row.as_of.date()} does not contain a summary object")
    manifest = _MANIFEST.fullmatch(str(base.get("gold_estimate_manifest_path")))
    digest = base.get("gold_estimate_manifest_sha256")
    if manifest is None or not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise RuntimeError(f"K{k} {row.as_of.date()} lacks a valid Gold manifest pin")
    return base, manifest


def _verify_gold(
    root: Path,
    policy: VerifiedIdentityPolicy,
    k: int,
    cutoff_date: date,
    base: dict[str, Any],
    manifest: re.Match[str],
    source: str,
    legacy_source: str | None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    estimate_id = manifest[1]
    identity = base.get("state_identity")
    prospective = identity.get("policy") if isinstance(identity, dict) else None
    context = None
    if prospective is not None:
        epoch = policy.registry.resolve(k, exclusive_cutoff(cutoff_date))
        if (
            not isinstance(prospective, dict)
            or epoch is None
            or (prospective.get("effective_digest") != epoch.effective_digest)
        ):
            raise RuntimeError(f"K{k} {cutoff_date} has an invalid prospective policy pin")
        context = policy.context(k, epoch.effective_digest)
        if context is None:
            raise RuntimeError(f"K{k} {cutoff_date} lacks a verified prospective reference")
    loaded = load_existing_estimate(
        root,
        estimate_id,
        {
            "estimate_id": estimate_id,
            "k": k,
            "as_of_date": cutoff_date.isoformat(),
            "gold_estimate_manifest_sha256": base["gold_estimate_manifest_sha256"],
            "gold_estimate_manifest_path": manifest[0],
            "feature_tuple_sha256": base.get("feature_tuple_sha256"),
            "source_sha256": source,
        },
        legacy_summary_source_sha256=legacy_source,
        state_identity_context=context,
    )
    if loaded is None:
        raise RuntimeError(f"K{k} {cutoff_date} Gold estimate is missing")
    summary, history = loaded
    [(_, expected)] = make_records(summary, history, cutoff_date, state_identity_context=context)
    if (
        RETROSPECTIVE_IDENTITY_KEY in expected
        or "record_sha" in expected
        or _canonical_json(expected) != _canonical_json(base)
    ):
        raise RuntimeError(f"K{k} {cutoff_date} PostgreSQL base payload differs from verified Gold")
    return summary, history


def _check_overlay_keys(value: Any) -> None:
    if isinstance(value, dict):
        if _FORBIDDEN_OVERLAY_FIELDS & value.keys():
            raise RuntimeError("Retrospective overlay contains forbidden publication fields")
        for nested in value.values():
            _check_overlay_keys(nested)
    elif isinstance(value, list):
        for nested in value:
            _check_overlay_keys(nested)


def _same_overlay(left: str | None, right: str | None) -> bool:
    return left == right or (
        left is not None
        and right is not None
        and _canonical_json(_decode_jsonb(left)) == _canonical_json(_decode_jsonb(right))
    )


def _write_record(stream: BinaryIO, item: Any) -> None:
    stream.write(canonical_json(item) + b"\n")


def _stage(
    connection: psycopg.Connection,
    settings: Settings,
    policy_path: Path,
    cohort: _Cohort,
    archive: BinaryIO | None,
) -> tuple[dict[str, Any], list[_Change]]:
    root = settings.medallion_dir
    target = _target(connection, settings)
    _LOGGER.info("Verifying identity policy and Gold references")
    policy = VerifiedIdentityPolicy.load(root, policy_path)
    references = {}
    for k in _KS:
        epoch, _ = policy.retrospective_context(k)
        reference = load_existing_estimate(
            root,
            epoch.reference_estimate_id,
            {
                "estimate_id": epoch.reference_estimate_id,
                "k": k,
                "gold_estimate_manifest_sha256": epoch.manifest_sha256,
                "feature_tuple_sha256": epoch.feature_tuple_sha256,
            },
        )
        if reference is None:
            raise RuntimeError(f"K{k} verified Gold reference is missing")
        references[k] = epoch, *reference
    header = {
        "format": _ARCHIVE_FORMAT,
        "target": target,
        "policy": policy.registry.document_sha256,
        "cohort": {"start": cohort.start.isoformat(), "end": cohort.end.isoformat()},
    }
    if archive is not None:
        _write_record(archive, header)
    _LOGGER.info("Indexing Gold runs and publication receipts")
    runs = _index_gold_runs(root)
    receipt_index = _index_publication_receipts(root)
    changes = []
    started = monotonic()
    next_report = started
    _LOGGER.info("Scanning PostgreSQL and verifying K4/K5 pairs")
    for pair_count, pair in enumerate(
        _cohort_pairs(connection, settings.destination_schema, cohort, digest_only=False), start=1
    ):
        cutoff = pair[0].as_of.date()
        left, right = [_base_and_manifest(row, k) for k, row in zip(_KS, pair, strict=True)]
        _selected_publication_receipts(
            root,
            {(left[1][1], right[1][1]): cutoff.isoformat()},
            receipt_index=receipt_index,
        )
        candidates = runs.get((left[1][1], right[1][1], cutoff.isoformat()), ())
        if any(not candidate.valid_claim for candidate in candidates):
            raise RuntimeError("Matching published run has inconsistent lineage")
        sources = _gold_pair_sources_from_runs(candidate.metadata for candidate in candidates)
        if sources is None:
            raise RuntimeError(f"No consistent Gold source lineage for {cutoff}")
        source, legacy_by_k = sources
        verified = [
            _verify_gold(root, policy, k, cutoff, base, manifest, source, legacy_by_k.get(str(k)))
            for k, (base, manifest) in zip(_KS, (left, right), strict=True)
        ]
        _verify_lineage(candidates, [summary for summary, _ in verified])
        for k, row, (summary, history) in zip(_KS, pair, verified, strict=True):
            epoch, reference, reference_history = references[k]
            overlay = map_retrospective_identity(
                summary,
                epoch,
                reference,
                current_inference=history,
                reference_inference=reference_history,
            )
            _check_overlay_keys(overlay)
            annotation = canonical_json(overlay).decode("utf-8")
            if row.overlay is not None and not _same_overlay(row.overlay, annotation):
                raise RuntimeError(f"K{k} {row.as_of.date()} already has a different overlay")
            change = _Change(
                k,
                row.id,
                row.as_of.isoformat(),
                row.published_at.isoformat(),
                row.xmin,
                _sha(row.base),
                row.overlay,
                annotation,
            )
            changes.append(change)
            if archive is not None:
                _write_record(archive, {"row": asdict(change), "base_payload": row.base})
        now = monotonic()
        if now >= next_report:
            _LOGGER.info("Verified pairs=%d elapsed_seconds=%.0f", pair_count, now - started)
            next_report = now + _PROGRESS_INTERVAL_SECONDS
    _LOGGER.info("Verification complete pairs=%d", len(changes) // len(_KS))
    return header, changes


def _plan_sha(header: dict[str, Any], changes: list[_Change]) -> str:
    digest = hashlib.sha256(canonical_json(header) + b"\n")
    for change in changes:
        # Already-applied assignments leave the operator's plan checksum stable.
        # The write transaction separately checks the exact before overlay and xmin.
        item = (
            change.k,
            change.id,
            change.as_of,
            change.published_at,
            change.base_sha256,
            change.annotation,
        )
        digest.update(canonical_json(item) + b"\n")
    return digest.hexdigest()


def _check_snapshot(
    connection: psycopg.Connection,
    schema: str,
    cohort: _Cohort,
    changes: list[_Change],
    *,
    require_xmin: bool,
    apply_xmin: str | None = None,
    archive_only: bool = False,
) -> tuple[bool, bool]:
    """Check the entire cohort against the archived before and intended after images."""
    before = after = True
    with closing(
        _cohort_pairs(connection, schema, cohort, digest_only=True, archive_only=archive_only)
    ) as pairs:
        observed = (row for pair in pairs for row in pair)
        for row, change in zip_longest(observed, changes):
            if (
                row is None
                or change is None
                or (
                    (row.id, row.as_of.isoformat(), row.published_at.isoformat(), row.base)
                    != (change.id, change.as_of, change.published_at, change.base_sha256)
                    or (require_xmin and row.xmin != change.xmin)
                )
            ):
                return False, False
            before &= row.overlay == change.before
            if change.before is not None:
                after &= row.overlay == change.before and (
                    apply_xmin is None or row.xmin == change.xmin
                )
            else:
                after &= _same_overlay(row.overlay, change.after) and (
                    apply_xmin is None or row.xmin == apply_xmin
                )
    return before, after


def _private_directory(path: Path) -> None:
    metadata = path.lstat()
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or metadata.st_uid != os.geteuid()
        or stat.S_IMODE(metadata.st_mode) != 0o700
    ):
        raise PermissionError(
            f"Archive directory must be owned by this user with mode 0700: {path}"
        )


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def _archive_writer(directory: Path) -> Iterator[tuple[Path, BinaryIO]]:
    directory.mkdir(mode=0o700, exist_ok=True)
    _private_directory(directory)
    fd, name = tempfile.mkstemp(prefix=".retrospective-", suffix=".part", dir=directory)
    staging = Path(name)
    path = directory / (staging.stem.removeprefix(".") + ".jsonl.gz")
    try:
        with os.fdopen(fd, "wb") as raw:
            with gzip.GzipFile(
                filename="", fileobj=raw, mode="wb", compresslevel=1, mtime=0
            ) as out:
                yield path, out
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(staging, path)
        for parent in (directory, directory.parent):
            _sync_directory(parent)
    except BaseException:
        staging.unlink(missing_ok=True)
        raise


@contextmanager
def _private_file(path: Path) -> Iterator[BinaryIO]:
    _private_directory(path.parent)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as raw:
        metadata = os.fstat(raw.fileno())
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or stat.S_IMODE(metadata.st_mode) != 0o600
            or metadata.st_nlink != 1
        ):
            raise PermissionError(f"Archive must be a private regular file with mode 0600: {path}")
        yield raw


def _archive_cohort(header: dict[str, Any]) -> _Cohort:
    bounds = header["cohort"]
    return _Cohort(date.fromisoformat(bounds["start"]), date.fromisoformat(bounds["end"]))


def _read_archive(
    path: Path,
    *,
    expected_sha256: str | None = None,
) -> tuple[dict[str, Any], list[_Change], str]:
    with _private_file(path) as raw:
        sha = hashlib.file_digest(raw, "sha256").hexdigest()
        if expected_sha256 is not None and sha != expected_sha256:
            raise RuntimeError("Archive checksum mismatch")
        raw.seek(0)
        with gzip.GzipFile(fileobj=raw, mode="rb") as stream:
            header = json.loads(stream.readline())
            if header.get("format") != _ARCHIVE_FORMAT:
                raise RuntimeError("Unsupported retrospective backfill archive")
            changes = []
            for line in stream:
                item = json.loads(line)
                change = _Change(**item["row"])
                if _sha(item["base_payload"]) != change.base_sha256:
                    raise RuntimeError("Archive base payload checksum mismatch")
                changes.append(change)
    authorized = _archive_cohort(header)
    for cutoff, left, right in zip_longest(authorized.dates(), changes[::2], changes[1::2]):
        if (
            cutoff is None
            or left is None
            or right is None
            or (left.k, right.k) != _KS
            or left.as_of != datetime.combine(cutoff, time.min, UTC).isoformat()
            or right.as_of != left.as_of
            or left.published_at != right.published_at
            or (left.before is None) != (right.before is None)
        ):
            raise RuntimeError("Archive has an incomplete or mismatched K4/K5 cohort")
    return header, changes, sha


def _receipt_path(archive: Path) -> Path:
    return archive.with_name(f"{archive.name}.receipt.json")


def _write_receipt(archive: Path, sha: str, apply_xid: str | None) -> Path:
    path = _receipt_path(archive)
    fd, name = tempfile.mkstemp(prefix=".receipt-", suffix=".part", dir=path.parent)
    staging = Path(name)
    try:
        with os.fdopen(fd, "wb") as raw:
            _write_record(raw, {"archive_sha256": sha, "apply_xid": apply_xid})
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(staging, path)
        _sync_directory(path.parent)
    finally:
        staging.unlink(missing_ok=True)
    return path


def _read_apply_xid(archive: Path, sha: str) -> str | None:
    with _private_file(_receipt_path(archive)) as raw:
        receipt = json.load(raw)
    if (
        not isinstance(receipt, dict)
        or set(receipt) != {"archive_sha256", "apply_xid"}
        or (receipt["archive_sha256"] != sha)
    ):
        raise RuntimeError("Recovery receipt does not match the archive checksum")
    xid = receipt["apply_xid"]
    if xid is not None and (
        not isinstance(xid, str)
        or not re.fullmatch(r"[1-9][0-9]{0,19}", xid)
        or not 3 <= int(xid) < 2**64
        or int(xid) % 2**32 < 3
    ):
        raise RuntimeError("Invalid apply transaction ID in recovery receipt")
    return xid


def _write_changes(
    connection: psycopg.Connection,
    schema: str,
    changes: list[_Change],
    *,
    rollback_xmin: str | None = None,
) -> None:
    rollback = rollback_xmin is not None
    for k in _KS:
        expression = (
            sql.SQL("payload - {field}")
            if rollback
            else sql.SQL("jsonb_set(payload, ARRAY[{field}], %s::jsonb)")
        )
        expected = (
            sql.SQL("payload -> {field} = %s::jsonb AND xmin::text = %s")
            if rollback
            else sql.SQL("NOT (payload ? {field}) AND xmin::text = %s")
        )
        query = sql.SQL(
            "UPDATE {table} SET payload = {expression} "
            "WHERE id = %s AND as_of_date = %s::timestamptz AND published_at = %s::timestamptz "
            "AND encode(sha256(convert_to((payload - {field})::text, 'UTF8')), 'hex') = %s "
            "AND {expected}"
        ).format(
            table=_table(schema, k),
            expression=expression.format(field=_OVERLAY),
            field=_OVERLAY,
            expected=expected.format(field=_OVERLAY),
        )
        for change in changes:
            if change.k != k or change.before is not None:
                continue
            guard = (change.id, change.as_of, change.published_at, change.base_sha256)
            parameters = (
                (*guard, change.annotation, rollback_xmin)
                if rollback
                else (change.annotation, *guard, change.xmin)
            )
            if connection.execute(query, parameters).rowcount != 1:
                raise RuntimeError(f"Guarded K{k} update rejected row {change.id} ({change.as_of})")


def _result(
    mode: str,
    header: dict[str, Any],
    changes: list[_Change],
    *,
    changed: bool = True,
    archive: Path | None = None,
    archive_sha256: str | None = None,
    recovery_receipt: Path | None = None,
) -> BackfillResult:
    return BackfillResult(
        mode,
        *(sum(row.k == k for row in changes) for k in _KS),
        *(sum(changed and row.k == k and row.before is None for row in changes) for k in _KS),
        _plan_sha(header, changes),
        header["cohort"]["start"],
        header["cohort"]["end"],
        str(archive) if archive is not None else None,
        archive_sha256,
        str(recovery_receipt) if recovery_receipt is not None else None,
    )


def run_retrospective_backfill(
    settings: Settings,
    *,
    start_date: date,
    end_date: date,
    apply: bool = False,
    archive_dir: Path | None = None,
    policy_path: Path | None = None,
    expected_plan_sha256: str | None = None,
) -> BackfillResult:
    """Verify the whole active cohort; only explicit apply opens a write transaction."""
    cohort = _Cohort(start_date, end_date)
    _id(settings.destination_schema)
    policy_path = policy_path or settings.identity_policy_path
    if policy_path is None:
        raise ValueError("Supply --policy or set REGIME_IDENTITY_POLICY_PATH")
    if apply and archive_dir is None:
        raise ValueError("Apply requires a private --archive-dir")
    if not apply and archive_dir is not None:
        raise ValueError("An archive directory is only used with apply")
    if expected_plan_sha256 is not None and not _SHA256.fullmatch(expected_plan_sha256):
        raise ValueError("Expected plan checksum must be a lowercase SHA256 hex digest")

    if apply:
        _LOGGER.info("Waiting for compute lock mode=apply")
    lock = compute_lock(settings.medallion_dir) if apply else _dry_run_lock(settings.medallion_dir)
    with lock, _connect(settings) as connection:
        writer = _archive_writer(archive_dir.absolute()) if archive_dir else nullcontext(None)
        with writer as archive:
            with connection.transaction():
                connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
                _configure(connection)
                header, changes = _stage(
                    connection, settings, policy_path, cohort, archive[1] if archive else None
                )
            if (
                expected_plan_sha256 is not None
                and _plan_sha(header, changes) != expected_plan_sha256
            ):
                raise RuntimeError("The verified cohort differs from the expected plan checksum")
        if archive is None:
            return _result("dry-run", header, changes)

        archive_path = archive[0]
        needs_update = any(row.before is None for row in changes)
        sha = receipt = None
        if needs_update:
            _LOGGER.info("Verifying the protected recovery archive")
            saved_header, saved_changes, sha = _read_archive(archive_path)
            if (saved_header, saved_changes) != (header, changes):
                raise RuntimeError("Durable archive differs from the verified backfill plan")
            receipt = _write_receipt(archive_path, sha, None)
        schema = settings.destination_schema
        try:
            with connection.transaction():
                _LOGGER.info("Acquiring PostgreSQL write locks for apply")
                _begin_write(connection, schema)
                if _target(connection, settings) != header["target"]:
                    raise RuntimeError("PostgreSQL destination changed after verification")
                before, _ = _check_snapshot(connection, schema, cohort, changes, require_xmin=True)
                if not before:
                    raise RuntimeError("PostgreSQL rows changed after verification")
                if sha is not None:
                    xid = connection.execute("SELECT pg_current_xact_id()::text").fetchone()[0]
                    _write_receipt(archive_path, sha, xid)
                    _LOGGER.info("Applying and checking the staged overlays")
                    _write_changes(connection, schema, changes)
                    _, after = _check_snapshot(
                        connection,
                        schema,
                        cohort,
                        changes,
                        require_xmin=False,
                        apply_xmin=str(int(xid) % 2**32),
                    )
                    if not after:
                        raise RuntimeError(
                            "PostgreSQL backfill readback differs from the archived after image"
                        )
        except BaseException as exc:
            if receipt is not None:
                _LOGGER.warning("Apply interrupted or failed. Recovery archive retained.")
                exc.add_note(f"Recovery archive: {archive_path} (SHA256 {sha})")
            raise
        finally:
            if not needs_update:
                archive_path.unlink()
        return _result(
            "apply",
            header,
            changes,
            archive=archive_path if needs_update else None,
            archive_sha256=sha,
            recovery_receipt=receipt,
        )


def rollback_retrospective_backfill(
    settings: Settings,
    archive: Path,
    *,
    archive_sha256: str,
) -> BackfillResult:
    """Remove only the overlays added by this archive if the entire target cohort still matches."""
    if not _SHA256.fullmatch(archive_sha256):
        raise ValueError("Rollback requires the recorded archive SHA256")
    schema = settings.destination_schema
    _id(schema)
    _LOGGER.info("Verifying rollback archive")
    header, changes, sha = _read_archive(archive, expected_sha256=archive_sha256)
    cohort = _archive_cohort(header)
    xid = _read_apply_xid(archive, sha)
    apply_xmin = str(int(xid) % 2**32) if xid is not None else None
    _LOGGER.info("Waiting for compute lock mode=rollback")
    with (
        compute_lock(settings.medallion_dir),
        _connect(settings) as connection,
        connection.transaction(),
    ):
        _LOGGER.info("Acquiring PostgreSQL write locks for rollback")
        _begin_write(connection, schema)
        if _target(connection, settings) != header["target"]:
            raise RuntimeError("PostgreSQL destination differs from the archive")
        before, after = _check_snapshot(
            connection,
            schema,
            cohort,
            changes,
            require_xmin=False,
            apply_xmin=apply_xmin,
            archive_only=True,
        )
        if not before:
            if not after:
                raise RuntimeError(
                    "PostgreSQL rows differ from the archived before and after images"
                )
            if (
                xid is None
                or connection.execute("SELECT pg_xact_status(%s::xid8)", (xid,)).fetchone()[0]
                != "committed"
            ):
                raise RuntimeError("Recovery receipt has no confirmed committed apply transaction")
            _LOGGER.info("Removing and checking the archived overlays")
            _write_changes(connection, schema, changes, rollback_xmin=apply_xmin)
            restored, _ = _check_snapshot(
                connection, schema, cohort, changes, require_xmin=False, archive_only=True
            )
            if not restored:
                raise RuntimeError("PostgreSQL rollback readback differs from the archive")
    return _result(
        "rollback",
        header,
        changes,
        changed=not before,
        archive=archive,
        archive_sha256=sha,
        recovery_receipt=_receipt_path(archive),
    )


@contextmanager
def _cli_logging() -> Iterator[None]:
    """Route CLI diagnostics directly to stderr during this invocation."""
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    handlers, level, propagate = _LOGGER.handlers, _LOGGER.level, _LOGGER.propagate
    disabled = _LOGGER.disabled
    try:
        _LOGGER.handlers = [handler]
        _LOGGER.setLevel(logging.INFO)
        _LOGGER.propagate = False
        _LOGGER.disabled = False
        yield
    finally:
        _LOGGER.handlers = handlers
        _LOGGER.setLevel(level)
        _LOGGER.propagate = propagate
        _LOGGER.disabled = disabled
        handler.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--apply", action="store_true", help="Archive and atomically add the overlays"
    )
    mode.add_argument("--rollback", type=Path, metavar="ARCHIVE", help="Restore an archived cohort")
    parser.add_argument(
        "--policy", type=Path, help="Checksummed registry containing both references"
    )
    parser.add_argument("--archive-dir", type=Path, help="Private directory for the apply archive")
    parser.add_argument("--start-date", type=date.fromisoformat, help="First authorized Tuesday")
    parser.add_argument("--end-date", type=date.fromisoformat, help="Last authorized Tuesday")
    parser.add_argument(
        "--expect-plan-sha256", help="Require the checksum reported by a prior dry run"
    )
    parser.add_argument(
        "--archive-sha256", help="Recorded compressed archive checksum for rollback"
    )
    args = parser.parse_args(argv)
    if args.rollback:
        if (
            not args.archive_sha256
            or args.archive_dir
            or args.policy
            or args.expect_plan_sha256
            or args.start_date
            or args.end_date
        ):
            parser.error("--rollback requires --archive-sha256 and takes no backfill options")
    else:
        if args.archive_sha256 or args.apply != (args.archive_dir is not None):
            parser.error("--apply and --archive-dir must be used together")
        if args.start_date is None or args.end_date is None:
            parser.error("--start-date and --end-date are required")
        try:
            _Cohort(args.start_date, args.end_date)
        except ValueError as exc:
            parser.error(str(exc))
    with _cli_logging():
        try:
            settings = get_settings()
            if args.rollback:
                result = rollback_retrospective_backfill(
                    settings, args.rollback, archive_sha256=args.archive_sha256
                )
            else:
                result = run_retrospective_backfill(
                    settings,
                    start_date=args.start_date,
                    end_date=args.end_date,
                    apply=args.apply,
                    policy_path=args.policy,
                    archive_dir=args.archive_dir,
                    expected_plan_sha256=args.expect_plan_sha256,
                )
        except KeyboardInterrupt:
            _LOGGER.warning("Retrospective backfill interrupted")
            return 130
        except Exception as exc:
            # PostgreSQL errors can include the full failing row in their detail.
            sqlstate = exc.sqlstate if isinstance(exc, psycopg.Error) else None
            _LOGGER.error(
                "Retrospective backfill failed error=%s sqlstate=%s",
                type(exc).__name__,
                sqlstate or "unavailable",
            )
            return 1
    print(json.dumps(asdict(result), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
