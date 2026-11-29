from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg
from psycopg import sql

from .config import DatabaseSettings, read_password
from .identity_policy import IdentityPolicyRegistry, ReferenceEvidence, load_verified_gold_reference
from .medallion import (
    StateIdentityContext,
    StateIdentityExpectations,
    StateIdentityValidationError,
    _validate_inference_frame,
    content_sha256,
    inference_history,
    load_existing_estimate,
    load_verified_model_estimate,
    validate_state_identity,
)
from .retrospective_identity import map_retrospective_identity

_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]*$")
_IDENTITY_PAIR_KEY = "state_identity_effective_digests"
_RUNTIME_SCALAR_KEYS = {
    f"{name}_version": name
    for name in (
        "python",
        "numpy",
        "pandas",
        "scikit_learn",
        "scipy",
        "hmmlearn",
        "pyarrow",
        "joblib",
        "psycopg",
    )
}
RETROSPECTIVE_IDENTITY_KEY = "retrospective_state_identity"
_FORBIDDEN_PAYLOAD_FIELDS = {
    "estimate_id",
    "estimate_ids",
    "record_sha",
    "record_sha256",
    "record_type",
}


class PublishedIntegrityError(ValueError):
    """An annotated publication cannot be verified against its Gold evidence."""


class PinnedIdentityPolicyUnavailable(PublishedIntegrityError):
    """A reviewed policy required to verify an existing publication is unavailable."""


@dataclass(frozen=True)
class VerifiedIdentityPolicy:
    registry: IdentityPolicyRegistry
    references: Mapping[tuple[str, str], dict[str, Any]]
    reference_histories: Mapping[tuple[str, str], pd.DataFrame]

    @classmethod
    def load(cls, root: Path, path: Path) -> VerifiedIdentityPolicy:
        references: dict[tuple[str, str], dict[str, Any]] = {}
        histories: dict[tuple[str, str], pd.DataFrame] = {}

        def verify(evidence: ReferenceEvidence) -> bool:
            pin = evidence.estimate_id, evidence.manifest_sha256
            reference = load_verified_gold_reference(root, evidence)
            if reference is None:
                return False
            if pin in histories:
                return True
            loaded = load_verified_model_estimate(
                root,
                evidence.estimate_id,
                {
                    "estimate_id": evidence.estimate_id,
                    "gold_estimate_manifest_sha256": evidence.manifest_sha256,
                },
            )
            if loaded is None or loaded[0] != reference:
                return False
            references[pin], histories[pin] = loaded
            return True

        return cls(IdentityPolicyRegistry.load(path, verifier=verify), references, histories)

    def context(self, k: int, effective_digest: str) -> StateIdentityContext | None:
        for epoch in self.registry.epochs_by_k.get(k, ()):
            if epoch.effective_digest == effective_digest:
                return epoch, self.references[epoch.reference_estimate_id, epoch.manifest_sha256]
        return None

    def retrospective_context(self, k: int) -> StateIdentityContext:
        # Use the original reviewed anchor across successive prospective epochs.
        epochs = self.registry.epochs_by_k.get(k, ())
        if not epochs:
            raise ValueError(f"No reviewed retrospective identity policy for K={k}")
        epoch = epochs[0]
        return epoch, self.references[epoch.reference_estimate_id, epoch.manifest_sha256]

    def map_retrospective(self, summary: dict[str, Any], inference: pd.DataFrame) -> dict[str, Any]:
        epoch, reference = self.retrospective_context(summary["k"])
        return map_retrospective_identity(
            summary,
            epoch,
            reference,
            current_inference=inference,
            reference_inference=self.reference_histories[
                epoch.reference_estimate_id, epoch.manifest_sha256
            ],
        )


@dataclass(frozen=True)
class _VerifiedPublication:
    summary: dict[str, Any]
    inference: pd.DataFrame
    payload: dict[str, Any]
    overlay: dict[str, Any] | None


def _id(value: str) -> sql.Identifier:
    if not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"Unsafe PostgreSQL identifier: {value!r}")
    return sql.Identifier(value)


def make_records(
    summary: dict[str, Any],
    states: pd.DataFrame,
    as_of_date: date,
    *,
    expected_state_identity: StateIdentityExpectations | None = None,
    state_identity_context: StateIdentityContext | None = None,
) -> list[tuple[date, dict[str, Any]]]:
    if RETROSPECTIVE_IDENTITY_KEY in summary:
        raise ValueError(f"Gold must not contain {RETROSPECTIVE_IDENTITY_KEY}")
    if "record_sha" in summary:
        raise ValueError("Gold must not contain record_sha")
    inference = inference_history(states)
    _validate_inference_frame(states, summary, str(summary.get("estimate_id", "unknown")))
    if (
        summary.get("inference_sha256") != inference["sha256"]
        or summary.get("observations") != len(states)
        or (summary.get("inference") is not None and summary["inference"] != inference)
    ):
        raise RuntimeError(
            f"Publication inference differs from verified Gold: {summary['estimate_id']}"
        )
    validate_state_identity(
        summary,
        states,
        expected_state_identity=expected_state_identity,
        state_identity_context=state_identity_context,
    )
    # Estimate identity and the payload digest remain in Gold. PostgreSQL exposes
    # only the active date summary and its integrity-checked inference history.
    header = {
        **{key: value for key, value in summary.items() if key not in _FORBIDDEN_PAYLOAD_FIELDS},
        "inference": inference,
    }
    return [(as_of_date, header)]


def _canonical_json(value: Any) -> str:
    def encode(item: Any) -> str:
        if item is None:
            return "null"
        if item is True:
            return "true"
        if item is False:
            return "false"
        if isinstance(item, str):
            return json.dumps(item, ensure_ascii=False)
        if isinstance(item, (int, Decimal, float)):
            if isinstance(item, float):
                if not math.isfinite(item):
                    raise ValueError("JSON numbers must be finite")
                number = Decimal(repr(item))
            else:
                number = Decimal(item)
            if not number.is_finite():
                raise ValueError("JSON numbers must be finite")
            if number == 0:
                return "0"
            parts = number.as_tuple()
            digits = list(parts.digits)
            exponent = parts.exponent
            while digits[-1] == 0:
                digits.pop()
                exponent += 1
            coefficient = str(digits[0])
            if len(digits) > 1:
                coefficient += "." + "".join(str(digit) for digit in digits[1:])
            sign = "-" if parts.sign else ""
            return f"{sign}{coefficient}e{exponent + len(digits) - 1}"
        if isinstance(item, list):
            return "[" + ",".join(encode(nested) for nested in item) + "]"
        if isinstance(item, dict):
            return (
                "{"
                + ",".join(
                    json.dumps(key, ensure_ascii=False) + ":" + encode(item[key])
                    for key in sorted(item)
                )
                + "}"
            )
        raise TypeError(f"Unsupported JSON value: {type(item).__name__}")

    return encode(value)


def _decode_jsonb(value: Any) -> Any:
    if isinstance(value, str):
        return json.loads(value, parse_int=Decimal, parse_float=Decimal)
    return value


def _read_published_rows(
    fetch: Callable[[sql.Composed, tuple[date]], list[tuple[Any, ...]]],
    schema: str,
    as_of_date: date,
) -> dict[int, tuple[dict[str, Any], datetime]]:
    """Read both K values using the caller's repeatable-read transaction."""
    rows = {}
    for k in (4, 5):
        found = fetch(
            sql.SQL(
                "SELECT payload::text, published_at FROM {}.{} "
                "WHERE as_of_date=(%s::date::timestamp AT TIME ZONE 'UTC')"
            ).format(_id(schema), _id(f"k{k}")),
            (as_of_date,),
        )
        if not found:
            continue
        if len(found) != 1 or found[0][1] is None:
            raise RuntimeError(f"Published K={k} has an invalid date summary")
        payload = _decode_jsonb(found[0][0])
        if (
            isinstance(payload, dict)
            and RETROSPECTIVE_IDENTITY_KEY in payload
            and (_FORBIDDEN_PAYLOAD_FIELDS & payload.keys())
        ):
            raise PublishedIntegrityError(
                f"Published K={k} annotated payload contains forbidden identity fields"
            )
        if not isinstance(payload, dict) or _FORBIDDEN_PAYLOAD_FIELDS & payload.keys():
            raise RuntimeError(f"Published K={k} payload contains forbidden identity fields")
        rows[k] = (payload, found[0][1])
    return rows


def read_published_pair(
    settings: DatabaseSettings, schema: str, as_of_date: date, *, application_name: str
) -> dict[int, tuple[dict[str, Any], datetime]]:
    with psycopg.connect(
        **_connection_options(settings, application_name), autocommit=False
    ) as conn:
        conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        conn.read_only = True
        return _read_published_rows(
            lambda query, params: conn.execute(query, params).fetchall(), schema, as_of_date
        )


def _connection_options(settings: DatabaseSettings, application_name: str) -> dict[str, Any]:
    return {
        "host": settings.host,
        "port": settings.port,
        "dbname": settings.database,
        "user": settings.user,
        "password": read_password(settings.password_file),
        "sslmode": "disable",
        "connect_timeout": 10,
        "application_name": application_name,
    }


def _prospective_context(
    payload: dict[str, Any], k: int, policy: VerifiedIdentityPolicy
) -> StateIdentityContext | None:
    identity = payload.get("state_identity")
    epoch = identity.get("policy") if isinstance(identity, dict) else None
    if isinstance(epoch, dict):
        digest = epoch.get("effective_digest")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise PublishedIntegrityError(f"Published K={k} has an invalid prospective policy pin")
        context = policy.context(k, digest)
        if context is None:
            raise PinnedIdentityPolicyUnavailable(
                f"Reviewed prospective identity policy for K={k} "
                f"with digest {digest} is unavailable"
            )
        return context
    return None


def _annotated_pair(rows: Mapping[int, tuple[dict[str, Any], datetime]]) -> bool:
    annotated = {k for k, (payload, _) in rows.items() if RETROSPECTIVE_IDENTITY_KEY in payload}
    if annotated and annotated != {4, 5}:
        raise PublishedIntegrityError("Published K4/K5 pair is only partly annotated")
    return bool(annotated)


def _verify_published_payload(
    payload: dict[str, Any],
    expected: dict[str, Any],
    summary: dict[str, Any],
    inference: pd.DataFrame,
    policy: VerifiedIdentityPolicy | None,
) -> dict[str, Any] | None:
    base = {key: value for key, value in payload.items() if key != RETROSPECTIVE_IDENTITY_KEY}
    if _canonical_json(base) != _canonical_json(expected):
        raise ValueError("Published base payload differs from verified Gold")
    if RETROSPECTIVE_IDENTITY_KEY not in payload:
        return None
    if policy is None:
        raise PinnedIdentityPolicyUnavailable(
            "Retrospective identity requires the reviewed identity policy registry"
        )
    stored_overlay = payload[RETROSPECTIVE_IDENTITY_KEY]
    stored_policy = stored_overlay.get("policy") if isinstance(stored_overlay, dict) else None
    digest = stored_policy.get("effective_digest") if isinstance(stored_policy, dict) else None
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise PublishedIntegrityError("Published retrospective identity has an invalid policy pin")
    if policy.context(summary["k"], digest) is None:
        raise PinnedIdentityPolicyUnavailable(
            f"Reviewed retrospective identity policy for K={summary['k']} "
            f"with digest {digest} is unavailable"
        )
    overlay = policy.map_retrospective(summary, inference)
    if _canonical_json(payload[RETROSPECTIVE_IDENTITY_KEY]) != _canonical_json(overlay):
        raise ValueError("Published retrospective identity differs from verified Gold")
    return overlay


def _validate_run_pair_metadata(
    metadata: Mapping[str, Any],
    lineage: Mapping[str, Any],
    summaries: Sequence[Mapping[str, Any]],
) -> bool:
    """Validate the ordered identity pins and computation generation for one run."""
    if any(_IDENTITY_PAIR_KEY in item for item in (metadata, lineage, *summaries)):
        digests = []
        for summary in summaries:
            identity = summary.get("state_identity")
            policy = identity.get("policy") if isinstance(identity, dict) else None
            digests.append(policy.get("effective_digest") if isinstance(policy, dict) else None)
        if (
            lineage.get(_IDENTITY_PAIR_KEY) != digests
            or any(summary.get(_IDENTITY_PAIR_KEY) != digests for summary in summaries)
            or (_IDENTITY_PAIR_KEY in metadata and metadata[_IDENTITY_PAIR_KEY] != digests)
        ):
            return False
    key = "computation_generation"
    if any(key in item for item in (metadata, lineage, *summaries)) and (
        key not in lineage
        or any(key not in summary or summary[key] != lineage[key] for summary in summaries)
        or (key in metadata and metadata[key] != lineage[key])
    ):
        raise RuntimeError(f"Gold run {metadata.get('run_id')} has inconsistent {key}")
    return True


def _validate_run_hashes(
    metadata: Mapping[str, Any],
    summaries: Sequence[Mapping[str, Any]],
    *,
    runtime_evidence: dict[str, str] | None = None,
    code_evidence: dict[str, str] | None = None,
) -> None:
    """Check lineage; runtime_evidence accumulates claims for one selected pair."""
    lineage = metadata.get("lineage")
    if not isinstance(lineage, Mapping):
        raise RuntimeError("Gold run has invalid lineage")
    source = metadata.get("source_sha256") or lineage.get("source_sha256")
    if not source or (
        "source_sha256" in metadata
        and "source_sha256" in lineage
        and metadata["source_sha256"] != lineage["source_sha256"]
    ):
        raise RuntimeError("Gold run has inconsistent source_sha256")
    observed_versions = runtime_evidence if runtime_evidence is not None else {}
    observed_code = code_evidence if code_evidence is not None else {}

    def observe_code(value: Any) -> None:
        if value is None:
            return
        if not isinstance(value, str) or not value:
            raise RuntimeError("Gold run has invalid code_sha256")
        if "code_sha256" in observed_code and observed_code["code_sha256"] != value:
            raise RuntimeError("Gold run has inconsistent code_sha256")
        observed_code["code_sha256"] = value

    def observe(component: str, value: Any) -> None:
        if value is None:
            return
        if not isinstance(value, str):
            raise RuntimeError("Gold lineage has invalid runtime_versions")
        if component in observed_versions and observed_versions[component] != value:
            raise RuntimeError("Gold lineage has inconsistent runtime_versions")
        observed_versions[component] = value

    def observe_summary(current_versions: dict[str, str], component: str, value: Any) -> None:
        if value is None:
            return
        observe(component, value)
        current_versions[component] = value

    summary_evidence: list[dict[str, str]] = []
    for summary in summaries:
        observe_code(summary.get("code_sha256"))
        current_versions: dict[str, str] = {}
        if "runtime_versions" in summary:
            versions = summary["runtime_versions"]
            if versions is None:
                versions = {}
            if not isinstance(versions, Mapping) or any(
                not isinstance(key, str) or (value is not None and not isinstance(value, str))
                for key, value in versions.items()
            ):
                raise RuntimeError("Gold summary has invalid runtime_versions")
            for key, value in versions.items():
                observe_summary(current_versions, key, value)
        for field, component in _RUNTIME_SCALAR_KEYS.items():
            if field in summary:
                observe_summary(current_versions, component, summary[field])
        summary_evidence.append(current_versions)
        if (
            "model_config" in summary
            and summary.get("model_config_sha256") is not None
            and content_sha256(summary["model_config"]) != summary["model_config_sha256"]
        ):
            raise RuntimeError("Gold run has inconsistent model_config")
    for container in (metadata, lineage):
        for field, component in _RUNTIME_SCALAR_KEYS.items():
            if field in container:
                observe(component, container[field])
        if "runtime_versions" in container:
            declared_versions = container["runtime_versions"]
            if not isinstance(declared_versions, Mapping) or any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in declared_versions.items()
            ):
                raise RuntimeError("Gold run has invalid runtime_versions")
            for key, value in declared_versions.items():
                observe(key, value)
            for summary_versions in summary_evidence:
                if any(
                    summary_versions.get(key) != value for key, value in declared_versions.items()
                ):
                    raise RuntimeError("Gold run has inconsistent runtime_versions")
        if "model_config" in container:
            digest = content_sha256(container["model_config"])
            if container.get("model_config_sha256", digest) != digest or any(
                (
                    summary.get("model_config_sha256") is not None
                    and summary["model_config_sha256"] != digest
                )
                or ("model_config" in summary and content_sha256(summary["model_config"]) != digest)
                for summary in summaries
            ):
                raise RuntimeError("Gold run has inconsistent model_config")
        for key, value in container.items():
            if key.endswith("_sha256") and key != "source_sha256" and value is not None:
                if key == "code_sha256":
                    observe_code(value)
                    continue
                if any(key not in summary or summary[key] != value for summary in summaries):
                    raise RuntimeError(f"Gold run has inconsistent {key}")
        if "feature_tuple_sha256_by_k" in container:
            hashes = container["feature_tuple_sha256_by_k"]
            if (
                not isinstance(hashes, Mapping)
                or hashes.keys() - {"4", "5"}
                or any(
                    str(k) in hashes and hashes[str(k)] != summary.get("feature_tuple_sha256")
                    for k, summary in zip((4, 5), summaries, strict=True)
                )
            ):
                raise RuntimeError("Gold run has inconsistent feature_tuple_sha256_by_k")
    source_maps = [item.get("source_sha256_by_k", {}) for item in (metadata, lineage)]
    if any(not isinstance(item, Mapping) or item.keys() - {"4", "5"} for item in source_maps):
        raise RuntimeError("Gold run has invalid source_sha256_by_k")
    for k, summary in zip((4, 5), summaries, strict=True):
        declared = [item[str(k)] for item in source_maps if str(k) in item]
        if len(set(declared)) > 1 or (
            summary.get("source_sha256") != source and summary.get("source_sha256") not in declared
        ):
            raise RuntimeError(f"Gold run has inconsistent K={k} source_sha256")


def _receipt_pair_ids(value: Any) -> tuple[str, str] | None:
    if isinstance(value, dict) and set(value) == {"4", "5"}:
        pair = value["4"], value["5"]
        if all(isinstance(item, str) and item for item in pair) and pair[0] != pair[1]:
            return pair
    return None


@dataclass(frozen=True)
class _PublicationReceiptIndex:
    by_pair: dict[tuple[str, str], list[tuple]]
    by_claimed_run: dict[str, list[tuple]]
    run_ids_by_pair: dict[tuple[str, str], set[str]]


def _index_publication_receipts(root: Path) -> _PublicationReceiptIndex:
    """Index both receipt and run claims once for efficient pair validation."""
    catalog = root / "gold" / "_metadata" / "regime_engine"
    by_pair: dict[tuple[str, str], list[tuple]] = {}
    by_claimed_run: dict[str, list[tuple]] = {}
    run_ids_by_pair: dict[tuple[str, str], set[str]] = {}
    for path in catalog.glob("run_id=*/run.json"):
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except OSError, ValueError:
            continue
        if not isinstance(metadata, dict):
            continue
        pair = _receipt_pair_ids(metadata.get("estimate_ids"))
        if pair is not None:
            run_ids_by_pair.setdefault(pair, set()).add(path.parent.name.removeprefix("run_id="))
    for path in sorted(catalog.glob("run_id=*/publication.json")):
        original = path.read_bytes()
        try:
            receipt = json.loads(original)
        except ValueError:
            receipt = None
        if isinstance(receipt, dict) and receipt.get("status") != "published":
            continue
        run_id = path.parent.name.removeprefix("run_id=")
        run_path = path.with_name("run.json")
        try:
            metadata = json.loads(run_path.read_text(encoding="utf-8"))
        except OSError, ValueError:
            metadata = None
        receipt_pair = (
            _receipt_pair_ids(receipt.get("estimate_ids")) if isinstance(receipt, dict) else None
        )
        run_pair = (
            _receipt_pair_ids(metadata.get("estimate_ids")) if isinstance(metadata, dict) else None
        )
        record = (path, run_id, original, receipt, metadata, receipt_pair, run_pair)
        for pair in {receipt_pair, run_pair} - {None}:
            by_pair.setdefault(pair, []).append(record)
        claimed_run = receipt.get("run_id") if isinstance(receipt, dict) else None
        if isinstance(claimed_run, str):
            by_claimed_run.setdefault(claimed_run, []).append(record)
    return _PublicationReceiptIndex(by_pair, by_claimed_run, run_ids_by_pair)


def _selected_publication_receipts(
    root: Path,
    pairs: dict[tuple[str, str], str],
    *,
    receipt_index: _PublicationReceiptIndex | None = None,
) -> list[tuple[Path, str, bytes, dict[str, Any]]]:
    index = receipt_index if receipt_index is not None else _index_publication_receipts(root)
    selected = []
    seen: set[Path] = set()
    for pair, cutoff in pairs.items():
        records = list(index.by_pair.get(pair, []))
        for run_id in index.run_ids_by_pair.get(pair, set()):
            records.extend(index.by_claimed_run.get(run_id, []))
        for path, run_id, original, receipt, metadata, receipt_pair, run_pair in records:
            if path in seen:
                continue
            seen.add(path)
            if not isinstance(metadata, dict):
                raise RuntimeError(f"Published receipt {run_id} has no matching run metadata")
            if not isinstance(receipt, dict):
                raise RuntimeError(f"Published receipt {run_id} is invalid")
            if (
                metadata.get("run_id") != run_id
                or run_pair != pair
                or metadata.get("as_of_date") != cutoff
                or (receipt.get("estimate_ids") is not None and receipt_pair != pair)
                or (receipt.get("as_of_date") is not None and receipt["as_of_date"] != cutoff)
                or (receipt.get("run_id") is not None and receipt["run_id"] != run_id)
            ):
                raise RuntimeError(f"Published receipt {run_id} contradicts its run or active pair")
            selected.append((path, run_id, original, receipt))
    return selected


def _validate_matching_run_candidates(
    root: Path,
    as_of_date: date,
    ids: dict[str, str],
    summaries: list[dict[str, Any]],
    identity_digests: list[str | None] | None,
    target_run_id: str | None,
    *,
    require_match: bool = True,
) -> None:
    """Validate every run that claims this pair before changing any run evidence."""
    catalog = root / "gold" / "_metadata" / "regime_engine"
    matching_runs = []
    runtime_evidence: dict[str, str] = {}
    code_evidence: dict[str, str] = {}
    for path in catalog.glob("run_id=*/run.json"):
        try:
            candidate = json.loads(path.read_text(encoding="utf-8"))
        except OSError, ValueError:
            continue
        if (
            not isinstance(candidate, dict)
            or candidate.get("as_of_date") != as_of_date.isoformat()
            or candidate.get("estimate_ids") != ids
        ):
            continue
        candidate_lineage = candidate.get("lineage")
        completed = candidate.get("completed_ks", list((4, 5)))
        if (
            candidate.get("run_id") != path.parent.name.removeprefix("run_id=")
            or not isinstance(candidate_lineage, dict)
            or candidate_lineage.get("estimate_ids", ids) != ids
            or candidate_lineage.get(_IDENTITY_PAIR_KEY) != identity_digests
            or not isinstance(completed, list)
            or any(type(k) is not int or k not in (4, 5) for k in completed)
            or len(completed) != len(set(completed))
            or (set(completed) != set((4, 5)) and candidate.get("run_id") != target_run_id)
        ):
            raise RuntimeError("Matching published run has inconsistent lineage")
        _validate_run_hashes(
            candidate, summaries, runtime_evidence=runtime_evidence, code_evidence=code_evidence
        )
        if not _validate_run_pair_metadata(candidate, candidate_lineage, summaries):
            raise RuntimeError("Matching published run has inconsistent identity lineage")
        matching_runs.append(candidate)
    if not matching_runs and not require_match:
        return
    if _gold_pair_sources_from_runs(matching_runs) is None:
        raise RuntimeError("Matching published runs have no verified source lineage")


def _gold_pair_run_candidates(medallion_dir: Path) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Read complete candidate run records regardless of publication receipts."""
    catalog = medallion_dir / "gold" / "_metadata" / "regime_engine"
    for path in catalog.glob("run_id=*/run.json"):
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except OSError, ValueError:
            continue
        if not isinstance(metadata, dict):
            continue
        ids = metadata.get("estimate_ids")
        lineage = metadata.get("lineage")
        completed = metadata.get("completed_ks", [4, 5])
        if (
            metadata.get("run_id") != path.parent.name.removeprefix("run_id=")
            or not isinstance(ids, dict)
            or set(ids) != {"4", "5"}
            or not all(isinstance(value, str) for value in ids.values())
            or not isinstance(lineage, dict)
            or lineage.get("estimate_ids", ids) != ids
            or not isinstance(metadata.get("as_of_date"), str)
            or not isinstance(completed, list)
            or not (4 in completed and 5 in completed and all(k in (4, 5) for k in completed))
        ):
            continue
        yield path, metadata


def _matching_gold_pair_runs(
    medallion_dir: Path, expected_ids: dict[str, str], as_of_date: date
) -> Iterator[dict[str, Any]]:
    cutoff = as_of_date.isoformat()
    for _, metadata in _gold_pair_run_candidates(medallion_dir):
        if metadata["estimate_ids"] == expected_ids and metadata["as_of_date"] == cutoff:
            yield metadata


def _has_gold_pair_lineage(
    medallion_dir: Path,
    estimate_ids: dict[int, str],
    summaries: dict[int, dict[str, Any]],
    as_of_date: date,
) -> bool:
    expected_ids = {str(k): estimate_ids[k] for k in (4, 5)}
    found_consistent = False
    runtime_evidence: dict[str, str] = {}
    code_evidence: dict[str, str] = {}
    for metadata in _matching_gold_pair_runs(medallion_dir, expected_ids, as_of_date):
        lineage = metadata["lineage"]
        _validate_run_hashes(
            metadata,
            (summaries[4], summaries[5]),
            runtime_evidence=runtime_evidence,
            code_evidence=code_evidence,
        )
        if not _validate_run_pair_metadata(metadata, lineage, (summaries[4], summaries[5])):
            continue
        source_sha = metadata.get("source_sha256") or lineage.get("source_sha256")
        if not source_sha or (
            "source_sha256" in metadata
            and "source_sha256" in lineage
            and metadata["source_sha256"] != lineage["source_sha256"]
        ):
            continue
        source_sha_by_k = lineage.get("source_sha256_by_k", {})
        consistent = True
        tuple_hashes = lineage.get("feature_tuple_sha256_by_k", {})
        for k in (4, 5):
            summary = summaries[k]
            if summary.get("as_of_date") != as_of_date.isoformat():
                consistent = False
                break
            if summary.get("source_sha256") not in (None, source_sha, source_sha_by_k.get(str(k))):
                consistent = False
                break
            if tuple_hashes.get(str(k)) not in (None, summary.get("feature_tuple_sha256")):
                consistent = False
                break
            for key in ("feature_policy_sha256", "code_sha256", "model_config_sha256"):
                declared = lineage.get(key, metadata.get(key))
                if (
                    declared is not None
                    and not (key == "code_sha256" and summary.get(key) is None)
                    and summary.get(key) != declared
                ):
                    consistent = False
                    break
            if not consistent:
                break
            declared_pair = summary.get("estimate_ids")
            if declared_pair is not None and declared_pair != expected_ids:
                consistent = False
                break
        if consistent:
            found_consistent = True
    return found_consistent


def _gold_pair_sources(
    medallion_dir: Path, estimate_ids: dict[int, str], as_of_date: date
) -> tuple[str, dict[str, str]] | None:
    """Find the shared manifest source and any legacy summary sources for a pair."""
    expected_ids = {str(k): estimate_ids[k] for k in (4, 5)}
    return _gold_pair_sources_from_runs(
        _matching_gold_pair_runs(medallion_dir, expected_ids, as_of_date)
    )


def _gold_pair_sources_from_runs(
    runs: Iterable[dict[str, Any]],
) -> tuple[str, dict[str, str]] | None:
    sources: set[tuple[str, str | None, str | None]] = set()
    for metadata in runs:
        lineage = metadata["lineage"]
        top_source = metadata.get("source_sha256")
        lineage_source = lineage.get("source_sha256")
        if top_source is not None and lineage_source is not None and top_source != lineage_source:
            raise PublishedIntegrityError("Gold run has contradictory source hashes")
        source = top_source or lineage_source
        by_k = lineage.get("source_sha256_by_k", {})
        if not isinstance(source, str) or not source or not isinstance(by_k, dict):
            continue
        if any(by_k.get(str(k)) is not None and not isinstance(by_k[str(k)], str) for k in (4, 5)):
            continue
        sources.add((source, by_k.get("4"), by_k.get("5")))
    if len(sources) > 1:
        raise PublishedIntegrityError("Gold pair has contradictory source lineage")
    if not sources:
        return None
    source, k4, k5 = sources.pop()
    return source, {str(k): value for k, value in ((4, k4), (5, k5)) if value is not None}


def has_verified_published_pair(
    settings: DatabaseSettings,
    schema: str,
    as_of_date: date,
    medallion_dir: Path,
    *,
    expected_state_identity_by_k: Mapping[int, StateIdentityExpectations] | None = None,
    state_identity_context_by_k: Mapping[int, StateIdentityContext] | None = None,
    identity_policy: VerifiedIdentityPolicy | None = None,
) -> bool:
    """Return true when both active date rows match verified Gold and any pinned digests."""
    expectations = expected_state_identity_by_k or {}
    contexts = state_identity_context_by_k or {}
    if (expectations.keys() | contexts.keys()) - {4, 5}:
        raise ValueError("state_identity expectations must be keyed by K4 or K5")
    rows = read_published_pair(
        settings, schema, as_of_date, application_name="regime-engine-last-only-check"
    )
    verify_annotated_published_pair(rows, as_of_date, medallion_dir, identity_policy)
    try:
        return (
            _verify_published_models(
                rows, as_of_date, medallion_dir, expectations, contexts, identity_policy
            )
            is not None
        )
    except PublishedIntegrityError:
        raise
    except ValueError:
        return False


def verify_annotated_published_pair(
    rows: dict[int, tuple[dict[str, Any], datetime]],
    as_of_date: date,
    medallion_dir: Path,
    identity_policy: VerifiedIdentityPolicy | None,
    *,
    require_lineage: bool = True,
    recovery_run: Mapping[str, Any] | None = None,
) -> bool:
    """Verify annotations using the reviewed epochs pinned by the publication.

    The registry must retain each retrospective and prospective epoch needed
    by the pair. Its digest covers reviewed values absent from the overlay, so
    a removed epoch cannot be reconstructed from PostgreSQL or Gold. Missing
    policy evidence stops verification before a retry or receipt repair.
    """
    if not _annotated_pair(rows):
        return False
    if identity_policy is None:
        raise PinnedIdentityPolicyUnavailable(
            "Annotated publication requires the reviewed identity policy"
        )
    contexts = {
        k: context
        for k, (payload, _) in rows.items()
        if (context := _prospective_context(payload, k, identity_policy)) is not None
    }
    try:
        verified = _verify_published_models(
            rows,
            as_of_date,
            medallion_dir,
            {},
            contexts,
            identity_policy,
            require_lineage=require_lineage,
            recovery_run=recovery_run,
        )
    except PinnedIdentityPolicyUnavailable:
        raise
    except (ValueError, TypeError, KeyError) as exc:
        raise PublishedIntegrityError(
            f"Annotated publication failed integrity verification: {exc}"
        ) from exc
    if verified is None:
        raise PublishedIntegrityError("Annotated publication does not match a verified Gold pair")
    return True


def _verify_published_models(
    rows: dict[int, tuple[dict[str, Any], datetime]],
    as_of_date: date,
    medallion_dir: Path,
    expectations: Mapping[int, StateIdentityExpectations],
    contexts: Mapping[int, StateIdentityContext],
    identity_policy: VerifiedIdentityPolicy | None,
    *,
    require_lineage: bool = True,
    recovery_run: Mapping[str, Any] | None = None,
) -> dict[int, _VerifiedPublication] | None:
    _annotated_pair(rows)
    if set(rows) != {4, 5} or rows[4][1] != rows[5][1]:
        return None
    verified: dict[int, str] = {}
    for k in (4, 5):
        payload = rows[k][0]
        match = re.search(r"estimate_id=([^/]+)", str(payload.get("gold_estimate_manifest_path")))
        if not match:
            return None
        verified[k] = match.group(1)
    if recovery_run is not None:
        if (
            recovery_run.get("estimate_ids") != {str(k): verified[k] for k in (4, 5)}
            or recovery_run.get("as_of_date") != as_of_date.isoformat()
            or not isinstance(recovery_run.get("lineage"), dict)
            or recovery_run["lineage"].get("estimate_ids", {str(k): verified[k] for k in (4, 5)})
            != {str(k): verified[k] for k in (4, 5)}
        ):
            return None
        sources = _gold_pair_sources_from_runs([dict(recovery_run)])
    else:
        sources = _gold_pair_sources(medallion_dir, verified, as_of_date)
    if sources is None:
        return None
    source, source_by_k = sources
    publications = {}
    for k in (4, 5):
        payload = rows[k][0]
        if payload.get("k") != k or payload.get("as_of_date") != as_of_date.isoformat():
            return None
        estimate_id = verified[k]
        context = contexts.get(k)
        load_options = {"state_identity_context": context} if context is not None else {}
        if str(k) in source_by_k:
            load_options["legacy_summary_source_sha256"] = source_by_k[str(k)]
        try:
            cached = load_existing_estimate(
                medallion_dir,
                estimate_id,
                {"estimate_id": estimate_id, "source_sha256": source},
                **load_options,
            )
        except StateIdentityValidationError:
            return None
        if cached is None:
            return None
        summary, states = cached
        if date.fromisoformat(summary["as_of_date"]) != as_of_date:
            return None
        if summary.get("estimate_ids", {str(key): verified[key] for key in (4, 5)}) != {
            str(key): verified[key] for key in (4, 5)
        }:
            return None
        [(_, expected)] = make_records(
            summary,
            states,
            as_of_date,
            expected_state_identity=expectations.get(k),
            state_identity_context=context,
        )
        overlay = _verify_published_payload(payload, expected, summary, states, identity_policy)
        publications[k] = _VerifiedPublication(summary, states, expected, overlay)
    gold_summaries = {k: publication.summary for k, publication in publications.items()}
    if recovery_run is not None:
        _validate_run_hashes(recovery_run, (gold_summaries[4], gold_summaries[5]))
        if not _validate_run_pair_metadata(
            recovery_run, recovery_run["lineage"], (gold_summaries[4], gold_summaries[5])
        ):
            return None
    if verified[4] == verified[5] or (
        require_lineage
        and recovery_run is None
        and not _has_gold_pair_lineage(medallion_dir, verified, gold_summaries, as_of_date)
    ):
        return None
    if require_lineage:
        try:
            _validate_matching_run_candidates(
                medallion_dir,
                as_of_date,
                {str(k): verified[k] for k in (4, 5)},
                [gold_summaries[k] for k in (4, 5)],
                gold_summaries[4].get(_IDENTITY_PAIR_KEY),
                recovery_run.get("run_id") if recovery_run is not None else None,
            )
        except RuntimeError as exc:
            if recovery_run is not None:
                raise
            raise PublishedIntegrityError(str(exc)) from exc
    return publications


def _carry_retrospective_identity(
    rows: dict[int, tuple[dict[str, Any], datetime]],
    as_of_date: date,
    proposed: dict[int, dict[str, Any]],
    medallion_dir: Path | None,
    identity_policy: VerifiedIdentityPolicy | None,
    contexts: Mapping[int, StateIdentityContext],
) -> dict[int, dict[str, Any]]:
    if not _annotated_pair(rows):
        if rows:
            if medallion_dir is None:
                raise PublishedIntegrityError("Existing publication requires verified Gold")
            historical_contexts = {}
            for k, (payload, _) in rows.items():
                if payload.get("state_identity") is not None and identity_policy is None:
                    raise PinnedIdentityPolicyUnavailable(
                        f"Reviewed prospective identity policy for K={k} is unavailable"
                    )
                if identity_policy is not None:
                    context = _prospective_context(payload, k, identity_policy)
                    if context is not None:
                        historical_contexts[k] = context
            try:
                active = _verify_published_models(
                    rows, as_of_date, medallion_dir, {}, historical_contexts, identity_policy
                )
            except PublishedIntegrityError:
                raise
            except ValueError as exc:
                raise PublishedIntegrityError(
                    f"Existing publication failed integrity verification: {exc}"
                ) from exc
            if active is None:
                raise PublishedIntegrityError("Existing publication does not match verified Gold")
        if identity_policy is None or any(
            not identity_policy.registry.epochs_by_k.get(k) for k in (4, 5)
        ):
            return proposed
        if medallion_dir is None:
            raise ValueError("Retrospective identity requires verified Gold")
        replacement = _verify_published_models(
            {k: (proposed[k], datetime.min.replace(tzinfo=UTC)) for k in (4, 5)},
            as_of_date,
            medallion_dir,
            {},
            contexts,
            identity_policy,
        )
        if replacement is None:
            raise ValueError("Publication does not match a verified Gold pair")
        return {
            k: {
                **proposed[k],
                RETROSPECTIVE_IDENTITY_KEY: identity_policy.map_retrospective(
                    publication.summary, publication.inference
                ),
            }
            for k, publication in replacement.items()
        }
    if medallion_dir is None or identity_policy is None:
        raise ValueError(
            "Annotated publications require verified Gold and the reviewed identity policy"
        )
    historical_contexts = {
        k: context
        for k, (payload, _) in rows.items()
        if (context := _prospective_context(payload, k, identity_policy)) is not None
    }
    verified = _verify_published_models(
        rows, as_of_date, medallion_dir, {}, historical_contexts, identity_policy
    )
    if verified is None:
        raise ValueError("Annotated publication does not match a verified Gold pair")
    if all(_canonical_json(verified[k].payload) == _canonical_json(proposed[k]) for k in (4, 5)):
        overlays = {k: verified[k].overlay for k in (4, 5)}
    else:
        replacements = _verify_published_models(
            {k: (proposed[k], rows[k][1]) for k in (4, 5)},
            as_of_date,
            medallion_dir,
            {},
            contexts,
            identity_policy,
        )
        if replacements is None:
            raise ValueError("Replacement does not match a verified Gold pair")
        overlays = {
            k: identity_policy.map_retrospective(publication.summary, publication.inference)
            for k, publication in replacements.items()
        }
    return {k: {**proposed[k], RETROSPECTIVE_IDENTITY_KEY: overlays[k]} for k in (4, 5)}


def publish_models(
    settings: DatabaseSettings,
    schema: str,
    as_of_date: date,
    models: dict[int, tuple[dict[str, Any], pd.DataFrame]],
    *,
    expected_state_identity_by_k: Mapping[int, StateIdentityExpectations] | None = None,
    state_identity_context_by_k: Mapping[int, StateIdentityContext] | None = None,
    medallion_dir: Path | None = None,
    identity_policy: VerifiedIdentityPolicy | None = None,
) -> None:
    """Publish a pair from the required verified Gold root in one transaction."""
    if set(models) != {4, 5}:
        raise ValueError("A Tuesday cutoff must publish complete K4 and K5 estimates together")
    if medallion_dir is None:
        raise ValueError("Publication requires a verified Gold root")
    expectations = expected_state_identity_by_k or {}
    contexts = state_identity_context_by_k or {}
    if (expectations.keys() | contexts.keys()) - models.keys():
        raise ValueError("state_identity expectations must be keyed by K4 or K5")
    proposed: dict[int, dict[str, Any]] = {}
    for k in sorted(models):
        summary, states = models[k]
        if summary.get("k") != k or summary.get("as_of_date") != as_of_date.isoformat():
            raise ValueError(f"K={k} summary identity does not match publication date")
        [(_, payload)] = make_records(
            summary,
            states,
            as_of_date,
            expected_state_identity=expectations.get(k),
            state_identity_context=contexts.get(k),
        )
        proposed[k] = payload
    verified = _verify_published_models(
        {k: (proposed[k], datetime.min.replace(tzinfo=UTC)) for k in (4, 5)},
        as_of_date,
        medallion_dir,
        expectations,
        contexts,
        identity_policy,
    )
    if verified is None:
        raise ValueError("Publication does not match a verified Gold pair")
    # The database generates id on insert. Republishing a date keeps its existing id.
    insert_template = sql.SQL(
        """INSERT INTO {}.{} (as_of_date, payload, published_at)
           VALUES ((%s::date::timestamp AT TIME ZONE 'UTC'),%s::jsonb,transaction_timestamp())
           ON CONFLICT (as_of_date) DO UPDATE SET
             payload=EXCLUDED.payload, published_at=EXCLUDED.published_at"""
    )
    verify_template = sql.SQL(
        "SELECT as_of_date, payload = %s::jsonb, published_at FROM {}.{} "
        "WHERE as_of_date=(%s::date::timestamp AT TIME ZONE 'UTC')"
    )
    with psycopg.connect(
        **_connection_options(settings, "regime-engine-publisher"), autocommit=False
    ) as conn:
        # An update to either row after this snapshot makes the corresponding
        # upsert fail serialization, leaving the concurrent annotations intact.
        conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        try:
            with conn.cursor() as cursor:

                def fetch(query: sql.Composed, params: tuple[date]) -> list[tuple[Any, ...]]:
                    cursor.execute(query, params)
                    return cursor.fetchall()

                rows = _read_published_rows(fetch, schema, as_of_date)
                if set(rows) == {4, 5}:
                    active_ids = []
                    for k in (4, 5):
                        match = re.search(
                            r"estimate_id=([^/]+)",
                            str(rows[k][0].get("gold_estimate_manifest_path")),
                        )
                        if match is None:
                            break
                        active_ids.append(match.group(1))
                    if len(active_ids) == 2:
                        _selected_publication_receipts(
                            medallion_dir,
                            {(active_ids[0], active_ids[1]): as_of_date.isoformat()},
                        )
                payloads = _carry_retrospective_identity(
                    rows, as_of_date, proposed, medallion_dir, identity_policy, contexts
                )
                prepared = {
                    k: json.dumps(payload, ensure_ascii=False, allow_nan=False)
                    for k, payload in payloads.items()
                }
                # Both upserts share this transaction; either both active rows
                # advance to the new Gold generation or neither one does.
                for k, payload in prepared.items():
                    insert = insert_template.format(_id(schema), _id(f"k{k}"))
                    cursor.executemany(insert, [(as_of_date, payload)])
                observed_publication_times = []
                expected_midnight = datetime.combine(as_of_date, datetime.min.time(), UTC)
                for k in (4, 5):
                    verify = verify_template.format(_id(schema), _id(f"k{k}"))
                    cursor.execute(verify, (prepared[k], as_of_date))
                    found = cursor.fetchall()
                    if (
                        len(found) != 1
                        or found[0][0] != expected_midnight
                        or found[0][1] is not True
                        or found[0][2] is None
                    ):
                        raise RuntimeError(
                            f"PostgreSQL K={k} publication readback differs from the "
                            "verified summary"
                        )
                    observed_publication_times.append(found[0][2])
                if observed_publication_times[0] != observed_publication_times[1]:
                    raise RuntimeError("PostgreSQL K4/K5 publication timestamps differ")
            conn.commit()
        except Exception:
            conn.rollback()
            raise
