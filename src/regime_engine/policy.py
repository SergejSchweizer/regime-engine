from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FeatureSet:
    k: int
    model_id: str
    features: tuple[str, ...]
    feature_tuple_sha256: str


@dataclass(frozen=True)
class FeaturePolicy:
    source_sha256: str
    feature_sets: dict[int, FeatureSet]
    source_evaluation_id: str


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def load_feature_policy(path: Path) -> FeaturePolicy:
    raw = path.read_bytes()
    sidecar = path.with_suffix(".sha256")
    if not sidecar.is_file():
        raise FileNotFoundError(f"Feature policy checksum is missing: {sidecar}")
    expected_file_hash = sidecar.read_text(encoding="utf-8").split()[0]
    actual_file_hash = hashlib.sha256(raw).hexdigest()
    if actual_file_hash != expected_file_hash:
        raise ValueError("Feature policy file checksum does not match its sidecar")

    document = json.loads(raw)
    sets: dict[int, FeatureSet] = {}
    for raw_k, item in document["fixed_feature_sets"].items():
        k = int(raw_k)
        features = tuple(item["features"])
        tuple_hash = hashlib.sha256(canonical_json(list(features))).hexdigest()
        if tuple_hash != item["feature_tuple_sha256"]:
            raise ValueError(f"K={k} feature tuple checksum mismatch")
        sets[k] = FeatureSet(
            k=k,
            model_id=item["model_id"],
            features=features,
            feature_tuple_sha256=tuple_hash,
        )
    if set(sets) != {4, 5}:
        raise ValueError("The pinned feature policy must define exactly K=4 and K=5")
    return FeaturePolicy(
        source_sha256=actual_file_hash,
        feature_sets=sets,
        source_evaluation_id=document["source"]["evaluation_id"],
    )
