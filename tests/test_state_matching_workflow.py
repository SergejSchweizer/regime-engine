from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

import regime_engine.pipeline as pipeline
import regime_engine.state_matching as state_matching


def test_compare_estimates_loads_both_verified_gold_summaries(monkeypatch, tmp_path) -> None:
    summaries = {
        "current-id": {"estimate_id": "current-id", "k": 4},
        "reference-id": {"estimate_id": "reference-id", "k": 4},
    }
    loaded_ids = []

    def load(root, estimate_id, identity):
        assert root == tmp_path
        assert identity == {"estimate_id": estimate_id}
        loaded_ids.append(estimate_id)
        return summaries[estimate_id], pd.DataFrame()

    received = []

    def compare(current, reference):
        received.extend((current, reference))
        return {"schema_version": "regime-state-matching.v1"}

    monkeypatch.setattr(pipeline, "load_verified_model_estimate", load)
    monkeypatch.setattr(state_matching, "compare_summaries", compare)

    result = pipeline.compare_estimates(
        SimpleNamespace(medallion_dir=tmp_path), "current-id", "reference-id"
    )

    assert loaded_ids == ["current-id", "reference-id"]
    assert received == [summaries["current-id"], summaries["reference-id"]]
    assert result["schema_version"] == "regime-state-matching.v1"


def test_compare_estimates_rejects_missing_or_unverified_gold(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(pipeline, "load_verified_model_estimate", lambda *args: None)

    with pytest.raises(FileNotFoundError, match="Verified Gold estimate is missing"):
        pipeline.compare_estimates(
            SimpleNamespace(medallion_dir=tmp_path), "missing-id", "reference-id"
        )
