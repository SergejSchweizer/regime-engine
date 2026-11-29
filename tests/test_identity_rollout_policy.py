from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from regime_engine.dates import exclusive_cutoff, latest_closed_weekday
from regime_engine.identity_policy import (
    IdentityPolicyRegistry,
    ReferenceEvidence,
    load_verified_gold_reference,
)

REPO = Path(__file__).resolve().parents[1]
POLICY = REPO / "data/regime_identity_policy_v1.json"
GOLD_ROOT = REPO / "lake"
REFERENCE_DATE = date(2023, 11, 28)
ESTIMATE_DATE = date(2026, 12, 1)
EFFECTIVE = datetime.fromisoformat("2026-12-02T00:00:00Z")
PUBLISHED = datetime.fromisoformat("2026-11-28T16:21:32.034891Z")
VERIFIED_BY = datetime.fromisoformat("2026-11-29T15:17:24.725578Z")
PINS = {
    4: (
        "55b19a86be9bf161b093104e7c7cfef5e68a33ce8cdab23385b1f8aa367b72a7",
        "2b9523e55622d7d39a5707441202b3c2d3c3ae85e327190c3cd7a7ece1f1d0d5",
    ),
    5: (
        "5564d38c16e1e845770f0aa4ec509d8a6a8c0fb944c3128cfa964965706a913f",
        "916cbf1c9fbc9026d0a595adf85b351b4b4c38e2f7728e1ef52579b9c8a10c70",
    ),
}
LABELS = {
    4: ("Mid Vol High USD", "Mid Vol Low USD", "High Vol", "Low Vol High USD"),
    5: ("Low Vol Low USD", "Low Vol High USD", "Mid Vol High USD", "High Vol", "High Vol Low USD"),
}
STABLE_IDS = {
    4: ("mid_vol_high_usd", "mid_vol_low_usd", "high_vol", "low_vol_high_usd"),
    5: ("low_vol_low_usd", "low_vol_high_usd", "mid_vol_high_usd", "high_vol", "high_vol_low_usd"),
}


def test_candidate_resolves_only_from_december_1_estimate_cutoff() -> None:
    def matches_captured_pin(evidence: ReferenceEvidence) -> bool:
        return PINS[evidence.k] == (evidence.estimate_id, evidence.manifest_sha256)

    registry = IdentityPolicyRegistry.load(POLICY, verifier=matches_captured_pin)
    assert set(registry.epochs_by_k) == {4, 5}
    assert exclusive_cutoff(ESTIMATE_DATE) == EFFECTIVE
    amsterdam = ZoneInfo("Europe/Amsterdam")
    prior_job = datetime(2026, 12, 1, 17, tzinfo=amsterdam)
    next_job = prior_job + timedelta(weeks=1)
    prior_week = latest_closed_weekday("tue", prior_job)
    first_week = latest_closed_weekday("tue", next_job)
    assert prior_week == date(2026, 11, 24)
    assert first_week == ESTIMATE_DATE

    for k, epochs in registry.epochs_by_k.items():
        (epoch,) = epochs
        assert epoch.namespace == f"k{k}"
        assert epoch.effective_cutoff_utc == EFFECTIVE
        assert epoch.reference_cutoff_utc == exclusive_cutoff(REFERENCE_DATE)
        assert epoch.reference_available_at_utc == VERIFIED_BY
        assert (
            epoch.reference_cutoff_utc
            < PUBLISHED
            < VERIFIED_BY
            < epoch.reviewed_at_utc
            <= epoch.approved_at_utc
            < EFFECTIVE
        )
        assert (epoch.distance_threshold, epoch.ambiguity_margin) == (0.70, 0.05)
        assert epoch.labels == LABELS[k]
        assert epoch.stable_ids == STABLE_IDS[k]
        assert registry.resolve(k, exclusive_cutoff(prior_week)) is None
        assert registry.resolve(k, EFFECTIVE - timedelta(microseconds=1)) is None
        assert registry.resolve(k, EFFECTIVE) == epoch
        assert registry.resolve(k, exclusive_cutoff(first_week)) == epoch

    k4 = registry.epochs_by_k[4][0]
    k5 = registry.epochs_by_k[5][0]
    assert k4.features != k5.features
    assert k4.effective_digest != k5.effective_digest


def test_candidate_loads_verified_local_gold_and_profiles_match() -> None:
    for estimate_id, _ in PINS.values():
        manifest = (
            GOLD_ROOT
            / "gold/_metadata/regime_engine"
            / f"estimate_id={estimate_id}"
            / "manifest.parquet"
        )
        try:
            manifest.lstat()
        except FileNotFoundError:
            pytest.skip(f"pinned Gold manifest is unavailable: {manifest}")
    summaries = {}

    def verify(evidence: ReferenceEvidence) -> bool:
        summary = load_verified_gold_reference(GOLD_ROOT, evidence)
        assert summary is not None, f"Gold verification failed for K={evidence.k}"
        summaries[evidence.k] = summary
        return True

    registry = IdentityPolicyRegistry.load(POLICY, verifier=verify)
    for k, (epoch,) in registry.epochs_by_k.items():
        summary = summaries[k]
        assert summary["as_of_date"] == REFERENCE_DATE.isoformat()
        for stable_id, means in zip(epoch.stable_ids, summary["state_means_native"], strict=True):
            profile = epoch.feature_profiles[stable_id]
            for feature, mean in zip(epoch.features, means, strict=True):
                assert f"{feature}={mean:.6f}" in profile
