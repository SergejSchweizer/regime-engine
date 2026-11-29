import json
import math
from datetime import date
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

import regime_engine.pipeline as pipeline

_SPEC = spec_from_file_location(
    "compute_regimes", Path(__file__).resolve().parents[1] / "compute_regimes.py"
)
assert _SPEC is not None and _SPEC.loader is not None
compute_regimes = module_from_spec(_SPEC)
_SPEC.loader.exec_module(compute_regimes)


def test_start_date_accepts_tuesday_and_defaults_to_existing_tuesday(monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", ["compute_regimes"])
    assert compute_regimes.parse_args().start_date == date(2010, 1, 5)

    monkeypatch.setattr("sys.argv", ["compute_regimes", "--start-date", "2026-11-24"])
    assert compute_regimes.parse_args().start_date == date(2026, 11, 24)


def test_start_date_rejects_non_tuesday(monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", ["compute_regimes", "--start-date", "2026-11-25"])
    with pytest.raises(SystemExit):
        compute_regimes.parse_args()


@pytest.mark.parametrize("flag", ["--compute_missing_only", "--compute-missing-only"])
def test_last_only_flag_aliases(monkeypatch, flag) -> None:
    monkeypatch.setattr("sys.argv", ["compute_regimes", flag])
    assert compute_regimes.parse_args().compute_missing_only


@pytest.mark.parametrize("flag", ["--compute_last_only", "--compute-last-only"])
def test_removed_last_only_flags_are_rejected(monkeypatch, flag) -> None:
    monkeypatch.setattr("sys.argv", ["compute_regimes", flag])
    with pytest.raises(SystemExit):
        compute_regimes.parse_args()


def test_last_only_rejects_explicit_range(monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.argv", ["compute_regimes", "--compute-missing-only", "--end-date", "2026-11-24"]
    )
    with pytest.raises(SystemExit):
        compute_regimes.main()


def test_last_only_dispatches_single_latest_closed_tuesday(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("sys.argv", ["compute_regimes", "--compute-missing-only", "--cpus", "auto"])
    monkeypatch.setattr(compute_regimes, "get_settings", lambda: SimpleNamespace(log_dir=tmp_path))
    monkeypatch.setattr(
        compute_regimes, "configure_logging", lambda *_: __import__("logging").getLogger()
    )
    monkeypatch.setattr(compute_regimes, "latest_closed_weekday", lambda _: date(2026, 11, 24))
    seen = {}

    def backfill(settings, start, end, cpus, **kwargs):
        seen.update(start=start, end=end, cpus=cpus, **kwargs)
        return {"failed_cutoffs": 0, "failures": []}

    monkeypatch.setattr(compute_regimes, "run_tuesday_backfill", backfill)
    assert compute_regimes.main() == 0
    assert seen["start"] == seen["end"] == date(2026, 11, 24)
    assert seen["last_only"] is True


def test_compare_estimates_parses_an_explicit_current_reference_pair(monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["compute_regimes", "--compare-estimates", "current-id", "reference-id"],
    )

    assert compute_regimes.parse_args().compare_estimates == ["current-id", "reference-id"]


def test_compare_cli_is_read_only_and_does_not_configure_file_logging(
    monkeypatch, capsys, tmp_path
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["compute_regimes", "--compare-estimates", "current-id", "reference-id"],
    )
    monkeypatch.setattr(
        compute_regimes,
        "get_settings",
        lambda: SimpleNamespace(log_dir=tmp_path / ".logs", medallion_dir=tmp_path / "lake"),
    )
    monkeypatch.setattr(
        compute_regimes,
        "configure_logging",
        lambda *args, **kwargs: pytest.fail("comparison must not configure file logging"),
    )
    monkeypatch.setattr(
        compute_regimes,
        "compare_estimates",
        lambda settings, current, reference: {
            "current_estimate_id": current,
            "reference_estimate_id": reference,
        },
    )

    assert compute_regimes.main() == 0

    assert capsys.readouterr().out == (
        '{\n  "current_estimate_id": "current-id",\n  "reference_estimate_id": "reference-id"\n}\n'
    )
    assert not (tmp_path / ".logs").exists()


def test_compare_cli_uses_default_matcher_thresholds(monkeypatch, capsys, tmp_path) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["compute_regimes", "--compare-estimates", "current-id", "reference-id"],
    )
    monkeypatch.setattr(
        compute_regimes, "get_settings", lambda: SimpleNamespace(medallion_dir=tmp_path)
    )

    def load_summary(root, estimate_id, identity):
        assert root == tmp_path
        assert identity == {"estimate_id": estimate_id}
        mean = 0.0 if estimate_id == "reference-id" else 2.0
        return {
            "estimate_id": estimate_id,
            "k": 1,
            "feature_names": ["volatility"],
            "state_means_native": [[mean]],
            "state_covariances_native": [[[1.0]]],
        }, None

    monkeypatch.setattr(pipeline, "load_verified_model_estimate", load_summary)

    assert compute_regimes.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["schema_version"] == "regime-state-matching.v1"
    assert result["thresholds"] == {
        "eligible_distance_exclusive": math.log(2.0),
        "plausibility_loss_inclusive": 0.05,
    }
    assert result["current_states"][0]["status"] == "matched"
