from datetime import date
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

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
