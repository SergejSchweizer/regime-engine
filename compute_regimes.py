from __future__ import annotations

import argparse
import json
import sys
from datetime import date

from regime_engine.config import get_settings
from regime_engine.dates import WEEKDAYS, latest_closed_weekday
from regime_engine.logging_config import configure_logging
from regime_engine.parallelism import available_cpu_count, parse_cpu_count
from regime_engine.pipeline import (
    _error_detail,
    _log_exception,
    compare_estimates,
    retry_publication,
    run_compute,
    run_tuesday_backfill,
)


def parse_tuesday_date(value: str) -> date:
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if parsed.weekday() != 1:
        raise argparse.ArgumentTypeError("must be a Tuesday")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute weekly K4/K5 regimes from available macro feature data."
    )
    parser.add_argument(
        "--compute_day_of_week",
        "--compute-day-of-week",
        choices=tuple(WEEKDAYS),
        default="tue",
        help="Weekday whose last fully closed date is used (default: tue).",
    )
    parser.add_argument(
        "--as_of_date",
        "--as-of-date",
        type=date.fromisoformat,
        help="Explicit cutoff date; overrides --compute_day_of_week.",
    )
    parser.add_argument(
        "--start-date",
        type=parse_tuesday_date,
        default=date(2010, 1, 5),
        help="First Tuesday in the point-in-time backfill (default: 2010-01-05).",
    )
    parser.add_argument(
        "--end-date",
        type=date.fromisoformat,
        help="Last Tuesday to include; defaults to the latest fully closed Tuesday.",
    )
    parser.add_argument("--k", type=int, choices=(4, 5), help="Compute only one K.")
    parser.add_argument(
        "--cpus",
        type=parse_cpu_count,
        default=available_cpu_count(),
        help="Concurrent deterministic starts (positive integer or auto; default: all available).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Fit without saving or publishing.")
    parser.add_argument(
        "--allow-stale-source",
        action="store_true",
        help="Allow an intentional historical/backfill run on stale source data.",
    )
    parser.add_argument(
        "--compute_missing_only",
        "--compute-missing-only",
        action="store_true",
        help=(
            "Compute only the latest fully closed Tuesday; skip only an already-published "
            "K4/K5 date pair verified against Gold and the effective identity policies."
        ),
    )
    parser.add_argument(
        "--retry-run-id",
        help=(
            "Republish a completed Gold estimate by run ID without reading "
            "macro_loader or refitting; the saved pair must match current cutoff policy."
        ),
    )
    parser.add_argument(
        "--compare-estimates",
        nargs=2,
        metavar=("CURRENT_ESTIMATE_ID", "REFERENCE_ESTIMATE_ID"),
        help="Match Gaussian states from two verified Gold estimates; performs no fit or write.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.cpus <= 0:
        raise SystemExit("--cpus must be a positive integer")
    if args.dry_run and args.retry_run_id:
        raise SystemExit("--dry-run and --retry-run-id cannot be used together")
    if args.compute_missing_only and (args.as_of_date or args.end_date):
        raise SystemExit(
            "--compute-missing-only cannot be combined with --as-of-date or --end-date"
        )
    if args.compute_missing_only and args.compute_day_of_week != "tue":
        raise SystemExit("The point-in-time backfill is currently defined for Tuesdays")
    if args.compute_missing_only and args.retry_run_id:
        raise SystemExit("--compute-missing-only cannot be combined with --retry-run-id")
    if args.compare_estimates and (
        args.retry_run_id
        or args.as_of_date
        or args.end_date
        or args.k
        or args.dry_run
        or args.allow_stale_source
        or args.compute_missing_only
        or args.start_date != date(2010, 1, 5)
    ):
        raise SystemExit("--compare-estimates cannot be combined with run or retry options")
    settings = get_settings()
    if args.compare_estimates:
        current_id, reference_id = args.compare_estimates
        try:
            result = compare_estimates(settings, current_id, reference_id)
        except Exception as exc:
            print(f"state matching failed: {_error_detail(exc)}", file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    log_name = f"regime-engine-k{args.k}.log" if args.k else "regime-engine.log"
    logger = configure_logging(settings.log_dir, log_name)
    as_of_date = args.as_of_date or latest_closed_weekday(args.compute_day_of_week)
    logger.info(
        "run_requested as_of_date=%s weekday=%s k=%s cpus=%d dry_run=%s last_only=%s",
        as_of_date,
        args.compute_day_of_week,
        args.k or "4,5",
        args.cpus,
        args.dry_run,
        args.compute_missing_only,
    )
    try:
        if args.retry_run_id:
            result = retry_publication(settings, args.retry_run_id, logger)
        elif args.as_of_date:
            result = run_compute(
                settings,
                args.as_of_date,
                args.cpus,
                selected_k=args.k,
                dry_run=args.dry_run,
                allow_stale_source=args.allow_stale_source,
                logger=logger,
            )
        else:
            end_date = args.end_date or as_of_date
            start_date = as_of_date if args.compute_missing_only else args.start_date
            if args.compute_day_of_week != "tue":
                raise ValueError("The point-in-time backfill is currently defined for Tuesdays")
            result = run_tuesday_backfill(
                settings,
                start_date,
                end_date,
                args.cpus,
                selected_k=args.k,
                dry_run=args.dry_run,
                allow_stale_source=args.allow_stale_source,
                last_only=args.compute_missing_only,
                logger=logger,
            )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 1 if result.get("failed_cutoffs", 0) or result.get("failures") else 0
    except Exception as exc:
        _log_exception(logger, "compute_failed as_of_date=%s", exc, as_of_date)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
