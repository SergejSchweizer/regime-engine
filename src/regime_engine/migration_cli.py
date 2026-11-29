from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from .config import get_settings
from .logging_config import configure_logging
from .summary_migration import run_summary_migration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify Gold/PostgreSQL publications, archive source rows, and migrate to "
            "date-keyed active summaries."
        ),
        epilog=("Set REGIME_IDENTITY_POLICY_PATH to verify Gold estimates with active identity."),
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Archive, select verified date pairs, convert Gold, and atomically apply the cutover.",
    )
    parser.add_argument(
        "--admin-container",
        default="quant-postgres",
        help="Local PostgreSQL container used for the administrator transaction.",
    )
    return parser.parse_args()


def main() -> int:
    settings = get_settings()
    logger = configure_logging(settings.log_dir, "regime-engine-summary-migration.log")
    args = parse_args()
    try:
        summary = run_summary_migration(
            settings,
            apply=args.apply,
            admin_container=args.admin_container,
            logger=logger,
        )
        print(json.dumps(asdict(summary), indent=2, ensure_ascii=False))
        return 0
    except Exception:
        logger.exception("summary_migration_failed apply=%s", args.apply)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
