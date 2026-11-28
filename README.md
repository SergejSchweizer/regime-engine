# Regime Engine

This repository computes weekly Tuesday Gaussian HMM estimates for K4 and K5 using expanding observation windows. The initial backfill starts on 2010-01-05 and runs through the latest fully closed Tuesday. This is a compute-only job: it does not select features, run evaluation/OOS folds, rank candidate-model performance, call MLflow, or create plots.

## Historical source semantics

The source is [`macro_loader.macro_features`](https://github.com/SergejSchweizer/macro-loader), which exposes one current value for each observation and feature. Its `available_at_utc` is generated from the next weekday, rather than preserved from each historical provider release. Historical revisions and their actual release timestamps are unavailable in this source. Therefore, estimates before the current snapshot are **retrospective**, not historically vintaged point-in-time estimates. Every Gold summary, run record, and PostgreSQL summary includes `source_vintage_mode=retrospective_current_snapshot` and an explanatory note.

For each Tuesday, the job still applies the observation timestamp and generated availability cutoff, then fits on the full eligible expanding window. The cutoff prevents observations dated after that Tuesday from entering; it cannot reconstruct what revised values were known at that time.

## Source and destination

- Read-only source: database `macro_loader`, relation `macro_loader.macro_features`, role `macro_reader`.
- Source columns: `timestamp_m1`, `available_at_utc`, `feature_name`, and `value`.
- Destination: one database `regime_engine`, schema `regime_engine`, tables `k4` and `k5`, role `regime_writer`.
- Both connections default to `10.10.1.3:54321` with TLS disabled.
- Passwords are read from `~/.config/regime-engine/macro_reader_password` and `~/.config/regime-engine/regime_writer_password`. Keep each file mode `0600`; credentials are not stored in the repository, `.env`, or logs.

The ordered features for each K are pinned in [data/engine_eval_feature_policy_v1.json](data/engine_eval_feature_policy_v1.json). Their hashes are checked before a run; `REGIME_FEATURE_POLICY` cannot override this repository-tracked policy.

## Python environment

The repository uses CPython 3.15.2 as pinned by `.python-version`. `hmmlearn==0.3.3` needs a C++ compiler when building from source on CPython 3.15.

```bash
uv python install 3.15.2
sudo apt-get install build-essential
uv sync --python 3.15.2 --extra dev
.venv/bin/python --version
```

## Run and resume

The default command computes K4 and K5 for every Tuesday from 2010-01-05 through the latest fully closed Tuesday:

```bash
.venv/bin/python compute_regimes.py --compute_day_of_week tue --cpus 4
```

Use `--cpus auto` (also the CLI default) to use the CPUs available to the process, respecting affinity and the tightest parent or child cgroup quota. HMM initializations run in parallel up to the number of seeds; each worker limits native BLAS/OpenMP pools to one thread to avoid nested oversubscription. The runtime currently exposes 6 CPUs, so scheduled jobs use 6 concurrent starts.

The individual scheduled jobs use the same command with `--k 4` or `--k 5`. Each job writes its model to Gold; PostgreSQL publication waits until both matching Gold estimates are present and verified, then commits K4 and K5 together. A K4-only scheduled pass may therefore finish staging Gold without publishing; the queued K5 pass completes those paired transactions. `--start-date` and `--end-date` bound a backfill; `--as-of-date` runs one closed Tuesday. Dates must be Tuesdays and cannot be in the future. Each cutoff needs at least 504 complete observations.

Estimate identity includes the Tuesday, shared K4/K5 source-prefix hash, feature policy, code and lockfile hashes, model configuration (including the training-window start), and runtime versions. A historical revision affecting only K5 therefore changes both member identities for that cutoff. Previously published IDs are skipped only after matching Gold artifacts pass checksum and identity checks; a database estimate with a missing Gold artifact fails closed and preserves the remaining files. If Gold exists but a database write failed, rerunning loads the verified Gold and retries publication. An interrupted uncommitted Gold estimate is cleaned up before refitting. `--dry-run` performs no persistence or database writes. To retry a completed run directly from Gold, use:

```bash
.venv/bin/python compute_regimes.py --retry-run-id <run_id>
```

The estimate schedule starts on 2010-01-05. Its expanding training window defaults to `REGIME_TRAINING_START_DATE=2006-01-01`, configurable in `.env`; this gives K5 a sufficiently long history for the first cutoff. Stale source data is rejected unless `--allow-stale-source` is explicitly provided. HMM fitting uses window-local standardization, primary seeds `[11, 23, 37, 53, 71, 89, 107, 131]`, a full covariance matrix, and at least six valid starts. If fewer than six primary fits pass convergence, monotonic-likelihood, covariance, and state-occupancy checks, six deterministic fallback seeds are tried. The selected initialization has the best training likelihood among valid starts.

Each estimate summary includes state-persistence diagnostics: the model-implied expected dwell in observations, decoded run counts and survival estimates, right/left censoring, and observed run durations between real timestamps. Gaps longer than four times the median sample interval split runs. Bootstrap intervals are conditional on the filtered-probability argmax sequence; they do not include uncertainty from refitting the HMM or latent-state classification. These diagnostics live inside the single Gold/PostgreSQL `summary` record alongside the full inference history; no `state` record rows are published.

Filtered state IDs remain local to each Tuesday. To compare two checksum-verified Gold estimates explicitly, use their estimate IDs:

```bash
.venv/bin/python compute_regimes.py --compare-estimates <CURRENT_ESTIMATE_ID> <REFERENCE_ESTIMATE_ID>
```

The read-only command requires equal K and the same ordered feature tuple. It matches native-unit Gaussian emissions with Bhattacharyya distance and a global assignment, and labels uncertain or distant pairs `ambiguous` or `unmatched`. It does not rewrite either estimate or claim transitive identity across a series of Tuesday fits.

## Medallion lake

The lake uses the Xetra loader's [canonical Bronze/Silver/Gold path layout](https://github.com/SergejSchweizer/xetra-loader#lake-storage-format), Parquet/Zstandard artifacts, and per-layer Parquet manifests under `_metadata/`:

- Bronze: monthly partitions for one checksum-verified source snapshot shared by the scheduled K4/K5 pair. The active pointer records which K passes completed and is cleared only after both K4 and K5 finish the full requested range, in either cron order. A completed pair pass clears it even if individual cutoffs fail, allowing the next Tuesday to fetch newer source data and retry missing estimates. A process crash before both passes complete leaves the pointer for recovery. If that pointer is older than the requested end date, the next pass refreshes the snapshot through the requested end instead of silently skipping the tail.
- Silver: annual ordered, complete-case feature matrices for each K.
- Gold: per-estimate summary records with the inference history nested in a single Parquet row, model parameters, forecasts, and serialized model/scaler files. Gold paths use `dataset_id`, `dataset_type`, `exchange`, and `symbol` partitions, following the Xetra Gold shape. The reader can also verify older timeline artifacts.

The default root is `./lake`. Set `XDL_MEDALLION_ROOT` to the Xetra loader's configured lake root when both repositories should share a physical lake. Weekly estimates create no image files. Gold artifacts are SHA-256 verified on resume.

## PostgreSQL schema

The migrations create one schema and two tables. Apply them in order using an administrator role that owns the database objects:

```bash
docker exec -i quant-postgres psql -U postgres -d regime_engine -v ON_ERROR_STOP=1 < migrations/001_regime_engine.sql
docker exec -i quant-postgres psql -U postgres -d regime_engine -v ON_ERROR_STOP=1 < migrations/002_record_hash_text.sql
docker exec -i quant-postgres psql -U postgres -d regime_engine -v ON_ERROR_STOP=1 < migrations/003_regime_writer_least_privilege.sql
docker exec -i quant-postgres psql -U postgres -d regime_engine -v ON_ERROR_STOP=1 < migrations/004_regime_writer_database_privileges.sql
docker exec -i quant-postgres psql -U postgres -d regime_engine -v ON_ERROR_STOP=1 < migrations/005_summary_only_publication.sql
docker exec -i quant-postgres psql -U postgres -d regime_engine -v ON_ERROR_STOP=1 < migrations/006_compact_summary_table.sql
```

For an existing installation with legacy state rows in the active tables, run the verified summary migration after migrations 001–004:

```bash
.venv/bin/python -m regime_engine.migration_cli                 # read-only preflight
.venv/bin/python -m regime_engine.migration_cli --apply          # Gold conversion + summary-only rows
docker exec -i quant-postgres psql -U postgres -d regime_engine -v ON_ERROR_STOP=1 < migrations/006_compact_summary_table.sql
```

The migration verifies every published K4/K5 observation against checksum-verified Gold before it writes. It keeps previous Gold manifests and timelines in the sibling `.regime-engine-archive/<lake-root-name>/summary-only-v1` directory. Before converting active legacy state rows, it writes and reads back a private gzip JSONL snapshot of the exact repeatable-read PostgreSQL rows under `~/.local/share/regime-engine/postgres-archive/`; the snapshot includes per-table row counts and source digests. It does not create PostgreSQL archive tables. If an older deployment already has a `regime_engine_archive` schema, export and restore-verify that schema outside PostgreSQL, then drop it before running the summary migration or migration 006. Migration 005 enforces summary payloads. For an existing deployment, run migration 006 after the summary migration CLI; the CLI verifies/converts Gold and summary rows but does not remove the two legacy columns. Migration 006 removes obsolete `row_index` and `observation_ts`, keys each table by `estimate_id`, checks exact table/index definitions, rejects invalid or null publication timestamps, delete triggers, and inbound foreign keys, and aborts on unknown dependencies. Existing rows retain their date, type, hash, payload, and publication time. For an empty installation, apply migrations 001–006 in order.

The admin owns the database, destination schema, and tables. The runtime `regime_writer` role receives database `CONNECT`, schema `USAGE`, and table `SELECT, INSERT`; it cannot create or alter database objects or temporary objects. Migration 004 also removes inherited `CREATE` on the `public` schema in this dedicated database. Its default transactions are writable so the granted inserts work. Each active table stores exactly one summary row per estimate with columns `estimate_id`, `as_of_date`, `record_type`, `record_sha256`, `payload`, and `published_at`; `estimate_id` is the primary key. The database contains no archived state-row tables. The inference history is nested in the summary with its observation count and SHA-256; the table constraints reject empty or inconsistent histories. K4 and K5 publication for each cutoff is one transaction and checks immutable row hashes and payloads before accepting an existing estimate. If publication needs to repair a missing K4/K5 partner, it copies the existing member's `published_at` so both rows still form one verified cutoff pair.

## Schedule and logs

Two user crontab entries run Tuesday at 17:00 Europe/Amsterdam: one for K4 and one for K5. Both call the repository `.venv` with `--cpus auto`. A shared file lock under the Medallion root queues the jobs so neither is skipped, even if different log directories are configured. The first job records an active Bronze source snapshot and stages its K estimates in Gold; the other job reuses that exact snapshot. PostgreSQL publishes each complete K4/K5 cutoff in one transaction. After both K passes finish the full range, the pointer clears even if cutoffs failed; the next scheduled run fetches a fresh source snapshot and retries missing estimates with current code/config/data hashes. Each job backfills missing or incomplete cutoffs since 2010 and skips matching estimates only when both Gold and PostgreSQL records verify.

The development test suite enforces at least 85% statement coverage with `pytest-cov`.

Debug and model diagnostics are written to `.logs/regime-engine-k4.log` and `.logs/regime-engine-k5.log` for the scheduled jobs; a paired CLI run uses `.logs/regime-engine.log`. Every start maintains all three log families under a shared retention lock, including an old inactive base log. Log files rotate daily, stay uncompressed for 21 days, remain archived for 90 more days, and are then deleted. Cron stdout is discarded because run status and errors are in `.logs`.
