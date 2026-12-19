# Regime Engine

This repository computes weekly Tuesday Gaussian HMM estimates for K4 and K5 using expanding observation windows. The initial backfill starts on 2010-01-05 and runs through the latest fully closed Tuesday. This is a compute-only job: it does not select features, run evaluation/OOS folds, rank candidate-model performance, call MLflow, or create plots.

## Historical source semantics

The engine derives the fixed model features on demand from the [macro loader's PostgreSQL raw tables](https://github.com/SergejSchweizer/macro-loader). The tables retain one current value per observation, with `available_at_utc` generated from the next weekday. Historical revisions and actual provider release timestamps are unavailable. Every Gold summary, run record, and PostgreSQL summary records `source_vintage_mode=retrospective_current_snapshot` and an explanatory note.

For each Tuesday, the job still applies the observation timestamp and generated availability cutoff, then fits on the full eligible expanding window. The cutoff prevents observations dated after that Tuesday from entering; it cannot reconstruct what revised values were known at that time.

## Source and destination

- Read-only source: database and schema `macro_loader`, role `macro_reader`. A single repeatable-read transaction reads `macro_raw_vstoxx`, `macro_raw_usd_broad`, `macro_raw_vix`, `macro_raw_move`, and `macro_raw_vix1y` as required by the requested features.
- `MACRO_DB_RELATION=raw_features` selects the default source mode. To use an existing legacy projection, set `MACRO_DB_SCHEMA` and `MACRO_DB_RELATION` to its schema and relation names. That projection must provide `timestamp_m1`, `available_at_utc`, `feature_name`, and `value`.
- Destination: one database `regime_engine`, schema `regime_engine`, tables `k4` and `k5`, role `regime_writer`.
- Both PostgreSQL connections default to `10.10.1.3:5432` with TLS disabled.
- Passwords are read from `~/.config/regime-engine/macro_reader_password` and `~/.config/regime-engine/regime_writer_password`. Keep each file mode `0600`; credentials are not stored in the repository, `.env`, or logs.

The ordered features for each K are pinned in [data/engine_eval_feature_policy_v1.json](data/engine_eval_feature_policy_v1.json). Their hashes are checked before a run; `REGIME_FEATURE_POLICY` cannot override this repository-tracked policy.

| Raw series | Derived features |
|---|---|
| VSTOXX `indexvalue` | Natural log of positive levels and difference from the previous observation |
| Broad USD `indexvalue` | Natural log of positive levels and difference from 20 observations earlier |
| VIX `close` | Geometric return over 20 consecutive log returns, expressed as a fraction |
| MOVE `close` | Natural log of the ratio to the level five observations earlier |
| VIX1Y `close` | Sample standard deviation of five consecutive daily log returns |

Lags count observations with a raw value in their own series. Rolling calculations require the full window. The engine filters both the observation time and availability before the exclusive cutoff and retains missing results for the complete-case selection. Bronze records the source used and saves the computed feature snapshot so sequential K4 and K5 passes use the same inputs.

## Python environment

The repository uses CPython 3.15.2 as pinned by `.python-version`. `hmmlearn==0.3.3` needs a C++ compiler when building from source on CPython 3.15.

```bash
uv python install 3.15.2
sudo apt-get install build-essential
uv sync --python 3.15.2 --extra dev
.venv/bin/python --version
```

## Run and resume

The default command recomputes K4 and K5 for every Tuesday from 2010-01-05 through the latest fully closed Tuesday, even when that cutoff already has a published summary:

```bash
.venv/bin/python compute_regimes.py --compute_day_of_week tue --cpus auto
```

Use `--cpus auto` (also the CLI default) to use the CPUs available to the process, respecting affinity and the tightest parent or child cgroup quota. HMM initializations run in parallel up to the number of seeds; each worker limits native BLAS/OpenMP pools to one thread to avoid nested oversubscription. The runtime currently exposes 6 CPUs, so scheduled jobs use 6 concurrent starts.

The individual scheduled jobs use the same command with `--k 4` or `--k 5`. Each job writes its model to Gold; PostgreSQL publication waits until both matching Gold estimates are present and verified, then commits K4 and K5 together. A K4-only scheduled pass may therefore finish staging Gold without publishing; the queued K5 pass completes those paired transactions. `--start-date` and `--end-date` bound a backfill; `--as-of-date` runs one closed Tuesday. Dates must be Tuesdays and cannot be in the future. Each cutoff needs at least 504 complete observations.

Estimate identity includes the Tuesday, shared K4/K5 source-prefix hash, feature policy, code and lockfile hashes, model configuration (including the training-window start), and runtime versions. A full backfill refits every eligible cutoff and atomically replaces the active PostgreSQL pair by date. `--compute_missing_only` (also `--compute-missing-only`) processes just the latest fully closed Tuesday and skips it only when its K4/K5 date pair verifies against Gold. Identity remains in Gold. `--dry-run` performs no persistence or database writes. To retry a completed run directly from Gold, use:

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

## Stable identities and English labels

The prepared RE018 policy is `data/regime_identity_policy_v1.json`, verified by its SHA-256 sidecar. It maps each estimate's original local state IDs to a stable ID and concise English label by matching its Gaussian emission to the fixed reference for that K. K4 and K5 have separate identity namespaces. The policy uses a strict Bhattacharyya distance limit of 0.70 and a global-assignment ambiguity margin of 0.05. Labels describe measured reference features, not returns or market direction:

| K | Reference local state → stable ID → label |
|---|---|
| 4 | `state_0` → `mid_vol_high_usd` → **Mid Vol High USD**; `state_1` → `mid_vol_low_usd` → **Mid Vol Low USD**; `state_2` → `high_vol` → **High Vol**; `state_3` → `low_vol_high_usd` → **Low Vol High USD** |
| 5 | `state_0` → `low_vol_low_usd` → **Low Vol Low USD**; `state_1` → `low_vol_high_usd` → **Low Vol High USD**; `state_2` → `mid_vol_high_usd` → **Mid Vol High USD**; `state_3` → `high_vol` → **High Vol**; `state_4` → `high_vol_low_usd` → **High Vol Low USD** |

The mapping is stored in the optional `payload.state_identity.states` array in original local state order (`state_0` through `state_3` for K4 and `state_0` through `state_4` for K5). Inference, transition, and forecast arrays continue to use their original local indices. `latest_selected_local_state_id`, `latest_selected_stable_id`, and `latest_selected_label` identify the latest filtered-probability winner. An ambiguous, unmatched, or not-yet-effective identity has null stable ID and label. Matching status and distance describe identity evidence; `latest_filtered_probability` is the separate HMM probability and does not establish identity confidence. Legacy summaries without `state_identity` remain readable. Policy resolution uses the estimate cutoff, so later policies and reference estimates cannot label earlier cutoffs.

The candidate's effective cutoff is **2026-12-02 00:00 UTC** for the **2026-12-01 estimate**. The candidate uses the technically reviewed 2023-11-28 references; the user selected the 2023-11-28 K5 reference. Retrospective replay gives K4 152/152 selected-state matches; K5 gives 42/47 (89.36%) in 2026 and 6/8 (75%) in the latest eight weeks, below the illustrative 90% review floor. These are retrospective current-snapshot results, not a guarantee of prospective coverage. The production cron environment uses this policy.

Historical estimates keep their then-effective `state_identity` or lack of identity. An independently verified PostgreSQL overlay, `payload.retrospective_state_identity`, maps all local states against the reviewed reference, including estimates made before that reference was available. It records the reference and policy provenance and explicitly marks the mapping as retrospective; it is not evidence that the label was known at the estimate date. Each state has a concise English `label`; ambiguous and unmatched states use `Unknown` with a null stable ID. `latest_selected_label` gives the selected state's label. The overlay leaves the original Gold summary unchanged, and the publisher verifies or recomputes it when publishing an annotated pair.

For example, read the selected historical labels with `SELECT as_of_date, payload #>> '{retrospective_state_identity,latest_selected_label}' AS label FROM regime_engine.k4 ORDER BY as_of_date;` (use `regime_engine.k5` for K5). The full per-state mapping is in `payload->'retrospective_state_identity'->'states'`. The backfill command `PYTHONPATH=src .venv/bin/python -m regime_engine.retrospective_backfill --policy data/regime_identity_policy_v1.json --start-date 2010-01-05 --end-date 2026-11-24` defaults to a read-only verification and plan for that exact cohort; update the date range to match the actual complete cohort. Use `--help` for guarded apply and archive-based rollback options. Retain the policy, reference Gold artifacts and private backfill archive for verification and recovery.

The estimate cutoff still excludes observations after Tuesday 23:59:59.999999 UTC, but the source retains revised current values and generated availability timestamps, so historical estimates remain `retrospective_current_snapshot`, not true historical vintages. No weekly plots are generated. K4 and K5 publication remains one PostgreSQL transaction per cutoff; a failure in either member rolls back both active summaries. To roll back prospective policy activation, remove `REGIME_IDENTITY_POLICY_PATH` from both cron environments. This affects subsequent processing only.

For weekly monitoring, report selected-label coverage and unresolved state counts separately for K4 and K5. This read-only query uses no credentials in its text; connect through the protected `regime_reader` configuration or an authorized operator session:

```sql
WITH summaries AS (
    SELECT 4 AS k, as_of_date, payload FROM regime_engine.k4
    UNION ALL
    SELECT 5 AS k, as_of_date, payload FROM regime_engine.k5
), states AS (
    SELECT s.k, s.as_of_date, s.payload,
           x.state->>'status' AS status
    FROM summaries AS s
    LEFT JOIN LATERAL jsonb_array_elements(
        COALESCE(s.payload->'state_identity'->'states', '[]'::jsonb)
    ) AS x(state) ON true
)
SELECT k,
       count(DISTINCT as_of_date) AS summary_dates,
       count(DISTINCT as_of_date) FILTER (
           WHERE payload->'state_identity' ? 'latest_selected_label'
       ) AS identity_payload_dates,
       count(DISTINCT as_of_date) FILTER (
           WHERE NULLIF(payload #>> '{state_identity,latest_selected_label}', '') IS NOT NULL
       ) AS selected_label_dates,
       count(*) FILTER (WHERE status IN ('ambiguous', 'unmatched')) AS unresolved_states,
       count(*) FILTER (WHERE status = 'no_applicable_policy') AS not_yet_effective_states
FROM states
GROUP BY k
ORDER BY k;
```

Review coverage, unresolved reasons and distance/drift changes weekly. The repository operator is the maintainer and reviewer: retain counts and denominators, compare emission means and marginal standard deviations, and review a new versioned epoch before any future cutoff is changed. Check `.logs/regime-engine-k4.log` and `.logs/regime-engine-k5.log` plus paired Gold run/publication records for errors; do not put credentials in commands or logs.

## Medallion lake

The lake uses the Xetra loader's [canonical Bronze/Silver/Gold path layout](https://github.com/SergejSchweizer/xetra-loader#lake-storage-format), Parquet/Zstandard artifacts, and per-layer Parquet manifests under `_metadata/`:

- Bronze: monthly partitions for one checksum-verified source snapshot shared by the scheduled K4/K5 pair. The active pointer records which K passes completed and is cleared only after both K4 and K5 finish the full requested range, in either cron order. A completed pair pass clears it even if individual cutoffs fail, allowing the next Tuesday to fetch newer source data and retry missing estimates. A process crash before both passes complete leaves the pointer for recovery. If that pointer is older than the requested end date, the next pass refreshes the snapshot through the requested end instead of silently skipping the tail.
- Silver: annual ordered, complete-case feature matrices for each K.
- Gold: per-estimate summary records with the inference history nested in a single Parquet row, model parameters, forecasts, and serialized model/scaler files. Gold paths use `dataset_id`, `dataset_type`, `exchange`, and `symbol` partitions, following the Xetra Gold shape. The reader can also verify older timeline artifacts.

The default root is `./lake`. Set `XDL_MEDALLION_ROOT` to the Xetra loader's configured lake root when both repositories should share a physical lake. Weekly estimates create no image files. Gold artifacts are SHA-256 verified on resume.

## PostgreSQL schema

The migrations create one schema and two tables in the `regime_engine` database. For an empty installation, apply migrations 001–009 in order as the administrator who owns the database objects.

```bash
docker exec -i quant-postgres psql -U postgres -d regime_engine -v ON_ERROR_STOP=1 < migrations/001_regime_engine.sql
docker exec -i quant-postgres psql -U postgres -d regime_engine -v ON_ERROR_STOP=1 < migrations/002_record_hash_text.sql
docker exec -i quant-postgres psql -U postgres -d regime_engine -v ON_ERROR_STOP=1 < migrations/003_regime_writer_least_privilege.sql
docker exec -i quant-postgres psql -U postgres -d regime_engine -v ON_ERROR_STOP=1 < migrations/004_regime_writer_database_privileges.sql
docker exec -i quant-postgres psql -U postgres -d regime_engine -v ON_ERROR_STOP=1 < migrations/005_summary_only_publication.sql
docker exec -i quant-postgres psql -U postgres -d regime_engine -v ON_ERROR_STOP=1 < migrations/006_compact_summary_table.sql
docker exec -i quant-postgres psql -U postgres -d regime_engine -v ON_ERROR_STOP=1 < migrations/007_date_keyed_summary_tables.sql
docker exec -i quant-postgres psql -U postgres -d regime_engine -v ON_ERROR_STOP=1 < migrations/008_local_summary_ids.sql
docker exec -i quant-postgres psql -U postgres -d regime_engine -v ON_ERROR_STOP=1 < migrations/009_id_first_summary_columns.sql
```

For an existing installation with legacy or compact estimate-keyed tables, run the verified summary migration after migrations 001–004.

```bash
.venv/bin/python -m regime_engine.migration_cli                 # read-only checksum-verified preflight
.venv/bin/python -m regime_engine.migration_cli --apply          # archive, select, and atomically apply
```

The migration validates every existing K4/K5 row against checksum-verified Gold before selecting the latest complete verified pair per date. Inconsistent pairs or tied latest pairs fail closed. Its read-only PostgreSQL connection sets `statement_timeout=0` through connection startup options, scoped to that connection only, and streams large result sets; role and server settings are unchanged. Before applying, it writes and restore-verifies a private gzip JSONL snapshot of every exact pre-migration PostgreSQL row under `~/.local/share/regime-engine/postgres-archive/`, outside PostgreSQL. Gold identity and hashes remain in Gold and the private archive. The CLI applies the migration 007 layout directly. Migration 007 introduced UTC-midnight `as_of_date TIMESTAMPTZ` as the primary key alongside `payload JSONB` and `published_at TIMESTAMPTZ`.

Once both tables have the migration 007 layout, apply 008 and then 009. Migration 008 assigns IDs and leaves `id` at the end of each table. An installation already on 008 starts at 009. Migration 009 rebuilds both tables in one transaction in the order `id`, `as_of_date`, `payload`, `published_at`. It preserves the rows and IDs, each locked sequence's exact `last_value` and `is_called`, the owner, existing grants (including `regime_reader` SELECT where granted), and the primary key, date uniqueness, and summary checks.

Run 009 in a maintenance window. It holds exclusive table locks, waits up to two minutes per lock, and needs space for the replacement tables and indexes. End transactions with older snapshots before the swap and update consumers that rely on column position. The migration preserves table, sequence, composite type, and column grants, including grants on system columns and revocations from `PUBLIC`. It replays delegated grants under their original grantors. If the administrator cannot assume a grantor role, the role lacks the access needed to reissue a grant, or PostgreSQL records a different grantor, the transaction aborts.

The rebuild rejects logical replication membership, automatic extension dependencies on replaced objects, and non-default index tablespaces. It also rejects stored row-level security policies (including disabled ones), object comments, security labels, custom TOAST options or grants, and identity sequence column grants. Migration 008 expects its original column order. After upgrading, rerun 009 to verify the four physical column positions. The summary migration CLI verifies a complete 007, 008, or 009 layout and rejects mixed layouts. For identity layouts, it checks that `regime_writer` has effective sequence `SELECT` without a grant option, `USAGE`, or `UPDATE`.

Each active table has its own `id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY`. The independent sequences increment by one and can have gaps after upserts or rollbacks. IDs have no cross-table or chronological meaning, and there are no foreign keys. The `as_of_date` column remains unique and constrained to UTC midnight. The runtime `regime_writer` role has database `CONNECT`, schema `USAGE`, and table `SELECT, INSERT, UPDATE`. Migration 008 grants it `SELECT` on the two identity sequences so CLI verification can inspect their positions. `SELECT` does not grant sequence `USAGE` or `nextval`. The publisher upserts on `as_of_date`, preserving the existing ID while replacing the payload and publication timestamp. It writes K4 and K5 in one transaction per cutoff.

The database contains no archived state-row tables. Active payloads omit `estimate_id`, `estimate_ids`, `record_sha256`, and `record_type`. The nested inference keeps its count and SHA-256, with matching database integrity constraints.

## Schedule and logs

The active crontab runs Tuesdays in `Europe/Amsterdam`, with K4 scheduled at 17:00 and K5 at 17:01. Both use the repository `.venv`, `--cpus auto`, and `--compute_missing_only`; the shared blocking compute lock keeps their work sequential. Both jobs inherit the configured policy environment assignment:

```cron
CRON_TZ=Europe/Amsterdam
REGIME_ROOT=/home/dev_engine/regime-engine
REGIME_PYTHON=/home/dev_engine/regime-engine/.venv/bin/python
REGIME_IDENTITY_POLICY_PATH=/home/dev_engine/regime-engine/data/regime_identity_policy_v1.json

# Run K4 first at 17:00 local time.
0 17 * * 2 cd "$REGIME_ROOT" && "$REGIME_PYTHON" "$REGIME_ROOT/compute_regimes.py" --compute_day_of_week tue --k 4 --cpus auto --compute_missing_only >/dev/null 2>&1

# Launch K5 at 17:01; the blocking compute lock queues it until K4 finishes.
1 17 * * 2 cd "$REGIME_ROOT" && "$REGIME_PYTHON" "$REGIME_ROOT/compute_regimes.py" --compute_day_of_week tue --k 5 --cpus auto --compute_missing_only >/dev/null 2>&1
```

Each job checks the latest fully closed Tuesday and skips only when the active K4/K5 date pair verifies against Gold; otherwise the complete pair is fitted/published transactionally.

Both jobs load the configured identity policy. The first eligible production pair, with the December 1, 2026 cutoff, was published on December 8 and verified against Gold and the effective policy. The selected labels were `Mid Vol High USD` for K4 and `High Vol` for K5.

The development test suite enforces at least 85% statement coverage with `pytest-cov`.

Debug and model diagnostics are written to `.logs/regime-engine-k4.log` and `.logs/regime-engine-k5.log` for the scheduled jobs; a paired CLI run uses `.logs/regime-engine.log`. Every start maintains all three log families under a shared retention lock, including an old inactive base log. Log files rotate daily, stay uncompressed for 21 days, remain archived for 90 more days, and are then deleted. Cron stdout is discarded because run status and errors are in `.logs`.
