# Regime Engine — Compute-Only Backlog

Status: RE-001 through RE-011 are deployed; implementation, acceptance tests, full Tuesday backfill, and PostgreSQL/Gold population audits are complete. Sequential K4/K5 cron entries are active. RE-012 and RE-014 through RE-017 infrastructure are implemented, and the RE-018 rollout rehearsal passed. The candidate policy and labels are technically reviewed, with the user's selection of K5's 2023-11-28 anchor. The reviewed policy is configured in both production cron jobs. The first eligible production pair ran on December 8, 2026 and was verified against Gold and the effective policy.
Scope: point-in-time estimates for every Tuesday starting 2010-01-05, K=4 and K=5 with fixed local feature lists, expanding windows ending at each `available_at` cutoff, Gold medallion persistence, and PostgreSQL publication. There is no model evaluation, holdout/OOS split, feature selection, model ranking, or image generation.

## 1. Target behavior

```bash
.venv/bin/python compute_regimes.py --compute_day_of_week tue --cpus auto
```

The default command processes every Tuesday from 2010-01-05 to the latest fully closed Tuesday, for K=4 and K=5. Use `--start-date` and `--end-date` to bound the interval; `--as-of-date` runs one cutoff. An optional `--k 4|5` supports a deliberate single-K rerun. Gold is persisted per K before publication, so a retry can reuse a completed model. PostgreSQL publication for a complete K4/K5 cutoff is transactional.

- The scheduled weekday and cutoff are Tuesday in UTC. For each Tuesday, the inclusive data cutoff is Tuesday 23:59:59.999999 UTC (exclusive Wednesday 00:00 UTC).
- The macro_loader relation retains only one current value per observation/feature. Its `available_at_utc` is generated from the next weekday, not a provider release timestamp. Historical revisions cannot be reconstructed; all historical results must be labelled `retrospective_current_snapshot`, not claimed as true point-in-time vintages. The cutoff still excludes observations dated after the Tuesday.
- Use the full expanding history from `REGIME_TRAINING_START_DATE` (default `2006-01-01`) through the latest complete observation available by the cutoff. The estimate schedule starts on `2010-01-05`; the training origin is separate and included in estimate identity. There is no train/test partition. The full eligible window is used to fit the model and calculate filtered states.
- The fixed K4/K5 feature lists come only from the checked-in `data/engine_eval_feature_policy_v1.json`. The weekly executable reads that local file; it performs no remote feature selection or service lookup.
- Run K4 and K5 independently with up to all process-available CPUs (or fewer if explicitly requested). Do not rank or compare them. Keep state IDs local to each estimate; do not promise that `state_0` means the same thing in another week.
- Save Bronze source snapshots, Silver feature matrices, and complete Gold estimates before PostgreSQL publication. Weekly runs create no plots or image files.
- `--compute_missing_only` reruns the latest fully closed Tuesday only and reuses Gold when the published K4/K5 pair verifies. A full backfill always refits under a unique computation generation, preserving older Gold vintages while replacing the date-keyed PostgreSQL active pair.

## 2. Fixed local feature policy

The ordered per-K feature lists and their source provenance are pinned in [data/engine_eval_feature_policy_v1.json](data/engine_eval_feature_policy_v1.json); verify against [data/engine_eval_feature_policy_v1.sha256](data/engine_eval_feature_policy_v1.sha256). The names and order are part of each estimate identity. Any mismatch, missing feature, or hash failure stops that K and records an explicit error. Do not select features during a weekly run.

| K | Model | Fixed ordered features | Tuple SHA-256 |
|---|---|---|---|
| 4 | `gaussian_hmm_k4_full` | `vstoxx_log_level`, `vstoxx_delta_1obs`, `usd_broad_log_level`, `usd_broad_delta_20obs`, `vix_return_geom_20obs_pct` | `737d95dfe952cff0a65955f85754663227e5e120952485cb9f06b1deda7665a0` |
| 5 | `gaussian_hmm_k5_full` | `vstoxx_log_level`, `vstoxx_delta_1obs`, `move_log_return_5obs`, `usd_broad_log_level`, `vix1y_volatility_5obs` | `0897399ce7276b728362a7ecbba86200b875b4019333a3c5128b9cbf877dc134` |

The upstream selection policy recorded in the local snapshot is TRAIN-only; OOS outcomes were descriptive validation and are not used by this script. The script itself computes no OOS data or evaluation metrics.

## 3. Source, medallion, and cutoff rules

- Source PostgreSQL access is read-only. Derive only the fixed K4/K5 features on demand from the required `macro_loader.macro_raw_*` tables as `macro_reader`. The password is loaded from a protected secret file. Host and port default to `10.10.1.3:5432` with TLS disabled and remain deployment-configurable.
- Bronze stores an immutable Parquet snapshot with source identity, capture time, cutoff, `available_at` range, row counts, and SHA-256. It preserves original observation and availability timestamps and nulls.
- Silver projects the exact ordered feature list separately for K4 and K5, retains complete cases without filling or interpolation, and stores source-row mapping and coverage counts. Scaler values are computed from this cutoff's expanding window only.
- Gold stores one immutable estimate per K and cutoff, keyed by a deterministic estimate ID derived from K, cutoff, fixed feature tuple/hash, source-prefix hash, statistical config, and code revision. It contains the complete HMM fit and current filtered state data; the PostgreSQL summary references the verified Gold estimate manifest path and SHA-256.
- Each K-specific job first commits its own Gold estimate. PostgreSQL publication waits until both matching Gold estimates are present and verified, then commits both tables in one transaction. A database outage never loses a completed estimate. A checksum or identity conflict fails closed; there is no silent overwrite.

## 4. HMM calculation and stored values

Fit one Gaussian full-covariance HMM for each K on all complete rows in that estimate's expanding window. Use the pinned profile: `hmmlearn==0.3.3`, log implementation, primary seeds `[11,23,37,53,71,89,107,131]`, fallback seeds `[149,167,179,191,211,223]` when fewer than six primary starts are valid, `n_iter=1000`, `tol=1e-4`, `min_covar=1e-6`, and the documented priors. Fit the scaler on the same eligible window. Reject material likelihood regressions and limit native thread pools within each seed worker. Choose the highest finite TRAIN log-likelihood among valid deterministic starts; this selects a fit initialization, not a competing model. Require at least six valid starts across the primary and fallback sets; otherwise record an invalid estimate and do not publish it.

For each estimate, Gold must store:

- Cutoff, K, feature names/order/hash, input snapshot/prefix hashes, row counts, source timestamps, scaler means/scales, code/config hashes, start seed outcomes, winner seed, convergence and fit diagnostics.
- Training log-likelihood total and per observation; no OOS likelihood, AIC/BIC, fold scores, or cross-model ranking.
- Start probabilities, transition matrix, state means and full covariances in scaled and feature coordinates, state IDs, model/package manifest and hashes.
- Filtered state probabilities for the eligible window with timestamps; latest state probabilities, argmax state, confidence, entropy, and predictive log density.
- A versioned state-persistence summary in the single estimate summary record: HMM-implied dwell, filtered-argmax run lengths and survival with censoring, calendar-time occupancy and completed-run durations. Long observation gaps are excluded from calendar exposure. Confidence intervals state their conditional-on-decoding interpretation.
- A read-only, explicit two-estimate comparison that maps local Gaussian states by native-unit emission mean and covariance, reports all candidate distances and marks matched, unmatched, or ambiguous assignments. It does not relabel states or infer a transitive identity chain.
- Forecast probabilities, means, and total covariances for horizons 1, 2, 3, 7, 14, and 30 retained observations, with timestamps and feature order.
- Runtime, warnings, exceptions with secrets redacted, status/reason, checkpoint information, and publication receipt.

Store numeric arrays and time series as typed Parquet; nested metadata as canonical JSON; serialized model payloads as binary. Record schema/media type, byte size, and SHA-256 for each payload. Missing values require an explicit reason and are never encoded as zero. Weekly estimates store no plots, PNGs, SVGs, or other images.

## 5. PostgreSQL destination

Use **one database** named `regime_engine`, schema `regime_engine`, and two tables: `k4` and `k5` (unquoted PostgreSQL identifiers, therefore lowercase). Connect with role `regime_writer`; load its password only from a protected secret file. Host/port default to `10.10.1.3:5432`, TLS disabled, configurable for deployment. Admin-run migrations create the schema and tables, then grant schema `USAGE` and table `SELECT, INSERT, UPDATE` for date-keyed upserts to the runtime role. Migration 008 also grants `SELECT` on the two identity sequences for CLI position checks. This does not grant sequence `USAGE` or `nextval`. Never place a password in this repository, generated config, or logs.

Each active table stores one summary per UTC cutoff in `as_of_date`, `payload`, and `published_at`, with a table-local identity `id` as the primary key and a unique UTC-midnight `as_of_date`. Migration 008 places `id` last and migration 009 places it first. Republishing a date preserves its ID. Estimate identities and artifact hashes remain in Gold, and the published summary omits `estimate_id`, `record_sha256`, and `record_type` fields. Verify both Gold estimates and upsert K4/K5 in one transaction per cutoff; a failed member rolls back the pair.

## 6. Atomic implementation work

### RE-001 — CLI, configuration, and fixed feature file — implemented; full backfill verified

Deliver the single `compute_regimes.py` entry point, argument validation, UTC cutoff handling, source/destination configuration, fixed feature snapshot loading/hash validation, secret-file support, and structured logging. The repository contains no remote evaluation client or network lookup.

### RE-002 — Bronze source snapshot — implemented; full backfill verified

Deliver repeatable-read, read-only feature extraction using `available_at_utc`, deterministic as-of row selection, an immutable Parquet snapshot, and a checksummed manifest. The default computes the pinned features from raw tables. Reject a stale source for scheduled runs and make any historical override explicit.

### RE-003 — Silver projection and expanding-window planner — implemented; full backfill verified

Deliver K-specific fixed feature projection, complete-case matrices, coverage diagnostics, cutoff plan, and deterministic estimate IDs. No fill, feature selection, or held-out period.

### RE-004 — HMM fit, filtering, and forecasts — implemented; full backfill verified

Deliver separate K4/K5 fits using the pinned settings, deterministic multistart selection, forward-filtered state probabilities, latest regime, forecast arrays, and typed invalid/error outcomes. No evaluation or comparison pipeline.

### RE-005 — Gold persistence and resume — implemented; full backfill verified

Deliver typed Gold Parquet/JSON/binary payloads, manifests/hashes, atomic commits, locking, idempotent resume, and retryable publication status. Enforce zero image artifacts.

### RE-006 — PostgreSQL schema and publisher — implemented; compact schema deployed and verified

Deliver an admin-run migration for database `regime_engine`, schema `regime_engine`, tables `k4` and `k5`; transactionally publish validated Gold rows with idempotency and conflict rejection using `regime_writer`.

### RE-007 — Tuesday backfill, logs, and operations — implemented; full backfill populated

Deliver end-to-end orchestration in the single script, schedule configuration using the repository `.venv`, catch-up/retry behavior, and operator instructions. Debug logs go to `.logs`: retain 3 weeks, archive for 3 months, then delete. No model evaluation or image artifacts are generated.

### RE-008 — State persistence diagnostics and cross-estimate matching — implemented; summaries populated

Add the versioned `state_persistence` object to each Gold model summary and the same PostgreSQL summary payload. Include expected dwell from each transition diagonal, argmax run survival with left/right censoring, bootstrap uncertainty conditional on the decoded sequence, calendar-time occupancy that excludes long gaps, completed-run lengths and elapsed seconds, and the current run as a lower bound. Expose `--compare-estimates CURRENT_ID REFERENCE_ID` as a read-only command over checksum-verified Gold summaries. Require matching K and ordered feature tuples; use Gaussian Bhattacharyya distances with a global assignment and explicit ambiguous/unmatched outputs. Keep one summary payload per active date and create no state record rows.

### RE-009 — Date-keyed summary tables and sequential Tuesday schedule — implemented; backfill and schedule active

Validate and privately archive every pre-migration PostgreSQL row against checksum-verified Gold, then retain only the latest complete verified K4/K5 pair per date. Migration 007 installed `as_of_date TIMESTAMPTZ PRIMARY KEY`, `payload JSONB`, and `published_at TIMESTAMPTZ`; no estimate identity/hash/type keys are stored in active columns or payloads. Backfill all Tuesdays from 2010-01-05 through the latest fully closed Tuesday, then install two local `.venv` cron entries for Europe/Amsterdam: K4 at Tuesday 17:00 and K5 at Tuesday 17:01, each using `--cpus auto --compute_missing_only` and the shared blocking compute lock.

### RE-010 — Local summary IDs — deployed 2026-11-29

Each active table has an independent `BIGINT GENERATED ALWAYS AS IDENTITY` primary key and a unique UTC-midnight publication date. Migration 008 backfilled IDs transactionally and grants `regime_writer` sequence `SELECT` for CLI position verification, without `USAGE` or `nextval`. The database still has exactly two tables and no foreign keys. Deployment verification retained all 882 rows per table and matched the pre-migration date, payload, and publication-time digests; IDs are unique from 1 through 882 in each table.

### RE-011 — ID-first summary columns — deployed 2026-11-29

Migration 009 rebuilds K4 and K5 atomically to place `id` at physical position 1. It copies every row with its existing ID, restores the locked identity sequence states, and preserves ownership, constraints, and supported ACLs with their original grantors. The rebuild rejects metadata it cannot preserve, including logical replication membership, automatic extension dependencies, non-default index tablespaces, and grants on internal TOAST relations or identity sequence columns. The CLI verifies complete 008 and 009 installations during the rollout, including effective writer sequence privileges. Production cutover completed on 2026-11-29; both tables have the requested column order and retain 882 rows, and verification succeeded using the runtime role.

### Planned PRs — stable regime identities and English labels

RE-012 through RE-018 are implemented as described below; the first eligible prospective production pair has been verified. Separately, the user authorized retrospective labeling of the existing PostgreSQL cohort, which was completed on 2026-11-29. Keep the current compute-only pipeline, fixed per-K features, two PostgreSQL summary tables, existing local state indices, and no weekly plots. A stable identity refers to a comparable emission regime, while `state_persistence` describes dwell and occupancy; neither guarantees that a regime cannot change. K4 and K5 have separate identity namespaces. The short English labels below were initial hypotheses for review against the selected reference, not claims about ETF returns.

Candidate labels for the 2026-11-24 local states: K4: state 0 `Mid USD+`, state 1 `Mid USD-`, state 2 `Stress`, state 3 `Calm USD+`; K5: state 0 `Calm USD+`, state 1 `Calm USD-`, state 2 `High USD-`, state 3 `Stress`, state 4 `Mid USD+`. `USD+`/`USD-` mean relatively high/low USD index levels, not direction of change. An approved anchor can assign different stable IDs and labels; names must remain concise, English, interpretable, and unique within each K and policy version.

### RE-012 — PR: Robust covariance matching — implemented

**Depends on:** RE-008. Investigate the 2024-01-09 K4 covariance symmetry failure; distinguish floating-point noise from invalid inputs using a documented, scale-aware criterion before symmetric positive-definite validation. Preserve meaningful rejection and existing distance/assignment behavior.

**Acceptance:**

- [x] The recorded historical case and its two adjacent weekly comparisons complete without masking material asymmetry; characterize the actual stored differences.
- [x] Tests cover tiny near-zero covariance entries, scale differences, non-finite values, genuinely asymmetric and non-positive-definite matrices, and known matching results.
- [x] No historical data is rewritten by the comparison; matcher thresholds and any changes are documented.

The matcher accepts pair-specific roundoff up to eight float64 epsilons times the geometric mean of feature variances, while retaining the relative tolerance and positive-definite checks. The verified 2024-01-09 comparison and both adjacent weeks pass without changing Gold data.

### RE-013 — PR: Versioned reference and label policy — implemented; policy configured

**Depends on:** RE-012. Define an immutable, checksum-verified local policy and validated reference per K and epoch: reference estimate/manifest digest, ordered feature tuple and hash, reference cutoff, approval/availability timestamp, effective cutoff, matching thresholds, stable IDs, short English labels, and reviewable feature-profile evidence.

**Acceptance:**

- [x] Reject invalid hashes, wrong K or feature tuple, duplicate IDs or labels within a policy, missing fields, and a reference or approval unavailable before activation. K4 and K5 IDs cannot collide in meaning.
- [x] Resolve the applicable version by cutoff; pre-activation cutoffs have no stable identity. Adding a later policy does not change the earlier policy or its effective digest.
- [x] Labels describe measured features and do not imply bull/bear ETF returns without separate evidence. Document anchor selection, review, activation and version changes; label examples above remain provisional until reviewed.

Policy loading, validation, reference verification and review guidance are implemented. Both reviewed reference epochs are configured for the scheduled jobs, effective from the 2026-12-01 estimate.

### RE-014 — PR: Deterministic identity mapping — implemented

**Depends on:** RE-012 and RE-013. Map each local state directly to the applicable fixed reference with the existing native-coordinate Gaussian distance and global one-to-one assignment; use pinned thresholds and keep previous-week comparison as a separate diagnostic.

**Acceptance:**

- [x] Permuting local state indices preserves stable IDs, labels and associated probabilities; matches are one-to-one and deterministic across retries and execution order.
- [x] Distinguish `matched`, `ambiguous`, `unmatched`, and no applicable policy; unresolved identities and labels are null, with distances and reasons available. Never force a label or treat HMM posterior confidence as match confidence.
- [x] Gradual drift, ties, competition for an anchor, skipped weeks, changed feature tuples and invalid covariance fail or resolve explicitly; no transitive chain silently changes an identity.
- [x] State matching does not alter model parameters, local state IDs, inference values, or training.

The mapper applies pinned per-epoch thresholds and preserves local indices. Review covered ambiguous assignments, cutoff validation, and exact assignment losses at extreme thresholds.

### RE-015 — PR: Forward replay and anchor selection report — implemented

**Depends on:** RE-012 through RE-014. Provide a read-only, reproducible analysis of candidate references using saved weekly estimates and only references and policies available before each evaluated cutoff. Compare anchor choices independently per K; use current historical snapshots with their retrospective vintage disclosure. Produce numeric tables and a concise report, without creating weekly plots or changing production.

**Acceptance:**

- [x] Report date coverage, all-state and selected-state match rates, ambiguity/unmatched rates, distances, local permutations, label switches, feature-profile drift, and failures, grouped by K and period.
- [x] Include candidate/threshold provenance and hashes, deterministic inputs, the 2013-versus-2026 reference-drift case, and the previously failing K4 covariance case. Record excluded and failed pairs in denominators.
- [x] Show how proposed labels correspond to measured feature profiles; do not assert ETF returns or causal interpretation from these features. Document suggested anchor epochs, thresholds and minimum coverage for review rather than silently approving them.
- [x] Historical weekly signals use each week's own estimate, never earlier observations reclassified by a later fit; no future policy/reference leaks into a cutoff. Report that current source vintages do not reconstruct past revisions.

The prepared candidate pins the technically reviewed 2023-11-28 references. The replay reports K4 selected-state matches of 152/152; K5 has 42/47 (89.36%) in 2026 and 6/8 (75%) in the latest eight weeks, below the illustrative 90% floor. The user selected the 2023-11-28 K5 anchor; this does not make the evidence a production coverage guarantee. The policy's effective cutoff is 2026-12-02 00:00 UTC for the 2026-12-01 estimate. The selected policy has been configured in cron; future match coverage remains to be observed.

### RE-016 — PR: Persist state identity in Gold and PostgreSQL — implemented and verified in production

**Depends on:** RE-013 and RE-014. Add a versioned `state_identity` object to the single Gold summary and PostgreSQL JSONB payload. Preserve local state arrays and expose, per local state, stable ID, English label, status, distance/reason, reference and effective policy provenance; expose selected stable ID/label separately. Provide an unambiguous mapping for inference, transition and forecast arrays.

**Acceptance:**

- [x] Round-trip and validate K4/K5 mappings, null unresolved results, unique resolved IDs, selected-state consistency and policy/reference hashes; reject malformed or mismatched mappings.
- [x] Legacy summaries remain readable without the new field; inference hashes and existing local indices, observation arrays, and matrix meanings do not change. No state record rows or extra PostgreSQL tables are created.
- [x] PostgreSQL and Gold expose equivalent identity data and the pair remains atomic; preserve the existing date key, generated local integer IDs, database privileges and retry behavior.

Identity persistence and strict verified-reference handling are implemented. The configured policy supplied the reviewed labels for the first eligible production pair.

### RE-017 — PR: Orchestration, retry and identity-aware scheduling — implemented and configured

**Depends on:** RE-013, RE-014 and RE-016. Integrate the effective policy into compute, estimate and paired-run identity, Gold reuse, publication, and `--compute_missing_only`; retain existing sequential Tuesday cron commands and CPU limits.

**Acceptance:**

- [x] An activated cutoff cannot be skipped on the basis of a legacy or wrong-policy payload; unchanged model/input/policy retries are idempotent, while a changed effective policy cannot silently reuse an incompatible result.
- [x] Test K4/K5 in both execution orders, interrupted Gold-only retry, database outage and paired rollback, concurrent execution, and out-of-order backfill. Future inputs and future policies cannot change an earlier cutoff's selected policy or mapping.
- [x] DEBUG logs capture policy selection, match outcomes and errors without credentials; no images, OOS evaluation or extra state records are created by weekly jobs.

Policy-aware skip, retry, pairing and receipt recovery are implemented. Both scheduled jobs inherit the configured `REGIME_IDENTITY_POLICY_PATH`. The December 1 jobs verified the November 24 estimate. The December 8 jobs published the first eligible pair for the December 1 estimate.

### RE-018 — PR: Reviewed rollout and operational documentation — deployed and verified in production

**Depends on:** RE-015 through RE-017. Document the selected reference epochs, reviewed English labels, thresholds, coverage evidence, known limitations, and response to drift. Deploy prospectively only after replay and integration acceptance; maintain README as a sidecar reflecting deployed behavior.

**Acceptance:**

- [x] Rehearse end to end on isolated Gold/PostgreSQL data, with paired rollback, legacy-reader compatibility, permissions, cron command inspection and summary payload verification.
- [x] Document weekly per-K mapping coverage, selected-label coverage, unresolved counts and drift review; the repository operator is the maintainer and reviewer. Introduce later epochs under new policy IDs and future cutoffs without rewriting prior identities.
- [x] Document prospective labeling, separately authorized retrospective enrichment, retrospective source vintages, schema and recovery. The separately authorized retrospective enrichment adds a clearly marked PostgreSQL payload overlay without changing Gold base summaries or claiming that later reference labels were historically available.
- [x] Configure both production cron environments with `REGIME_IDENTITY_POLICY_PATH=/home/dev_engine/regime-engine/data/regime_identity_policy_v1.json`.
- [x] On 2026-11-29, verify that the latest closed Tuesday (2026-11-24) has no effective identity epoch and its active K4/K5 PostgreSQL pair matches checksum-verified Gold.
- [x] Verify the first eligible production K4/K5 pair, permissions and summary payloads. The December 1 estimate was published on December 8. The active PostgreSQL summaries match verified Gold and the policy pins, and the writer has schema `USAGE` and table `SELECT`, `INSERT` and `UPDATE` without `DELETE` on either table.

On 2026-11-29, the separately authorized retrospective backfill added `retrospective_state_identity` to all 882 existing rows in each table. Direct PostgreSQL verification found a label for each of 3,528 K4 states and 4,410 K5 states; the latest selected label is `Unknown` for 144 K4 and 132 K5 estimates. This hindsight overlay is distinct from the prospective `state_identity` used by the scheduled production pair. PR #20 was rebased into `main`; 963 tests passed with 91.32% coverage, and a full restored-copy apply and rollback succeeded. A private pre-change archive and recovery receipt are retained outside the repository.

## 7. Acceptance

- `compute_regimes.py --compute_day_of_week tue --cpus auto` refits every eligible Tuesday from 2010-01-05 through the latest fully closed Tuesday and atomically replaces the active K4/K5 pair for each date. `--compute_missing_only` restricts a run to the latest cutoff and skips only an already published pair verified against Gold.
- Both K-specific ordered feature lists match the local snapshot and tuple hashes.
- Every included observation satisfies the Tuesday cutoff. Current revised source values may be used for older observations; the persisted vintage label discloses this limitation.
- HMM fitting uses the full expanding window with no OOS/holdout split; persisted outputs include fit likelihoods, filtered regimes, and forecasts.
- Every newly written Gold and PostgreSQL estimate has exactly one top-level summary record; its nested inference and state-persistence arrays do not create separate state record types.
- State persistence reports model-implied dwell, censor-aware decoded runs, calendar-time occupancy/duration, and conditional bootstrap intervals; the explicit matching command verifies both Gold inputs and performs no fit, database access, or writes.
- The command creates no plot/image files, no candidate/model ranking, and no OOS evaluation metrics.
- Repeating the same cutoff is idempotent. Gold survives PostgreSQL outage and publication retry does not refit.
- Gold payload and PostgreSQL references pass hash/content checks; both table writes for a cutoff are atomic.
- Two `.venv` cron commands run Tuesday in Europe/Amsterdam: K4 starts at 17:00, K5 at 17:01, and the shared blocking lock serializes their computation. Both use `--cpus auto --compute_missing_only`; enable the schedule only after the active backfill and migration are complete.
- Both cron entries use the maximum CPU count available to the process, including its cgroup quota.
- A clean deployment uses the local `.venv`, local feature snapshot, and protected database secret; the job needs no external evaluation/tracking service.

## 8. Deployment evidence

Deployment and population audit completed on 2026-11-28. The installed CPython is 3.15.2; `uv pip check` reports all 24 locked packages compatible. The full suite passed 243 tests at 89.98% coverage (minimum 85%); subsequent retrospective-label verification passed 963 tests at 91.32%. The built-in read-only Gold/PostgreSQL audit verified 1,764 publications, 0 state rows, and an already-summary-only schema. `regime_engine.k4` and `regime_engine.k5` each contain 882 summary rows, from 2010-01-05 through 2026-11-24, with table-local `id` primary keys, unique UTC-midnight `as_of_date` values, and no legacy estimate identity/hash/type keys. Gold run catalogs cover all 882 dates for both K values and report no image artifacts. The source view is readable by `macro_reader`. The Tuesday schedule is active in `Europe/Amsterdam`: K4 at 17:00 and K5 at 17:01, using the repository `.venv`, `--cpus auto`, and `--compute_missing_only`; the shared blocking lock serializes compute work. DEBUG records are present in `.logs` with directory/file modes 0700/0600. A fresh `uv sync` on this host needs a C++ compiler to build `hmmlearn==0.3.3`; the compiler is not installed, while the existing `.venv` and its locked dependencies pass checks and tests. Do not claim evaluation or OOS performance from this compute-only pipeline.
