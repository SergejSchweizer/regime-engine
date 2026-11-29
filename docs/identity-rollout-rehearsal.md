# RE-018 identity rollout rehearsal

## Scope and disposition

The rehearsal uses a disposable PostgreSQL instance, a synthetic macro source
and a fresh Bronze, Silver and Gold root. It runs the existing CLI, Gaussian HMM
fits, policy resolver, checksum-verified Gold reader, PostgreSQL publisher and
identity replay. The CLI clock is injected at the schedule boundary and CLI
settings point to temporary paths and a private Unix socket. The installed
scheduler was inspected read-only. The test invokes the weekly commands in order
and the full suite exercises competing jobs and the shared compute lock.

**Production activation remains pending.** The temporary K4/K5 references,
English labels, approval times and thresholds exercise the runtime contract.
Reviewed production epochs and their coverage evidence belong in the rollout
decision record.

## Reproduce

Run from the checkout as a non-root user with the repository virtual environment
and PostgreSQL server tools (`pg_config --bindir` must locate `initdb`, `pg_ctl`
and `psql`). A skip for unavailable server tools leaves the PostgreSQL rehearsal
unverified. The test creates and stops its own server with TCP disabled,
server logs in the temporary directory and local trust confined to its private
socket directory. A temporary, mode-0600
dummy password file exercises the runtime file check. The test seeds only the
temporary macro database, applies migrations 001–009 as its local admin, and
uses `macro_reader` and `regime_writer` at runtime. External database settings
and repository dotenv loading are excluded by the test setup and command.

```bash
run_dir=$(mktemp -d /tmp/re018-test.XXXXXX) &&
env PYTHONDONTWRITEBYTECODE=1 PYTHON_DOTENV_DISABLED=1 TMPDIR="$run_dir" COVERAGE_FILE="$run_dir/.coverage" .venv/bin/python -m pytest -p no:cacheprovider --no-cov -q -s tests/test_identity_rollout_rehearsal.py
```

On the cron host, a read-only comparison of the full active crontab with the
README block found them identical.

The pytest entry point injects isolated settings and a simulated clock before
calling the CLI. Its argument vectors for the two weekly jobs and source-free
publication recovery are shown below. The retry run ID comes from the paired
Gold `run.json` in the rehearsal.

```text
K4: ["--compute_day_of_week", "tue", "--k", "4", "--cpus", "auto", "--compute_missing_only"]
K5: ["--compute_day_of_week", "tue", "--k", "5", "--cpus", "auto", "--compute_missing_only"]
Retry: ["--retry-run-id", "<rehearsal run ID>"]
```

## Rehearsal assertions

The targeted run passed both tests on CPython 3.15.2 and PostgreSQL 15.19.
The full suite passed 522 tests at 91.60% statement coverage, above the 85%
requirement. Ruff lint and format checks passed. Both pytest runs emitted
NumPy compatibility deprecation warnings from `hmmlearn`.

The rehearsal reported the following CLI exits and replay rates.

```text
Weekly CLI exits: legacy 0/0; pre-activation skips 0/0; first pair 0/1; Gold retry 0; post-retry skips 0/0; repeat retry 0
Replay K4: verified=100%, matched=100%, selected=100%
Replay K5: verified=100%, matched=60%, selected=0%
```

K4 matched 4/4 states and K5 matched 3/5. The selected K5 state stayed
unresolved. These rates describe one synthetic cutoff and exercise unresolved
output.

| Step | Observed result |
| --- | --- |
| Simulated 2026-11-17 at 17:00 and 17:01 Amsterdam time | Both jobs select the 2026-11-10 estimate date. K4 stages one Gold estimate and exits 0. K5 publishes the unlabeled pair and exits 0. |
| Install a checksummed K4/K5 policy with effective cutoff 2026-11-18 00:00 UTC | Both epochs resolve at the first eligible cutoff. The 2026-11-10 pair remains unlabeled and both last-only checks skip it while source SELECT is revoked. Its PostgreSQL rows and Gold bytes are unchanged. |
| Verify the older timeline reader | A separately seeded `filtered-state-timeline.v1` fixture loads and verifies for both K values. Reading it leaves every fixture file byte-identical. |
| Simulated 2026-11-24 at 17:00 Amsterdam time | K4 selects 2026-11-17, stages Gold and exits 0 with one pending partner cutoff and zero SQL rows for that date. |
| Simulated 2026-11-24 at 17:01 Amsterdam time | K5 reuses the K4 Bronze snapshot despite revoked source SELECT. The admin-installed test trigger sees the K4 upsert from the K5 write in the same transaction and raises. CLI exits 1. A separate runtime connection sees zero K4 and K5 rows for 2026-11-17. Both verified Gold estimates and the `publication_failed` status and receipt remain available. |
| Drop the fixture trigger and retry the exact run | Exit 0. Gold retry publishes one UTC-midnight row per K with equal publication timestamps. The JSONB agrees with verified Gold, the prior pair remains unchanged, and the failed status and receipt are archived. Both weekly checks then exit 0 and skip with source SELECT still revoked. Repeating explicit retry preserves the IDs and payloads and refreshes the shared publication timestamp. |
| Replay the first eligible pair | The replay CLI uses both anchor pins, both target pins and the persisted verification policy. It writes `replay.json`, `metrics.csv` and `report.md` outside the lake. Per-state assignments, effective digests and selected stable IDs agree with the persisted result. Gold and PostgreSQL are unchanged. |

The SQL layout is `regime_engine.k4` and `regime_engine.k5`, each with
`id`, `as_of_date`, `payload` and `published_at` in that order. The test
checks database CONNECT, schema USAGE, table SELECT/INSERT/UPDATE and
sequence SELECT for `regime_writer`. It checks absence of database CREATE
and TEMPORARY, schema CREATE, destructive and administrative table grants,
and sequence USAGE, UPDATE and SELECT grant option. IDs are table-local.
Rolled-back inserts and upserts can advance sequences.

The optional `payload.state_identity` uses `regime-state-identity.v1`.
It carries the policy digest, anchor provenance and a mapping in
`current_local_state_id` order, with stable IDs and labels for definitive
matches. `latest_selected_local_state_id`, `latest_selected_stable_id`
and `latest_selected_label` describe the latest selected state. A legacy
payload can omit the object. An unresolved mapping has null stable ID and
label. Consumers should keep indexing inference, transition and forecast
arrays by local state and use the mapping for display. Stable IDs are scoped
to K. The summary still omits the top-level keys `estimate_id`,
`estimate_ids`, `record_type` and `record_sha256`.

For example, this read-only query shows the selected state and provenance on
each side of the rehearsal date pair.

```sql
SELECT k, id, as_of_date, published_at,
       payload #>> '{state_identity,policy,effective_digest}' AS policy_digest,
       payload #>> '{state_identity,latest_selected_local_state_id}' AS local_state_id,
       payload #>> '{state_identity,latest_selected_stable_id}' AS stable_id,
       payload #>> '{state_identity,latest_selected_label}' AS label
FROM (
    SELECT 4 AS k, id, as_of_date, published_at, payload FROM regime_engine.k4
    UNION ALL
    SELECT 5 AS k, id, as_of_date, published_at, payload FROM regime_engine.k5
) AS pair
WHERE as_of_date = TIMESTAMPTZ '2026-11-17 00:00:00+00'
ORDER BY k;
```

## Activation decision and schedule

- The modeling reviewer should sign off a K4 and K5 anchor, its verified
  manifest hash and ordered feature tuple, one measured profile and English
  label per reference local state, thresholds, per-K review floors and
  forward replay evidence. Record actual availability, review and approval
  times in UTC. The sampled study used simulated timestamps and illustrated
  90% selected-state coverage as a floor. The two newer K5 anchors each
  achieved 6/8 selected matches (75%) in the 2026 sample. The sample does not
  establish coverage in intervening weeks. See [sample study](identity-replay-study/study.md)
  and [policy review](identity-policy.md).
- The deployment operator should record the decision, verify production
  anchor access and manifest pins using the job account, and confirm the
  two active rows per date remain independently recoverable from the
  retained database backup and prior Gold. Record the recoverable DB backup
  and Gold generation before the change. The identity payload uses the
  current schema.
- Publish the reviewed policy JSON and its SHA-256 sidecar at a stable,
  versioned path and configure `REGIME_IDENTITY_POLICY_PATH` consistently
  for both jobs before the first eligible scheduled pass. The checkout
  inspected on 2026-11-29 had no repository `.env`, and the active crontab
  had no policy setting. The CLI reads repository `.env` with
  `override=False`, so a job environment value takes precedence. Set the
  configuration between weekly job pairs to avoid using different epochs
  across K4 and K5. Verify the registry and reference pins before exposing
  either job to the setting. A bad checksum or reference can fail a run
  before its last-only skip check, even ahead of activation. Keep the
  installed crontab and CPU/lock behavior.
- Choose a future Wednesday 00:00 UTC effective cutoff for the corresponding
  Tuesday estimate, strictly after recorded approval. The existing Tuesday
  17:00/17:01 Amsterdam schedule runs before that evening's cutoff closes
  and processes the previous Tuesday. On 2026-11-29, the earliest illustrative
  next cutoff is Wednesday 2026-12-02 00:00 UTC for the 2026-12-01 estimate,
  first picked up by cron on 2026-12-08 at 17:00/17:01 Amsterdam time. The
  2026-12-01 cron pair selects 2026-11-24. These dates are conditional on
  completed review, approval and configuration. If any gate is missed,
  choose a later future cutoff.
- When activation is accepted, update the README as the deployed-behavior
  sidecar. Record the effective cutoff and first cron launch, policy path
  and reference to the approved evidence, the optional payload and legacy
  reader behavior, monitoring ownership and the Gold retry command.

Prospective labeling starts with the approved effective cutoff. Any deliberate
retrospective enrichment requires separate authorization, date scope, backup and
review. Both use the source's current snapshot with generated availability
timestamps, recorded as `retrospective_current_snapshot`. True historical
vintages require provider release timestamps and historical revisions.

## Operate and recover

At the first scheduled pass the operator should check the two repository log
families, the paired Gold `run.json` and `publication.json`, and both
PostgreSQL rows for the eligible date. Correlate estimate manifests with the
runtime role's active summaries and shared publication timestamp. With complete
Gold and a failed transaction, investigate PostgreSQL and retry the exact run
under the same effective policy. Retry verifies both immutable estimates and
their policy digests. When later cron has moved to a new cutoff, use the explicit
run ID for publication recovery. An incomplete pair requires a separately
approved dated compute. If commit succeeded but receipt creation failed, the
next same-date last-only check can reconcile verified PostgreSQL rows and Gold
lineage. Check the state of both before choosing between reconciliation and retry.

If activation needs to be held before publication, coordinate the job
configuration for both K values and preserve the staged artifacts. After
publication, keep the original policy bytes and reference Gold available.
Removing an effective policy can cause last-only verification to reject the
labeled pair and recompute. Pause or resume scheduled processing only as an
operator decision. A change to published rows requires an approved recovery plan
for the whole pair using the preserved backup or verified Gold and its
corresponding policy.

For each eligible date report verified-date coverage, matched state slots,
selected-state match rate, counts and reasons for ambiguous and unmatched
states, and missing or failed dates separately for K4 and K5. Use pinned
targets and a verification policy with the [replay CLI](identity-replay.md).
Keep counts and denominators, compare distances to the approved thresholds,
and review changes in native means and marginal standard deviations for matched
states alongside selected-label changes. The deployment operator collects
the evidence and escalates verification failures or coverage below the
approved floors. The modeling reviewer examines drift, revised source values,
assignment ambiguity and reference suitability. If a change is warranted,
review a new epoch and append it with a new policy ID and future effective
cutoff. Preserve the earlier schedule and its effective digests.
