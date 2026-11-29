# Identity replay and anchor review

Run from the repository checkout with its virtual environment.

```sh
.venv/bin/python -m regime_engine.identity_replay \
  --gold-root /path/to/medallion \
  --manifest /path/to/replay-input.json \
  --output-dir /path/to/replay-output
```

The Gold root is the directory containing `gold/`. The command reads local Gold
and creates `replay.json`, `metrics.csv`, and `report.md` in the requested output
directory. Use a directory outside the medallion roots with those filenames
available. No fitting, database connection, or publication takes place.
Invalid input or an output error exits with code 2. Missing or failed weeks
are reported as data and the command exits with code 0 when it writes the report.

## Input manifest

The top-level `schema_version` is `regime-identity-replay-input.v1`. Supply the
following fields.

| Field | Contents |
| --- | --- |
| `estimates` | An array of objects with `week` (Tuesday in YYYY-MM-DD format), `k` (4 or 5), `estimate_id`, and `manifest_sha256` (64 lowercase hex characters). Use the SHA256 of the Gold estimate's `manifest.parquet`. Allow one pin per week and K. Include every scheduled reference, even if it lies outside the periods. |
| `periods` | An array of objects with unique `id`, `start`, and `end`. Bounds are inclusive Tuesdays. Every Tuesday is expected, including weeks without a pin. Overlapping periods each receive their own metrics. |
| `candidates` | An array of objects with unique `id` and an inline `policy` document containing `schema_version` and `epochs`. Use the [identity policy schema](identity-policy.md). Compare anchor choices by declaring separate candidates. Each candidate runs for the K values in its own schedule. |
| `review_floors` | An object with `date_coverage`, `all_state_match_rate`, and `selected_state_match_rate`, each a fraction in [0, 1]. These are reviewer-supplied criteria. |
| `diagnostics` | An array of optional pair overrides with `case`, `candidate`, `k`, `week`, and `reference_week`. Supply an empty array to use automatic selection. |
| `verification_policy` | Optional identity policy document for identities already persisted in Gold. Supply the actual policy schedule used for those estimates, independently of the candidate schedules. Pin every reference needed by its epochs in `estimates`. |

For example, a diagnostic override can target the covariance regression with
an adjacent prior reference carried by the named candidate's effective epoch.

```json
{
  "case": "covariance_regression",
  "candidate": "adjacent-reference",
  "k": 4,
  "week": "2024-01-09",
  "reference_week": "2024-01-02"
}
```

For each candidate and K, automatic diagnostics use the latest pinned 2026
target with an eligible 2013 reference for `reference_drift`. For K4 they also
use the pinned 2024-01-09 target and its applicable earlier reference for
`covariance_regression`. An override replaces automatic selection for the
same case, candidate, and K. An explicitly requested pair with a different
effective reference is excluded. Diagnostics are reported separately from
period denominators.

## Reading the results

Each Tuesday's exclusive cutoff is midnight UTC at the start of Wednesday.
The reference cutoff, availability, review, and approval must all precede
the target cutoff. An epoch can first apply exactly at its declared effective
cutoff. Gold manifest and artifact verification happens when a pinned estimate
is evaluated. An unavailable or corrupt effective reference fails that pair.
Each signal uses the last filtered probabilities in its own weekly estimate.
The report discloses the retrospective source vintage and depends on the
declared reference availability and review times.

For a Gold estimate with an active persisted identity, replay resolves the
verification policy at that estimate's cutoff. It verifies the epoch's pinned
reference first and supplies both to the Gold loader, which re-derives the
persisted mapping. If that reference has an active persisted identity, the
same process continues through strictly earlier pinned estimates. A missing
verification schedule, unavailable reference, or mismatched persisted
mapping fails the affected estimate. Candidate epochs remain independent of
this verification. When a verification schedule is supplied, an estimate with
a persisted identity must match the epoch resolved at its cutoff, including
whether an epoch applies. Legacy estimates without an identity field remain
readable. The replay uses the full Gold loader for this check. The model-only
loader omits the persisted identity and cannot perform this comparison.

`metrics.csv` groups rows by candidate, K, and period. Date coverage divides
verified target dates by expected Tuesdays. All-state rates use K slots per
expected date. Selected-state rates use one slot per expected date. These
denominators include missing, failed, and excluded dates. An evaluated week
can contain ambiguous or unmatched states. Distances summarize finite
assigned and nearest-candidate values with sample counts. Feature drift
summarizes absolute changes in the native feature mean and marginal standard
deviation for definitive matches, in each feature's own units.

`replay.json` lists pins in week and K order and weekly results in candidate,
K, period ID, and week order. It records assignment candidates, state reasons,
signed feature drift, and each current local index's assigned reference
index. A local permutation is complete when every state is definitively
assigned. Permutation changes and selected-label switches compare consecutive
calendar weeks in the same period under the same epoch. Each metric reports
its comparable-week denominator and skips unresolved pairs or policy changes.

The JSON records the exact input file hash, normalized manifest hash,
each supplied policy's canonical document hash and a separate canonical hash
after sorting its epochs, epoch digests, thresholds, Gold manifest
and inference hashes, feature policy hash, code hashes, and numeric runtime.
Preserve the original manifest and the pinned artifacts for repeat runs.
`report.md` shows proposed epochs, threshold settings, date and match coverage,
review floor outcomes, and historical diagnostics. The JSON pairs proposed
labels with their declared rationale and measured reference feature profiles
where available. Use these measurements and coverage together for anchor
review. Labels describe feature profiles. ETF return and causal
interpretations require separate evidence.

The [historical sample study](identity-replay-study/study.md) includes its
pinned input manifest, generated numeric results, and simulated policy metadata.
