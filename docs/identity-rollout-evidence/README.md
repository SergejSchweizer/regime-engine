# RE-018 identity rollout evidence

## Recommendation

**Recommend the 2023-11-28 K4 reference for human review and recommend withholding the paired K4/K5 rollout for the December 1 estimate. The human rollout decision is pending.** Keep the K4 distance and margin at **0.70 / 0.05**. K4 matches 608/608 all-state slots and 152/152 selected-state slots with this reference, the longest fully covered candidate at those settings. The alternative from 2024-01-02 also matches every eligible slot and has one fewer eligible Tuesday. The later K4 anchors cover fewer Tuesdays and introduce no observed match benefit on common dates. The 2026-11-24 K4 estimate is a verified target and has zero subsequent targets in this replay.

**Recommend withholding K5.** The strongest full-year K5 comparators match 223/235 all-state slots (94.89%) and 42/47 selected-state slots (89.36%) in 2026. In the latest eight weeks they match 36/40 all-state slots (90.00%) and 6/8 selected-state slots (75.00%). The newer candidates with eligible recent observations also match 6/8 selected states there. The tested distance sensitivity does not change the 2026 selected-state result. Keep 2026-11-24 K5 as a candidate for forward observation. Its digest is available for prospective review but it has zero eligible subsequent Tuesday targets in this capture. The study's selected-state floor remains the reason to withhold K5. [Exact proposed reference pins and review record](prospective-selection.json)

### Proposed reference label semantics

Vol means relative VSTOXX log-level in the reference profile. USD means relative broad USD index log-level. An upper or lower level is a within-anchor measurement and implies no direction of change. K4 states 0 and 1 have the two intermediate VSTOXX means and distinct USD means. State 2 has the highest VSTOXX mean, VSTOXX one-observation change and 20-observation VIX geometric return. State 3 has the lowest VSTOXX mean and highest USD mean. For the candidate K5 profile the VSTOXX mean order is 0, 1, 4, 2, 3 from lowest to highest. K5 state 3 also has the highest five-observation MOVE log return and highest five-observation VIX1Y volatility mean. Labels describe these reference profiles. They are proposed names with no implication of causal effects or asset returns. [Full native means and standard deviations](anchor-availability.json)

| K | Reference week | Reference local state | Proposed stable ID | Proposed label | VSTOXX log mean | USD log mean |
| --- | --- | ---: | --- | --- | ---: | ---: |
| 4 | 2023-11-28 | 0 | `mid_vol_high_usd` | Mid Vol High USD | 3.13876 | 4.73463 |
| 4 | 2023-11-28 | 1 | `mid_vol_low_usd` | Mid Vol Low USD | 3.02313 | 4.53028 |
| 4 | 2023-11-28 | 2 | `high_vol` | High Vol | 3.61581 | 4.59551 |
| 4 | 2023-11-28 | 3 | `low_vol_high_usd` | Low Vol High USD | 2.73821 | 4.75364 |
| 5 | 2026-11-24 | 0 | `low_vol_high_usd` | Low Vol High USD | 2.74011 | 4.77032 |
| 5 | 2026-11-24 | 1 | `lower_mid_vol_low_usd` | Lower-Mid Vol Low USD | 2.89699 | 4.53982 |
| 5 | 2026-11-24 | 2 | `upper_mid_vol_low_usd` | Upper-Mid Vol Low USD | 3.24028 | 4.51073 |
| 5 | 2026-11-24 | 3 | `high_vol` | High Vol | 3.63004 | 4.63577 |
| 5 | 2026-11-24 | 4 | `mid_vol_high_usd` | Mid Vol High USD | 3.10334 | 4.74561 |

IDs are scoped by K. The replay uses VSTOXX rank labels for comparison. Within a candidate, replacing those labels with the proposed one-to-one names does not change assignments or the number of label switches.

## Evidence and method

The PostgreSQL snapshot ran against the active K4 and K5 tables in one UTC, repeatable-read, read-only transaction at **2026-11-29 15:11:54.888546 UTC**. Each table held 882 rows for 2010-01-05 through 2026-11-24 and zero top-level `state_identity` fields. The capture retained 152 consecutive Tuesday targets per K, from 2024-01-02 through 2026-11-24, and two earlier control references per K. All 154 captured dates had both K values with the same recorded publication time. The target counts were 53, 52 and 47 in 2024, 2025 and 2026 respectively. Every pin comes from the active row's canonical Gold manifest path and exact SHA-256. All 38 pins in the sample study recur byte-for-byte as pins in this input. [PostgreSQL snapshot](postgres-snapshot.json) · [Replay input](replay-input.json) · [Sample study](../identity-replay-study/study.md)

For these legacy estimates the repository replay uses the full Gold loader. It checks the manifest digest and listed artifact bytes, the Gold estimate ID, K, week, ordered feature tuple and feature policy, inference history and digest, both observation and generated availability times against that week's cutoff, and the latest filtered probabilities and selected local state against its Gold history. The supplemental check compares the replay provenance fields and selected local state to the captured PostgreSQL header for every target. It does not compare all PostgreSQL JSONB fields to Gold or exercise a publication transaction. The database and verified Gold estimates were legacy, so the replay took no persisted identity verification schedule. [Replay implementation](../../src/regime_engine/identity_replay.py) · [Cross-check script](summarize.py)

Nine anchor dates are compared per K at the study distance and margin of **0.70 / 0.05**. For six dates the distance is also tested at **0.60** and **0.85** while holding the margin at **0.05**. The 2013 anchor is the drift control, the two early anchors repeat the study, and the later dates test fresher alternatives with varying forward exposure. Each candidate has a valid retrospective-simulation epoch. Its availability, review and approval are deliberately simulated at +1, +2 and +3 hours from its reference cutoff, and its first eligible cutoff is one week later. Those timestamps express the counterfactual. The exact active manifests in this study were published in November 2026 and the simulations do not establish historical policy eligibility or true point-in-time data vintages. The source has revised observations and generated availability timestamps. Each weekly signal uses the final filtered observation in that week's own expanding-window estimate. [Replay input](replay-input.json) · [Policy timing rules](../identity-policy.md)

## Replay results

All 304 target pins and all four earlier reference pins passed full Gold verification. Across the 6,384 candidate/K/calendar rows, 2,930 evaluated and 3,454 were excluded before the candidate epoch. There were no missing estimates, Gold failures, mapping exceptions or captured PostgreSQL header mismatches. The nine historical diagnostic rows all evaluated. The 2024-01-09 K4 covariance case against 2024-01-02 produced 4/4 definitive matches. The 2013 reference against 2026-11-24 matched 2/4 K4 states and 3/5 K5 states, with both selected states unmatched. [Cross-check](target-cross-check.json) · [Generated report](results/report.md)

The table is at 0.70 distance and 0.05 margin. Forward weeks begin at each candidate's simulated first effective week. Latest eight means the same 2026-10-06 through 2026-11-24 window for all rows. [Exact denominators and sensitivity results](comparison.csv)

| Reference | Forward weeks | K4 all / selected | K5 all / selected | Latest 8 K4 all / selected | Latest 8 K5 all / selected |
| --- | ---: | --- | --- | --- | --- |
| 2013-11-26 | 152 | 304/608 · 4/152 | 443/760 · 6/152 | 16/32 · 0/8 | 22/40 · 1/8 |
| 2023-11-28 | 152 | 608/608 · 152/152 | 742/760 · 145/152 | 32/32 · 8/8 | 36/40 · 6/8 |
| 2024-01-02 | 151 | 604/604 · 151/151 | 737/755 · 144/151 | 32/32 · 8/8 | 36/40 · 6/8 |
| 2025-06-24 | 74 | 296/296 · 74/74 | 358/370 · 69/74 | 32/32 · 8/8 | 36/40 · 6/8 |
| 2025-12-30 | 47 | 188/188 · 47/47 | 223/235 · 42/47 | 32/32 · 8/8 | 36/40 · 6/8 |
| 2026-03-31 | 34 | 136/136 · 34/34 | 160/170 · 30/34 | 32/32 · 8/8 | 36/40 · 6/8 |
| 2026-06-30 | 21 | 84/84 · 21/21 | 95/105 · 17/21 | 32/32 · 8/8 | 36/40 · 6/8 |
| 2026-09-29 | 8 | 32/32 · 8/8 | 36/40 · 6/8 | 32/32 · 8/8 | 36/40 · 6/8 |
| 2026-11-24 | 0 | No forward targets | No forward targets | 8 excluded | 8 excluded |

For the 2023-11-28 K5 reference, the yearly all-state and selected counts were 261/265 and 52/53 in 2024, 258/260 and 51/52 in 2025, and 223/235 and 42/47 in 2026. The 2026 all-state shortfall comprises six ambiguous and six unmatched outcomes. All five unresolved selected states were unmatched on January 27, September 15 and 22, October 6 and November 3. Their nearest distances ran 0.53995–0.56175, inside the exclusive 0.70 limit. In each case an eligible edge existed and none was plausible under the global assignment loss rule. Selected filtered probabilities of 97.89%–99.99% did not resolve identity. In the last eight weeks, the all-state shortfall comprises two ambiguous and two unmatched outcomes, including both unresolved selected states.

The K4 2023 reference preserved all 608 VSTOXX mean ranks in complete permutations. Within 2026, its local permutation changed on 44/46 comparable consecutive weeks and selected identity switched on 5/46. For the same K5 benchmark those counts were 33/35 and 4/37, with the smaller denominators reflecting unresolved outcomes. Median 2026 assigned all-state distance was 0.00843 over 188 K4 matches and 0.02259 over 223 K5 matches. K4's median absolute VSTOXX and USD log-mean changes were 0.00149 and 0.00958 in native units. Detailed distances, switches, permutations and feature drift are available by candidate and year. The replay quantifies comparability of emission distributions over the observed fits. A sample dominated by similar expanding-window fits does not establish performance in a different market regime. [Metrics CSV](results/metrics.csv) · [Weekly replay JSON, gzip](results/replay.json.gz)

## How to read the results

The yearly and whole-calendar denominators are all expected Tuesdays for selected state and K times that number for all states. Pre-epoch exclusions, missing and failed rows remain visible. The eligible-forward slice uses the calendar from the first effective cutoff through 2026-11-24 and retains any missing or failed rows in that window. Use the common calendar windows for direct comparisons across candidates with different anchor dates. The 100% verified-date, 90% all-state and 90% selected-state floors are the study's illustrative review floors. All-state coverage counts slots and does not weight by their posterior probabilities. Selected-state coverage counts one weekly filtered winner. Profile rank preservation counts slots only on complete permutations and compares within-K VSTOXX log-level mean order.

The mapper measures Bhattacharyya distance on native-coordinate Gaussian emissions, including means and full covariances. An eligible edge must be strictly inside the distance limit. One-to-one assignments compete globally with the option to leave states unassigned. A match is definitive when the same eligible reference is required across assignments within the inclusive loss margin of the optimum. Ambiguity includes a plausible unassigned alternative to an eligible reference; an unmatched outcome has no plausible reference. Both yield null stable ID and label, with reasons and candidate distances retained. A label describes its reference emission profile. It carries no ETF return, causal, or HMM posterior confidence claim. Local indices, probabilities and model arrays retain their meanings. The label-switch count only compares consecutive selected matches under the same epoch. [Matching implementation](../../src/regime_engine/state_matching.py) · [Replay output schema](../identity-replay.md)

## Availability, review and effective date

The source availability in each inference row is macro observation metadata. The candidate epoch's reference availability concerns the exact Gold manifest and artifacts. The active PostgreSQL rows record publication of the exact digest. The paired Gold publication receipts identify both estimates and report `published`, with no timestamp field. PostgreSQL records `published_at` using transaction time, and the audit independently observed the committed rows and checked the exact files on November 29. Use the observed verification time as a conservative prospective availability bound. The recorded publication time is stronger historical evidence than file mtimes, which can change through copying, restoration or migration. Neither timestamp establishes the reference's earliest availability. The recommended K4 digest was recorded published on **2026-11-28 16:21:32.034891 UTC**. Both 2026-11-24 digests were recorded published at **2026-11-28 17:19:31.802887 UTC**. The replay completion was recorded at **2026-11-29 15:17:24.725577658 UTC**. The verified-availability bound for both proposed references is **2026-11-29 15:17:24.725578 UTC**, rounded up to microsecond precision. This analytical review was recorded at **2026-11-29 15:18:49.598109 UTC**. Human review and approval timestamps are pending. [Manifest and receipt evidence](anchor-availability.json) · [PostgreSQL snapshot](postgres-snapshot.json) · [Publication schema](../../migrations/009_id_first_summary_columns.sql)

The next Tuesday is **2026-12-01**. Its estimate cutoff is **2026-12-02 00:00:00 UTC** (01:00 CET). A prospective epoch for that estimate would need real human review and approval of the exact reference and epoch before the cutoff, and completed rollout acceptance. The repository requires reference cutoff ≤ verified availability ≤ review ≤ approval < effective cutoff. The Tuesday 17:00 and 17:01 CET cron jobs on December 1 resolve the already-closed November 24 estimate. With the observed schedule, the first regular jobs that could process the December 1 estimate are on December 8 at those same local times. The requested effective date and first scheduled processing time are separate. [Cutoff implementation](../../src/regime_engine/dates.py) · [Policy timing rules](../identity-policy.md)

## Reproduce

Run from the repository root with the existing virtual environment and Gold artifacts matching the pins. The replay records input and policy hashes, runtime and code hashes. The original replay ran in 4 minutes 52.5 seconds at checkout `6f6dff9d115320590e52ec32917b6bc8ea5c829d`. Byte comparisons require a matching runtime and replay code. Each block uses a new directory and stops on the first error.

To reproduce the archived capture and compare it with the archived outputs:

```sh
(
  set -eu
  e=docs/identity-rollout-evidence
  out="$e/reproduction-archived"
  mkdir "$out"
  sha256sum -c "$e/SHA256SUMS"
  .venv/bin/python -B -m regime_engine.identity_replay \
    --gold-root lake --manifest "$e/replay-input.json" --output-dir "$out"
  .venv/bin/python -B "$e/summarize.py" --snapshot "$e/postgres-snapshot.json" \
    --replay "$out/replay.json" --out "$out"
  gzip -n -9 "$out/replay.json"
  cmp "$e/results/replay.json.gz" "$out/replay.json.gz"
  cmp "$e/comparison.csv" "$out/comparison.csv"
)
```

To verify a fresh read-only PostgreSQL capture with its own replay input and snapshot:

```sh
(
  set -eu
  e=docs/identity-rollout-evidence
  out="$e/reproduction-fresh"
  mkdir "$out"
  .venv/bin/python -B "$e/capture.py" --gold-root lake --out "$out"
  .venv/bin/python -B -m regime_engine.identity_replay \
    --gold-root lake --manifest "$out/replay-input.json" --output-dir "$out"
  .venv/bin/python -B "$e/summarize.py" --snapshot "$out/postgres-snapshot.json" \
    --replay "$out/replay.json" --out "$out"
)
```

Fresh rows and timestamps may differ from the archived capture. The cross-check exits nonzero after writing its diagnostics when provenance or paired publication checks fail.

The work is selection analysis only. The isolated end-to-end rehearsal, rollback verification and first prospective pair are separate rollout acceptance items. For subsequent review, the policy owner should use the per-K selected and all-state coverage, unresolved reasons, distances and native-feature drift from consecutive scheduled weeks. If coverage degrades, retain unresolved identities as null, compare the existing and proposed reference on common forward windows, and record a new approved epoch with a distinct ID and a future cutoff. Historical estimates and policy digests stay as published. Any retrospective enrichment requires separate authorization. [Backlog](../../BACKLOG.md) · [Policy review guidance](../identity-policy.md)
