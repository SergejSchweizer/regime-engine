# RE-018 prospective identity policy candidate

The [policy candidate](../data/regime_identity_policy_v1.json) and its
[SHA-256 sidecar](../data/regime_identity_policy_v1.sha256) are prepared for
review. The policy is configured in cron and first becomes effective for the 2026-12-01 estimate. The first eligible production pair has not yet run. The user selected the K5 reference on 2026-11-29; see [the selection record](identity-reference-decision.md).

## Reference selection and timing

Both K4 and K5 pin the verified 2023-11-28 Gold estimates. K5 uses that tested
anchor, selected by the user on 2026-11-29 after comparing the available evidence.
The earlier evidence recommendation withheld the paired rollout because of
K5's selected-state coverage. [Selection and replay evidence](identity-rollout-evidence/README.md)

| K | Gold estimate ID | Manifest SHA-256 |
| --- | --- | --- |
| 4 | `55b19a86be9bf161b093104e7c7cfef5e68a33ce8cdab23385b1f8aa367b72a7` | `2b9523e55622d7d39a5707441202b3c2d3c3ae85e327190c3cd7a7ece1f1d0d5` |
| 5 | `5564d38c16e1e845770f0aa4ec509d8a6a8c0fb944c3128cfa964965706a913f` | `916cbf1c9fbc9026d0a595adf85b351b4b4c38e2f7728e1ef52579b9c8a10c70` |

| Event | UTC |
| --- | --- |
| Reference estimate cutoff | 2023-11-29T00:00:00Z |
| PostgreSQL publication timestamp for both exact pins | 2026-11-28T16:21:32.034891Z |
| Read-only PostgreSQL snapshot observed both committed rows | 2026-11-29T15:11:54.888546Z |
| Conservative verified availability bound used by both epochs | 2026-11-29T15:17:24.725578Z |
| Assistant technical review, `reviewed_at_utc` | 2026-11-29T15:24:17.472812Z |
| Assistant technical acceptance of the candidate, `approved_at_utc` | 2026-11-29T15:25:14.650451Z |
| Prospective effective cutoff for the 2026-12-01 estimate | 2026-12-02T00:00:00Z |

The captured PostgreSQL rows record the publication transaction time. Full
Gold verification completed at 2026-11-29T15:17:24.725577658Z. The availability
bound rounds that time up to the registry's microsecond precision and covers the exact manifest
digests and artifacts and leaves their earliest availability unspecified.
Both schema review fields record actual UTC times for assistant technical
review of this candidate. The user selected the K5 reference on 2026-11-29; this choice is recorded separately from the earlier assistant technical acceptance. No separate human approval of every label and threshold was recorded. [Captured anchor evidence](identity-rollout-evidence/anchor-availability.json) ·
[PostgreSQL snapshot](identity-rollout-evidence/postgres-snapshot.json) ·
[Replay timing](identity-rollout-evidence/replay-timing.txt)

The registry resolves neither epoch for the 2026-11-24 estimate or any cutoff
before 2026-12-02T00:00:00Z. Both epochs first apply to the 2026-12-01 estimate. At 17:00 and 17:01 CET on December 1 the
normal jobs still resolve the November 24 estimate. December 8 is the first
regular processing date for the December 1 estimate. [Cutoff implementation](../src/regime_engine/dates.py) ·
[Observed schedule](identity-rollout-evidence/README.md#availability-review-and-effective-date)

## Labels and matching

Vol and USD denote relative VSTOXX and broad USD index log-level means within
each anchor. The JSON includes all five native feature means and a profile for
each reference-local state. Stable IDs are unique within each K namespace.
[Full-precision native means and standard deviations](identity-rollout-evidence/anchor-availability.json)

| K | Reference state | Stable ID | Label | VSTOXX log mean | USD log mean |
| --- | ---: | --- | --- | ---: | ---: |
| 4 | 0 | `mid_vol_high_usd` | Mid Vol High USD | 3.138759 | 4.734626 |
| 4 | 1 | `mid_vol_low_usd` | Mid Vol Low USD | 3.023130 | 4.530277 |
| 4 | 2 | `high_vol` | High Vol | 3.615815 | 4.595513 |
| 4 | 3 | `low_vol_high_usd` | Low Vol High USD | 2.738206 | 4.753644 |
| 5 | 0 | `low_vol_low_usd` | Low Vol Low USD | 2.896796 | 4.539819 |
| 5 | 1 | `low_vol_high_usd` | Low Vol High USD | 2.728943 | 4.753299 |
| 5 | 2 | `mid_vol_high_usd` | Mid Vol High USD | 3.118102 | 4.734058 |
| 5 | 3 | `high_vol` | High Vol | 3.650161 | 4.624722 |
| 5 | 4 | `high_vol_low_usd` | High Vol Low USD | 3.239709 | 4.510688 |

Both epochs use an exclusive Bhattacharyya distance limit of 0.70 and an
inclusive global assignment ambiguity margin of 0.05. Ambiguous and unmatched
states carry null stable IDs and labels, including when the selected state
is unresolved. The labels describe reference emissions. [Matching rules](identity-rollout-evidence/README.md#how-to-read-the-results)

For this anchor pair, the retrospective replay found 608/608 all-state and
152/152 selected-state matches for K4. K5 matched 223/235 all-state slots in
2026 and 36/40 in the latest eight weeks (October 6 through November 24).
K5 selected-state coverage was **42/47 (89.36%) in 2026** and **6/8 (75%) in
the latest eight weeks**, both below the study's illustrative 90% floor.
The replay used simulated policy timing on retrospective fits. The November
2026 availability bound governs this prospective candidate. [Replay counts and sensitivity](identity-rollout-evidence/comparison.csv)

## Local verification

From the repository root, the focused tests check the sidecar, exact pins,
per-K feature contracts, timestamps, cutoff resolution, and native profiles.
The Gold test reads the manifests and artifacts from the local `lake` and
skips when either pinned manifest is absent. These commands use no database
connection.

```sh
sha256sum -c data/regime_identity_policy_v1.sha256
.venv/bin/python -B -m pytest -o addopts='' -p no:cacheprovider tests/test_identity_rollout_policy.py
```
