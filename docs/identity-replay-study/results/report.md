# Identity anchor replay

Each weekly signal comes from the latest filtered inference of its own pinned weekly fit. Policy and reference eligibility use the supplied review, approval, and availability times, which are assertions and are not independently verified. Current source snapshots contain revised values and cannot reconstruct historical data vintages or prove when an estimate first became available.

Candidate epochs and thresholds are proposals for review. Labels describe measured feature profiles. ETF returns and causal effects require separate evidence.

## Coverage by candidate, K and period

| Candidate | K | Period | Expected | Verified | Evaluated | Excluded | Missing | Failed | All matched | Selected matched | Review floors |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| anchor_2013 | 4 | 2024_sample | 8 | 8 | 8 | 0 | 0 | 0 | 50.0% | 0.0% | Below floor |
| anchor_2013 | 4 | 2026_sample | 8 | 8 | 8 | 0 | 0 | 0 | 50.0% | 0.0% | Below floor |
| anchor_2013 | 5 | 2024_sample | 8 | 8 | 8 | 0 | 0 | 0 | 57.5% | 0.0% | Below floor |
| anchor_2013 | 5 | 2026_sample | 8 | 8 | 8 | 0 | 0 | 0 | 55.0% | 12.5% | Below floor |
| anchor_2023 | 4 | 2024_sample | 8 | 8 | 8 | 0 | 0 | 0 | 100.0% | 100.0% | Met |
| anchor_2023 | 4 | 2026_sample | 8 | 8 | 8 | 0 | 0 | 0 | 100.0% | 100.0% | Met |
| anchor_2023 | 5 | 2024_sample | 8 | 8 | 8 | 0 | 0 | 0 | 100.0% | 100.0% | Met |
| anchor_2023 | 5 | 2026_sample | 8 | 8 | 8 | 0 | 0 | 0 | 90.0% | 75.0% | Below floor |
| anchor_2024 | 4 | 2024_sample | 8 | 8 | 8 | 0 | 0 | 0 | 100.0% | 100.0% | Met |
| anchor_2024 | 4 | 2026_sample | 8 | 8 | 8 | 0 | 0 | 0 | 100.0% | 100.0% | Met |
| anchor_2024 | 5 | 2024_sample | 8 | 8 | 8 | 0 | 0 | 0 | 100.0% | 100.0% | Met |
| anchor_2024 | 5 | 2026_sample | 8 | 8 | 8 | 0 | 0 | 0 | 90.0% | 75.0% | Below floor |

The declared review floors are 100.0% verified dates, 90.0% all-state matches, and 90.0% selected-state matches. The match rates include every expected week.

## Proposed anchor epochs

| Candidate | K | Reference cutoff (UTC) | Effective cutoff (UTC) | Distance limit | Ambiguity margin |
| --- | ---: | --- | --- | ---: | ---: |
| anchor_2013 | 4 | 2013-11-27T00:00:00+00:00 | 2013-12-04T00:00:00+00:00 | 0.7 | 0.05 |
| anchor_2013 | 5 | 2013-11-27T00:00:00+00:00 | 2013-12-04T00:00:00+00:00 | 0.7 | 0.05 |
| anchor_2023 | 4 | 2023-11-29T00:00:00+00:00 | 2023-12-06T00:00:00+00:00 | 0.7 | 0.05 |
| anchor_2023 | 5 | 2023-11-29T00:00:00+00:00 | 2023-12-06T00:00:00+00:00 | 0.7 | 0.05 |
| anchor_2024 | 4 | 2024-01-03T00:00:00+00:00 | 2024-01-10T00:00:00+00:00 | 0.7 | 0.05 |
| anchor_2024 | 5 | 2024-01-03T00:00:00+00:00 | 2024-01-10T00:00:00+00:00 | 0.7 | 0.05 |

The JSON pairs each proposed label with its profile rationale and, where measured, the reference state's native means and standard deviations.

## Historical diagnostics

- covariance_regression, anchor_2013, K4, 2013-11-26 to 2024-01-09. 2/4 states matched, median assigned distance 0.28322.
- covariance_regression, anchor_2023, K4, 2023-11-28 to 2024-01-09. 4/4 states matched, median assigned distance 5.61543e-06.
- covariance_regression, anchor_2024, K4, 2024-01-02 to 2024-01-09. 4/4 states matched, median assigned distance 1.61652e-07.
- reference_drift, anchor_2013, K4, 2013-11-26 to 2026-11-24. 2/4 states matched, median assigned distance 0.307017.
- reference_drift, anchor_2013, K5, 2013-11-26 to 2026-11-24. 3/5 states matched, median assigned distance 0.225965.
