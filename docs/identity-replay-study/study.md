# Sampled historical anchor comparison

This study compares three hypothetical reference dates for K4 and K5 using the
pinned Gold estimates in [input.json](input.json). The complete numeric results,
weekly assignments, measured reference profiles, and hashes are in
[replay.json](results/replay.json) and [metrics.csv](results/metrics.csv). The
[generated report](results/report.md) records the candidate epochs and diagnostics.

**All availability, review, and approval timestamps in this study are
simulated.** They place a hypothetical availability, review, and approval
one, two, and three hours after the reference cutoff, followed by effectiveness
at the next weekly cutoff. No person approved these policies, and the timestamps
do not establish when the historical estimates were actually available. The
current source snapshots include later revisions, so these runs do not recreate
the data vintage available at the time. The candidate labels rank the reference
states by native VSTOXX log-level mean within each K and reference date. They
are proposed names for review. These candidate policies have no production
activation.

The sample contains eight consecutive Tuesdays from 2024-01-09 through
2024-02-27 and eight from 2026-10-06 through 2026-11-24. It pins all 32 target
estimates across K4 and K5 plus six reference estimates. All 32 targets
verified. Each candidate has 32 evaluated pairs across both K values and
periods. These two selected windows do not represent the intervening weeks or
the whole 2013–2026 history, and their rates should not be extrapolated.

The comparison uses an exclusive distance threshold of 0.7 and an ambiguity
margin of 0.05. The illustrative review floors require 100% verified target
dates, 90% matched states, and 90% matched selected states. They are proposals
for review, not established acceptance criteria.

| Reference | K | 2024 matched states | 2024 selected matches | 2026 matched states | 2026 selected matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2013-11-26 | 4 | 16/32 (50%) | 0/8 | 16/32 (50%) | 0/8 |
| 2023-11-28 | 4 | 32/32 (100%) | 8/8 | 32/32 (100%) | 8/8 |
| 2024-01-02 | 4 | 32/32 (100%) | 8/8 | 32/32 (100%) | 8/8 |
| 2013-11-26 | 5 | 23/40 (57.5%) | 0/8 | 22/40 (55%) | 1/8 |
| 2023-11-28 | 5 | 40/40 (100%) | 8/8 | 36/40 (90%) | 6/8 |
| 2024-01-02 | 5 | 40/40 (100%) | 8/8 | 36/40 (90%) | 6/8 |

For K5 in the 2026 window, each newer anchor produces two ambiguous and two
unmatched state outcomes among 40 state slots. Two of the eight selected
states are unmatched. Both newer anchors meet the illustrative K4 floors in
both windows and the K5 floors in the 2024 window. Neither meets the 90%
selected-state floor for K5 in the 2026 window. These results justify further
review of the two newer reference dates and K5 thresholds using broader
coverage. They do not select or approve an anchor.

For the 2013-11-26 reference against 2026-11-24, K4 matches 2/4 states and
K5 matches 3/5. The previously failing K4 covariance comparison for
2024-01-09 against 2024-01-02 completes with 4/4 matches. It also completes
against the other two references, with 2/4 and 4/4 matches for 2013 and 2023.

For illustration, the 2023 K4 reference's Highest VSTOXX state has a
`vstoxx_log_level` native mean of 3.61581, while its Lowest VSTOXX state has
2.73821. The 2023 K5 reference's Highest VSTOXX state has a mean of 3.65016,
while its Lowest VSTOXX state has 2.72894. These ranks describe each reference
independently and the same name does not establish identity across different
candidate anchors. The manifest and JSON record all proposed-state feature means, and the
JSON also records marginal standard deviations and matched-state feature
drift. The measurements support reviewing feature-profile names without
claiming ETF returns or causality.

To regenerate the output, use an empty destination outside the Gold root.

```sh
.venv/bin/python -m regime_engine.identity_replay \
  --gold-root lake \
  --manifest docs/identity-replay-study/input.json \
  --output-dir /tmp/identity-replay-study-results
```

The manifest pins exact Gold manifest hashes. Reproduction requires those
same Gold artifacts, the feature policy, and compatible code and numeric
libraries. Runtime and code hashes in the JSON identify the environment used
for the included run.
