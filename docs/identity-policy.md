# Identity policy review and use

No identity policy is activated by this repository. Select each K's anchor from
verified Gold estimates using a documented, reproducible review of feature
profiles and matching behavior. A reviewer must record the evidence for each
reference state, its concise English label, the proposed thresholds, and the
review and approval times. Labels describe measured features. Claims about
bull or bear ETF returns require separate evidence and review; text validation
cannot establish whether a label is English or supported by the evidence.

Policy files use `regime-identity-policy.v1` and a SHA256 sidecar for the exact
file bytes. Load with `IdentityPolicyRegistry.load(path, verifier=...)`; use
`gold_reference_verifier(root)` for the repository's read-only Gold loader.
The helper verifies the manifest and artifacts, estimate ID, K, ordered
features, feature hash and the exclusive cutoff derived from the estimate date.
Availability is a separately reviewed historical assertion: current files do
not establish when an estimate first became available. The registry checks the
K4/K5 tuples against the checksum-pinned local feature policy. There must be
one identity per reference local state, in reference local state order.

All policy times are UTC ISO timestamps with seconds and at most six fractional
digits. Reference cutoff must be no later than availability, availability no
later than review, review no later than approval, and approval strictly before
the effective cutoff. A resolver returns the latest epoch effective at the
requested UTC cutoff, or `None` before the first epoch. The stable ID namespace
is the pair `(K, stable_id)`; IDs use lowercase ASCII letters, digits and
underscores and begin with a letter.

The effective digest is SHA256 over compact, key-sorted UTF-8 JSON of the
validated epoch's normalized values. Timestamps are rendered in UTC with six
fractional digits and `Z`; thresholds are represented as finite floats and
strings are trimmed. Feature and identity order is preserved. The document hash
is over compact, key-sorted JSON of the input snapshot; the sidecar hashes the
original file bytes. Appending a later epoch changes the document hashes but not
an earlier epoch's effective digest. Introduce a new epoch with a distinct
policy ID and effective cutoff after its review and approval; do not rewrite an
earlier epoch. Review the impact on historical resolution before distributing an
updated document.

Keep every reviewed epoch that is pinned by a published prospective identity
or retrospective overlay, together with its verified Gold reference. The epoch
digest covers review and approval times, feature profiles, and other values that
the published overlay does not contain. If an epoch is removed or replaced,
the digest and overlay cannot reconstruct those reviewed inputs. Verification,
retry, and receipt repair therefore stop before changing the published pair
when a required epoch is unavailable. Retain earlier epochs when adding a new
one. Supplying the original, checksum-verified policy and reference restores
verification.

Retrospective publication uses the earliest reviewed epoch for each K as its
anchor. Verification recomputes the complete overlay against that epoch. A
row cannot select another reviewed epoch merely by changing its policy digest.
