"""Cross-check replay against the PostgreSQL snapshot and count comparable weeks."""

import argparse
import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


def read_json(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_bytes())


def coverage(rows, k):
    status = Counter(row["status"] for row in rows)
    selected = Counter(
        row["selected_status"] if row["status"] == "evaluated" else row["status"] for row in rows
    )
    states = Counter()
    rank_checked = rank_equal = 0
    for row in rows:
        if row["status"] != "evaluated":
            states[row["status"]] += k
            continue
        states.update(state["status"] for state in row["states"])
        if row["complete_local_permutation"]:
            pairs = [
                (
                    state["feature_drift"]["vstoxx_log_level"]["current"]["mean"],
                    state["feature_drift"]["vstoxx_log_level"]["reference"]["mean"],
                )
                for state in row["states"]
            ]
            current_order = sorted(range(k), key=lambda i: pairs[i][0])
            reference_order = sorted(range(k), key=lambda i: pairs[i][1])
            rank_checked += k
            rank_equal += sum(a == b for a, b in zip(current_order, reference_order, strict=True))
    return {
        "weeks": len(rows),
        "verified": sum(row["verified_target"] for row in rows),
        "evaluated": status["evaluated"],
        "excluded": status["excluded"],
        "missing": status["missing"],
        "failed": status["failed"],
        "state_slots": len(rows) * k,
        "all_matched": states["matched"],
        "all_ambiguous": states["ambiguous"],
        "all_unmatched": states["unmatched"],
        "selected_matched": selected["matched"],
        "selected_ambiguous": selected["ambiguous"],
        "selected_unmatched": selected["unmatched"],
        "vstoxx_rank_preserved": rank_equal,
        "vstoxx_rank_checked": rank_checked,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = read_json(args.replay)
    snapshot = read_json(args.snapshot)
    active = {}
    checked = set()
    checked_references = set()
    problems = set()
    series = defaultdict(list)
    for row in snapshot["rows"]:
        key = row["week"], row["table_k"]
        if key in active:
            problems.add((key, "duplicate_active_row", "duplicate week and K"))
        active[key] = row
    source_pins = {}
    for pin in data["inputs"]["estimates"]:
        key = pin["week"], pin["k"]
        if key in source_pins:
            problems.add((key, "duplicate_pin", "duplicate week and K"))
        source_pins[key] = pin
    for key in set(active) | set(source_pins):
        if key not in active or key not in source_pins:
            problems.add((key, "active_pin_mismatch", "missing active row or pin"))
            continue
        pin = source_pins[key]
        expected_path = (
            f"gold/_metadata/regime_engine/estimate_id={pin['estimate_id']}/manifest.parquet"
        )
        if active[key].get("manifest_path") != expected_path:
            problems.add((key, "db_gold_mismatch", "manifest_path"))
        if active[key].get("manifest_sha256") != pin["manifest_sha256"]:
            problems.add((key, "db_gold_mismatch", "manifest_sha256"))
    for week in {key[0] for key in active}:
        pair = [active.get((week, k)) for k in (4, 5)]
        try:
            times = [datetime.fromisoformat(row["published_at"]) for row in pair if row]
            valid_pair = len(times) == 2 and all(t.utcoffset() is not None for t in times)
            valid_pair = valid_pair and times[0] == times[1]
        except TypeError, ValueError, KeyError:
            valid_pair = False
        if not valid_pair:
            problems.add(((week, 0), "publication_pair_mismatch", "missing or unequal times"))
    for row in data["weeks"] + data["diagnostics"]:
        key = row["week"], row["k"]
        if "case" not in row:
            series[row["candidate"], row["k"]].append(row)
        if row["status"] in {"failed", "missing"}:
            problems.add((key, row["status"], row.get("reason", "unspecified")))
        if not row["verified_target"]:
            if row["status"] not in {"failed", "missing"}:
                problems.add((key, row["status"], row.get("reason", "unverified_target")))
            continue
        db_row = active.get(key)
        if db_row is None:
            problems.add((key, "missing_active_row", "target"))
            continue
        if row["pin"] != source_pins.get(key):
            problems.add((key, "replay_pin_mismatch", "target"))
        provenance = row["target_provenance"]
        for field, actual in {
            "manifest_sha256": row["pin"]["manifest_sha256"],
            "inference_sha256": provenance["inference_sha256"],
            "source_sha256": provenance["source_sha256"],
            "feature_tuple_sha256": provenance["feature_tuple_sha256"],
            "source_vintage_mode": provenance["source_vintage_mode"],
            "latest_selected_state": row["selected_local_state_id"],
        }.items():
            if db_row[field] != actual:
                problems.add((key, "db_gold_mismatch", field))
        checked.add(key)
        if "reference_provenance" in row:
            reference = row["reference_pin"]
            ref_key = reference["week"], reference["k"]
            ref_db = active.get(ref_key)
            if ref_db is None:
                problems.add((ref_key, "missing_active_row", "reference"))
                continue
            if reference != source_pins.get(ref_key):
                problems.add((ref_key, "replay_pin_mismatch", "reference"))
            for field, actual in {
                "manifest_sha256": reference["manifest_sha256"],
                **row["reference_provenance"],
            }.items():
                if field in ref_db and ref_db[field] != actual:
                    problems.add((ref_key, "reference_db_gold_mismatch", field))
            checked_references.add(ref_key)
    for key in set(active) - checked:
        if key[0] >= "2024-01-02":
            problems.add((key, "unverified_active_row", "no successful target verification"))
    for key in set(active) - checked - checked_references:
        problems.add((key, "unverified_pin", "neither target nor reference verified"))
    checks = {
        "active_pins": len(source_pins),
        "verified_active_targets": len(checked),
        "verified_active_references": len(checked_references),
        "verified_active_union": len(checked | checked_references),
        "unverified_as_targets": sorted(set(active) - checked),
        "problems": sorted(problems),
    }
    with (args.out / "target-cross-check.json").open("x", encoding="utf-8") as stream:
        json.dump(checks, stream, indent=2)
        stream.write("\n")

    records = []
    for (candidate, k), rows in sorted(series.items()):
        rows.sort(key=lambda row: row["week"])
        segments = {
            "whole_calendar": rows,
            "eligible_forward": [row for row in rows if row["epoch_digest"] is not None],
            "common_2026": [row for row in rows if row["week"] >= "2026-01-06"],
            "common_2026_q3_plus": [row for row in rows if row["week"] >= "2026-07-07"],
            "common_last_8": [row for row in rows if row["week"] >= "2026-10-06"],
        }
        for segment, weeks in segments.items():
            records.append(
                {
                    "candidate": candidate,
                    "k": k,
                    "segment": segment,
                    "first": weeks[0]["week"] if weeks else "",
                    "last": weeks[-1]["week"] if weeks else "",
                    **coverage(weeks, k),
                }
            )
    if records:
        with (args.out / "comparison.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    if problems:
        print(
            f"Cross-check found {len(problems)} problem(s); see target-cross-check.json",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
