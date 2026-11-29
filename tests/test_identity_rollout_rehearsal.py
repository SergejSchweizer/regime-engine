from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import numpy as np
import psycopg
import pytest
from psycopg import sql
from test_summary_migration import _gold_pair, _seed_legacy_gold

import compute_regimes as cli
from regime_engine import identity_replay, medallion, pipeline
from regime_engine.config import DatabaseSettings, Settings
from regime_engine.dates import exclusive_cutoff, latest_closed_weekday
from regime_engine.policy import canonical_json, load_feature_policy
from regime_engine.publisher import make_records

REPO = Path(__file__).resolve().parents[1]
ANCHOR = date(2026, 11, 10)
FIRST = date(2026, 11, 17)
KS = (4, 5)
AMSTERDAM = ZoneInfo("Europe/Amsterdam")


def _pg_run(*args, **kwargs):
    return subprocess.run(args, check=True, text=True, capture_output=True, timeout=60, **kwargs)


@pytest.fixture
def cluster(monkeypatch):
    pg_config = shutil.which("pg_config")
    if not pg_config or os.geteuid() == 0:
        pytest.skip("requires PostgreSQL server tools and a non-root account")
    bindir = Path(_pg_run(pg_config, "--bindir").stdout.strip())
    if not all((bindir / name).is_file() for name in ("initdb", "pg_ctl", "psql")):
        pytest.skip("PostgreSQL server tools are unavailable")
    for name in tuple(os.environ):
        if name.startswith("PG"):
            monkeypatch.delenv(name)
    # A short path fits PostgreSQL's Unix socket limit, even in deeply nested checkouts.
    with TemporaryDirectory(prefix="re018-", dir="/tmp") as directory:
        root = Path(directory)
        socket = root / "socket"
        socket.mkdir(mode=0o700)
        data = root / "pg"
        log = root / "pg.log"
        _pg_run(
            bindir / "initdb",
            "-D",
            data,
            "-U",
            "rehearsal_admin",
            "--auth-local=trust",
            "--auth-host=reject",
            "--no-locale",
            "--encoding=UTF8",
        )
        try:
            _pg_run(
                bindir / "pg_ctl",
                "-D",
                data,
                "-l",
                log,
                "-w",
                "start",
                "-o",
                f"-h '' -k {socket} -p 5432 -c log_destination=stderr",
            )
            with psycopg.connect(
                host=str(socket),
                port=5432,
                dbname="postgres",
                user="rehearsal_admin",
                autocommit=True,
            ) as admin:
                assert admin.execute("SHOW listen_addresses").fetchone() == ("",)
                print(f"Isolated {admin.execute('SELECT version()').fetchone()[0]}")
                admin.execute("CREATE ROLE regime_writer LOGIN")
                admin.execute("CREATE ROLE macro_reader LOGIN")
                admin.execute("CREATE DATABASE regime_engine")
                admin.execute("CREATE DATABASE macro_loader")
            for migration in sorted((REPO / "migrations").glob("00[1-9]_*.sql")):
                _pg_run(
                    bindir / "psql",
                    "-X",
                    "-v",
                    "ON_ERROR_STOP=1",
                    "-h",
                    socket,
                    "-p",
                    "5432",
                    "-U",
                    "rehearsal_admin",
                    "-d",
                    "regime_engine",
                    "-f",
                    migration,
                )
            yield root, socket
        finally:
            if (data / "postmaster.pid").exists():
                _pg_run(bindir / "pg_ctl", "-D", data, "-m", "fast", "-w", "stop")


def _settings(root, socket):
    secret = root / "dummy-password"
    secret.touch(mode=0o600)
    secret.write_text("isolated-socket-only\n", encoding="utf-8")
    return Settings(
        source=DatabaseSettings(str(socket), 5432, "macro_loader", "macro_reader", secret),
        destination=DatabaseSettings(str(socket), 5432, "regime_engine", "regime_writer", secret),
        source_schema="macro_loader",
        source_relation="macro_features",
        destination_schema="regime_engine",
        policy_path=REPO / "data" / "engine_eval_feature_policy_v1.json",
        medallion_dir=root / "lake",
        log_dir=root / "logs",
        max_source_age_days=7,
        training_start_date=date(2006, 1, 1),
    )


def _connect(settings, *, admin=False):
    return psycopg.connect(
        host=settings.host,
        port=settings.port,
        dbname=settings.database,
        user="rehearsal_admin" if admin else settings.user,
        autocommit=True,
        options="-c timezone=UTC",
    )


def _seed_source(conn, settings):
    features = load_feature_policy(settings.policy_path).feature_sets
    k5_only = set(features[5].features) - set(features[4].features)
    names = sorted(set(features[4].features) | set(features[5].features))
    conn.execute("CREATE SCHEMA macro_loader")
    conn.execute("""
        CREATE TABLE macro_loader.macro_features (
            timestamp_m1 timestamptz, available_at_utc timestamptz,
            feature_name text, value double precision
        )
        """)
    conn.execute("GRANT USAGE ON SCHEMA macro_loader TO macro_reader")
    conn.execute("GRANT SELECT ON macro_loader.macro_features TO macro_reader")
    first_sample = FIRST - timedelta(days=560)
    rng = np.random.default_rng(18018)
    with conn.cursor().copy("COPY macro_loader.macro_features FROM STDIN") as copy:
        for offset in range(561):
            observed = datetime.combine(first_sample + timedelta(days=offset), time.min, UTC)
            regime = (offset // 9) % 5
            for feature in names:
                group = regime if feature in k5_only else min(regime, 3)
                copy.write_row(
                    (
                        observed,
                        observed + timedelta(hours=12),
                        feature,
                        float(6 * group + rng.normal(scale=0.65)),
                    )
                )


def _check_writer(conn):
    assert conn.execute(
        """SELECT current_user, rolsuper, rolcreatedb, rolcreaterole, rolreplication,
                  has_database_privilege(current_database(), 'CONNECT'),
                  has_database_privilege(current_database(), 'CREATE,TEMPORARY'),
                  has_schema_privilege('regime_engine', 'USAGE'),
                  has_schema_privilege('regime_engine', 'CREATE')
           FROM pg_roles WHERE rolname = current_user"""
    ).fetchone() == ("regime_writer", False, False, False, False, True, False, True, False)
    for k in KS:
        table = f"regime_engine.k{k}"
        privileges = conn.execute(
            """SELECT has_table_privilege(%s, privilege)
               FROM unnest(ARRAY['SELECT','INSERT','UPDATE','DELETE','TRUNCATE',
                                 'REFERENCES','TRIGGER','UPDATE WITH GRANT OPTION'])
               AS privilege""",
            (table,),
        ).fetchall()
        assert privileges == [(True,)] * 3 + [(False,)] * 5
        sequence = conn.execute("SELECT pg_get_serial_sequence(%s, 'id')", (table,)).fetchone()[0]
        assert conn.execute(
            """SELECT has_sequence_privilege(%s, privilege)
               FROM unnest(ARRAY['SELECT','USAGE','UPDATE','SELECT WITH GRANT OPTION'])
               AS privilege""",
            (sequence,),
        ).fetchall() == [(True,), (False,), (False,), (False,)]
        assert conn.execute(
            """SELECT attname FROM pg_attribute
               WHERE attrelid = %s::regclass AND attnum > 0 AND NOT attisdropped ORDER BY attnum""",
            (table,),
        ).fetchall() == [("id",), ("as_of_date",), ("payload",), ("published_at",)]


def _rows(conn, cutoff):
    return {
        k: conn.execute(
            sql.SQL(
                "SELECT id, as_of_date, payload, published_at FROM {} WHERE as_of_date = %s"
            ).format(sql.Identifier("regime_engine", f"k{k}")),
            (datetime.combine(cutoff, time.min, UTC),),
        ).fetchall()
        for k in KS
    }


def _run_path(lake, cutoff):
    [path] = [
        path
        for path in lake.glob("gold/_metadata/regime_engine/run_id=*/run.json")
        if json.loads(path.read_bytes())["as_of_date"] == cutoff.isoformat()
    ]
    return path


def _gold_hashes(root):
    return {
        path.relative_to(root): medallion.sha256_file(path)
        for path in root.rglob("*")
        if path.is_file()
    }


def _install_policy(root, anchors):
    path = root / "identity-policy.json"
    times = [
        datetime.combine(FIRST, time(17, minute), AMSTERDAM).astimezone(UTC).isoformat()
        for minute in (2, 3, 4)
    ]
    epochs = [
        {
            "k": k,
            "namespace": f"k{k}",
            "policy_id": f"rehearsal-k{k}",
            "effective_cutoff_utc": exclusive_cutoff(FIRST).isoformat(),
            "reference": {
                "estimate_id": anchor["estimate_id"],
                "manifest_sha256": anchor["gold_estimate_manifest_sha256"],
                "cutoff_utc": exclusive_cutoff(ANCHOR).isoformat(),
                "available_at_utc": times[0],
                "features": anchor["feature_names"],
                "feature_tuple_sha256": anchor["feature_tuple_sha256"],
            },
            "reviewed_at_utc": times[1],
            "approved_at_utc": times[2],
            "matching_thresholds": {"distance": 0.7, "ambiguity_margin": 0.05},
            "identities": [
                {
                    "stable_id": f"synthetic_{i}",
                    "label": f"Synthetic state {i}",
                    "feature_profile": "Synthetic Gaussian emission profile.",
                }
                for i in range(k)
            ],
        }
        for k, anchor in anchors.items()
    ]
    policy = {"schema_version": "regime-identity-policy.v1", "epochs": epochs}
    raw = canonical_json(policy)
    path.write_bytes(raw)
    path.with_suffix(".sha256").write_text(hashlib.sha256(raw).hexdigest(), encoding="utf-8")
    return path, policy


def _replay(root, lake, policy, anchors, active):
    document = {
        "schema_version": "regime-identity-replay-input.v1",
        "estimates": [
            {
                "week": summary["as_of_date"],
                "k": k,
                "estimate_id": summary["estimate_id"],
                "manifest_sha256": summary["gold_estimate_manifest_sha256"],
            }
            for pair in (anchors, active)
            for k, summary in pair.items()
        ],
        "periods": [{"id": "first", "start": FIRST.isoformat(), "end": FIRST.isoformat()}],
        "candidates": [{"id": "synthetic", "policy": policy}],
        "verification_policy": policy,
        "diagnostics": [],
        "review_floors": {
            "date_coverage": 1,
            "all_state_match_rate": 0.9,
            "selected_state_match_rate": 0.9,
        },
    }
    path = root / "replay-input.json"
    path.write_bytes(canonical_json(document))
    output = root / "replay"
    assert (
        identity_replay.main(
            [
                "--gold-root",
                str(lake),
                "--manifest",
                str(path),
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    assert {item.name for item in output.iterdir()} == {"replay.json", "metrics.csv", "report.md"}
    report = json.loads((output / "replay.json").read_bytes())
    assert {group["k"] for group in report["groups"]} == set(KS)
    assert {week["k"] for week in report["weeks"]} == set(KS)
    for week in report["weeks"]:
        assert week["status"] == "evaluated"
        saved = active[week["k"]]["state_identity"]
        assert week["epoch_digest"] == saved["policy"]["effective_digest"]
        assert week["selected_stable_id"] == saved["latest_selected_stable_id"]
        assert (
            sum(state["status"] == "matched" for state in week["states"])
            == {
                4: 4,
                5: 3,
            }[week["k"]]
        )
        if week["k"] == 5:
            selected = week["states"][week["selected_local_state_id"]]
            assert selected["status"] in {"ambiguous", "unmatched"}
            assert selected["stable_id"] is None and selected["label"] is None
            assert week["selected_stable_id"] is None and week["selected_label"] is None
            assert saved["latest_selected_stable_id"] is None
            assert saved["latest_selected_label"] is None
        for observed, expected in zip(week["states"], saved["states"], strict=True):
            assert {key: observed[key] for key in expected} == expected
    for group in report["groups"]:
        assert group["date_coverage"] == 1
        assert group["all_states"]["counts"]["matched"] == {4: 4, 5: 3}[group["k"]]
        assert group["all_states"]["denominator"] == group["k"]
        assert group["selected_states"]["counts"]["matched"] == {4: 1, 5: 0}[group["k"]]
        print(
            f"Replay K{group['k']}: verified={group['date_coverage']:.0%}, "
            f"matched={group['all_state_match_rate']:.0%}, "
            f"selected={group['selected_state_match_rate']:.0%}"
        )


def test_runtime_role_prospective_rollout(cluster, monkeypatch, capsys):
    root, socket = cluster
    settings = _settings(root, socket)
    lake = settings.medallion_dir
    # The rehearsal models one deployed version across its weekly invocations.
    # Other workers may edit source files in the shared checkout during the test.
    deployment_code_sha = pipeline._code_sha256()
    monkeypatch.setattr(pipeline, "_code_sha256", lambda: deployment_code_sha)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    def compute(*args, exit_code=0):
        monkeypatch.setattr(sys, "argv", [str(REPO / "compute_regimes.py"), *args])
        assert cli.main() == exit_code
        return json.loads(capsys.readouterr().out)

    def weekly(k, local_day, minute):
        launch = datetime.combine(local_day, time(17, minute), AMSTERDAM)
        monkeypatch.setattr(
            cli, "latest_closed_weekday", lambda day: latest_closed_weekday(day, launch)
        )
        return (
            "--compute_day_of_week",
            "tue",
            "--k",
            str(k),
            "--cpus",
            "auto",
            "--compute_missing_only",
        )

    with (
        _connect(settings.source, admin=True) as source,
        _connect(settings.destination, admin=True) as admin,
        _connect(settings.destination) as writer,
    ):
        _check_writer(writer)
        _seed_source(source, settings)
        first_result = compute(*weekly(4, FIRST, 0))
        assert first_result["pending_partner_cutoffs"] == 1, first_result
        second_result = compute(*weekly(5, FIRST, 1))
        if second_result["newly_published_cutoffs"] != 1:
            records = [
                json.loads(path.read_text())
                for path in (lake / "gold/_metadata/regime_engine").glob("run_id=*/run.json")
            ]
            candidates = [
                {
                    "run_id": item.get("run_id"),
                    "completed_ks": item.get("completed_ks"),
                    "estimate_ids": item.get("estimate_ids"),
                    "source_sha256": item.get("source_sha256"),
                    "code_sha256": item.get("lineage", {}).get("code_sha256"),
                    "model_config_sha256": item.get("lineage", {}).get("model_config_sha256"),
                }
                for item in records
                if item.get("as_of_date") == ANCHOR.isoformat()
            ]
            pytest.fail(f"Initial weekly pair was not published: {second_result}; {candidates}")
        prior = _rows(writer, ANCHOR)
        anchors = {}
        anchor_run = json.loads(_run_path(lake, ANCHOR).read_bytes())
        for k in KS:
            estimate_id = anchor_run["estimate_ids"][str(k)]
            anchors[k], inference = medallion.load_existing_estimate(
                lake, estimate_id, {"estimate_id": estimate_id}
            )
            assert "state_identity" not in anchors[k]
            assert make_records(anchors[k], inference, ANCHOR) == [(ANCHOR, prior[k][0][2])]
        before_gold = _gold_hashes(lake / "gold")

        path, policy = _install_policy(root, anchors)
        settings = replace(settings, identity_policy_path=path)
        resolve = pipeline._load_identity_resolver(
            settings,
            load_feature_policy(settings.policy_path),
            cli.configure_logging(settings.log_dir),
        )
        assert resolve(ANCHOR).digests is None
        identity = resolve(FIRST)
        assert identity.digests is not None and all(identity.digests)
        source.execute("REVOKE SELECT ON macro_loader.macro_features FROM macro_reader")
        for k in KS:
            skipped = compute(*weekly(k, FIRST, 5))
            assert skipped["skipped"] and skipped["end_date"] == ANCHOR.isoformat()
        assert _rows(writer, ANCHOR) == prior
        assert _gold_hashes(lake / "gold") == before_gold
        source.execute("GRANT SELECT ON macro_loader.macro_features TO macro_reader")

        next_launch = FIRST + timedelta(days=7)
        staged = compute(*weekly(4, next_launch, 0))
        assert staged["end_date"] == FIRST.isoformat()
        assert staged["pending_partner_cutoffs"] == 1
        assert _rows(writer, FIRST) == {4: [], 5: []}
        run_path = _run_path(lake, FIRST)
        assert json.loads(run_path.read_bytes())["completed_ks"] == [4]

        admin.execute("""
            CREATE FUNCTION regime_engine.fail_rehearsal_k5() RETURNS trigger
            LANGUAGE plpgsql AS $$
            BEGIN
                IF current_user = 'regime_writer' AND EXISTS (
                    SELECT FROM regime_engine.k4 WHERE as_of_date = NEW.as_of_date
                ) THEN
                    RAISE EXCEPTION 'RE018 K5 rejected after K4 upsert';
                END IF;
                RAISE EXCEPTION 'RE018 K5 reached without expected writer and K4 upsert';
            END
            $$;
            CREATE TRIGGER fail_rehearsal_k5 BEFORE INSERT ON regime_engine.k5
                FOR EACH ROW EXECUTE FUNCTION regime_engine.fail_rehearsal_k5()
            """)
        # K5 must reuse Bronze. Retry and subsequent skips must succeed with the source closed.
        source.execute("REVOKE SELECT ON macro_loader.macro_features FROM macro_reader")
        failed = compute(*weekly(5, next_launch, 1), exit_code=1)
        assert failed["failed_cutoffs"] == 1 and failed["newly_published_cutoffs"] == 0
        assert failed["bronze_snapshot_run_id"] == staged["bronze_snapshot_run_id"]
        assert "RE018 K5 rejected after K4 upsert" in (root / "pg.log").read_text()
        assert _rows(writer, FIRST) == {4: [], 5: []}
        assert _rows(writer, ANCHOR) == prior
        run = json.loads(run_path.read_bytes())
        assert run["status"] == "publication_failed" and run["completed_ks"] == [4, 5]
        receipt_path = run_path.with_name("publication.json")
        failed_receipt = json.loads(receipt_path.read_bytes())
        assert failed_receipt["status"] == "publication_failed"

        active = {}
        histories = {}
        for k in KS:
            estimate_id = run["estimate_ids"][str(k)]
            active[k], histories[k] = medallion.load_existing_estimate(
                lake, estimate_id, {"estimate_id": estimate_id}, **identity.load_options(k)
            )
        gold_before_retry = _gold_hashes(lake / "gold")
        admin.execute("DROP TRIGGER fail_rehearsal_k5 ON regime_engine.k5")
        retried = compute("--retry-run-id", run["run_id"])
        assert retried["published"] and retried["retried_from_gold"]
        assert json.loads(receipt_path.read_bytes())["estimate_ids"] == run["estimate_ids"]
        assert json.loads(run_path.read_bytes())["status"] == "published"
        archived_status = run_path.parent / "run-history"
        [archived_run] = archived_status.glob("*.json")
        assert json.loads(archived_run.read_bytes()) == run
        [archived_receipt] = (run_path.parent / "publication-history").glob("*.json")
        assert json.loads(archived_receipt.read_bytes()) == failed_receipt
        run_directory = run_path.parent.relative_to(lake / "gold")
        for path, digest in gold_before_retry.items():
            if not path.is_relative_to(run_directory):
                assert medallion.sha256_file(lake / "gold" / path) == digest, path

        published = _rows(writer, FIRST)
        for k in KS:
            [(row_id, timestamp, payload, published_at)] = published[k]
            assert row_id > prior[k][0][0]
            assert timestamp == datetime.combine(FIRST, time.min, UTC)
            assert published_at == published[4][0][3]
            assert (
                not {"estimate_id", "estimate_ids", "record_sha", "record_sha256", "record_type"}
                & payload.keys()
            )
            assert {
                key: value
                for key, value in payload.items()
                if key != "retrospective_state_identity"
            } == {
                key: value
                for key, value in active[k].items()
                if key not in {"estimate_id", "estimate_ids", "record_sha256", "record_type"}
            }
            assert payload[
                "retrospective_state_identity"
            ] == identity.verified_policy.map_retrospective(active[k], histories[k])
            state_identity = payload["state_identity"]
            assert state_identity["policy"]["effective_digest"] == identity.digests[KS.index(k)]
            assert [state["current_local_state_id"] for state in state_identity["states"]] == list(
                range(k)
            )
            assert payload["source_vintage_mode"] == "retrospective_current_snapshot"

        for k in KS:
            assert compute(*weekly(k, next_launch, k - 4))["skipped"]
        assert _rows(writer, FIRST) == published
        assert _rows(writer, ANCHOR) == prior
        assert compute("--retry-run-id", run["run_id"])["retried_from_gold"]
        republished = _rows(writer, FIRST)
        for k in KS:
            assert republished[k][0][:3] == published[k][0][:3]
            assert republished[k][0][3] > published[k][0][3]
        assert republished[4][0][3] == republished[5][0][3]
        before_replay = _gold_hashes(lake)
        with capsys.disabled():
            print(
                "Weekly CLI exits: legacy 0/0; pre-activation skips 0/0; first pair 0/1; "
                "Gold retry 0; post-retry skips 0/0; repeat retry 0"
            )
            _replay(root, lake, policy, anchors, active)
        assert _gold_hashes(lake) == before_replay
        assert _rows(writer, FIRST) == republished
        assert _rows(writer, ANCHOR) == prior


def test_legacy_timeline_reader_is_read_only(tmp_path):
    gold, rows, _ = _gold_pair()
    _seed_legacy_gold(tmp_path, gold, rows)
    before = _gold_hashes(tmp_path)
    for k in KS:
        estimate_id = f"estimate-k{k}"
        summary, inference = medallion.load_existing_estimate(
            tmp_path, estimate_id, {"estimate_id": estimate_id, "k": k}
        )
        assert "state_identity" not in summary
        assert summary["inference"] == medallion.inference_history(inference)
    assert _gold_hashes(tmp_path) == before
