BEGIN;

CREATE SCHEMA IF NOT EXISTS regime_engine AUTHORIZATION CURRENT_USER;

CREATE TABLE IF NOT EXISTS regime_engine.k4 (
    estimate_id text NOT NULL,
    row_index integer NOT NULL,
    as_of_date date NOT NULL,
    record_type text NOT NULL CHECK (record_type IN ('summary', 'state')),
    observation_ts timestamptz,
    record_sha256 text NOT NULL CHECK (length(record_sha256) = 64),
    payload jsonb NOT NULL,
    published_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (estimate_id, row_index),
    CHECK ((record_type = 'summary' AND row_index = 0 AND observation_ts IS NULL)
        OR (record_type = 'state' AND row_index > 0 AND observation_ts IS NOT NULL))
);

CREATE TABLE IF NOT EXISTS regime_engine.k5 (
    estimate_id text NOT NULL,
    row_index integer NOT NULL,
    as_of_date date NOT NULL,
    record_type text NOT NULL CHECK (record_type IN ('summary', 'state')),
    observation_ts timestamptz,
    record_sha256 text NOT NULL CHECK (length(record_sha256) = 64),
    payload jsonb NOT NULL,
    published_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (estimate_id, row_index),
    CHECK ((record_type = 'summary' AND row_index = 0 AND observation_ts IS NULL)
        OR (record_type = 'state' AND row_index > 0 AND observation_ts IS NOT NULL))
);

CREATE INDEX IF NOT EXISTS k4_as_of_date_idx ON regime_engine.k4 (as_of_date);
CREATE INDEX IF NOT EXISTS k4_observation_ts_idx ON regime_engine.k4 (observation_ts);
CREATE INDEX IF NOT EXISTS k5_as_of_date_idx ON regime_engine.k5 (as_of_date);
CREATE INDEX IF NOT EXISTS k5_observation_ts_idx ON regime_engine.k5 (observation_ts);

GRANT USAGE ON SCHEMA regime_engine TO regime_writer;
GRANT SELECT, INSERT ON regime_engine.k4, regime_engine.k5 TO regime_writer;

COMMIT;
