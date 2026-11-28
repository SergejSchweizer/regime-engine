BEGIN;

ALTER TABLE regime_engine.k4
    ALTER COLUMN record_sha256 TYPE text USING record_sha256::text;
ALTER TABLE regime_engine.k5
    ALTER COLUMN record_sha256 TYPE text USING record_sha256::text;

COMMIT;
