BEGIN;

LOCK TABLE regime_engine.k4, regime_engine.k5 IN ACCESS EXCLUSIVE MODE;

-- Existing state rows are converted from verified Gold by
-- regime_engine.migration_cli. Never drop them from a SQL-only migration.
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM regime_engine.k4 WHERE record_type <> 'summary'
    ) OR EXISTS (
        SELECT 1 FROM regime_engine.k5 WHERE record_type <> 'summary'
    ) THEN
        RAISE EXCEPTION 'Summary-only constraints require the verified summary backfill first'
            USING HINT = 'Run .venv/bin/python -m regime_engine.migration_cli --apply as the database administrator.';
    END IF;
END
$$;

ALTER TABLE regime_engine.k4 DROP CONSTRAINT IF EXISTS k4_summary_only;
ALTER TABLE regime_engine.k5 DROP CONSTRAINT IF EXISTS k5_summary_only;

ALTER TABLE regime_engine.k4 ADD CONSTRAINT k4_summary_only CHECK (
    record_type = 'summary' AND row_index = 0 AND observation_ts IS NULL
    AND (payload->>'record_type') IS NOT DISTINCT FROM 'summary'
    AND (payload #>> '{inference,schema_version}') IS NOT DISTINCT FROM 'regime-inference-summary.v1'
    AND COALESCE((payload #>> '{inference,sha256}') ~ '^[0-9a-f]{64}$', false)
    AND (payload #>> '{inference,sha256}') IS NOT DISTINCT FROM (payload->>'inference_sha256')
    AND jsonb_typeof(payload #> '{inference,observations}') IS NOT DISTINCT FROM 'array'
    AND CASE
        WHEN COALESCE(payload->>'observations', '') ~ '^[1-9][0-9]*$'
        THEN jsonb_array_length(payload #> '{inference,observations}') = (payload->>'observations')::integer
        ELSE false
    END
);

ALTER TABLE regime_engine.k5 ADD CONSTRAINT k5_summary_only CHECK (
    record_type = 'summary' AND row_index = 0 AND observation_ts IS NULL
    AND (payload->>'record_type') IS NOT DISTINCT FROM 'summary'
    AND (payload #>> '{inference,schema_version}') IS NOT DISTINCT FROM 'regime-inference-summary.v1'
    AND COALESCE((payload #>> '{inference,sha256}') ~ '^[0-9a-f]{64}$', false)
    AND (payload #>> '{inference,sha256}') IS NOT DISTINCT FROM (payload->>'inference_sha256')
    AND jsonb_typeof(payload #> '{inference,observations}') IS NOT DISTINCT FROM 'array'
    AND CASE
        WHEN COALESCE(payload->>'observations', '') ~ '^[1-9][0-9]*$'
        THEN jsonb_array_length(payload #> '{inference,observations}') = (payload->>'observations')::integer
        ELSE false
    END
);

COMMIT;
