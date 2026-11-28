BEGIN;

SET LOCAL lock_timeout = '2min';
LOCK TABLE regime_engine.k4, regime_engine.k5 IN ACCESS EXCLUSIVE MODE;

DO $$
DECLARE
    table_name text;
    table_oid regclass;
    actual_columns text[];
    actual_indexes text[];
    primary_key_name text;
    primary_key_columns text[];
    expected_primary_key_columns text[];
    primary_key_deferrable boolean;
    is_legacy boolean;
    has_invalid_rows boolean;
    index_name text;
    expected_index_column text;
    index_definition_valid boolean;
    primary_key_index_valid boolean;
    expected_constraints text[];
    required_constraints text[];
    actual_constraints text[];
    summary_check text;
BEGIN
    IF to_regnamespace('regime_engine_archive') IS NOT NULL THEN
        RAISE EXCEPTION
            'The PostgreSQL archive schema must be exported and retired before migration 006';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE contype = 'f'
          AND confrelid IN ('regime_engine.k4'::regclass, 'regime_engine.k5'::regclass)
    ) THEN
        RAISE EXCEPTION 'Cannot compact regime tables with inbound foreign keys';
    END IF;

    FOREACH table_name IN ARRAY ARRAY['k4', 'k5'] LOOP
        table_oid := format('regime_engine.%I', table_name)::regclass;

        SELECT array_agg(attname::text ORDER BY attnum)
        INTO actual_columns
        FROM pg_attribute
        WHERE attrelid = table_oid AND attnum > 0 AND NOT attisdropped;

        IF actual_columns = ARRAY[
            'estimate_id', 'row_index', 'as_of_date', 'record_type', 'observation_ts',
            'record_sha256', 'payload', 'published_at'
        ]::text[] THEN
            is_legacy := true;
        ELSIF actual_columns = ARRAY[
            'estimate_id', 'as_of_date', 'record_type', 'record_sha256', 'payload', 'published_at'
        ]::text[] THEN
            is_legacy := false;
        ELSE
            RAISE EXCEPTION 'Unexpected columns in regime_engine.%: %', table_name, actual_columns;
        END IF;

        DROP TABLE IF EXISTS pg_temp._m006_expected_constraints;
        CREATE TEMP TABLE _m006_expected_constraints (
            record_type text,
            row_index integer,
            observation_ts timestamptz,
            record_sha256 text,
            payload jsonb
        );
        IF is_legacy THEN
            EXECUTE format(
                'ALTER TABLE pg_temp._m006_expected_constraints '
                'ADD CONSTRAINT %I CHECK (record_type IN (%L, %L))',
                table_name || '_record_type_check', 'summary', 'state'
            );
            EXECUTE format(
                'ALTER TABLE pg_temp._m006_expected_constraints '
                'ADD CONSTRAINT %I CHECK ((record_type = %L AND row_index = 0 '
                'AND observation_ts IS NULL) OR (record_type = %L AND row_index > 0 '
                'AND observation_ts IS NOT NULL))',
                table_name || '_check', 'summary', 'state'
            );
            summary_check :=
                'record_type = ''summary'' AND row_index = 0 AND observation_ts IS NULL';
        ELSE
            EXECUTE format(
                'ALTER TABLE pg_temp._m006_expected_constraints '
                'ADD CONSTRAINT %I CHECK (record_type = %L)',
                table_name || '_record_type_check', 'summary'
            );
            summary_check := 'record_type = ''summary''';
        END IF;
        EXECUTE format(
            'ALTER TABLE pg_temp._m006_expected_constraints '
            'ADD CONSTRAINT %I CHECK (length(record_sha256) = 64)',
            table_name || '_record_sha256_check'
        );
        summary_check := summary_check ||
            ' AND (payload->>''record_type'') IS NOT DISTINCT FROM ''summary''' ||
            ' AND (payload #>> ''{inference,schema_version}'') '
            'IS NOT DISTINCT FROM ''regime-inference-summary.v1''' ||
            ' AND COALESCE((payload #>> ''{inference,sha256}'') ~ ''^[0-9a-f]{64}$'', false)' ||
            ' AND (payload #>> ''{inference,sha256}'') '
            'IS NOT DISTINCT FROM (payload->>''inference_sha256'')' ||
            ' AND jsonb_typeof(payload #> ''{inference,observations}'') '
            'IS NOT DISTINCT FROM ''array''' ||
            ' AND CASE WHEN COALESCE(payload->>''observations'', '''') ~ ''^[1-9][0-9]*$''' ||
            ' THEN jsonb_array_length(payload #> ''{inference,observations}'') '
            ' = (payload->>''observations'')::integer ELSE false END';
        EXECUTE format(
            'ALTER TABLE pg_temp._m006_expected_constraints '
            'ADD CONSTRAINT %I CHECK (%s)',
            table_name || '_summary_only', summary_check
        );
        SELECT array_agg(conname || ':' || pg_get_constraintdef(oid, true) ORDER BY conname)
        INTO expected_constraints
        FROM pg_constraint
        WHERE conrelid = 'pg_temp._m006_expected_constraints'::regclass
          AND contype = 'c';
        SELECT array_agg(conname || ':' || pg_get_constraintdef(oid, true) ORDER BY conname)
        INTO required_constraints
        FROM pg_constraint
        WHERE conrelid = 'pg_temp._m006_expected_constraints'::regclass
          AND contype = 'c'
          AND (NOT is_legacy OR conname <> table_name || '_summary_only');
        SELECT array_agg(conname || ':' || pg_get_constraintdef(oid, true) ORDER BY conname)
        INTO actual_constraints
        FROM pg_constraint
        WHERE conrelid = table_oid AND contype = 'c';
        IF NOT (required_constraints <@ actual_constraints)
           OR NOT (actual_constraints <@ expected_constraints) THEN
            RAISE EXCEPTION
                'Unexpected check constraint definitions on regime_engine.%: expected %, found %',
                table_name, expected_constraints, actual_constraints;
        END IF;
        DROP TABLE pg_temp._m006_expected_constraints;

        IF NOT EXISTS (
            SELECT 1
            FROM pg_attribute AS attribute
            WHERE attribute.attrelid = table_oid
              AND attribute.attname = 'published_at'
              AND attribute.attnum > 0
              AND NOT attribute.attisdropped
              AND attribute.attnotnull
              AND attribute.atttypid = 'timestamptz'::regtype
        ) THEN
            RAISE EXCEPTION
                'Cannot compact regime_engine.%: published_at must be NOT NULL timestamptz',
                table_name;
        END IF;
        EXECUTE format(
            'SELECT EXISTS (SELECT 1 FROM regime_engine.%I WHERE published_at IS NULL)',
            table_name
        ) INTO has_invalid_rows;
        IF has_invalid_rows THEN
            RAISE EXCEPTION
                'Cannot compact regime_engine.%: published_at cannot contain nulls', table_name;
        END IF;

        EXECUTE format(
            'SELECT EXISTS (SELECT 1 FROM regime_engine.%I '
            'WHERE record_type IS DISTINCT FROM %L)',
            table_name, 'summary'
        ) INTO has_invalid_rows;
        IF has_invalid_rows THEN
            RAISE EXCEPTION 'Cannot compact regime_engine.%: rows must all be summaries', table_name;
        END IF;

        IF is_legacy THEN
            EXECUTE format(
                'SELECT EXISTS (SELECT 1 FROM regime_engine.%I '
                'WHERE row_index IS DISTINCT FROM 0 OR observation_ts IS NOT NULL)',
                table_name
            ) INTO has_invalid_rows;
            IF has_invalid_rows THEN
                RAISE EXCEPTION
                    'Cannot compact regime_engine.%: summary row identity is invalid', table_name;
            END IF;
        END IF;

        EXECUTE format(
            'SELECT EXISTS (SELECT 1 FROM regime_engine.%I GROUP BY estimate_id HAVING count(*) > 1)',
            table_name
        ) INTO has_invalid_rows;
        IF has_invalid_rows THEN
            RAISE EXCEPTION
                'Cannot compact regime_engine.%: estimate IDs must be unique', table_name;
        END IF;

        EXECUTE format(
            'SELECT EXISTS (SELECT 1 FROM regime_engine.%I WHERE estimate_id IS NULL)',
            table_name
        ) INTO has_invalid_rows;
        IF has_invalid_rows THEN
            RAISE EXCEPTION
                'Cannot compact regime_engine.%: estimate_id cannot be null', table_name;
        END IF;

        SELECT array_agg(indexname::text ORDER BY indexname)
        INTO actual_indexes
        FROM pg_indexes
        WHERE schemaname = 'regime_engine' AND tablename = table_name;
        IF is_legacy THEN
            IF actual_indexes IS DISTINCT FROM ARRAY[
                table_name || '_as_of_date_idx',
                table_name || '_observation_ts_idx',
                table_name || '_pkey'
            ]::text[] THEN
                RAISE EXCEPTION
                    'Unexpected indexes on regime_engine.%: %', table_name, actual_indexes;
            END IF;
        ELSIF actual_indexes IS DISTINCT FROM ARRAY[
            table_name || '_as_of_date_idx', table_name || '_pkey'
        ]::text[] THEN
            RAISE EXCEPTION
                'Unexpected indexes on compact regime_engine.%: %', table_name, actual_indexes;
        END IF;

        FOREACH expected_index_column IN ARRAY
            CASE WHEN is_legacy THEN ARRAY['as_of_date', 'observation_ts']
                 ELSE ARRAY['as_of_date'] END
        LOOP
            index_name := table_name || '_' || expected_index_column || '_idx';
            SELECT COALESCE(
                am.amname = 'btree'
                AND ix.indisvalid
                AND ix.indisready
                AND NOT ix.indisunique
                AND ix.indpred IS NULL
                AND ix.indexprs IS NULL
                AND ix.indnkeyatts = 1
                AND ix.indnatts = 1
                AND pg_get_indexdef(index_class.oid) = format(
                    'CREATE INDEX %I ON regime_engine.%I USING btree (%I)',
                    index_name, table_name, expected_index_column
                )
                AND array_agg(a.attname::text ORDER BY key_column.ordinality)
                    FILTER (WHERE key_column.ordinality <= ix.indnkeyatts)
                    = ARRAY[expected_index_column]::text[],
                false
            )
            INTO index_definition_valid
            FROM pg_class AS index_class
            JOIN pg_index AS ix ON ix.indexrelid = index_class.oid
            JOIN pg_am AS am ON am.oid = index_class.relam
            CROSS JOIN LATERAL unnest(ix.indkey) WITH ORDINALITY
                AS key_column(attnum, ordinality)
            LEFT JOIN pg_attribute AS a
              ON a.attrelid = ix.indrelid AND a.attnum = key_column.attnum
            WHERE index_class.oid = to_regclass(format('regime_engine.%I', index_name))
            GROUP BY index_class.oid, am.amname, ix.indisvalid, ix.indisready, ix.indisunique,
                     ix.indpred IS NULL, ix.indexprs IS NULL,
                     ix.indnkeyatts, ix.indnatts;
            IF NOT COALESCE(index_definition_valid, false) THEN
                RAISE EXCEPTION
                    'Unexpected definition for regime_engine.% index %', table_name, index_name;
            END IF;
        END LOOP;

        SELECT c.conname,
               array_agg(a.attname::text ORDER BY key_column.ordinality),
               c.condeferrable
        INTO primary_key_name, primary_key_columns, primary_key_deferrable
        FROM pg_constraint AS c
        CROSS JOIN LATERAL unnest(c.conkey) WITH ORDINALITY
            AS key_column(attnum, ordinality)
        JOIN pg_attribute AS a
          ON a.attrelid = c.conrelid AND a.attnum = key_column.attnum
        WHERE c.conrelid = table_oid AND c.contype = 'p'
        GROUP BY c.conname, c.condeferrable;

        IF is_legacy THEN
            expected_primary_key_columns := ARRAY['estimate_id', 'row_index']::text[];
        ELSE
            expected_primary_key_columns := ARRAY['estimate_id']::text[];
        END IF;
        IF primary_key_name IS NULL
           OR primary_key_deferrable
           OR primary_key_name <> (table_name || '_pkey')
           OR primary_key_columns IS DISTINCT FROM expected_primary_key_columns THEN
            RAISE EXCEPTION 'Unexpected primary key on regime_engine.%', table_name;
        END IF;

        SELECT COALESCE(
            am.amname = 'btree'
            AND ix.indisvalid
            AND ix.indisready
            AND ix.indisunique
            AND ix.indpred IS NULL
            AND ix.indexprs IS NULL
            AND ix.indnkeyatts = cardinality(expected_primary_key_columns)
            AND ix.indnatts = ix.indnkeyatts
            AND pg_get_indexdef(index_class.oid) = format(
                'CREATE UNIQUE INDEX %I ON regime_engine.%I USING btree (%s)',
                table_name || '_pkey', table_name,
                array_to_string(expected_primary_key_columns, ', ')
            )
            AND array_agg(a.attname::text ORDER BY key_column.ordinality)
                FILTER (WHERE key_column.ordinality <= ix.indnkeyatts)
                = expected_primary_key_columns,
            false
        )
        INTO primary_key_index_valid
        FROM pg_class AS index_class
        JOIN pg_index AS ix ON ix.indexrelid = index_class.oid
        JOIN pg_am AS am ON am.oid = index_class.relam
        CROSS JOIN LATERAL unnest(ix.indkey) WITH ORDINALITY
            AS key_column(attnum, ordinality)
        LEFT JOIN pg_attribute AS a
          ON a.attrelid = ix.indrelid AND a.attnum = key_column.attnum
        WHERE index_class.oid = to_regclass(format('regime_engine.%I', table_name || '_pkey'))
        GROUP BY index_class.oid, am.amname, ix.indisvalid, ix.indisready, ix.indisunique,
                 ix.indpred IS NULL, ix.indexprs IS NULL,
                 ix.indnkeyatts, ix.indnatts;
        IF NOT COALESCE(primary_key_index_valid, false) THEN
            RAISE EXCEPTION
                'Unexpected definition for regime_engine.% primary key index', table_name;
        END IF;

        IF EXISTS (
            SELECT 1
            FROM pg_constraint AS c
            WHERE c.conrelid = table_oid
              AND c.contype <> 'p'
              AND (
                  c.contype <> 'c'
                  OR c.conname <> ALL (ARRAY[
                      table_name || '_check',
                      table_name || '_record_type_check',
                      table_name || '_record_sha256_check',
                      table_name || '_summary_only'
                  ])
              )
        ) THEN
            RAISE EXCEPTION 'Unexpected constraints on regime_engine.%', table_name;
        END IF;

        IF EXISTS (
            SELECT 1 FROM pg_trigger
            WHERE tgrelid = table_oid AND NOT tgisinternal AND (tgtype & 8) = 8
        ) THEN
            RAISE EXCEPTION 'Cannot compact regime_engine.% with a DELETE trigger', table_name;
        END IF;
    END LOOP;
END $$;

ALTER TABLE regime_engine.k4 DROP CONSTRAINT IF EXISTS k4_check;
ALTER TABLE regime_engine.k5 DROP CONSTRAINT IF EXISTS k5_check;
ALTER TABLE regime_engine.k4 DROP CONSTRAINT IF EXISTS k4_record_type_check;
ALTER TABLE regime_engine.k5 DROP CONSTRAINT IF EXISTS k5_record_type_check;
ALTER TABLE regime_engine.k4 DROP CONSTRAINT IF EXISTS k4_record_sha256_check;
ALTER TABLE regime_engine.k5 DROP CONSTRAINT IF EXISTS k5_record_sha256_check;
ALTER TABLE regime_engine.k4 DROP CONSTRAINT IF EXISTS k4_summary_only;
ALTER TABLE regime_engine.k5 DROP CONSTRAINT IF EXISTS k5_summary_only;
ALTER TABLE regime_engine.k4 DROP CONSTRAINT k4_pkey;
ALTER TABLE regime_engine.k5 DROP CONSTRAINT k5_pkey;

DROP INDEX IF EXISTS regime_engine.k4_observation_ts_idx;
DROP INDEX IF EXISTS regime_engine.k5_observation_ts_idx;
ALTER TABLE regime_engine.k4 DROP COLUMN IF EXISTS row_index RESTRICT;
ALTER TABLE regime_engine.k4 DROP COLUMN IF EXISTS observation_ts RESTRICT;
ALTER TABLE regime_engine.k5 DROP COLUMN IF EXISTS row_index RESTRICT;
ALTER TABLE regime_engine.k5 DROP COLUMN IF EXISTS observation_ts RESTRICT;

ALTER TABLE regime_engine.k4 ADD PRIMARY KEY (estimate_id);
ALTER TABLE regime_engine.k5 ADD PRIMARY KEY (estimate_id);

ALTER TABLE regime_engine.k4 ADD CONSTRAINT k4_record_type_check CHECK (record_type = 'summary');
ALTER TABLE regime_engine.k5 ADD CONSTRAINT k5_record_type_check CHECK (record_type = 'summary');
ALTER TABLE regime_engine.k4 ADD CONSTRAINT k4_record_sha256_check CHECK (length(record_sha256) = 64);
ALTER TABLE regime_engine.k5 ADD CONSTRAINT k5_record_sha256_check CHECK (length(record_sha256) = 64);

ALTER TABLE regime_engine.k4 ADD CONSTRAINT k4_summary_only CHECK (
    record_type = 'summary'
    AND (payload->>'record_type') IS NOT DISTINCT FROM 'summary'
    AND (payload #>> '{inference,schema_version}')
      IS NOT DISTINCT FROM 'regime-inference-summary.v1'
    AND COALESCE((payload #>> '{inference,sha256}') ~ '^[0-9a-f]{64}$', false)
    AND (payload #>> '{inference,sha256}') IS NOT DISTINCT FROM (payload->>'inference_sha256')
    AND jsonb_typeof(payload #> '{inference,observations}') IS NOT DISTINCT FROM 'array'
    AND CASE WHEN COALESCE(payload->>'observations', '') ~ '^[1-9][0-9]*$'
      THEN jsonb_array_length(payload #> '{inference,observations}')
        = (payload->>'observations')::integer
      ELSE false END
);
ALTER TABLE regime_engine.k5 ADD CONSTRAINT k5_summary_only CHECK (
    record_type = 'summary'
    AND (payload->>'record_type') IS NOT DISTINCT FROM 'summary'
    AND (payload #>> '{inference,schema_version}')
      IS NOT DISTINCT FROM 'regime-inference-summary.v1'
    AND COALESCE((payload #>> '{inference,sha256}') ~ '^[0-9a-f]{64}$', false)
    AND (payload #>> '{inference,sha256}') IS NOT DISTINCT FROM (payload->>'inference_sha256')
    AND jsonb_typeof(payload #> '{inference,observations}') IS NOT DISTINCT FROM 'array'
    AND CASE WHEN COALESCE(payload->>'observations', '') ~ '^[1-9][0-9]*$'
      THEN jsonb_array_length(payload #> '{inference,observations}')
        = (payload->>'observations')::integer
      ELSE false END
);

COMMIT;
