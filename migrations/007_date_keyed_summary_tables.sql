BEGIN;

SET LOCAL lock_timeout = '2min';
LOCK TABLE regime_engine.k4, regime_engine.k5 IN ACCESS EXCLUSIVE MODE;

DO $$
DECLARE
    target_table text;
    table_oid regclass;
    columns text[];
    invalid boolean;
    k4_columns text[];
    k5_columns text[];
BEGIN
    SELECT array_agg(attname::text ORDER BY attnum) INTO k4_columns
      FROM pg_attribute WHERE attrelid='regime_engine.k4'::regclass
        AND attnum>0 AND NOT attisdropped;
    SELECT array_agg(attname::text ORDER BY attnum) INTO k5_columns
      FROM pg_attribute WHERE attrelid='regime_engine.k5'::regclass
        AND attnum>0 AND NOT attisdropped;
    IF k4_columns IS DISTINCT FROM k5_columns THEN
        RAISE EXCEPTION 'K4/K5 schemas are inconsistent before migration 007';
    END IF;
    FOREACH target_table IN ARRAY ARRAY['k4', 'k5'] LOOP
        table_oid := format('regime_engine.%I', target_table)::regclass;
        SELECT array_agg(attname::text ORDER BY attnum)
          INTO columns
          FROM pg_attribute
         WHERE attrelid = table_oid AND attnum > 0 AND NOT attisdropped;

        IF columns = ARRAY['as_of_date','payload','published_at']::text[] THEN
            IF (SELECT atttypid <> 'timestamptz'::regtype OR NOT attnotnull
                  FROM pg_attribute WHERE attrelid = table_oid AND attname = 'as_of_date')
               OR (SELECT atttypid <> 'jsonb'::regtype OR NOT attnotnull
                     FROM pg_attribute WHERE attrelid = table_oid AND attname = 'payload')
               OR (SELECT atttypid <> 'timestamptz'::regtype OR NOT attnotnull
                     FROM pg_attribute WHERE attrelid = table_oid AND attname = 'published_at')
               OR NOT EXISTS (
                    SELECT 1 FROM pg_constraint c
                     WHERE c.conrelid = table_oid AND c.contype = 'p'
                       AND (SELECT array_agg(a.attname::text ORDER BY u.ordinality)
                              FROM unnest(c.conkey) WITH ORDINALITY u(attnum, ordinality)
                              JOIN pg_attribute a ON a.attrelid=c.conrelid AND a.attnum=u.attnum)
                           = ARRAY['as_of_date']::text[]
               ) THEN
                RAISE EXCEPTION 'Unexpected date-keyed schema for regime_engine.%', target_table;
            END IF;
            SELECT EXISTS (
                SELECT 1 FROM pg_indexes WHERE schemaname='regime_engine'
                  AND tablename=target_table AND indexname<>target_table||'_pkey'
            ) INTO invalid;
            IF invalid THEN
                RAISE EXCEPTION 'Unexpected indexes on regime_engine.%', target_table;
            END IF;
            EXECUTE format(
                'SELECT EXISTS (SELECT 1 FROM regime_engine.%I '
                'WHERE payload ?| ARRAY[''estimate_id'',''estimate_ids'',''record_sha256'',''record_type''])',
                target_table
            ) INTO invalid;
            IF invalid THEN
                RAISE EXCEPTION 'Forbidden metadata key remains in regime_engine.% payload', target_table;
            END IF;
            EXECUTE format(
                'SELECT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid=%L::regclass '
                'AND conname <> ALL (%L::text[]))',
                'regime_engine.'||target_table,
                ARRAY[target_table||'_pkey',target_table||'_utc_midnight',target_table||'_summary_integrity']
            ) INTO invalid;
            IF invalid THEN
            RAISE EXCEPTION 'Unexpected constraints on regime_engine.%', target_table;
            END IF;
            EXECUTE format(
                'SELECT array_agg(conname::text ORDER BY conname) '
                'FROM pg_constraint WHERE conrelid=%L::regclass',
                'regime_engine.'||target_table
            ) INTO columns;
            IF columns IS DISTINCT FROM ARRAY[
                target_table||'_pkey',target_table||'_summary_integrity',target_table||'_utc_midnight'
            ]::text[] THEN
                RAISE EXCEPTION 'Missing or unexpected constraints on regime_engine.%', target_table;
            END IF;
            EXECUTE format(
                'SELECT EXISTS (SELECT 1 FROM regime_engine.%I WHERE '
                'as_of_date <> date_trunc(''day'',as_of_date AT TIME ZONE ''UTC'') AT TIME ZONE ''UTC'' '
                'OR payload ?| ARRAY[''estimate_id'',''estimate_ids'',''record_sha256'',''record_type''] '
                'OR NOT COALESCE((payload->>''observations'') ~ ''^[1-9][0-9]*$'', false) '
                'OR jsonb_typeof(payload #> ''{inference,observations}'') <> ''array'' '
                'OR jsonb_array_length(payload #> ''{inference,observations}'') '
                '<> (payload->>''observations'')::integer '
                'OR payload->>''inference_sha256'' IS DISTINCT FROM '
                'payload #>> ''{inference,sha256}'')',
                target_table
            ) INTO invalid;
            IF invalid THEN
                RAISE EXCEPTION 'Invalid date or summary payload in regime_engine.%', target_table;
            END IF;
            CONTINUE;
        END IF;

        IF columns <> ARRAY[
            'estimate_id','as_of_date','record_type','record_sha256','payload','published_at'
        ]::text[] THEN
            RAISE EXCEPTION 'Run the checksum-verified summary migration before 007; found %', columns;
        END IF;
        EXECUTE format('SELECT count(*) > 0 FROM regime_engine.%I', target_table)
          INTO invalid;
        IF invalid THEN
            RAISE EXCEPTION
                'Migration 007 refuses populated regime_engine.%; run the checksum-verified CLI cutover',
                target_table;
        END IF;
        EXECUTE format(
            'SELECT EXISTS (SELECT 1 FROM regime_engine.%I WHERE record_type <> ''summary'' '
            'OR as_of_date IS NULL OR payload IS NULL OR published_at IS NULL)',
            target_table
        ) INTO invalid;
        IF invalid THEN
            RAISE EXCEPTION 'Invalid or metadata-bearing summary row in regime_engine.%', target_table;
        END IF;
        EXECUTE format(
            'SELECT EXISTS (SELECT 1 FROM regime_engine.%I GROUP BY as_of_date HAVING count(*) > 1)',
            target_table
        ) INTO invalid;
        IF invalid THEN
            RAISE EXCEPTION 'Duplicate dates remain in regime_engine.%; run verified preflight/apply', target_table;
        END IF;

        EXECUTE format('ALTER TABLE regime_engine.%I DROP CONSTRAINT %I',
                       target_table, target_table || '_pkey');
        EXECUTE format('ALTER TABLE regime_engine.%I DROP CONSTRAINT IF EXISTS %I',
                       target_table, target_table || '_record_type_check');
        EXECUTE format('ALTER TABLE regime_engine.%I DROP CONSTRAINT IF EXISTS %I',
                       target_table, target_table || '_record_sha256_check');
        EXECUTE format('ALTER TABLE regime_engine.%I DROP CONSTRAINT IF EXISTS %I',
                       target_table, target_table || '_summary_only');
        EXECUTE format('DROP INDEX IF EXISTS regime_engine.%I_as_of_date_idx', target_table);
        EXECUTE format('UPDATE regime_engine.%I SET payload = payload - ''estimate_id'' '
                       '- ''estimate_ids'' - ''record_sha256'' - ''record_type''', target_table);
        EXECUTE format('ALTER TABLE regime_engine.%I ALTER COLUMN as_of_date TYPE timestamptz '
                       'USING (as_of_date::timestamp AT TIME ZONE ''UTC'')', target_table);
        EXECUTE format('ALTER TABLE regime_engine.%I DROP COLUMN estimate_id RESTRICT', target_table);
        EXECUTE format('ALTER TABLE regime_engine.%I DROP COLUMN record_type RESTRICT', target_table);
        EXECUTE format('ALTER TABLE regime_engine.%I DROP COLUMN record_sha256 RESTRICT', target_table);
        EXECUTE format('ALTER TABLE regime_engine.%I ALTER COLUMN as_of_date SET NOT NULL', target_table);
        EXECUTE format('ALTER TABLE regime_engine.%I ADD PRIMARY KEY (as_of_date)', target_table);
        EXECUTE format(
            'ALTER TABLE regime_engine.%I ADD CONSTRAINT %I CHECK '
            '(as_of_date = date_trunc(''day'', as_of_date AT TIME ZONE ''UTC'') AT TIME ZONE ''UTC'')',
            target_table, target_table || '_utc_midnight'
        );
        EXECUTE format(
            'ALTER TABLE regime_engine.%I ADD CONSTRAINT %I CHECK '
            '(NOT (payload ?| ARRAY[''estimate_id'',''estimate_ids'',''record_sha256'',''record_type'']) '
            'AND COALESCE((payload->>''observations'') ~ ''^[1-9][0-9]*$'', false) '
            'AND CASE WHEN jsonb_typeof(payload #> ''{inference,observations}'') = ''array'' '
            'AND COALESCE(payload->>''observations'', '''') ~ ''^[1-9][0-9]*$'' '
            'THEN jsonb_array_length(payload #> ''{inference,observations}'') '
            '= (payload->>''observations'')::integer ELSE false END '
            'AND COALESCE((payload #>> ''{inference,sha256}'') ~ ''^[0-9a-f]{64}$'', false) '
            'AND payload->>''inference_sha256'' IS NOT DISTINCT FROM '
            'payload #>> ''{inference,sha256}'')',
            target_table, target_table || '_summary_integrity'
        );
    END LOOP;
END $$;

DO $$
DECLARE table_name text; actual text[]; types text[]; primary_key text[];
  key_deferrable boolean; indexes text[];
BEGIN
    FOREACH table_name IN ARRAY ARRAY['k4','k5'] LOOP
        SELECT array_agg(attname::text ORDER BY attnum) INTO actual
          FROM pg_attribute WHERE attrelid=format('regime_engine.%I',table_name)::regclass
            AND attnum>0 AND NOT attisdropped;
        IF actual IS DISTINCT FROM ARRAY['as_of_date','payload','published_at']::text[] THEN
            RAISE EXCEPTION 'Migration 007 produced unexpected columns on regime_engine.%', table_name;
        END IF;
        SELECT array_agg(attname::text || ':' || atttypid::regtype::text || ':' || attnotnull::text
                         ORDER BY attnum) INTO types
          FROM pg_attribute WHERE attrelid=format('regime_engine.%I',table_name)::regclass
            AND attnum>0 AND NOT attisdropped;
        IF types IS DISTINCT FROM ARRAY[
            'as_of_date:timestamp with time zone:true',
            'payload:jsonb:true',
            'published_at:timestamp with time zone:true'
        ]::text[] THEN
            RAISE EXCEPTION 'Migration 007 produced unexpected column types on regime_engine.%', table_name;
        END IF;
        SELECT array_agg(a.attname::text ORDER BY u.ordinality), c.condeferrable
          INTO primary_key, key_deferrable
          FROM pg_constraint c CROSS JOIN LATERAL unnest(c.conkey) WITH ORDINALITY u(attnum,ordinality)
          JOIN pg_attribute a ON a.attrelid=c.conrelid AND a.attnum=u.attnum
         WHERE c.conrelid=format('regime_engine.%I',table_name)::regclass AND c.contype='p'
         GROUP BY c.condeferrable;
        IF primary_key IS DISTINCT FROM ARRAY['as_of_date']::text[] OR key_deferrable THEN
            RAISE EXCEPTION 'Migration 007 produced an unexpected primary key on regime_engine.%', table_name;
        END IF;
        SELECT array_agg(indexname::text ORDER BY indexname) INTO indexes FROM pg_indexes
         WHERE schemaname='regime_engine' AND tablename=table_name;
        IF indexes IS DISTINCT FROM ARRAY[table_name||'_pkey']::text[] THEN
            RAISE EXCEPTION 'Migration 007 produced unexpected indexes on regime_engine.%', table_name;
        END IF;
    END LOOP;
END $$;

CREATE TEMP TABLE _m007_expected_k4 (
    as_of_date timestamptz,
    payload jsonb
) ON COMMIT DROP;
CREATE TEMP TABLE _m007_expected_k5 (
    as_of_date timestamptz,
    payload jsonb
) ON COMMIT DROP;
ALTER TABLE pg_temp._m007_expected_k4 ADD CONSTRAINT k4_utc_midnight CHECK
  (as_of_date = date_trunc('day', as_of_date AT TIME ZONE 'UTC') AT TIME ZONE 'UTC');
ALTER TABLE pg_temp._m007_expected_k5 ADD CONSTRAINT k5_utc_midnight CHECK
  (as_of_date = date_trunc('day', as_of_date AT TIME ZONE 'UTC') AT TIME ZONE 'UTC');
ALTER TABLE pg_temp._m007_expected_k4 ADD CONSTRAINT k4_summary_integrity CHECK (
  NOT (payload ?| ARRAY['estimate_id','estimate_ids','record_sha256','record_type'])
  AND COALESCE((payload->>'observations') ~ '^[1-9][0-9]*$', false)
  AND CASE WHEN jsonb_typeof(payload #> '{inference,observations}') = 'array'
      AND COALESCE(payload->>'observations', '') ~ '^[1-9][0-9]*$'
    THEN jsonb_array_length(payload #> '{inference,observations}') = (payload->>'observations')::integer
    ELSE false END
  AND COALESCE((payload #>> '{inference,sha256}') ~ '^[0-9a-f]{64}$', false)
  AND payload->>'inference_sha256' IS NOT DISTINCT FROM payload #>> '{inference,sha256}'
);
ALTER TABLE pg_temp._m007_expected_k5 ADD CONSTRAINT k5_summary_integrity CHECK (
  NOT (payload ?| ARRAY['estimate_id','estimate_ids','record_sha256','record_type'])
  AND COALESCE((payload->>'observations') ~ '^[1-9][0-9]*$', false)
  AND CASE WHEN jsonb_typeof(payload #> '{inference,observations}') = 'array'
      AND COALESCE(payload->>'observations', '') ~ '^[1-9][0-9]*$'
    THEN jsonb_array_length(payload #> '{inference,observations}') = (payload->>'observations')::integer
    ELSE false END
  AND COALESCE((payload #>> '{inference,sha256}') ~ '^[0-9a-f]{64}$', false)
  AND payload->>'inference_sha256' IS NOT DISTINCT FROM payload #>> '{inference,sha256}'
);

DO $$
DECLARE
    table_name text;
    expected_table regclass;
    actual_checks text[];
    expected_checks text[];
BEGIN
    FOREACH table_name IN ARRAY ARRAY['k4','k5'] LOOP
        expected_table := format('pg_temp._m007_expected_%s', table_name)::regclass;
        SELECT array_agg(conname::text || ':' || pg_get_constraintdef(oid, false) ORDER BY conname)
          INTO expected_checks FROM pg_constraint
         WHERE conrelid = expected_table AND contype = 'c';
        SELECT array_agg(conname::text || ':' || pg_get_constraintdef(oid, false) ORDER BY conname)
          INTO actual_checks FROM pg_constraint
         WHERE conrelid = format('regime_engine.%I', table_name)::regclass AND contype = 'c'
           AND convalidated;
        IF actual_checks IS DISTINCT FROM expected_checks THEN
            RAISE EXCEPTION 'Unexpected constraint definitions on regime_engine.%', table_name;
        END IF;
    END LOOP;
END $$;

GRANT SELECT, INSERT, UPDATE ON regime_engine.k4, regime_engine.k5 TO regime_writer;

COMMIT;
