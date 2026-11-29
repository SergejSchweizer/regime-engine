BEGIN;

SET LOCAL lock_timeout = '2min';
SET LOCAL search_path = pg_catalog, pg_temp;
LOCK TABLE regime_engine.k4, regime_engine.k5 IN ACCESS EXCLUSIVE MODE;

-- Use PostgreSQL's own deparser to compare the existing, validated 007 checks.
CREATE TEMP TABLE m008_expected_checks (
    as_of_date timestamptz,
    payload jsonb,
    CONSTRAINT utc_midnight CHECK (
        as_of_date = date_trunc('day', as_of_date AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'
    ),
    CONSTRAINT summary_integrity CHECK (
        NOT (payload ?| ARRAY['estimate_id','estimate_ids','record_sha256','record_type'])
        AND COALESCE((payload->>'observations') ~ '^[1-9][0-9]*$', false)
        AND CASE WHEN jsonb_typeof(payload #> '{inference,observations}') = 'array'
            AND COALESCE(payload->>'observations', '') ~ '^[1-9][0-9]*$'
          THEN jsonb_array_length(payload #> '{inference,observations}')
            = (payload->>'observations')::integer
          ELSE false END
        AND COALESCE((payload #>> '{inference,sha256}') ~ '^[0-9a-f]{64}$', false)
        AND payload->>'inference_sha256' IS NOT DISTINCT FROM payload #>> '{inference,sha256}'
    )
) ON COMMIT DROP;

DO $$
DECLARE
    target_table text;
    table_oid regclass;
    identity_schema boolean;
    first_identity_schema boolean;
    actual text[];
    expected text[];
    expected_checks text[];
    sequence_name text;
    sequence_oid regclass;
    sequence_start bigint;
    sequence_type regtype;
    sequence_increment bigint;
    sequence_min bigint;
    sequence_max bigint;
    sequence_cache bigint;
    sequence_cycle boolean;
    sequence_last bigint;
    sequence_called boolean;
    next_value numeric;
    maximum_id bigint;
    base_columns constant text[] := ARRAY[
        'as_of_date:timestamp with time zone:true:::',
        'payload:jsonb:true:::',
        'published_at:timestamp with time zone:true:::now()'
    ];
BEGIN
    IF (SELECT array_agg(c.relname::text ORDER BY c.relname)
        FROM pg_class c WHERE c.relnamespace = 'regime_engine'::regnamespace
          AND c.relkind IN ('r', 'p', 'f')) IS DISTINCT FROM ARRAY['k4', 'k5'] THEN
        RAISE EXCEPTION 'Migration 008 requires exactly regime_engine.k4 and regime_engine.k5';
    END IF;

    IF EXISTS (
        SELECT 1 FROM pg_class c
         WHERE c.oid IN ('regime_engine.k4'::regclass, 'regime_engine.k5'::regclass)
           AND c.relrowsecurity
    ) THEN
        RAISE EXCEPTION 'Migration 008 refuses row-level security on regime_engine.k4/k5';
    END IF;

    IF EXISTS (
        SELECT 1 FROM pg_constraint
         WHERE contype = 'f'
           AND confrelid IN ('regime_engine.k4'::regclass, 'regime_engine.k5'::regclass)
    ) THEN
        RAISE EXCEPTION 'Migration 008 refuses inbound foreign keys to regime_engine.k4/k5';
    END IF;

    SELECT array_agg(conname::text || ':' || pg_get_constraintdef(oid, false) ORDER BY conname)
      INTO expected_checks FROM pg_constraint
     WHERE conrelid = 'pg_temp.m008_expected_checks'::regclass AND contype = 'c';

    FOREACH target_table IN ARRAY ARRAY['k4', 'k5'] LOOP
        table_oid := format('regime_engine.%I', target_table)::regclass;
        SELECT array_agg(
            a.attname::text || ':' || format_type(a.atttypid, a.atttypmod) || ':'
            || a.attnotnull::text || ':' || a.attidentity::text || ':' || a.attgenerated::text
            || ':' || COALESCE(pg_get_expr(d.adbin, d.adrelid), '') ORDER BY a.attnum
        ) INTO actual
          FROM pg_attribute a LEFT JOIN pg_attrdef d
            ON d.adrelid = a.attrelid AND d.adnum = a.attnum
         WHERE a.attrelid = table_oid AND a.attnum > 0 AND NOT a.attisdropped;

        identity_schema := actual IS NOT DISTINCT FROM (base_columns || ARRAY['id:bigint:true:a::']);
        IF NOT identity_schema AND actual IS DISTINCT FROM base_columns THEN
            RAISE EXCEPTION 'Unexpected columns on regime_engine.% before migration 008',
                target_table;
        END IF;
        IF first_identity_schema IS NULL THEN
            first_identity_schema := identity_schema;
        ELSIF identity_schema IS DISTINCT FROM first_identity_schema THEN
            RAISE EXCEPTION 'K4/K5 schemas are mixed before/after migration 008';
        END IF;

        expected := ARRAY[
            'pkey:PRIMARY KEY (' || CASE WHEN identity_schema THEN 'id' ELSE 'as_of_date' END || ')'
        ] || expected_checks;
        IF identity_schema THEN
            expected := ARRAY['as_of_date_key:UNIQUE (as_of_date)'] || expected;
        END IF;
        SELECT array_agg(
            substr(conname::text, length(target_table) + 2) || ':'
            || pg_get_constraintdef(oid, false) ORDER BY conname
        ) INTO actual FROM pg_constraint
         WHERE conrelid = table_oid AND contype <> 'n'
           AND convalidated AND starts_with(conname::text, target_table || '_');
        IF actual IS DISTINCT FROM expected OR (
            SELECT count(*) FROM pg_constraint WHERE conrelid = table_oid AND contype <> 'n'
        ) <> cardinality(expected) THEN
            RAISE EXCEPTION 'Unexpected constraints on regime_engine.% before migration 008',
                target_table;
        END IF;

        expected := ARRAY[format(
            'CREATE UNIQUE INDEX %1$I ON regime_engine.%2$I USING btree (%3$I)',
            target_table || '_pkey', target_table,
            CASE WHEN identity_schema THEN 'id' ELSE 'as_of_date' END
        )];
        IF identity_schema THEN
            expected := ARRAY[format(
                'CREATE UNIQUE INDEX %1$I ON regime_engine.%2$I USING btree (as_of_date)',
                target_table || '_as_of_date_key', target_table
            )] || expected;
        END IF;
        SELECT array_agg(pg_get_indexdef(i.indexrelid) ORDER BY c.relname)
          INTO actual FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
         WHERE i.indrelid = table_oid AND i.indisvalid AND i.indisready;
        IF actual IS DISTINCT FROM expected OR (
            SELECT count(*) FROM pg_index WHERE indrelid = table_oid
        ) <> cardinality(expected) THEN
            RAISE EXCEPTION 'Unexpected indexes on regime_engine.% before migration 008',
                target_table;
        END IF;

    END LOOP;

    IF NOT first_identity_schema THEN
        FOREACH target_table IN ARRAY ARRAY['k4', 'k5'] LOOP
            EXECUTE format(
                'ALTER TABLE regime_engine.%1$I '
                'ADD COLUMN id bigint GENERATED ALWAYS AS IDENTITY, '
                'DROP CONSTRAINT %2$I, ADD CONSTRAINT %2$I PRIMARY KEY (id), '
                'ADD CONSTRAINT %3$I UNIQUE (as_of_date)',
                target_table, target_table || '_pkey', target_table || '_as_of_date_key'
            );
        END LOOP;
    END IF;

    FOREACH target_table IN ARRAY ARRAY['k4', 'k5'] LOOP
        table_oid := format('regime_engine.%I', target_table)::regclass;
        sequence_name := pg_get_serial_sequence(
            format('%I.%I', 'regime_engine', target_table), 'id'
        );
        IF sequence_name IS NULL THEN
            RAISE EXCEPTION 'Missing identity sequence on regime_engine.%', target_table;
        END IF;
        sequence_oid := sequence_name::regclass;
        SELECT seqtypid::regtype, seqstart, seqincrement, seqmin, seqmax, seqcache, seqcycle
          INTO sequence_type, sequence_start, sequence_increment, sequence_min,
               sequence_max, sequence_cache, sequence_cycle
          FROM pg_sequence WHERE seqrelid = sequence_oid;
        IF NOT FOUND OR sequence_type <> 'bigint'::regtype
           OR sequence_start <> 1 OR sequence_increment <> 1 OR sequence_min <> 1
           OR sequence_max <> 9223372036854775807 OR sequence_cache <> 1 OR sequence_cycle THEN
            RAISE EXCEPTION 'Unexpected identity sequence on regime_engine.%', target_table;
        END IF;

        EXECUTE format('SELECT last_value, is_called FROM %s', sequence_oid)
          INTO sequence_last, sequence_called;
        EXECUTE format('SELECT max(id) FROM regime_engine.%I', target_table)
          INTO maximum_id;
        next_value := sequence_last::numeric
            + CASE WHEN sequence_called THEN sequence_increment::numeric ELSE 0 END;
        IF next_value < sequence_min OR next_value > sequence_max THEN
            RAISE EXCEPTION
                'Identity sequence for regime_engine.% is exhausted or out of range; '
                'next value % is outside %..%',
                target_table, next_value, sequence_min, sequence_max;
        ELSIF maximum_id IS NOT NULL AND next_value <= maximum_id::numeric THEN
            RAISE EXCEPTION
                'Identity sequence for regime_engine.% would next issue %, not above max(id) %',
                target_table, next_value, maximum_id;
        END IF;

        EXECUTE format(
            'REVOKE USAGE, UPDATE ON SEQUENCE %s FROM regime_writer', sequence_oid
        );
        EXECUTE format('GRANT SELECT ON SEQUENCE %s TO regime_writer', sequence_oid);
        IF NOT has_sequence_privilege('regime_writer', sequence_oid, 'SELECT')
           OR has_sequence_privilege('regime_writer', sequence_oid, 'USAGE')
           OR has_sequence_privilege('regime_writer', sequence_oid, 'UPDATE') THEN
            RAISE EXCEPTION
                'regime_writer must have only SELECT on regime_engine.% identity sequence; '
                'revoke USAGE and UPDATE inherited from PUBLIC, role memberships, or ownership',
                target_table;
        END IF;
    END LOOP;
END $$;

COMMIT;
