BEGIN;

SET LOCAL lock_timeout = '2min';
SET LOCAL search_path = pg_catalog, pg_temp;
SET LOCAL row_security = off;
SET LOCAL default_tablespace = '';
LOCK TABLE ONLY regime_engine.k4, ONLY regime_engine.k5 IN ACCESS EXCLUSIVE MODE;

-- Use PostgreSQL's own deparser to compare the existing, validated 007 checks.
CREATE TEMP TABLE m009_expected_checks (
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
    actual text[];
    attribute_numbers smallint[];
    id_first boolean;
    pair_id_first boolean;
    owner_oid oid;
    old_table regclass;
    new_table regclass;
    old_toast oid;
    old_sequence regclass;
    new_sequence regclass;
    sequence_name name;
    last_id bigint;
    sequence_called boolean;
    acl_object record;
    acl_entry record;
    effective_acl aclitem[];
    previous_acl aclitem[];
    object_clause text;
    column_clause text;
    grant_option text;
    migration_role name := current_user;
    next_id numeric;
    maximum_id bigint;
    bad_copy boolean;
    replaced_object_issue text;
    summary_check text;
    midnight_check text;
    id_column constant text[] := ARRAY['id:bigint:true:a::'];
    summary_columns constant text[] := ARRAY[
        'as_of_date:timestamp with time zone:true:::',
        'payload:jsonb:true:::',
        'published_at:timestamp with time zone:true:::now()'
    ];
BEGIN
    IF (SELECT array_agg(relname::text ORDER BY relname) FROM pg_class
         WHERE relnamespace = 'regime_engine'::regnamespace AND relkind IN ('r', 'p', 'f'))
       IS DISTINCT FROM ARRAY['k4', 'k5'] THEN
        RAISE EXCEPTION 'Migration 009 requires exactly regime_engine.k4 and regime_engine.k5';
    END IF;

    SELECT pg_get_constraintdef(oid) INTO STRICT summary_check
      FROM pg_constraint WHERE conrelid = 'pg_temp.m009_expected_checks'::regclass
       AND conname = 'summary_integrity';
    SELECT pg_get_constraintdef(oid) INTO STRICT midnight_check
      FROM pg_constraint WHERE conrelid = 'pg_temp.m009_expected_checks'::regclass
       AND conname = 'utc_midnight';

    FOREACH target_table IN ARRAY ARRAY['k4', 'k5'] LOOP
        table_oid := format('regime_engine.%I', target_table)::regclass;
        IF EXISTS (
            SELECT 1 FROM pg_class WHERE oid = table_oid
             AND (relkind <> 'r' OR relispartition OR relrowsecurity OR relforcerowsecurity)
        ) OR EXISTS (
            SELECT 1 FROM pg_inherits WHERE inhrelid = table_oid OR inhparent = table_oid
        ) OR EXISTS (
            SELECT 1 FROM pg_policy WHERE polrelid = table_oid
        ) THEN
            RAISE EXCEPTION 'Migration 009 requires a standalone table without RLS: %', table_oid;
        END IF;
        IF EXISTS (
            SELECT 1 FROM pg_constraint WHERE confrelid = table_oid AND contype = 'f'
        ) THEN
            RAISE EXCEPTION 'Migration 009 refuses inbound foreign keys to %', table_oid;
        END IF;

        SELECT array_agg(
            a.attname::text || ':' || format_type(a.atttypid, a.atttypmod) || ':'
            || a.attnotnull::text || ':' || a.attidentity::text || ':' || a.attgenerated::text
            || ':' || COALESCE(pg_get_expr(d.adbin, d.adrelid), '') ORDER BY a.attnum
        ), array_agg(a.attnum ORDER BY a.attnum) INTO actual, attribute_numbers FROM pg_attribute a
        LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
        WHERE a.attrelid = table_oid AND a.attnum > 0 AND NOT a.attisdropped;

        id_first := actual IS NOT DISTINCT FROM (id_column || summary_columns);
        IF id_first AND attribute_numbers IS DISTINCT FROM ARRAY[1, 2, 3, 4]::smallint[] THEN
            RAISE EXCEPTION 'Migration 009 requires physical column positions 1 through 4 on %',
                table_oid;
        END IF;
        IF NOT id_first AND actual IS DISTINCT FROM (summary_columns || id_column) THEN
            RAISE EXCEPTION 'Migration 009 requires the 008 or 009 column definitions on %',
                table_oid;
        END IF;
        IF pair_id_first IS NULL THEN
            pair_id_first := id_first;
        ELSIF pair_id_first IS DISTINCT FROM id_first THEN
            RAISE EXCEPTION 'K4/K5 schemas are mixed across migrations 008/009';
        END IF;

        SELECT array_agg(
            conname::text || ':' || pg_get_constraintdef(oid) ORDER BY conname
        ) INTO actual FROM pg_constraint WHERE conrelid = table_oid AND contype <> 'n';
        IF actual IS DISTINCT FROM ARRAY[
            target_table || '_as_of_date_key:UNIQUE (as_of_date)',
            target_table || '_pkey:PRIMARY KEY (id)',
            target_table || '_summary_integrity:' || summary_check,
            target_table || '_utc_midnight:' || midnight_check
        ] OR EXISTS (
            SELECT 1 FROM pg_constraint WHERE conrelid = table_oid AND NOT convalidated
        ) THEN
            RAISE EXCEPTION 'Unexpected constraints on % before migration 009', table_oid;
        END IF;

        SELECT array_agg(pg_get_indexdef(i.indexrelid) ORDER BY c.relname)
          INTO actual FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
         WHERE i.indrelid = table_oid;
        IF actual IS DISTINCT FROM ARRAY[
            format('CREATE UNIQUE INDEX %I ON %s USING btree (as_of_date)',
                   target_table || '_as_of_date_key', table_oid),
            format('CREATE UNIQUE INDEX %I ON %s USING btree (id)',
                   target_table || '_pkey', table_oid)
        ] OR EXISTS (
            SELECT 1 FROM pg_index WHERE indrelid = table_oid
              AND (NOT indisvalid OR NOT indisready OR NOT indislive)
        ) THEN
            RAISE EXCEPTION 'Unexpected indexes on % before migration 009', table_oid;
        END IF;

        -- Reject features that DROP TABLE would remove implicitly or the copy would change.
        IF NOT id_first AND EXISTS (
            SELECT 1 FROM pg_subscription_rel WHERE srrelid = table_oid
        ) THEN
            RAISE EXCEPTION 'Migration 009 refuses logical replication subscriber membership on %',
                table_oid;
        END IF;
        IF NOT id_first AND EXISTS (
            SELECT 1 FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
             WHERE i.indrelid = table_oid AND c.reltablespace <> 0
        ) THEN
            RAISE EXCEPTION 'Migration 009 refuses non-default index tablespaces on %', table_oid;
        END IF;
        -- pg_attver is managed by PostgreSQL and is assigned to the replacement columns.
        IF NOT id_first AND (
            EXISTS (
                SELECT 1 FROM pg_attribute a JOIN pg_type t ON t.oid = a.atttypid
                 WHERE a.attrelid = table_oid AND a.attname IN ('id','as_of_date','payload','published_at')
                   AND (EXISTS (
                            SELECT 1 FROM unnest(a.attoptions) AS options(setting)
                             WHERE split_part(setting, '=', 1) <> 'pg_attver'
                        )
                        OR COALESCE(a.attstattarget, -1) <> -1 OR a.attstorage <> t.typstorage
                        OR a.attcompression <> '')
            )
        ) THEN
            RAISE EXCEPTION 'Migration 009 refuses custom column metadata on %',
                table_oid;
        END IF;
        IF NOT id_first AND (
            EXISTS (
                SELECT 1 FROM pg_class WHERE oid = table_oid
                 AND (relpersistence <> 'p' OR reloptions IS NOT NULL OR reltablespace <> 0
                      OR relreplident <> 'd'
                      OR relam <> (SELECT oid FROM pg_am WHERE amname = 'heap'))
            )
            OR EXISTS (SELECT 1 FROM pg_trigger WHERE tgrelid = table_oid)
            OR EXISTS (SELECT 1 FROM pg_rewrite WHERE ev_class = table_oid)
            OR EXISTS (SELECT 1 FROM pg_statistic_ext WHERE stxrelid = table_oid)
            OR EXISTS (SELECT 1 FROM pg_index WHERE indrelid = table_oid
                        AND (indisreplident OR indisclustered))
            OR EXISTS (
                SELECT 1 FROM pg_depend d JOIN pg_class c ON d.objid = c.oid
                 WHERE d.refclassid = 'pg_class'::regclass AND d.refobjid = table_oid
                   AND d.classid = 'pg_class'::regclass AND c.relkind = 'S'
                   AND d.deptype <> 'i'
            )
            OR EXISTS (SELECT 1 FROM pg_publication_tables
                        WHERE schemaname = 'regime_engine' AND tablename = target_table)
        ) THEN
            RAISE EXCEPTION 'Migration 009 refuses custom table dependencies on %', table_oid;
        END IF;
    END LOOP;

    FOREACH target_table IN ARRAY ARRAY['k4', 'k5'] LOOP
        old_table := format('regime_engine.%I', target_table)::regclass;
        SELECT relowner, reltoastrelid INTO STRICT owner_oid, old_toast
          FROM pg_class WHERE oid = old_table;
        old_sequence := pg_get_serial_sequence(old_table::text, 'id')::regclass;
        SELECT relname INTO sequence_name FROM pg_class
         WHERE oid = old_sequence AND relnamespace = 'regime_engine'::regnamespace;
        IF sequence_name IS NULL THEN
            RAISE EXCEPTION 'Missing local identity sequence on %', old_table;
        END IF;

        IF NOT pair_id_first THEN
            -- Rename locks the original sequence before reading it and frees its name.
            -- It leaves last_value and is_called intact, even if either table fails.
            EXECUTE format('ALTER SEQUENCE %s RENAME TO %I',
                           old_sequence, 'm009_' || target_table || '_old_seq');
            IF EXISTS (
                SELECT 1 FROM pg_attribute WHERE attrelid = old_sequence AND attacl IS NOT NULL
            ) THEN
                RAISE EXCEPTION 'Migration 009 refuses identity sequence column ACLs on %',
                    old_table;
            END IF;
            IF EXISTS (
                SELECT 1 FROM pg_class WHERE oid = old_toast AND relacl IS NOT NULL
            ) OR EXISTS (
                SELECT 1 FROM pg_attribute WHERE attrelid = old_toast AND attacl IS NOT NULL
            ) THEN
                RAISE EXCEPTION 'Migration 009 refuses TOAST relation or column ACLs on %',
                    old_table;
            END IF;
            IF EXISTS (
                SELECT 1 FROM pg_class WHERE oid = old_toast AND reloptions IS NOT NULL
            ) THEN
                RAISE EXCEPTION 'Migration 009 refuses custom TOAST options on %', old_table;
            END IF;
            -- RESTRICT handles external dependencies, but these objects are dropped with the table.
            WITH relations AS (
                SELECT old_table::oid AS oid UNION ALL SELECT old_sequence::oid
                UNION ALL SELECT old_toast
                UNION ALL SELECT indexrelid FROM pg_index WHERE indrelid IN (old_table, old_toast)
            ), row_type AS (
                SELECT t.oid, t.typarray FROM pg_class c JOIN pg_type t ON t.oid = c.reltype
                 WHERE c.oid = old_table
            ), objects AS (
                SELECT 'pg_class'::regclass::oid AS classoid, oid AS objoid FROM relations
                UNION ALL SELECT 'pg_type'::regclass, oid FROM row_type
                UNION ALL SELECT 'pg_type'::regclass, typarray FROM row_type
                UNION ALL SELECT 'pg_constraint'::regclass, oid FROM pg_constraint
                 WHERE conrelid = old_table
                UNION ALL SELECT 'pg_attrdef'::regclass, oid FROM pg_attrdef
                 WHERE adrelid = old_table
            )
            SELECT CASE
                WHEN EXISTS (
                    SELECT 1 FROM objects o JOIN pg_depend d
                      ON d.classid = o.classoid AND d.objid = o.objoid
                     WHERE d.deptype = 'x' AND d.refclassid = 'pg_extension'::regclass
                ) THEN 'automatic extension dependencies'
                WHEN EXISTS (
                    SELECT 1 FROM objects o
                     WHERE EXISTS (SELECT 1 FROM pg_description d
                                    WHERE d.classoid = o.classoid AND d.objoid = o.objoid)
                        OR EXISTS (SELECT 1 FROM pg_seclabel l
                                    WHERE l.classoid = o.classoid AND l.objoid = o.objoid)
                ) THEN 'object comments or security labels'
            END INTO replaced_object_issue;
            IF replaced_object_issue IS NOT NULL THEN
                RAISE EXCEPTION 'Migration 009 refuses % on %', replaced_object_issue, old_table;
            END IF;
        END IF;
        IF NOT has_sequence_privilege('regime_writer', old_sequence, 'SELECT')
           OR has_sequence_privilege('regime_writer', old_sequence,
                                     'USAGE, UPDATE, SELECT WITH GRANT OPTION') THEN
            RAISE EXCEPTION 'regime_writer must have only SELECT on % identity sequence', old_table;
        END IF;
        IF NOT EXISTS (
            SELECT 1 FROM pg_sequence WHERE seqrelid = old_sequence AND seqtypid = 'bigint'::regtype
             AND seqstart = 1 AND seqincrement = 1 AND seqmin = 1 AND seqmax = 9223372036854775807
             AND seqcache = 1 AND NOT seqcycle
        ) THEN
            RAISE EXCEPTION 'Unexpected identity sequence on % before migration 009', old_table;
        END IF;
        EXECUTE format('SELECT last_value, is_called FROM %s', old_sequence)
          INTO last_id, sequence_called;
        EXECUTE format('SELECT max(id) FROM %s', old_table) INTO maximum_id;
        next_id := last_id::numeric + CASE WHEN sequence_called THEN 1 ELSE 0 END;
        IF next_id NOT BETWEEN 1 AND 9223372036854775807 OR next_id <= maximum_id THEN
            RAISE EXCEPTION 'Invalid identity sequence position on %: next ID %, max ID %',
                old_table, next_id, maximum_id;
        END IF;
        IF pair_id_first THEN
            CONTINUE;
        END IF;

        EXECUTE format('ALTER TABLE %s RENAME TO %I',
                       old_table, 'm009_' || target_table || '_old');
        EXECUTE format(
            'CREATE TABLE regime_engine.%I ('
            'id bigint GENERATED ALWAYS AS IDENTITY (SEQUENCE NAME regime_engine.%I), '
            'as_of_date timestamptz NOT NULL, payload jsonb NOT NULL, '
            'published_at timestamptz NOT NULL DEFAULT now()) USING heap',
            target_table, sequence_name
        );
        new_table := format('regime_engine.%I', target_table)::regclass;
        new_sequence := pg_get_serial_sequence(new_table::text, 'id')::regclass;
        EXECUTE format(
            'INSERT INTO %s (id, as_of_date, payload, published_at) OVERRIDING SYSTEM VALUE '
            'SELECT id, as_of_date, payload, published_at FROM %s', new_table, old_table
        );
        EXECUTE format(
            'SELECT EXISTS (TABLE %s EXCEPT ALL '
            'SELECT id, as_of_date, payload, published_at FROM %s) '
            'OR EXISTS (SELECT id, as_of_date, payload, published_at FROM %s EXCEPT ALL TABLE %s)',
            new_table, old_table, old_table, new_table
        ) INTO bad_copy;
        IF bad_copy THEN
            RAISE EXCEPTION 'Migration 009 copy verification failed on %', new_table;
        END IF;
        -- The only setval is on a new sequence whose creation rolls back on failure.
        PERFORM setval(new_sequence, last_id, sequence_called);
        EXECUTE format('ALTER TABLE %s OWNER TO %I', new_table, pg_get_userbyid(owner_oid));

        -- Replay table, sequence, row type and column ACLs before dropping their originals.
        FOR acl_object IN
            SELECT new.oid AS target_oid,
                   CASE old.relkind WHEN 'S' THEN 'SEQUENCE' ELSE 'TABLE' END AS object_type,
                   NULL::name AS column_name, NULL::smallint AS target_attnum,
                   CASE old.relkind WHEN 'S' THEN 's'::"char" ELSE 'r'::"char" END AS acl_kind,
                   old.relacl AS source_acl, new.relacl AS target_acl
              FROM pg_class old JOIN pg_class new ON old.relkind = new.relkind
             WHERE ((old.oid = old_table AND new.oid = new_table)
                 OR (old.oid = old_sequence AND new.oid = new_sequence))
             UNION ALL
            SELECT new.oid, 'TYPE', NULL, NULL, 'T'::"char", old.typacl, new.typacl
              FROM pg_type old CROSS JOIN pg_type new
             WHERE old.typrelid = old_table AND new.typrelid = new_table
             UNION ALL
            SELECT new.attrelid, 'TABLE', old.attname, new.attnum, 'c'::"char",
                   old.attacl, new.attacl
              FROM pg_attribute old JOIN pg_attribute new USING (attname)
             WHERE old.attrelid = old_table AND new.attrelid = new_table
               AND NOT old.attisdropped AND NOT new.attisdropped
             ORDER BY target_attnum NULLS FIRST
        LOOP
            acl_object.source_acl := COALESCE(
                acl_object.source_acl, acldefault(acl_object.acl_kind, owner_oid));
            acl_object.target_acl := COALESCE(
                acl_object.target_acl, acldefault(acl_object.acl_kind, owner_oid));
            IF acl_object.source_acl @> acl_object.target_acl
               AND acl_object.target_acl @> acl_object.source_acl THEN
                CONTINUE;
            END IF;

            object_clause := format('%s %s', acl_object.object_type,
                CASE WHEN acl_object.object_type = 'TYPE' THEN acl_object.target_oid::regtype::text
                     ELSE acl_object.target_oid::regclass::text END);
            column_clause := CASE WHEN acl_object.column_name IS NULL THEN ''
                                  ELSE format(' (%I)', acl_object.column_name) END;
            FOR acl_entry IN
                SELECT DISTINCT grantee FROM aclexplode(NULLIF(acl_object.target_acl, '{}'::aclitem[]))
            LOOP
                EXECUTE format('REVOKE ALL%s ON %s FROM %s CASCADE',
                    column_clause, object_clause,
                    CASE WHEN acl_entry.grantee = 0 THEN 'PUBLIC'
                         ELSE quote_ident(pg_get_userbyid(acl_entry.grantee)) END);
            END LOOP;

            -- Replay only grants whose grantor already has the grant option. Each pass
            -- can unlock another level of delegation. Require exact grants and grantors.
            effective_acl := '{}'::aclitem[];
            LOOP
                previous_acl := effective_acl;
                FOR acl_entry IN
                    SELECT * FROM aclexplode(NULLIF(acl_object.source_acl, '{}'::aclitem[]))
                    EXCEPT
                    SELECT * FROM aclexplode(NULLIF(effective_acl, '{}'::aclitem[]))
                LOOP
                    grant_option := acl_entry.privilege_type || ' WITH GRANT OPTION';
                    IF acl_entry.grantor <> owner_oid THEN
                        IF NOT (CASE
                            WHEN acl_object.target_attnum IS NOT NULL THEN
                                has_column_privilege(acl_entry.grantor, acl_object.target_oid,
                                                     acl_object.target_attnum, grant_option)
                            WHEN acl_object.object_type = 'SEQUENCE' THEN
                                has_sequence_privilege(acl_entry.grantor, acl_object.target_oid,
                                                       grant_option)
                            WHEN acl_object.object_type = 'TYPE' THEN
                                has_type_privilege(acl_entry.grantor, acl_object.target_oid,
                                                   grant_option)
                            ELSE has_table_privilege(acl_entry.grantor, acl_object.target_oid,
                                                     grant_option)
                        END) THEN
                            CONTINUE;
                        END IF;
                        EXECUTE format('SET LOCAL ROLE %I', pg_get_userbyid(acl_entry.grantor));
                    END IF;
                    EXECUTE format('GRANT %s%s ON %s TO %s %s',
                        acl_entry.privilege_type, column_clause, object_clause,
                        CASE WHEN acl_entry.grantee = 0 THEN 'PUBLIC'
                             ELSE quote_ident(pg_get_userbyid(acl_entry.grantee)) END,
                        CASE WHEN acl_entry.is_grantable THEN 'WITH GRANT OPTION' ELSE '' END);
                    IF acl_entry.grantor <> owner_oid THEN
                        EXECUTE format('SET LOCAL ROLE %I', migration_role);
                    END IF;
                END LOOP;

                SELECT COALESCE(
                    CASE WHEN acl_object.target_attnum IS NOT NULL THEN (
                        SELECT attacl FROM pg_attribute
                         WHERE attrelid = acl_object.target_oid AND attnum = acl_object.target_attnum
                    ) WHEN acl_object.object_type = 'TYPE' THEN (
                        SELECT typacl FROM pg_type WHERE oid = acl_object.target_oid
                    ) ELSE (
                        SELECT relacl FROM pg_class WHERE oid = acl_object.target_oid
                    ) END, acldefault(acl_object.acl_kind, owner_oid)
                ) INTO effective_acl;
                EXIT WHEN effective_acl @> acl_object.source_acl
                      AND acl_object.source_acl @> effective_acl;
                IF (previous_acl @> effective_acl AND effective_acl @> previous_acl)
                   OR EXISTS (
                       SELECT * FROM aclexplode(NULLIF(effective_acl, '{}'::aclitem[]))
                       EXCEPT
                       SELECT * FROM aclexplode(NULLIF(acl_object.source_acl, '{}'::aclitem[]))
                   ) THEN
                    RAISE EXCEPTION 'Migration 009 could not preserve ACL grantor chain on %',
                        object_clause || column_clause;
                END IF;
            END LOOP;
        END LOOP;

        IF NOT has_sequence_privilege('regime_writer', new_sequence, 'SELECT')
           OR has_sequence_privilege('regime_writer', new_sequence,
                                     'USAGE, UPDATE, SELECT WITH GRANT OPTION') THEN
            RAISE EXCEPTION 'regime_writer must have only SELECT on % identity sequence', new_table;
        END IF;

        -- RESTRICT aborts the entire transaction on dependencies such as external views.
        -- Drop the original table and its identity sequence before reusing constraint names.
        EXECUTE format('DROP TABLE %s RESTRICT', old_table);
        EXECUTE format(
            'ALTER TABLE %s ADD CONSTRAINT %I PRIMARY KEY (id), '
            'ADD CONSTRAINT %I UNIQUE (as_of_date), ADD CONSTRAINT %I %s, ADD CONSTRAINT %I %s',
            new_table, target_table || '_pkey', target_table || '_as_of_date_key',
            target_table || '_summary_integrity', summary_check,
            target_table || '_utc_midnight', midnight_check
        );
    END LOOP;
END $$;

COMMIT;
