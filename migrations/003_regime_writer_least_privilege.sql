BEGIN;

-- Run this migration as the administrative role that should own the objects.
-- The runtime role must not own the schema or tables because ownership grants
-- implicit DDL and privilege-management rights that cannot be revoked.
ALTER SCHEMA regime_engine OWNER TO CURRENT_USER;
ALTER TABLE regime_engine.k4 OWNER TO CURRENT_USER;
ALTER TABLE regime_engine.k5 OWNER TO CURRENT_USER;

REVOKE ALL PRIVILEGES ON SCHEMA regime_engine FROM regime_writer;
REVOKE ALL PRIVILEGES ON TABLE regime_engine.k4, regime_engine.k5
    FROM regime_writer;

GRANT USAGE ON SCHEMA regime_engine TO regime_writer;
GRANT SELECT, INSERT, UPDATE ON TABLE regime_engine.k4, regime_engine.k5
    TO regime_writer;

-- This dedicated runtime role publishes rows; an inherited read-only default
-- would silently prevent otherwise-granted inserts from working.
ALTER ROLE regime_writer SET default_transaction_read_only = off;

COMMIT;
