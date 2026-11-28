-- Run as the administrative role that should own the destination database.
-- ALTER DATABASE cannot run inside a transaction block; each statement is
-- idempotent so this migration can be safely resumed if interrupted.
ALTER DATABASE regime_engine OWNER TO CURRENT_USER;
REVOKE CREATE ON DATABASE regime_engine FROM regime_writer;
GRANT CONNECT ON DATABASE regime_engine TO regime_writer;
REVOKE TEMPORARY ON DATABASE regime_engine FROM PUBLIC;
REVOKE TEMPORARY ON DATABASE regime_engine FROM regime_writer;

-- PostgreSQL installations may grant CREATE on public to PUBLIC. Remove that
-- inherited path in this dedicated runtime database so regime_writer cannot
-- create objects outside the owned regime_engine schema.
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE CREATE ON SCHEMA public FROM regime_writer;

ALTER ROLE regime_writer NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION;
