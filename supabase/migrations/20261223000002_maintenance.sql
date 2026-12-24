-- Scheduled maintenance (2026-12-23).
--
-- The reaper and lifecycle sweeps existed only as manual CLI scripts and were
-- never scheduled; production accumulated recordings stuck in `processing` for
-- two months and abandoned `pending` rows (docs/2026-12-23-technical-audit.md,
-- DB-2/OPS-1). rate_limit_events was never pruned (DB-5).
--
-- run_courtcheck_maintenance() runs every 15 minutes via pg_cron (free; part
-- of every Supabase project). If pg_cron is unavailable the migration still
-- succeeds and warns; schedule `select public.run_courtcheck_maintenance()`
-- some other way (see supabase/README.md).
--
-- Effect of the first run on a database with stuck rows: those rows become
-- `failed` with an explanatory error and can be reprocessed or deleted by
-- their owner. Nothing is deleted except rate-limit events older than 24 hours
-- (the retention 20260521000000_hardening_round2.sql already specified).
--
-- purge_audit_telemetry_noise() is NOT scheduled: deleting existing audit rows
-- is irreversible and needs an explicit decision.

BEGIN;

CREATE OR REPLACE FUNCTION public.run_courtcheck_maintenance()
RETURNS jsonb
LANGUAGE plpgsql VOLATILE SET search_path = '' AS $$
DECLARE
  v_reaped  integer;
  v_expired integer;
BEGIN
  SELECT count(*) INTO v_reaped FROM public.reap_stale_processing();
  SELECT count(*) INTO v_expired FROM public.expire_stale_pending();
  PERFORM public.rate_limit_prune();
  RETURN jsonb_build_object('reaped_processing', v_reaped, 'expired_pending', v_expired);
END
$$;

REVOKE EXECUTE ON FUNCTION public.run_courtcheck_maintenance() FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION public.run_courtcheck_maintenance() TO service_role;

-- Audit rows written before 20261223000000 for progress ticks carry no
-- information beyond timing. Counts them by default; deletes only when asked:
--   select public.purge_audit_telemetry_noise();       -- dry run, returns count
--   select public.purge_audit_telemetry_noise(true);   -- delete
CREATE OR REPLACE FUNCTION public.purge_audit_telemetry_noise(p_apply boolean DEFAULT false)
RETURNS bigint
LANGUAGE plpgsql VOLATILE SET search_path = '' AS $$
DECLARE
  c_telemetry CONSTANT text[] := ARRAY['progress', 'processing_stage', 'processing_heartbeat_at', 'updated_at'];
  v_count bigint;
BEGIN
  IF p_apply THEN
    DELETE FROM public.audit_log a
     WHERE a.table_name = 'matches' AND a.op = 'UPDATE'
       AND (a.old_row - c_telemetry) = (a.new_row - c_telemetry);
    GET DIAGNOSTICS v_count = ROW_COUNT;
  ELSE
    SELECT count(*) INTO v_count
      FROM public.audit_log a
     WHERE a.table_name = 'matches' AND a.op = 'UPDATE'
       AND (a.old_row - c_telemetry) = (a.new_row - c_telemetry);
  END IF;
  RETURN v_count;
END
$$;

REVOKE EXECUTE ON FUNCTION public.purge_audit_telemetry_noise(boolean) FROM PUBLIC, anon, authenticated, service_role;

DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_catalog.pg_available_extensions WHERE name = 'pg_cron') THEN
    CREATE EXTENSION IF NOT EXISTS pg_cron WITH SCHEMA pg_catalog;
    IF EXISTS (SELECT 1 FROM pg_catalog.pg_roles WHERE rolname = 'postgres') THEN
      GRANT USAGE ON SCHEMA cron TO postgres;
      GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA cron TO postgres;
    END IF;
    -- Re-scheduling an existing job name updates it, so re-runs are safe.
    PERFORM cron.schedule('courtcheck-maintenance', '*/15 * * * *',
                          'SELECT public.run_courtcheck_maintenance()');
  ELSE
    RAISE WARNING 'pg_cron is not available on this database. Schedule "select public.run_courtcheck_maintenance()" every 15 minutes another way (supabase/README.md).';
  END IF;
END
$$;

NOTIFY pgrst, 'reload schema';

COMMIT;
