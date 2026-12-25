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
-- audit_log is never pruned. The 7,402 progress-tick rows written before
-- 20261223000000 are kept by the owner's decision (2026-12-24); no function in
-- this repository deletes audit rows.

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
