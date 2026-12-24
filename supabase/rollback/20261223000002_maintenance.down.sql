-- Rollback for 20261223000002_maintenance.sql. Apply first when rolling back.
-- Leaves the pg_cron extension installed (dropping it deletes every job).

BEGIN;

DO $$
BEGIN
  IF to_regclass('cron.job') IS NOT NULL THEN
    PERFORM cron.unschedule(jobid) FROM cron.job WHERE jobname = 'courtcheck-maintenance';
  END IF;
END
$$;

DROP FUNCTION IF EXISTS public.run_courtcheck_maintenance();
DROP FUNCTION IF EXISTS public.purge_audit_telemetry_noise(boolean);

NOTIFY pgrst, 'reload schema';

COMMIT;
