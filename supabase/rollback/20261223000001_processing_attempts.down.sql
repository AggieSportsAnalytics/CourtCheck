-- Rollback for 20261223000001_processing_attempts.sql. Apply after the
-- maintenance rollback and only after the application code that calls these
-- functions has been reverted (the API and the Modal worker would fail).
-- Drops the attempt metadata columns; no recording data is touched.

BEGIN;

DROP FUNCTION IF EXISTS public.claim_match_processing(uuid, uuid);
DROP FUNCTION IF EXISTS public.report_match_progress(uuid, uuid, real, text);
DROP FUNCTION IF EXISTS public.complete_match_processing(uuid, uuid, jsonb);
DROP FUNCTION IF EXISTS public.fail_match_processing(uuid, uuid, text, boolean);
DROP FUNCTION IF EXISTS public.reap_stale_processing(interval, uuid);
DROP FUNCTION IF EXISTS public.expire_stale_pending(interval);
DROP FUNCTION IF EXISTS public.delete_player(uuid, uuid);

DROP INDEX IF EXISTS public.matches_in_flight_idx;

ALTER TABLE public.matches
  DROP COLUMN IF EXISTS processing_attempt_id,
  DROP COLUMN IF EXISTS processing_attempts,
  DROP COLUMN IF EXISTS processing_started_at,
  DROP COLUMN IF EXISTS processing_heartbeat_at,
  DROP COLUMN IF EXISTS processing_finished_at;

NOTIFY pgrst, 'reload schema';

COMMIT;
