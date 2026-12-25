-- Processing attempts (2026-12-23).
--
-- Fixes the weakness Copilot flagged on PR #82 and its root cause
-- (docs/2026-12-23-technical-audit.md, DB-2/DB-3/DB-4): a processing run had no
-- identity, so
--   * the stuck-run reaper had to judge liveness by matches.created_at, which is
--     the upload time, not the start of the current attempt;
--   * /api/trigger-process could start two GPU runs for one recording
--     (status was read, then written unconditionally);
--   * a stale or duplicate run could overwrite a newer run's status or results;
--   * results were written by ~9 separate UPDATEs.
--
-- Each run is now an attempt with its own id. Every state transition is a
-- single guarded statement in one of the functions below; a write from any
-- attempt other than the current one changes nothing and reports false.
--
--   claim_match_processing     pending|done|failed -> processing (new attempt)
--   report_match_progress      progress/stage heartbeat; false => stop working
--   complete_match_processing  processing -> done, all results in one statement
--   fail_match_processing      processing -> failed
--   reap_stale_processing      processing with no write for 20 min -> failed
--   expire_stale_pending       pending for 24 h (upload never finished) -> failed
--   delete_player              player + their recordings in one transaction
--
-- All functions are SECURITY INVOKER and executable only by service_role (the
-- Vercel API routes and the Modal worker). Additive: code deployed before this
-- migration keeps working after it.

BEGIN;

ALTER TABLE public.matches
  ADD COLUMN IF NOT EXISTS processing_attempt_id   uuid,
  ADD COLUMN IF NOT EXISTS processing_attempts     integer NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS processing_started_at   timestamptz,
  ADD COLUMN IF NOT EXISTS processing_heartbeat_at timestamptz,
  ADD COLUMN IF NOT EXISTS processing_finished_at  timestamptz;

-- The reaper and pending expiry scan only these two states.
CREATE INDEX IF NOT EXISTS matches_in_flight_idx
  ON public.matches (updated_at)
  WHERE status IN ('pending', 'processing');

-- ---------------------------------------------------------------------------
-- claim: start a new attempt. Returns no row if the recording does not belong
-- to p_user_id, has no upload, or is already processing — concurrent callers
-- serialize on the row lock and exactly one of them gets the attempt.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.claim_match_processing(p_match_id uuid, p_user_id uuid)
RETURNS TABLE (attempt_id uuid, input_path text)
LANGUAGE sql VOLATILE SET search_path = '' AS $$
  UPDATE public.matches m
     SET status                  = 'processing',
         progress                = 0.005,
         processing_stage        = 'Queueing compute',
         error                   = NULL,
         processing_attempt_id   = gen_random_uuid(),
         processing_attempts     = m.processing_attempts + 1,
         processing_started_at   = t.ts,
         processing_heartbeat_at = t.ts,
         processing_finished_at  = NULL
    FROM (SELECT clock_timestamp() AS ts) t
   WHERE m.id = p_match_id
     AND m.user_id = p_user_id
     AND m.status <> 'processing'
     AND m.input_path IS NOT NULL
  RETURNING m.processing_attempt_id, m.input_path
$$;

-- ---------------------------------------------------------------------------
-- progress heartbeat. false means this attempt is no longer current (superseded,
-- reaped, failed, or the recording was deleted) and the worker should stop.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.report_match_progress(
  p_match_id uuid, p_attempt_id uuid, p_progress real, p_stage text DEFAULT NULL
) RETURNS boolean
LANGUAGE sql VOLATILE SET search_path = '' AS $$
  WITH updated AS (
    UPDATE public.matches
       SET progress                = greatest(0::real, least(1::real, p_progress)),
           processing_stage        = coalesce(p_stage, processing_stage),
           processing_heartbeat_at = clock_timestamp()
     WHERE id = p_match_id
       AND processing_attempt_id = p_attempt_id
       AND status = 'processing'
    RETURNING 1
  )
  SELECT EXISTS (SELECT 1 FROM updated)
$$;

-- ---------------------------------------------------------------------------
-- complete: every result column and status='done' in one statement.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.complete_match_processing(
  p_match_id uuid, p_attempt_id uuid, p_results jsonb
) RETURNS boolean
LANGUAGE plpgsql VOLATILE SET search_path = '' AS $$
BEGIN
  IF p_results IS NULL OR jsonb_typeof(p_results) <> 'object' THEN
    RAISE EXCEPTION 'p_results must be a JSON object' USING ERRCODE = '22023';
  END IF;
  IF coalesce(p_results ->> 'results_path', '') = '' THEN
    RAISE EXCEPTION 'results_path is required to mark a recording done' USING ERRCODE = '22023';
  END IF;

  UPDATE public.matches
     SET status                  = 'done',
         progress                = 1,
         error                   = NULL,
         processing_heartbeat_at = clock_timestamp(),
         processing_finished_at  = clock_timestamp(),
         results_path            = p_results ->> 'results_path',
         bounce_heatmap_path     = p_results ->> 'bounce_heatmap_path',
         player_heatmap_path     = p_results ->> 'player_heatmap_path',
         player_shot_map_path    = p_results ->> 'player_shot_map_path',
         fps                     = (p_results ->> 'fps')::real,
         num_frames              = (p_results ->> 'num_frames')::numeric::integer,
         bounce_count            = (p_results ->> 'bounce_count')::numeric::integer,
         shot_count              = (p_results ->> 'shot_count')::numeric::integer,
         rally_count             = (p_results ->> 'rally_count')::numeric::integer,
         in_bounds_bounces       = (p_results ->> 'in_bounds_bounces')::numeric::integer,
         out_bounds_bounces      = (p_results ->> 'out_bounds_bounces')::numeric::integer,
         forehand_count          = (p_results ->> 'forehand_count')::numeric::integer,
         backhand_count          = (p_results ->> 'backhand_count')::numeric::integer,
         serve_count             = (p_results ->> 'serve_count')::numeric::integer,
         scouting_report         = p_results ->> 'scouting_report',
         shots                   = coalesce(nullif(p_results -> 'shots', 'null'::jsonb), '[]'::jsonb),
         coverage_grid           = coalesce(nullif(p_results -> 'coverage_grid', 'null'::jsonb), '[]'::jsonb),
         position_summary        = coalesce(nullif(p_results -> 'position_summary', 'null'::jsonb), '{}'::jsonb),
         net_approach_summary    = coalesce(nullif(p_results -> 'net_approach_summary', 'null'::jsonb), '{}'::jsonb),
         error_summary           = coalesce(nullif(p_results -> 'error_summary', 'null'::jsonb), '{}'::jsonb),
         rallies                 = coalesce(nullif(p_results -> 'rallies', 'null'::jsonb), '[]'::jsonb),
         rally_summary           = coalesce(nullif(p_results -> 'rally_summary', 'null'::jsonb), '{}'::jsonb)
   WHERE id = p_match_id
     AND processing_attempt_id = p_attempt_id
     AND status = 'processing';
  RETURN FOUND;
END
$$;

-- ---------------------------------------------------------------------------
-- fail. p_only_if_unstarted limits it to attempts whose worker never reported
-- (used by the API when the Modal dispatch itself fails).
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.fail_match_processing(
  p_match_id uuid, p_attempt_id uuid, p_error text, p_only_if_unstarted boolean DEFAULT false
) RETURNS boolean
LANGUAGE sql VOLATILE SET search_path = '' AS $$
  WITH updated AS (
    UPDATE public.matches
       SET status                 = 'failed',
           progress               = 0,
           error                  = left(coalesce(nullif(btrim(p_error), ''), 'Processing failed. Please try again.'), 500),
           processing_finished_at = clock_timestamp()
     WHERE id = p_match_id
       AND processing_attempt_id = p_attempt_id
       AND status = 'processing'
       AND (NOT p_only_if_unstarted OR processing_heartbeat_at <= processing_started_at)
    RETURNING 1
  )
  SELECT EXISTS (SELECT 1 FROM updated)
$$;

-- ---------------------------------------------------------------------------
-- reap: processing rows nothing has written to for p_stale_after. updated_at
-- moves on every progress write from the worker (new and pre-attempt code
-- alike), so a live run is never reaped: the longest silent phase in the
-- pipeline is the 15-minute encode budget. Modal kills a run at 30 minutes, so
-- a dead attempt is reaped at most ~20 minutes after its last write.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.reap_stale_processing(
  p_stale_after interval DEFAULT interval '20 minutes', p_match_id uuid DEFAULT NULL
) RETURNS TABLE (match_id uuid, attempt_id uuid, last_activity_at timestamptz)
LANGUAGE plpgsql VOLATILE SET search_path = '' AS $$
BEGIN
  IF p_stale_after < interval '10 minutes' THEN
    RAISE EXCEPTION 'p_stale_after must be at least 10 minutes' USING ERRCODE = '22023';
  END IF;

  RETURN QUERY
  WITH stale AS (
    SELECT s.id, s.updated_at AS seen_at
      FROM public.matches s
     WHERE s.status = 'processing'
       AND (p_match_id IS NULL OR s.id = p_match_id)
       AND s.updated_at < now() - p_stale_after
       FOR UPDATE SKIP LOCKED
  ), reaped AS (
    UPDATE public.matches m
       SET status                 = 'failed',
           progress               = 0,
           error                  = 'Processing stopped responding. Press Reprocess to try again.',
           processing_finished_at = clock_timestamp()
      FROM stale
     WHERE m.id = stale.id
    RETURNING m.id, m.processing_attempt_id, stale.seen_at
  )
  SELECT r.id, r.processing_attempt_id, r.seen_at FROM reaped r;
END
$$;

-- ---------------------------------------------------------------------------
-- expire pending: create-upload inserts the row before the browser uploads, and
-- trigger-process moves it on. A row still pending after p_older_than was
-- abandoned (signed upload URLs expire after 2 hours).
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.expire_stale_pending(
  p_older_than interval DEFAULT interval '24 hours'
) RETURNS TABLE (match_id uuid, upload_found boolean)
LANGUAGE plpgsql VOLATILE SET search_path = '' AS $$
BEGIN
  IF p_older_than < interval '3 hours' THEN
    RAISE EXCEPTION 'p_older_than must be at least 3 hours' USING ERRCODE = '22023';
  END IF;

  RETURN QUERY
  WITH stale AS (
    SELECT s.id,
           EXISTS (SELECT 1 FROM storage.objects o
                    WHERE o.bucket_id = 'raw-videos' AND o.name = s.input_path) AS has_upload
      FROM public.matches s
     WHERE s.status = 'pending'
       AND s.created_at < now() - p_older_than
       FOR UPDATE OF s SKIP LOCKED
  ), expired AS (
    UPDATE public.matches m
       SET status   = 'failed',
           progress = 0,
           error    = CASE WHEN stale.has_upload
                           THEN 'Processing never started. Press Reprocess to try again.'
                           ELSE 'The upload did not finish. Upload the recording again.'
                      END
      FROM stale
     WHERE m.id = stale.id
    RETURNING m.id, stale.has_upload
  )
  SELECT e.id, e.has_upload FROM expired e;
END
$$;

-- ---------------------------------------------------------------------------
-- delete_player: the roster's "delete player and their recordings" action as
-- one transaction. Returns the deleted recordings' Storage keys so the caller
-- can remove the objects. Locking the player first means a concurrent upload
-- bound to this player either lands before (and is deleted) or fails its FK.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.delete_player(p_player_id uuid, p_user_id uuid)
RETURNS TABLE (
  match_id uuid, input_path text, results_path text,
  bounce_heatmap_path text, player_heatmap_path text, player_shot_map_path text
)
LANGUAGE plpgsql VOLATILE SET search_path = '' AS $$
BEGIN
  PERFORM 1 FROM public.players p
   WHERE p.id = p_player_id AND p.user_id = p_user_id
     FOR UPDATE;
  IF NOT FOUND THEN
    RAISE EXCEPTION 'player not found' USING ERRCODE = 'P0002';
  END IF;

  RETURN QUERY
  WITH deleted AS (
    DELETE FROM public.matches m
     WHERE m.player_id = p_player_id AND m.user_id = p_user_id
    RETURNING m.id, m.input_path, m.results_path, m.bounce_heatmap_path,
              m.player_heatmap_path, m.player_shot_map_path
  )
  SELECT d.id, d.input_path, d.results_path, d.bounce_heatmap_path,
         d.player_heatmap_path, d.player_shot_map_path
    FROM deleted d;

  DELETE FROM public.players p WHERE p.id = p_player_id AND p.user_id = p_user_id;
END
$$;

-- ---------------------------------------------------------------------------
-- Privileges: service_role only.
-- ---------------------------------------------------------------------------
DO $$
DECLARE
  f text;
BEGIN
  FOREACH f IN ARRAY ARRAY[
    'public.claim_match_processing(uuid, uuid)',
    'public.report_match_progress(uuid, uuid, real, text)',
    'public.complete_match_processing(uuid, uuid, jsonb)',
    'public.fail_match_processing(uuid, uuid, text, boolean)',
    'public.reap_stale_processing(interval, uuid)',
    'public.expire_stale_pending(interval)',
    'public.delete_player(uuid, uuid)'
  ] LOOP
    EXECUTE format('REVOKE EXECUTE ON FUNCTION %s FROM PUBLIC, anon, authenticated', f);
    EXECUTE format('GRANT EXECUTE ON FUNCTION %s TO service_role', f);
  END LOOP;
END
$$;

-- PostgREST caches the schema; make the new functions callable immediately.
NOTIFY pgrst, 'reload schema';

COMMIT;
