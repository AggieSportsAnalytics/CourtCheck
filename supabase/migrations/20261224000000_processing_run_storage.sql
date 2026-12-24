-- Per-run result storage (2026-12-24).
--
-- Closes the race left open by 20261223000001_processing_attempts.sql
-- (docs/2026-12-23-technical-audit.md, DB-2 "What remains"): results were
-- uploaded to fixed keys (<match id>/processed.mp4 and the heatmap PNGs) with
-- upsert, so a run that was superseded while uploading (reaped as stale, then
-- reprocessed) could overwrite the files of the run that replaced it, and the
-- row would point at the wrong video.
--
-- Every run now writes only to its own folder in the results bucket:
--
--   <match id>/runs/<processing attempt id>/processed.mp4
--   <match id>/runs/<processing attempt id>/{bounce,player}_heatmap.png
--   <match id>/runs/<processing attempt id>/player_shot_map.png
--
-- complete_match_processing() now refuses result paths outside the completing
-- attempt's folder, so a row can only reference files written by the run that
-- completed it. Rows completed before this migration keep their
-- <match id>/<file> keys; they stay valid (matches_artifact_paths_scoped still
-- holds) until a new run replaces them. Only the function changes: no table,
-- column, constraint, or data is touched, and code deployed before this
-- migration never calls the function, so it keeps working.

BEGIN;

CREATE OR REPLACE FUNCTION public.complete_match_processing(
  p_match_id uuid, p_attempt_id uuid, p_results jsonb
) RETURNS boolean
LANGUAGE plpgsql VOLATILE SET search_path = '' AS $$
DECLARE
  v_folder text := p_match_id::text || '/runs/' || p_attempt_id::text || '/';
  v_key text;
  v_path text;
BEGIN
  IF p_results IS NULL OR jsonb_typeof(p_results) <> 'object' THEN
    RAISE EXCEPTION 'p_results must be a JSON object' USING ERRCODE = '22023';
  END IF;
  IF coalesce(p_results ->> 'results_path', '') = '' THEN
    RAISE EXCEPTION 'results_path is required to mark a recording done' USING ERRCODE = '22023';
  END IF;

  -- Each artifact must be a file directly inside this attempt's folder.
  FOREACH v_key IN ARRAY ARRAY['results_path', 'bounce_heatmap_path', 'player_heatmap_path',
                               'player_shot_map_path'] LOOP
    v_path := p_results ->> v_key;
    IF v_path IS NOT NULL AND (
         NOT starts_with(v_path, v_folder)
         OR length(v_path) = length(v_folder)
         OR strpos(substr(v_path, length(v_folder) + 1), '/') > 0
         OR strpos(v_path, '..') > 0) THEN
      RAISE EXCEPTION '% must be a file in this attempt''s folder %', v_key, v_folder
        USING ERRCODE = '22023';
    END IF;
  END LOOP;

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

-- CREATE OR REPLACE keeps existing grants; restate them so this file is
-- correct on its own.
REVOKE EXECUTE ON FUNCTION public.complete_match_processing(uuid, uuid, jsonb) FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION public.complete_match_processing(uuid, uuid, jsonb) TO service_role;

NOTIFY pgrst, 'reload schema';

COMMIT;
