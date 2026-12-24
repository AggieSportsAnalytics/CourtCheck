-- Rollback for 20261224000000_processing_run_storage.sql. Apply first when
-- rolling back (before the 2026-12-23 rollbacks), and only after the Modal
-- worker that uploads to per-run folders has been reverted: this restores the
-- 2026-12-23 definition of complete_match_processing(), which accepts any
-- result path (the table's matches_artifact_paths_scoped CHECK still confines
-- it to the recording's own folder). No data is touched; rows completed with
-- per-run paths keep them and stay valid.

BEGIN;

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

NOTIFY pgrst, 'reload schema';

COMMIT;
