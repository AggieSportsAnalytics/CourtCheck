-- Assertions run by run_db_tests.sh after the 2026-12-23 migrations, against
-- both the fresh build and the production replica (with supabase/tests/seed.sql
-- loaded). Any failed ASSERT aborts the run (ON_ERROR_STOP).
\set ON_ERROR_STOP on
SELECT set_config('test.scenario', :'scenario', false);

CREATE SCHEMA IF NOT EXISTS test;

-- Make a row look idle for p_age, bypassing the updated_at trigger (superuser only).
CREATE OR REPLACE FUNCTION test.idle(p_id uuid, p_age interval) RETURNS void
LANGUAGE plpgsql AS $$
BEGIN
  PERFORM set_config('session_replication_role', 'replica', true);
  UPDATE public.matches SET updated_at = now() - p_age WHERE id = p_id;
  PERFORM set_config('session_replication_role', 'origin', true);
END
$$;

-- ===========================================================================
-- T1 schema shape
-- ===========================================================================
DO $$
DECLARE
  v text;
BEGIN
  SELECT format_type(atttypid, atttypmod) INTO v FROM pg_attribute
   WHERE attrelid = 'public.matches'::regclass AND attname = 'notes';
  ASSERT v = 'jsonb', 'notes must be jsonb, got ' || v;

  ASSERT (SELECT count(*) FROM pg_attribute WHERE attrelid = 'public.matches'::regclass
           AND attname IN ('camera_id', 'camera_match', 'updated_at', 'processing_attempt_id',
                           'processing_attempts', 'processing_started_at',
                           'processing_heartbeat_at', 'processing_finished_at')
           AND NOT attisdropped) = 8, 'expected columns missing';

  ASSERT (SELECT bool_and(attnotnull) FROM pg_attribute WHERE attrelid = 'public.matches'::regclass
           AND attname IN ('status', 'progress', 'user_id', 'created_at', 'updated_at')),
         'status/progress/user_id/created_at/updated_at must be NOT NULL';

  ASSERT (SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'matches_user_id_fkey')
         = 'FOREIGN KEY (user_id) REFERENCES auth.users(id) ON DELETE CASCADE', 'matches.user_id FK';
  ASSERT (SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'matches_player_id_fkey')
         LIKE 'FOREIGN KEY (player_id) REFERENCES %players(id) ON DELETE SET NULL', 'matches.player_id FK';
  ASSERT (SELECT count(*) FROM pg_constraint WHERE conrelid = 'public.matches'::regclass AND contype = 'f') = 2,
         'matches must have exactly two foreign keys';
  ASSERT (SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'players_user_id_fkey')
         LIKE '%ON DELETE CASCADE', 'players.user_id FK';
  ASSERT (SELECT count(*) FROM pg_constraint WHERE conrelid = 'public.matches'::regclass AND convalidated
           AND conname IN ('matches_status_check', 'matches_progress_range', 'matches_artifact_paths_scoped',
                           'matches_user_id_fkey', 'matches_player_id_fkey')) = 5,
         'constraints must exist and be validated';

  ASSERT (SELECT relrowsecurity FROM pg_class WHERE oid = 'public.matches'::regclass), 'RLS must be on';
  ASSERT (SELECT array_agg(policyname) FROM pg_policies WHERE schemaname = 'public' AND tablename = 'matches')
         = ARRAY['matches_select_own']::name[], 'matches must have only matches_select_own';

  ASSERT NOT has_function_privilege('anon', 'public.claim_match_processing(uuid, uuid)', 'EXECUTE'), 'anon claim';
  ASSERT NOT has_function_privilege('authenticated', 'public.complete_match_processing(uuid, uuid, jsonb)', 'EXECUTE'), 'auth complete';
  ASSERT NOT has_function_privilege('authenticated', 'public.delete_player(uuid, uuid)', 'EXECUTE'), 'auth delete_player';
  ASSERT NOT has_function_privilege('authenticated', 'public.run_courtcheck_maintenance()', 'EXECUTE'), 'auth maintenance';
  ASSERT NOT has_function_privilege('service_role', 'public.purge_audit_telemetry_noise(boolean)', 'EXECUTE'), 'purge is admin-only';
  ASSERT has_function_privilege('service_role', 'public.claim_match_processing(uuid, uuid)', 'EXECUTE'), 'service claim';
  ASSERT has_function_privilege('service_role', 'public.report_match_progress(uuid, uuid, real, text)', 'EXECUTE'), 'service progress';
  RAISE NOTICE 'ok T1 schema shape';
END
$$;

-- ===========================================================================
-- T2 data survived the migration (seed rows, notes content)
-- ===========================================================================
DO $$
BEGIN
  ASSERT (SELECT count(*) FROM public.matches) = 10, 'all seeded recordings present';
  ASSERT (SELECT notes FROM public.matches WHERE id = '30000000-0000-4000-8000-000000000001')
         = '[{"timestamp_sec": 12.5, "text": "Deep return"}]'::jsonb, 'notes JSON preserved';
  ASSERT (SELECT notes FROM public.matches WHERE id = '30000000-0000-4000-8000-000000000009') IS NULL,
         'NULL notes stay NULL';
  ASSERT (SELECT player_id FROM public.matches WHERE id = '30000000-0000-4000-8000-000000000002')
         = '10000000-0000-4000-8000-000000000001', 'template-bound recording kept its player';
  RAISE NOTICE 'ok T2 data preserved';
END
$$;

-- ===========================================================================
-- T3 constraints reject invalid rows
-- ===========================================================================
DO $$
DECLARE
  c_user CONSTANT uuid := 'aaaaaaaa-0000-4000-8000-000000000001';
  v_id uuid := gen_random_uuid();
BEGIN
  BEGIN
    INSERT INTO public.matches (id, user_id, status) VALUES (v_id, c_user, 'queued');
    RAISE EXCEPTION 'status check missing';
  EXCEPTION WHEN check_violation THEN NULL;
  END;
  BEGIN
    INSERT INTO public.matches (id, user_id, status, progress) VALUES (v_id, c_user, 'pending', 1.5);
    RAISE EXCEPTION 'progress check missing';
  EXCEPTION WHEN check_violation THEN NULL;
  END;
  BEGIN
    INSERT INTO public.matches (id, user_id, input_path) VALUES (v_id, c_user, gen_random_uuid() || '/x.mp4');
    RAISE EXCEPTION 'path scope check missing';
  EXCEPTION WHEN check_violation THEN NULL;
  END;
  BEGIN
    INSERT INTO public.matches (id, user_id, results_path) VALUES (v_id, c_user, v_id || '/../other/processed.mp4');
    RAISE EXCEPTION 'path traversal check missing';
  EXCEPTION WHEN check_violation THEN NULL;
  END;
  BEGIN
    INSERT INTO public.matches (id, user_id) VALUES (v_id, NULL);
    RAISE EXCEPTION 'user_id NOT NULL missing';
  EXCEPTION WHEN not_null_violation THEN NULL;
  END;
  BEGIN
    INSERT INTO public.matches (id, user_id) VALUES (v_id, gen_random_uuid());
    RAISE EXCEPTION 'user_id FK missing';
  EXCEPTION WHEN foreign_key_violation THEN NULL;
  END;
  -- defaults fill a minimal row
  INSERT INTO public.matches (user_id, input_path, id) VALUES (c_user, v_id || '/ok.mp4', v_id);
  ASSERT (SELECT status = 'pending' AND progress = 0 AND notes = '[]'::jsonb AND shots = '[]'::jsonb
            AND processing_attempts = 0 FROM public.matches WHERE id = v_id), 'defaults';
  DELETE FROM public.matches WHERE id = v_id;
  RAISE NOTICE 'ok T3 constraints';
END
$$;

-- ===========================================================================
-- T4 RLS and privileges, as each API role
-- ===========================================================================
BEGIN;
SET LOCAL ROLE authenticated;
SELECT set_config('request.jwt.claims', '{"sub":"aaaaaaaa-0000-4000-8000-000000000001","role":"authenticated"}', true);
DO $$
BEGIN
  ASSERT (SELECT count(*) FROM public.matches) = 5, 'coach A sees exactly their 5 recordings';
  ASSERT NOT EXISTS (SELECT 1 FROM public.matches WHERE user_id <> auth.uid()), 'no foreign rows visible';
  BEGIN
    INSERT INTO public.matches (user_id, status) VALUES (auth.uid(), 'pending');
    RAISE EXCEPTION 'authenticated INSERT must be denied';
  EXCEPTION WHEN insufficient_privilege THEN NULL;
  END;
  BEGIN
    UPDATE public.matches SET results_path = id || '/processed.mp4';
    RAISE EXCEPTION 'authenticated UPDATE must be denied';
  EXCEPTION WHEN insufficient_privilege THEN NULL;
  END;
  BEGIN
    DELETE FROM public.matches;
    RAISE EXCEPTION 'authenticated DELETE must be denied';
  EXCEPTION WHEN insufficient_privilege THEN NULL;
  END;
  BEGIN
    PERFORM public.claim_match_processing('30000000-0000-4000-8000-000000000001', auth.uid());
    RAISE EXCEPTION 'authenticated must not call claim';
  EXCEPTION WHEN insufficient_privilege THEN NULL;
  END;
  -- players: templates + own only (unchanged behavior)
  ASSERT (SELECT count(*) FROM public.players) = 4, 'coach A sees 2 templates + 2 own players';
  RAISE NOTICE 'ok T4 authenticated';
END
$$;
ROLLBACK;

BEGIN;
SET LOCAL ROLE anon;
DO $$
BEGIN
  BEGIN
    PERFORM count(*) FROM public.matches;
    RAISE EXCEPTION 'anon must not read matches';
  EXCEPTION WHEN insufficient_privilege THEN NULL;
  END;
  ASSERT (SELECT count(*) FROM public.players) = 0, 'anon sees no players';
  RAISE NOTICE 'ok T4 anon';
END
$$;
ROLLBACK;

-- ===========================================================================
-- T5 attempt state machine (as service_role, the API and worker role)
-- ===========================================================================
BEGIN;
SET LOCAL ROLE service_role;
DO $$
DECLARE
  c_match CONSTANT uuid := '30000000-0000-4000-8000-000000000009';
  c_owner CONSTANT uuid := 'bbbbbbbb-0000-4000-8000-000000000002';
  a1 uuid;
  a2 uuid;
  a3 uuid;
  v_path text;
  v_row public.matches;
BEGIN
  -- wrong owner, missing row: no attempt
  ASSERT NOT EXISTS (SELECT 1 FROM public.claim_match_processing(c_match, 'aaaaaaaa-0000-4000-8000-000000000001')), 'foreign claim';
  ASSERT NOT EXISTS (SELECT 1 FROM public.claim_match_processing(gen_random_uuid(), c_owner)), 'missing row claim';

  -- reprocess a done recording
  SELECT attempt_id, input_path INTO a1, v_path FROM public.claim_match_processing(c_match, c_owner);
  ASSERT a1 IS NOT NULL AND v_path = c_match || '/b1.mp4', 'claim returns attempt and storage key';
  SELECT * INTO v_row FROM public.matches WHERE id = c_match;
  ASSERT v_row.status = 'processing' AND v_row.processing_attempts = 1 AND v_row.error IS NULL
     AND v_row.processing_started_at IS NOT NULL AND v_row.processing_finished_at IS NULL, 'claimed row state';
  ASSERT NOT EXISTS (SELECT 1 FROM public.claim_match_processing(c_match, c_owner)), 'second claim must fail';

  ASSERT public.report_match_progress(c_match, a1, 0.25, 'Following the ball and players'), 'current attempt reports';
  ASSERT NOT public.report_match_progress(c_match, gen_random_uuid(), 0.9, 'x'), 'unknown attempt rejected';
  ASSERT (SELECT progress FROM public.matches WHERE id = c_match) = 0.25::real, 'progress written';
  ASSERT public.report_match_progress(c_match, a1, 7, NULL), 'out-of-range progress is clamped';
  ASSERT (SELECT progress = 1 AND processing_stage = 'Following the ball and players'
            FROM public.matches WHERE id = c_match), 'clamped, stage kept';

  BEGIN
    PERFORM public.complete_match_processing(c_match, a1, '{"fps": 30}');
    RAISE EXCEPTION 'complete without results_path must fail';
  EXCEPTION WHEN invalid_parameter_value THEN NULL;
  END;

  ASSERT public.complete_match_processing(c_match, a1, jsonb_build_object(
    'results_path', c_match || '/runs/' || a1 || '/processed.mp4', 'fps', 29.97, 'num_frames', 3000.0,
    'shot_count', 20, 'rally_count', 7, 'bounce_count', 31, 'in_bounds_bounces', 25, 'out_bounds_bounces', 6,
    'forehand_count', 10, 'backhand_count', 7, 'serve_count', 3, 'scouting_report', 'report',
    'shots', jsonb_build_array(jsonb_build_object('frame', 1)), 'coverage_grid', NULL,
    'rallies', '[]'::jsonb, 'rally_summary', jsonb_build_object('total', 7))), 'complete current attempt';
  SELECT * INTO v_row FROM public.matches WHERE id = c_match;
  ASSERT v_row.status = 'done' AND v_row.progress = 1 AND v_row.num_frames = 3000 AND v_row.shot_count = 20
     AND v_row.shots = '[{"frame": 1}]'::jsonb AND v_row.coverage_grid = '[]'::jsonb
     AND v_row.bounce_heatmap_path IS NULL AND v_row.processing_finished_at IS NOT NULL, 'completed row state';
  ASSERT NOT public.complete_match_processing(c_match, a1, jsonb_build_object('results_path', c_match || '/runs/' || a1 || '/processed.mp4')),
         'a finished attempt cannot complete twice';
  ASSERT NOT public.fail_match_processing(c_match, a1, 'late failure'), 'a finished attempt cannot fail the row';
  ASSERT (SELECT status FROM public.matches WHERE id = c_match) = 'done', 'late failure ignored';

  -- reprocess again; the old attempt is now stale and can change nothing
  SELECT attempt_id INTO a2 FROM public.claim_match_processing(c_match, c_owner);
  ASSERT a2 IS NOT NULL AND a2 <> a1, 'new attempt id';
  ASSERT NOT public.report_match_progress(c_match, a1, 0.5, 'stale'), 'stale progress rejected';
  ASSERT NOT public.complete_match_processing(c_match, a1, jsonb_build_object('results_path', c_match || '/runs/' || a1 || '/processed.mp4')),
         'stale completion rejected';
  ASSERT NOT public.fail_match_processing(c_match, a1, 'stale failure'), 'stale failure rejected';
  ASSERT (SELECT processing_attempts FROM public.matches WHERE id = c_match) = 2, 'attempt counter';

  -- dispatch failure before the worker reported: allowed only while unstarted
  ASSERT public.fail_match_processing(c_match, a2, 'We could not start processing.', true), 'fail unstarted attempt';
  SELECT attempt_id INTO a3 FROM public.claim_match_processing(c_match, c_owner);
  ASSERT public.report_match_progress(c_match, a3, 0.1, 'Downloading recording'), 'worker started';
  ASSERT NOT public.fail_match_processing(c_match, a3, 'dispatch failed', true), 'started attempt is not failed by dispatch';
  ASSERT public.fail_match_processing(c_match, a3, '   '), 'worker failure';
  ASSERT (SELECT error FROM public.matches WHERE id = c_match) = 'Processing failed. Please try again.', 'blank error defaulted';

  -- a recording without an upload cannot be claimed
  UPDATE public.matches SET input_path = NULL WHERE id = '30000000-0000-4000-8000-000000000008';
  ASSERT NOT EXISTS (SELECT 1 FROM public.claim_match_processing('30000000-0000-4000-8000-000000000008', c_owner)),
         'no upload, no claim';
  RAISE NOTICE 'ok T5 attempt state machine';
END
$$;
ROLLBACK;

-- ===========================================================================
-- T5b per-run result paths: a run publishes only files from its own folder,
-- so a run superseded while uploading cannot replace its successor's files
-- ===========================================================================
BEGIN;
SET LOCAL ROLE service_role;
DO $$
DECLARE
  c_match CONSTANT uuid := '30000000-0000-4000-8000-000000000009';
  c_owner CONSTANT uuid := 'bbbbbbbb-0000-4000-8000-000000000002';
  a uuid;
  b uuid;
  v_before text;
  v_bad jsonb;
  v_row public.matches;
BEGIN
  SELECT results_path INTO v_before FROM public.matches WHERE id = c_match;
  SELECT attempt_id INTO a FROM public.claim_match_processing(c_match, c_owner);
  -- run A stops responding and is failed; the coach reprocesses (run B)
  ASSERT public.fail_match_processing(c_match, a, 'Processing stopped responding.'), 'run A failed';
  SELECT attempt_id INTO b FROM public.claim_match_processing(c_match, c_owner);
  ASSERT b IS NOT NULL AND b <> a, 'run B claimed';

  -- A's upload lands late: its completion changes nothing
  ASSERT NOT public.complete_match_processing(c_match, a, jsonb_build_object(
    'results_path', c_match || '/runs/' || a || '/processed.mp4')), 'late completion of run A rejected';
  ASSERT (SELECT results_path FROM public.matches WHERE id = c_match) = v_before, 'row untouched by run A';

  -- B may not publish files outside its own folder
  FOREACH v_bad IN ARRAY ARRAY[
    jsonb_build_object('results_path', c_match || '/runs/' || a || '/processed.mp4'),
    jsonb_build_object('results_path', c_match || '/processed.mp4'),
    jsonb_build_object('results_path', c_match || '/runs/' || b || '/'),
    jsonb_build_object('results_path', c_match || '/runs/' || b || '/nested/processed.mp4'),
    jsonb_build_object('results_path', c_match || '/runs/' || b || '/../' || a || '/processed.mp4'),
    jsonb_build_object('results_path', gen_random_uuid() || '/runs/' || b || '/processed.mp4'),
    jsonb_build_object('results_path', c_match || '/runs/' || b || '/processed.mp4',
                       'bounce_heatmap_path', c_match || '/runs/' || a || '/bounce_heatmap.png')
  ] LOOP
    BEGIN
      PERFORM public.complete_match_processing(c_match, b, v_bad);
      RAISE EXCEPTION 'completion with % must be rejected', v_bad;
    EXCEPTION WHEN invalid_parameter_value THEN NULL;
    END;
  END LOOP;
  ASSERT (SELECT status FROM public.matches WHERE id = c_match) = 'processing', 'rejected completions changed nothing';

  ASSERT public.complete_match_processing(c_match, b, jsonb_build_object(
    'results_path',         c_match || '/runs/' || b || '/processed.mp4',
    'bounce_heatmap_path',  c_match || '/runs/' || b || '/bounce_heatmap.png',
    'player_heatmap_path',  NULL,
    'player_shot_map_path', c_match || '/runs/' || b || '/player_shot_map.png')), 'run B publishes';
  SELECT * INTO v_row FROM public.matches WHERE id = c_match;
  ASSERT v_row.status = 'done' AND v_row.processing_attempt_id = b
     AND v_row.results_path = c_match || '/runs/' || b || '/processed.mp4'
     AND v_row.bounce_heatmap_path = c_match || '/runs/' || b || '/bounce_heatmap.png'
     AND v_row.player_heatmap_path IS NULL, 'row references only run B''s files';
  RAISE NOTICE 'ok T5b per-run result paths';
END
$$;
ROLLBACK;

-- ===========================================================================
-- T6 reaper, pending expiry, maintenance
-- ===========================================================================
BEGIN;
SELECT test.idle('30000000-0000-4000-8000-000000000003', interval '21 minutes');
SET LOCAL ROLE service_role;
DO $$
DECLARE
  v_count integer;
  v_result jsonb;
BEGIN
  BEGIN
    PERFORM public.reap_stale_processing(interval '1 minute');
    RAISE EXCEPTION 'short reap window must be rejected';
  EXCEPTION WHEN invalid_parameter_value THEN NULL;
  END;
  BEGIN
    PERFORM public.expire_stale_pending(interval '1 hour');
    RAISE EXCEPTION 'short pending window must be rejected';
  EXCEPTION WHEN invalid_parameter_value THEN NULL;
  END;

  -- the live row was created 45 days ago but written to just now: not stale
  SELECT count(*) INTO v_count FROM public.reap_stale_processing();
  ASSERT v_count = 1, 'exactly the idle processing row is reaped, got ' || v_count;
  ASSERT (SELECT status = 'failed' AND progress = 0 AND error LIKE 'Processing stopped responding%'
            FROM public.matches WHERE id = '30000000-0000-4000-8000-000000000003'), 'stuck row failed';
  ASSERT (SELECT status FROM public.matches WHERE id = '30000000-0000-4000-8000-000000000004') = 'processing',
         'live legacy run (old created_at, fresh writes) untouched';

  v_result := public.run_courtcheck_maintenance();
  ASSERT v_result = '{"expired_pending": 2, "reaped_processing": 0}'::jsonb, 'maintenance result ' || v_result;
  ASSERT (SELECT error FROM public.matches WHERE id = '30000000-0000-4000-8000-000000000005')
         = 'The upload did not finish. Upload the recording again.', 'abandoned upload message';
  ASSERT (SELECT error FROM public.matches WHERE id = '30000000-0000-4000-8000-000000000006')
         = 'Processing never started. Press Reprocess to try again.', 'uploaded-but-never-started message';
  ASSERT (SELECT status FROM public.matches WHERE id = '30000000-0000-4000-8000-000000000007') = 'pending',
         'in-progress upload untouched';
  ASSERT (SELECT count(*) FROM public.rate_limit_events) = 2, 'rate-limit events older than 24h pruned';

  -- a reaped attempt is dead: its worker can no longer write
  ASSERT (SELECT count(*) FROM public.claim_match_processing('30000000-0000-4000-8000-000000000003',
            'aaaaaaaa-0000-4000-8000-000000000001')) = 1, 'reaped row can be reprocessed';
  RAISE NOTICE 'ok T6 reaper and maintenance';
END
$$;
ROLLBACK;

-- ===========================================================================
-- T7 deletion rules
-- ===========================================================================
BEGIN;
SET LOCAL ROLE service_role;
DO $$
DECLARE
  v_paths text[];
BEGIN
  BEGIN
    PERFORM public.delete_player('20000000-0000-4000-8000-0000000000a1', 'bbbbbbbb-0000-4000-8000-000000000002');
    RAISE EXCEPTION 'deleting another coach''s player must fail';
  EXCEPTION WHEN no_data_found THEN NULL;
  END;
  BEGIN
    PERFORM public.delete_player('10000000-0000-4000-8000-000000000001', 'aaaaaaaa-0000-4000-8000-000000000001');
    RAISE EXCEPTION 'template players are not deletable';
  EXCEPTION WHEN no_data_found THEN NULL;
  END;

  SELECT array_agg(results_path) INTO v_paths
    FROM public.delete_player('20000000-0000-4000-8000-0000000000a1', 'aaaaaaaa-0000-4000-8000-000000000001');
  ASSERT v_paths = ARRAY['30000000-0000-4000-8000-000000000001/processed.mp4'], 'storage keys returned';
  ASSERT NOT EXISTS (SELECT 1 FROM public.matches WHERE id = '30000000-0000-4000-8000-000000000001'), 'recording deleted';
  ASSERT NOT EXISTS (SELECT 1 FROM public.players WHERE id = '20000000-0000-4000-8000-0000000000a1'), 'player deleted';

  ASSERT NOT EXISTS (SELECT 1 FROM public.delete_player('20000000-0000-4000-8000-0000000000a2',
                                                        'aaaaaaaa-0000-4000-8000-000000000001')),
         'player without recordings';
  ASSERT NOT EXISTS (SELECT 1 FROM public.players WHERE id = '20000000-0000-4000-8000-0000000000a2'), 'deleted';
  RAISE NOTICE 'ok T7 delete_player';
END
$$;
ROLLBACK;

BEGIN;
DO $$
BEGIN
  -- Deleting a player outside the API unlinks recordings instead of failing.
  DELETE FROM public.players WHERE id = '20000000-0000-4000-8000-0000000000b1';
  ASSERT (SELECT player_id FROM public.matches WHERE id = '30000000-0000-4000-8000-000000000009') IS NULL,
         'player delete sets recording.player_id NULL';
  -- Deleting an account removes its players and recordings (previously blocked
  -- by the player_id FK or left orphaned rows).
  DELETE FROM auth.users WHERE id = 'cccccccc-0000-4000-8000-000000000003';
  ASSERT NOT EXISTS (SELECT 1 FROM public.matches WHERE user_id = 'cccccccc-0000-4000-8000-000000000003'), 'recordings cascade';
  ASSERT NOT EXISTS (SELECT 1 FROM public.players WHERE user_id = 'cccccccc-0000-4000-8000-000000000003'), 'players cascade';
  RAISE NOTICE 'ok T7 foreign-key deletion rules';
END
$$;
ROLLBACK;

-- ===========================================================================
-- T8 audit log and updated_at
-- ===========================================================================
BEGIN;
DO $$
DECLARE
  c_match CONSTANT uuid := '30000000-0000-4000-8000-000000000009';
  v_before bigint;
  v_updated timestamptz;
BEGIN
  PERFORM test.idle(c_match, interval '1 hour');
  SELECT count(*) INTO v_before FROM public.audit_log WHERE row_id = c_match::text;
  UPDATE public.matches SET progress = 0.5 WHERE id = c_match;
  UPDATE public.matches SET processing_stage = 'Rendering' WHERE id = c_match;
  UPDATE public.matches SET name = name WHERE id = c_match;
  ASSERT (SELECT count(*) FROM public.audit_log WHERE row_id = c_match::text) = v_before,
         'telemetry-only and no-op updates are not audited';
  SELECT updated_at INTO v_updated FROM public.matches WHERE id = c_match;
  ASSERT v_updated > now() - interval '1 minute', 'updated_at bumped on update';
  UPDATE public.matches SET name = 'Renamed' WHERE id = c_match;
  ASSERT (SELECT count(*) FROM public.audit_log WHERE row_id = c_match::text) = v_before + 1,
         'a real change is audited';

  IF current_setting('test.scenario') = 'replica' THEN
    -- 3 progress ticks + 1 no-op written by the pre-migration trigger
    ASSERT public.purge_audit_telemetry_noise() = 4, 'dry run counts legacy noise';
    ASSERT public.purge_audit_telemetry_noise(true) = 4, 'purge deletes it';
  ELSE
    ASSERT public.purge_audit_telemetry_noise() = 0, 'fresh build logs no noise';
  END IF;
  ASSERT public.purge_audit_telemetry_noise() = 0, 'nothing left to purge';
  ASSERT EXISTS (SELECT 1 FROM public.audit_log WHERE op = 'INSERT'), 'meaningful audit rows kept';
  RAISE NOTICE 'ok T8 audit and updated_at';
END
$$;
ROLLBACK;

\echo 'assertions passed'
