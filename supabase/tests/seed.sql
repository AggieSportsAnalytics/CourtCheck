-- Synthetic data mirroring the states observed in production on 2026-12-23
-- (docs/2026-12-23-technical-audit.md). Valid both before the 2026-12-23
-- migrations (production replica) and after them (fresh build).
--
-- Owners: A = coach with recordings, B = second coach, C = account with data
-- that the tests delete to exercise the cascades.

INSERT INTO auth.users (id, email) VALUES
  ('aaaaaaaa-0000-4000-8000-000000000001', 'coach-a@example.test'),
  ('bbbbbbbb-0000-4000-8000-000000000002', 'coach-b@example.test'),
  ('cccccccc-0000-4000-8000-000000000003', 'coach-c@example.test');

INSERT INTO public.players (id, name, user_id, handedness) VALUES
  ('10000000-0000-4000-8000-000000000001', 'Template One', NULL, 'right'),
  ('10000000-0000-4000-8000-000000000002', 'Template Two', NULL, 'left'),
  ('20000000-0000-4000-8000-0000000000a1', 'Player A1',   'aaaaaaaa-0000-4000-8000-000000000001', 'right'),
  ('20000000-0000-4000-8000-0000000000a2', 'Player A2',   'aaaaaaaa-0000-4000-8000-000000000001', 'left'),
  ('20000000-0000-4000-8000-0000000000b1', 'Player B1',   'bbbbbbbb-0000-4000-8000-000000000002', 'right'),
  ('20000000-0000-4000-8000-0000000000c1', 'Player C1',   'cccccccc-0000-4000-8000-000000000003', 'right');

INSERT INTO public.matches
  (id, user_id, player_id, status, progress, processing_stage, error, name,
   input_path, results_path, bounce_heatmap_path, player_heatmap_path, player_shot_map_path,
   fps, num_frames, shot_count, rally_count, forehand_count, backhand_count, serve_count,
   scouting_report, notes, keypoints, shots, rally_summary, created_at)
VALUES
  -- done, bound to an owned player, notes stored as JSON text (production shape)
  ('30000000-0000-4000-8000-000000000001', 'aaaaaaaa-0000-4000-8000-000000000001',
   '20000000-0000-4000-8000-0000000000a1', 'done', 1, 'Generating heatmaps and scouting report', NULL, 'A1 vs Opp',
   '30000000-0000-4000-8000-000000000001/a1.mp4', '30000000-0000-4000-8000-000000000001/processed.mp4',
   '30000000-0000-4000-8000-000000000001/bounce_heatmap.png', '30000000-0000-4000-8000-000000000001/player_heatmap.png',
   '30000000-0000-4000-8000-000000000001/player_shot_map.png',
   30, 5400, 42, 12, 20, 15, 7, '1) Match Snapshot\nYou played 12 rallies.',
   '[{"timestamp_sec": 12.5, "text": "Deep return"}]', '[{"type": "set_start", "timestamp_sec": 0}]',
   '[{"frame": 100, "stroke": "forehand", "player": 1, "in": true}]', '{"total": 12}', now() - interval '20 days'),
  -- done, bound to a template player (one production row is like this)
  ('30000000-0000-4000-8000-000000000002', 'aaaaaaaa-0000-4000-8000-000000000001',
   '10000000-0000-4000-8000-000000000001', 'done', 1, NULL, NULL, NULL,
   '30000000-0000-4000-8000-000000000002/t1.mp4', '30000000-0000-4000-8000-000000000002/processed.mp4',
   NULL, NULL, NULL, 30, 900, 5, 2, 3, 1, 1, NULL, NULL, '[]', '[]', '{}', now() - interval '19 days'),
  -- processing for two months: the reaper must fail it
  ('30000000-0000-4000-8000-000000000003', 'aaaaaaaa-0000-4000-8000-000000000001',
   NULL, 'processing', 0.17, 'Following the ball and players', NULL, NULL,
   '30000000-0000-4000-8000-000000000003/stuck.mp4', NULL, NULL, NULL, NULL,
   NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, '[]', '[]', '{}', now() - interval '60 days'),
  -- processing right now under pre-attempt code: must NOT be reaped
  ('30000000-0000-4000-8000-000000000004', 'aaaaaaaa-0000-4000-8000-000000000001',
   NULL, 'processing', 0.30, 'Following the ball and players', NULL, NULL,
   '30000000-0000-4000-8000-000000000004/live.mp4', NULL, NULL, NULL, NULL,
   NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, '[]', '[]', '{}', now() - interval '45 days'),
  -- pending for 40 days, upload never landed
  ('30000000-0000-4000-8000-000000000005', 'aaaaaaaa-0000-4000-8000-000000000001',
   NULL, 'pending', 0, NULL, NULL, NULL,
   '30000000-0000-4000-8000-000000000005/abandoned.mp4', NULL, NULL, NULL, NULL,
   NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, '[]', '[]', '{}', now() - interval '40 days'),
  -- pending for 30 days, upload landed but processing never started
  ('30000000-0000-4000-8000-000000000006', 'bbbbbbbb-0000-4000-8000-000000000002',
   NULL, 'pending', 0, NULL, NULL, NULL,
   '30000000-0000-4000-8000-000000000006/uploaded.mp4', NULL, NULL, NULL, NULL,
   NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, '[]', '[]', '{}', now() - interval '30 days'),
  -- pending for 10 minutes: an upload in progress, must be left alone
  ('30000000-0000-4000-8000-000000000007', 'bbbbbbbb-0000-4000-8000-000000000002',
   NULL, 'pending', 0, NULL, NULL, NULL,
   '30000000-0000-4000-8000-000000000007/uploading.mp4', NULL, NULL, NULL, NULL,
   NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, '[]', '[]', '{}', now() - interval '10 minutes'),
  -- failed
  ('30000000-0000-4000-8000-000000000008', 'bbbbbbbb-0000-4000-8000-000000000002',
   NULL, 'failed', 0, NULL, 'Processing failed. Please try again.', NULL,
   '30000000-0000-4000-8000-000000000008/failed.mp4', NULL, NULL, NULL, NULL,
   NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, '[]', '[]', '{}', now() - interval '5 days'),
  -- done for coach B, notes NULL
  ('30000000-0000-4000-8000-000000000009', 'bbbbbbbb-0000-4000-8000-000000000002',
   '20000000-0000-4000-8000-0000000000b1', 'done', 1, NULL, NULL, 'B1 practice',
   '30000000-0000-4000-8000-000000000009/b1.mp4', '30000000-0000-4000-8000-000000000009/processed.mp4',
   NULL, NULL, NULL, 29.97, 3000, 18, 6, 9, 6, 3, '1) Match Snapshot\nShort recording.', NULL, '[]', '[]', '{}',
   now() - interval '3 days'),
  -- coach C's recording, deleted with the account in the cascade test
  ('30000000-0000-4000-8000-00000000000c', 'cccccccc-0000-4000-8000-000000000003',
   '20000000-0000-4000-8000-0000000000c1', 'done', 1, NULL, NULL, NULL,
   '30000000-0000-4000-8000-00000000000c/c1.mp4', '30000000-0000-4000-8000-00000000000c/processed.mp4',
   NULL, NULL, NULL, 30, 600, 3, 1, 2, 1, 0, NULL, NULL, '[]', '[]', '{}', now() - interval '1 day');

INSERT INTO storage.objects (bucket_id, name) VALUES
  ('raw-videos', '30000000-0000-4000-8000-000000000006/uploaded.mp4'),
  ('raw-videos', '30000000-0000-4000-8000-000000000003/stuck.mp4'),
  ('results',    '30000000-0000-4000-8000-000000000001/processed.mp4');

INSERT INTO public.rate_limit_events (user_id, bucket, at) VALUES
  ('aaaaaaaa-0000-4000-8000-000000000001', 'create-upload', now() - interval '3 days'),
  ('aaaaaaaa-0000-4000-8000-000000000001', 'create-upload', now() - interval '2 days'),
  ('bbbbbbbb-0000-4000-8000-000000000002', 'proxy-image',   now() - interval '25 hours'),
  ('aaaaaaaa-0000-4000-8000-000000000001', 'create-upload', now() - interval '5 minutes'),
  ('bbbbbbbb-0000-4000-8000-000000000002', 'proxy-image',   now() - interval '1 minute');

-- Progress ticks from the live run: audit_log rows that carry only telemetry.
UPDATE public.matches SET progress = 0.31 WHERE id = '30000000-0000-4000-8000-000000000004';
UPDATE public.matches SET progress = 0.32 WHERE id = '30000000-0000-4000-8000-000000000004';
UPDATE public.matches SET progress = 0.33, processing_stage = 'Following the ball and players'
 WHERE id = '30000000-0000-4000-8000-000000000004';
-- A no-op write, also observed in production.
UPDATE public.matches SET progress = progress WHERE id = '30000000-0000-4000-8000-000000000004';
