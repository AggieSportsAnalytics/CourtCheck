-- Baseline for objects that were created in the Supabase dashboard before this
-- repository tracked migrations: public.matches with the columns no later
-- migration adds, and the Storage buckets.
--
-- Back-dated so it sorts before every other migration: the 2026-04/05 files only
-- ALTER public.matches and UPDATE storage.buckets, so without this file a new
-- project cannot be built from the repository. Every statement is idempotent;
-- on the existing production project this file is a no-op. Column types,
-- constraints, and policies are brought to their canonical form by
-- 20261223000000_matches_integrity.sql, which runs on every environment.

-- user_id has no foreign key: none is visible in production and no migration
-- ever created one, and what deleting an account should do to its recordings
-- is undecided (supabase/README.md, "Account deletion").
CREATE TABLE IF NOT EXISTS public.matches (
  id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id             uuid,
  status              text NOT NULL DEFAULT 'pending',
  progress            real DEFAULT 0,
  error               text,
  name                text,
  match_date          date,
  input_path          text,
  results_path        text,
  bounce_heatmap_path text,
  player_heatmap_path text,
  fps                 real,
  num_frames          integer,
  bounce_count        integer,
  shot_count          integer,
  rally_count         integer,
  forehand_count      integer,
  backhand_count      integer,
  serve_count         integer,
  in_bounds_bounces   integer,
  out_bounds_bounces  integer,
  scouting_report     text,
  created_at          timestamptz DEFAULT now()
);

ALTER TABLE public.matches ENABLE ROW LEVEL SECURITY;

-- Size and MIME limits for these buckets are set by 20260521000000_hardening_round2.sql.
INSERT INTO storage.buckets (id, name, public) VALUES
  ('raw-videos', 'raw-videos', false),
  ('results', 'results', false),
  ('assets', 'assets', true),
  ('swing-clips', 'swing-clips', false)
ON CONFLICT (id) DO NOTHING;
