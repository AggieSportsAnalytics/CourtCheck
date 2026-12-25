-- The hand-created public.matches as it existed before this repository's first
-- migration, reconstructed from the production PostgREST schema on 2026-12-23.
-- Test-only: lets supabase/tests/run_db_tests.sh replay production's history
-- (dashboard table, then the legacy migrations as they were applied) and prove the
-- 2026-12-23 migrations converge it to the same schema as a fresh build.
--
-- Unknowns are modeled at their worst plausible value:
--   * user_id has no foreign key (S-1 in docs/2026-12-23-technical-audit.md);
--   * permissive dashboard-template policies for authenticated users (S-2),
--     consistent with the observed fact that anon reads return zero rows;
--   * notes is text, exactly as observed in production.

CREATE TABLE public.matches (
  id                  uuid PRIMARY KEY,
  status              text NOT NULL,
  input_path          text,
  results_path        text,
  created_at          timestamptz DEFAULT now(),
  progress            real DEFAULT 0,
  error               text,
  fps                 real,
  num_frames          integer,
  user_id             uuid,
  bounce_heatmap_path text,
  player_heatmap_path text,
  bounce_count        integer,
  shot_count          integer,
  rally_count         integer,
  forehand_count      integer,
  backhand_count      integer,
  serve_count         integer,
  in_bounds_bounces   integer,
  out_bounds_bounces  integer,
  scouting_report     text,
  name                text,
  notes               text,
  match_date          date
);

ALTER TABLE public.matches ENABLE ROW LEVEL SECURITY;

CREATE POLICY "Enable read access for authenticated users"
  ON public.matches FOR SELECT TO authenticated USING (true);
CREATE POLICY "Enable insert for authenticated users only"
  ON public.matches FOR INSERT TO authenticated WITH CHECK (true);
CREATE POLICY "Enable update for users based on user_id"
  ON public.matches FOR UPDATE TO authenticated USING (true) WITH CHECK (true);

-- Supabase's "automatically enable RLS" event-trigger helper, revoked by 20260520.
CREATE FUNCTION public.rls_auto_enable() RETURNS event_trigger
LANGUAGE plpgsql SECURITY DEFINER AS $$ BEGIN END $$;

INSERT INTO storage.buckets (id, name, public) VALUES
  ('raw-videos', 'raw-videos', false),
  ('results', 'results', false),
  ('assets', 'assets', true),
  ('swing-clips', 'swing-clips', false);
