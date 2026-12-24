-- Matches integrity (2026-12-23).
--
-- Brings public.matches to one canonical definition on every environment,
-- whatever its history (dashboard-created production table, or a fresh build
-- from 20260401000000_baseline_matches.sql). Background and evidence:
-- docs/2026-12-23-technical-audit.md (DB-1, DB-4, DB-5, DB-6).
--
--   1. Every column the application uses exists (production never received
--      camera_id / camera_match from 20260914000000_add_camera_id.sql).
--   2. notes becomes jsonb, as 20260422000001_add_notes.sql intended; production
--      still had the hand-made text column. The cast is lossless.
--   3. Constraints: status values, progress range, NOT NULL where the data
--      already guarantees it, and artifact paths scoped to the row's own folder
--      (the API signs whatever path a row holds with the service role).
--   4. Foreign keys get explicit deletion rules: deleting a player unlinks its
--      recordings (ON DELETE SET NULL) instead of failing; deleting an account
--      deletes its recordings, matching what 20260910 does for players.
--   5. updated_at, maintained by trigger.
--   6. RLS on matches is reduced to one owner-only SELECT policy. The app
--      reads and writes matches only with the service role, so no
--      authenticated write policy is needed, and any that exist would let a
--      user point an artifact path at another recording.
--   7. The audit trigger stops recording progress-only and no-op updates,
--      which were ~94% of audit_log.
--
-- Anything replaced (foreign keys, policies, constraints, the notes type) is
-- saved to courtcheck_private.migration_backup first, so
-- supabase/rollback/20261223000000_matches_integrity.down.sql can restore the
-- exact prior state. Safe to re-run.

BEGIN;

-- ---------------------------------------------------------------------------
-- 0. Private bookkeeping (schema not exposed through PostgREST)
-- ---------------------------------------------------------------------------
CREATE SCHEMA IF NOT EXISTS courtcheck_private;
REVOKE ALL ON SCHEMA courtcheck_private FROM PUBLIC;

-- One row per object this migration replaced (with its prior definition) or
-- created. The rollback script reads it to restore the exact prior state.
CREATE TABLE IF NOT EXISTS courtcheck_private.migration_backup (
  id          bigserial PRIMARY KEY,
  migration   text        NOT NULL,
  object_type text        NOT NULL CHECK (object_type IN (
                'constraint', 'policy', 'column_type', 'column_default', 'column_nullable',
                'created_constraint', 'created_policy')),
  table_name  text        NOT NULL,
  object_name text        NOT NULL,
  definition  jsonb       NOT NULL DEFAULT '{}'::jsonb,
  saved_at    timestamptz NOT NULL DEFAULT now(),
  UNIQUE (migration, object_type, table_name, object_name)
);

CREATE OR REPLACE FUNCTION courtcheck_private.record(
  p_type text, p_table regclass, p_name text, p_definition jsonb DEFAULT '{}'::jsonb
) RETURNS void
LANGUAGE sql SET search_path = '' AS $$
  INSERT INTO courtcheck_private.migration_backup (migration, object_type, table_name, object_name, definition)
  VALUES ('20261223000000_matches_integrity', p_type, p_table::text, p_name, p_definition)
  ON CONFLICT DO NOTHING
$$;

CREATE OR REPLACE FUNCTION courtcheck_private.is_recorded(p_type text, p_table regclass, p_name text)
RETURNS boolean
LANGUAGE sql STABLE SET search_path = '' AS $$
  SELECT EXISTS (
    SELECT 1 FROM courtcheck_private.migration_backup
     WHERE migration = '20261223000000_matches_integrity'
       AND object_type = p_type AND table_name = p_table::text AND object_name = p_name)
$$;

-- Replace every single-column foreign key on p_table(p_column) with the
-- canonical one, unless it is already exactly that.
CREATE OR REPLACE FUNCTION courtcheck_private.ensure_foreign_key(
  p_table regclass, p_column name, p_name name, p_definition text
) RETURNS void
LANGUAGE plpgsql SET search_path = '' AS $$
DECLARE
  r record;
  v_ok boolean := false;
BEGIN
  FOR r IN
    SELECT c.conname, pg_get_constraintdef(c.oid) AS def
      FROM pg_catalog.pg_constraint c
      JOIN pg_catalog.pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = c.conkey[1]
     WHERE c.conrelid = p_table AND c.contype = 'f'
       AND array_length(c.conkey, 1) = 1 AND a.attname = p_column
  LOOP
    IF r.conname = p_name AND r.def = p_definition THEN
      v_ok := true;
    ELSE
      PERFORM courtcheck_private.record('constraint', p_table, r.conname,
                                        jsonb_build_object('definition', r.def));
      EXECUTE format('ALTER TABLE %s DROP CONSTRAINT %I', p_table, r.conname);
    END IF;
  END LOOP;

  IF NOT v_ok THEN
    EXECUTE format('ALTER TABLE %s ADD CONSTRAINT %I %s NOT VALID', p_table, p_name, p_definition);
    EXECUTE format('ALTER TABLE %s VALIDATE CONSTRAINT %I', p_table, p_name);
    PERFORM courtcheck_private.record('created_constraint', p_table, p_name);
  END IF;
END
$$;

-- (Re)create a named CHECK constraint; a pre-existing definition with the same
-- name is saved first (only if this migration did not create it).
CREATE OR REPLACE FUNCTION courtcheck_private.ensure_check(
  p_table regclass, p_name name, p_expression text
) RETURNS void
LANGUAGE plpgsql SET search_path = '' AS $$
DECLARE
  v_def text;
BEGIN
  SELECT pg_get_constraintdef(c.oid) INTO v_def
    FROM pg_catalog.pg_constraint c
   WHERE c.conrelid = p_table AND c.conname = p_name;

  IF v_def IS NOT NULL THEN
    IF NOT courtcheck_private.is_recorded('created_constraint', p_table, p_name) THEN
      PERFORM courtcheck_private.record('constraint', p_table, p_name,
                                        jsonb_build_object('definition', v_def));
    END IF;
    EXECUTE format('ALTER TABLE %s DROP CONSTRAINT %I', p_table, p_name);
  END IF;

  EXECUTE format('ALTER TABLE %s ADD CONSTRAINT %I CHECK (%s) NOT VALID', p_table, p_name, p_expression);
  EXECUTE format('ALTER TABLE %s VALIDATE CONSTRAINT %I', p_table, p_name);
  PERFORM courtcheck_private.record('created_constraint', p_table, p_name);
END
$$;

CREATE OR REPLACE FUNCTION courtcheck_private.ensure_default(
  p_table regclass, p_column name, p_expression text
) RETURNS void
LANGUAGE plpgsql SET search_path = '' AS $$
DECLARE
  v_prior text;
BEGIN
  SELECT pg_get_expr(d.adbin, d.adrelid) INTO v_prior
    FROM pg_catalog.pg_attribute a
    LEFT JOIN pg_catalog.pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
   WHERE a.attrelid = p_table AND a.attname = p_column;
  PERFORM courtcheck_private.record('column_default', p_table, p_column,
                                    jsonb_build_object('default', v_prior));
  EXECUTE format('ALTER TABLE %s ALTER COLUMN %I SET DEFAULT %s', p_table, p_column, p_expression);
END
$$;

-- NOT NULL only where the data already satisfies it; a NULL needs a human
-- decision, not a guessed backfill.
CREATE OR REPLACE FUNCTION courtcheck_private.ensure_not_null(p_table regclass, p_column name)
RETURNS void
LANGUAGE plpgsql SET search_path = '' AS $$
DECLARE
  v_nullable boolean;
  v_has_nulls boolean;
BEGIN
  SELECT NOT a.attnotnull INTO v_nullable
    FROM pg_catalog.pg_attribute a
   WHERE a.attrelid = p_table AND a.attname = p_column;
  IF NOT v_nullable THEN
    RETURN;
  END IF;
  EXECUTE format('SELECT EXISTS (SELECT 1 FROM %s WHERE %I IS NULL)', p_table, p_column) INTO v_has_nulls;
  IF v_has_nulls THEN
    RAISE WARNING '% has rows where % IS NULL; NOT NULL left unenforced. Fix those rows and re-run this migration.',
      p_table, p_column;
    RETURN;
  END IF;
  PERFORM courtcheck_private.record('column_nullable', p_table, p_column);
  EXECUTE format('ALTER TABLE %s ALTER COLUMN %I SET NOT NULL', p_table, p_column);
END
$$;

-- Text notes from older clients were JSON arrays serialized to text. Parse
-- them; unwrap double-encoded strings; keep anything unparseable as one note.
CREATE OR REPLACE FUNCTION courtcheck_private.notes_text_to_jsonb(p_value text)
RETURNS jsonb
LANGUAGE plpgsql IMMUTABLE SET search_path = '' AS $$
DECLARE
  v jsonb;
BEGIN
  IF p_value IS NULL OR btrim(p_value) = '' THEN
    RETURN NULL;
  END IF;
  BEGIN
    v := p_value::jsonb;
  EXCEPTION WHEN others THEN
    RETURN jsonb_build_array(jsonb_build_object('timestamp_sec', 0, 'text', p_value));
  END;
  IF jsonb_typeof(v) = 'string' THEN
    BEGIN
      v := (v #>> '{}')::jsonb;
    EXCEPTION WHEN others THEN
      RETURN jsonb_build_array(jsonb_build_object('timestamp_sec', 0, 'text', v #>> '{}'));
    END;
  END IF;
  RETURN v;
END
$$;

-- ---------------------------------------------------------------------------
-- 1. Columns the application reads or writes
-- ---------------------------------------------------------------------------
ALTER TABLE public.matches
  ADD COLUMN IF NOT EXISTS user_id              uuid,
  ADD COLUMN IF NOT EXISTS status               text,
  ADD COLUMN IF NOT EXISTS progress             real,
  ADD COLUMN IF NOT EXISTS processing_stage     text,
  ADD COLUMN IF NOT EXISTS error                text,
  ADD COLUMN IF NOT EXISTS name                 text,
  ADD COLUMN IF NOT EXISTS match_date           date,
  ADD COLUMN IF NOT EXISTS player_id            uuid,
  ADD COLUMN IF NOT EXISTS favorited            boolean NOT NULL DEFAULT false,
  ADD COLUMN IF NOT EXISTS input_path           text,
  ADD COLUMN IF NOT EXISTS results_path         text,
  ADD COLUMN IF NOT EXISTS bounce_heatmap_path  text,
  ADD COLUMN IF NOT EXISTS player_heatmap_path  text,
  ADD COLUMN IF NOT EXISTS player_shot_map_path text,
  ADD COLUMN IF NOT EXISTS fps                  real,
  ADD COLUMN IF NOT EXISTS num_frames           integer,
  ADD COLUMN IF NOT EXISTS bounce_count         integer,
  ADD COLUMN IF NOT EXISTS shot_count           integer,
  ADD COLUMN IF NOT EXISTS rally_count          integer,
  ADD COLUMN IF NOT EXISTS forehand_count       integer,
  ADD COLUMN IF NOT EXISTS backhand_count       integer,
  ADD COLUMN IF NOT EXISTS serve_count          integer,
  ADD COLUMN IF NOT EXISTS in_bounds_bounces    integer,
  ADD COLUMN IF NOT EXISTS out_bounds_bounces   integer,
  ADD COLUMN IF NOT EXISTS scouting_report      text,
  ADD COLUMN IF NOT EXISTS keypoints            jsonb,
  ADD COLUMN IF NOT EXISTS notes                jsonb,
  ADD COLUMN IF NOT EXISTS shots                jsonb,
  ADD COLUMN IF NOT EXISTS coverage_grid        jsonb,
  ADD COLUMN IF NOT EXISTS position_summary     jsonb,
  ADD COLUMN IF NOT EXISTS net_approach_summary jsonb,
  ADD COLUMN IF NOT EXISTS error_summary        jsonb,
  ADD COLUMN IF NOT EXISTS rallies              jsonb,
  ADD COLUMN IF NOT EXISTS rally_summary        jsonb,
  ADD COLUMN IF NOT EXISTS camera_id            text,
  ADD COLUMN IF NOT EXISTS camera_match         jsonb,
  ADD COLUMN IF NOT EXISTS created_at           timestamptz,
  ADD COLUMN IF NOT EXISTS updated_at           timestamptz NOT NULL DEFAULT now();

-- notes: text -> jsonb (production drift).
DO $$
DECLARE
  v_type text;
BEGIN
  SELECT format_type(a.atttypid, a.atttypmod) INTO v_type
    FROM pg_catalog.pg_attribute a
   WHERE a.attrelid = 'public.matches'::regclass AND a.attname = 'notes' AND NOT a.attisdropped;

  IF v_type <> 'jsonb' THEN
    PERFORM courtcheck_private.record('column_type', 'public.matches', 'notes',
                                      jsonb_build_object('type', v_type));
    PERFORM courtcheck_private.ensure_default('public.matches', 'notes', 'NULL');
    ALTER TABLE public.matches
      ALTER COLUMN notes TYPE jsonb USING courtcheck_private.notes_text_to_jsonb(notes::text);
  END IF;
END
$$;

SELECT courtcheck_private.ensure_default('public.matches', c.col, c.expr)
  FROM (VALUES
    ('id',                   $d$gen_random_uuid()$d$),
    ('status',               $d$'pending'$d$),
    ('progress',             $d$0$d$),
    ('created_at',           $d$now()$d$),
    ('keypoints',            $d$'[]'::jsonb$d$),
    ('notes',                $d$'[]'::jsonb$d$),
    ('shots',                $d$'[]'::jsonb$d$),
    ('coverage_grid',        $d$'[]'::jsonb$d$),
    ('rallies',              $d$'[]'::jsonb$d$),
    ('position_summary',     $d$'{}'::jsonb$d$),
    ('net_approach_summary', $d$'{}'::jsonb$d$),
    ('error_summary',        $d$'{}'::jsonb$d$),
    ('rally_summary',        $d$'{}'::jsonb$d$)
  ) AS c (col, expr);

-- ---------------------------------------------------------------------------
-- 2. Constraints
-- ---------------------------------------------------------------------------
-- progress has a 0 default and the app reads NULL as 0; make that explicit.
UPDATE public.matches SET progress = 0 WHERE progress IS NULL;

SELECT courtcheck_private.ensure_not_null('public.matches', c.col)
  FROM (VALUES ('status'), ('progress'), ('user_id'), ('created_at')) AS c (col);

SELECT courtcheck_private.ensure_check('public.matches', 'matches_status_check',
  $c$status IN ('pending', 'processing', 'done', 'failed')$c$);

SELECT courtcheck_private.ensure_check('public.matches', 'matches_progress_range',
  $c$progress >= 0 AND progress <= 1$c$);

-- Storage keys must live under the row's own folder (<id>/...) and never climb
-- out of it. Every production row already satisfies this.
SELECT courtcheck_private.ensure_check('public.matches', 'matches_artifact_paths_scoped', $c$
  (input_path           IS NULL OR (starts_with(input_path,           id::text || '/') AND strpos(input_path,           '..') = 0)) AND
  (results_path         IS NULL OR (starts_with(results_path,         id::text || '/') AND strpos(results_path,         '..') = 0)) AND
  (bounce_heatmap_path  IS NULL OR (starts_with(bounce_heatmap_path,  id::text || '/') AND strpos(bounce_heatmap_path,  '..') = 0)) AND
  (player_heatmap_path  IS NULL OR (starts_with(player_heatmap_path,  id::text || '/') AND strpos(player_heatmap_path,  '..') = 0)) AND
  (player_shot_map_path IS NULL OR (starts_with(player_shot_map_path, id::text || '/') AND strpos(player_shot_map_path, '..') = 0))
$c$);

-- ---------------------------------------------------------------------------
-- 3. Foreign keys with explicit deletion rules
-- ---------------------------------------------------------------------------
SELECT courtcheck_private.ensure_foreign_key('public.matches', 'user_id', 'matches_user_id_fkey',
  'FOREIGN KEY (user_id) REFERENCES auth.users(id) ON DELETE CASCADE');

SELECT courtcheck_private.ensure_foreign_key('public.matches', 'player_id', 'matches_player_id_fkey',
  'FOREIGN KEY (player_id) REFERENCES public.players(id) ON DELETE SET NULL');

-- Re-assert 20260910000000_players_cascade_on_user_delete.sql; whether production
-- received it could not be verified.
SELECT courtcheck_private.ensure_foreign_key('public.players', 'user_id', 'players_user_id_fkey',
  'FOREIGN KEY (user_id) REFERENCES auth.users(id) ON DELETE CASCADE');

-- ---------------------------------------------------------------------------
-- 4. Indexes
-- ---------------------------------------------------------------------------
-- Recordings list, dashboard, and latest-heatmap queries: user_id = ? ORDER BY created_at DESC.
CREATE INDEX IF NOT EXISTS matches_user_id_created_at_idx
  ON public.matches (user_id, created_at DESC);

-- ---------------------------------------------------------------------------
-- 5. updated_at
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.set_updated_at()
RETURNS trigger
LANGUAGE plpgsql SET search_path = '' AS $$
BEGIN
  NEW.updated_at := now();
  RETURN NEW;
END
$$;
REVOKE EXECUTE ON FUNCTION public.set_updated_at() FROM PUBLIC, anon, authenticated;

DROP TRIGGER IF EXISTS matches_set_updated_at ON public.matches;
CREATE TRIGGER matches_set_updated_at
  BEFORE UPDATE ON public.matches
  FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- ---------------------------------------------------------------------------
-- 6. Row Level Security
-- ---------------------------------------------------------------------------
ALTER TABLE public.matches ENABLE ROW LEVEL SECURITY;

DO $$
DECLARE
  p record;
BEGIN
  FOR p IN
    SELECT policyname, permissive, roles, cmd, qual, with_check
      FROM pg_catalog.pg_policies
     WHERE schemaname = 'public' AND tablename = 'matches'
  LOOP
    IF NOT (p.policyname = 'matches_select_own'
            AND courtcheck_private.is_recorded('created_policy', 'public.matches', p.policyname)) THEN
      PERFORM courtcheck_private.record('policy', 'public.matches', p.policyname,
        jsonb_build_object('permissive', p.permissive, 'roles', to_jsonb(p.roles),
                           'cmd', p.cmd, 'qual', p.qual, 'with_check', p.with_check));
      RAISE NOTICE 'Replacing matches policy "%" (% for %: using %, check %)',
        p.policyname, p.cmd, p.roles, p.qual, p.with_check;
    END IF;
    EXECUTE format('DROP POLICY %I ON public.matches', p.policyname);
  END LOOP;
END
$$;

CREATE POLICY matches_select_own
  ON public.matches
  FOR SELECT
  TO authenticated
  USING (user_id = (SELECT auth.uid()));
SELECT courtcheck_private.record('created_policy', 'public.matches', 'matches_select_own');

-- Writes go through the service role only. Revoking the table privileges as
-- well means a future permissive policy cannot silently re-open writes.
REVOKE ALL ON public.matches FROM anon;
REVOKE INSERT, UPDATE, DELETE, TRUNCATE, REFERENCES, TRIGGER ON public.matches FROM authenticated;

-- ---------------------------------------------------------------------------
-- 7. Audit trigger: skip telemetry-only and no-op updates
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.audit_trigger()
RETURNS TRIGGER
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_actor UUID;
  v_row_id TEXT;
  -- Columns rewritten on every progress tick; an UPDATE that changes nothing
  -- else is processing telemetry, not an auditable change.
  c_telemetry CONSTANT text[] := ARRAY['progress', 'processing_stage', 'processing_heartbeat_at', 'updated_at'];
BEGIN
  IF TG_OP = 'UPDATE' AND (to_jsonb(OLD) - c_telemetry) = (to_jsonb(NEW) - c_telemetry) THEN
    RETURN NEW;
  END IF;

  -- auth.uid() is null when triggered by service_role; that's fine, we log NULL.
  BEGIN
    v_actor := auth.uid();
  EXCEPTION WHEN OTHERS THEN
    v_actor := NULL;
  END;

  v_row_id := COALESCE(
    (CASE WHEN TG_OP = 'DELETE' THEN OLD.id::text ELSE NEW.id::text END),
    NULL
  );

  INSERT INTO public.audit_log (actor, schema_name, table_name, op, row_id, old_row, new_row)
  VALUES (
    v_actor,
    TG_TABLE_SCHEMA,
    TG_TABLE_NAME,
    TG_OP,
    v_row_id,
    CASE WHEN TG_OP IN ('UPDATE', 'DELETE') THEN to_jsonb(OLD) ELSE NULL END,
    CASE WHEN TG_OP IN ('UPDATE', 'INSERT') THEN to_jsonb(NEW) ELSE NULL END
  );

  RETURN COALESCE(NEW, OLD);
END;
$$;

REVOKE EXECUTE ON FUNCTION public.audit_trigger() FROM PUBLIC, anon, authenticated;

COMMIT;
