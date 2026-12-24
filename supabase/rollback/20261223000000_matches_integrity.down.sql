-- Rollback for 20261223000000_matches_integrity.sql. Apply last, after the
-- attempts and maintenance rollbacks.
--
-- Restores every object the migration replaced, from
-- courtcheck_private.migration_backup: foreign keys and CHECK constraints
-- (with their prior definitions), matches RLS policies, column defaults and
-- nullability, the notes column type, table privileges, and the original audit
-- trigger. Objects the migration created are removed.
--
-- Deliberately kept: columns that only add data (camera_id, camera_match) and
-- notes content (converted back to text losslessly).

BEGIN;

-- Original audit trigger from 20260521000000_hardening_round2.sql.
CREATE OR REPLACE FUNCTION public.audit_trigger()
RETURNS TRIGGER
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_actor UUID;
  v_row_id TEXT;
BEGIN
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

DROP TRIGGER IF EXISTS matches_set_updated_at ON public.matches;
DROP FUNCTION IF EXISTS public.set_updated_at();
ALTER TABLE public.matches DROP COLUMN IF EXISTS updated_at;
DROP INDEX IF EXISTS public.matches_user_id_created_at_idx;

-- Supabase's default table privileges for the API roles.
GRANT ALL ON public.matches TO anon, authenticated;

DO $$
DECLARE
  c_migration CONSTANT text := '20261223000000_matches_integrity';
  r record;
  v_roles text;
BEGIN
  IF to_regclass('courtcheck_private.migration_backup') IS NULL THEN
    RAISE EXCEPTION 'courtcheck_private.migration_backup is missing; cannot roll back exactly.';
  END IF;

  -- Policies: remove the canonical one, recreate the originals.
  IF EXISTS (SELECT 1 FROM courtcheck_private.migration_backup
              WHERE migration = c_migration AND object_type = 'created_policy'
                AND object_name = 'matches_select_own') THEN
    DROP POLICY IF EXISTS matches_select_own ON public.matches;
  END IF;
  FOR r IN
    SELECT object_name, definition FROM courtcheck_private.migration_backup
     WHERE migration = c_migration AND object_type = 'policy' AND table_name = 'public.matches'
  LOOP
    SELECT string_agg(CASE WHEN role = 'public' THEN 'PUBLIC' ELSE quote_ident(role) END, ', ')
      INTO v_roles
      FROM jsonb_array_elements_text(r.definition -> 'roles') AS role;
    EXECUTE format('CREATE POLICY %I ON public.matches AS %s FOR %s TO %s %s %s',
      r.object_name,
      r.definition ->> 'permissive',
      r.definition ->> 'cmd',
      coalesce(v_roles, 'PUBLIC'),
      CASE WHEN r.definition ->> 'qual' IS NOT NULL
           THEN 'USING (' || (r.definition ->> 'qual') || ')' ELSE '' END,
      CASE WHEN r.definition ->> 'with_check' IS NOT NULL
           THEN 'WITH CHECK (' || (r.definition ->> 'with_check') || ')' ELSE '' END);
  END LOOP;

  -- Constraints: drop what the migration created, then restore what it replaced.
  FOR r IN
    SELECT table_name, object_name FROM courtcheck_private.migration_backup
     WHERE migration = c_migration AND object_type = 'created_constraint'
  LOOP
    EXECUTE format('ALTER TABLE %s DROP CONSTRAINT IF EXISTS %I', r.table_name, r.object_name);
  END LOOP;
  FOR r IN
    SELECT table_name, object_name, definition FROM courtcheck_private.migration_backup
     WHERE migration = c_migration AND object_type = 'constraint'
  LOOP
    EXECUTE format('ALTER TABLE %s ADD CONSTRAINT %I %s',
      r.table_name, r.object_name, r.definition ->> 'definition');
  END LOOP;

  -- Nullability the migration tightened.
  FOR r IN
    SELECT table_name, object_name FROM courtcheck_private.migration_backup
     WHERE migration = c_migration AND object_type = 'column_nullable'
  LOOP
    EXECUTE format('ALTER TABLE %s ALTER COLUMN %I DROP NOT NULL', r.table_name, r.object_name);
  END LOOP;

  -- Column type before defaults, so a restored default matches its type.
  FOR r IN
    SELECT table_name, object_name, definition FROM courtcheck_private.migration_backup
     WHERE migration = c_migration AND object_type = 'column_type'
  LOOP
    EXECUTE format('ALTER TABLE %s ALTER COLUMN %I DROP DEFAULT', r.table_name, r.object_name);
    EXECUTE format('ALTER TABLE %s ALTER COLUMN %I TYPE %s USING %I::text::%s',
      r.table_name, r.object_name, r.definition ->> 'type', r.object_name, r.definition ->> 'type');
  END LOOP;

  FOR r IN
    SELECT table_name, object_name, definition FROM courtcheck_private.migration_backup
     WHERE migration = c_migration AND object_type = 'column_default'
  LOOP
    IF r.definition ->> 'default' IS NULL THEN
      EXECUTE format('ALTER TABLE %s ALTER COLUMN %I DROP DEFAULT', r.table_name, r.object_name);
    ELSE
      EXECUTE format('ALTER TABLE %s ALTER COLUMN %I SET DEFAULT %s',
        r.table_name, r.object_name, r.definition ->> 'default');
    END IF;
  END LOOP;

  DELETE FROM courtcheck_private.migration_backup WHERE migration = c_migration;
END
$$;

DROP FUNCTION IF EXISTS courtcheck_private.ensure_foreign_key(regclass, name, name, text);
DROP FUNCTION IF EXISTS courtcheck_private.ensure_check(regclass, name, text);
DROP FUNCTION IF EXISTS courtcheck_private.ensure_default(regclass, name, text);
DROP FUNCTION IF EXISTS courtcheck_private.ensure_not_null(regclass, name);
DROP FUNCTION IF EXISTS courtcheck_private.notes_text_to_jsonb(text);
DROP FUNCTION IF EXISTS courtcheck_private.is_recorded(text, regclass, text);
DROP FUNCTION IF EXISTS courtcheck_private.record(text, regclass, text, jsonb);

NOTIFY pgrst, 'reload schema';

COMMIT;
