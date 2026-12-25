-- What deleting each coach account does, one line per account. Everything runs
-- in a transaction that is rolled back. run_db_tests.sh runs this on the
-- production replica before and after the 2026-12-23 and later migrations and
-- requires identical output: the account-deletion policy is undecided, so the
-- migrations must not change it (supabase/README.md, "Account deletion").
\set ON_ERROR_STOP on
\pset format unaligned
\pset tuples_only on

BEGIN;

-- Two accounts cover what the seed does not: a recording bound to no player,
-- and a recording bound to a template player (created here, so this also runs
-- on a copy of production data).
INSERT INTO auth.users (id, email) VALUES
  ('dddddddd-0000-4000-8000-000000000004', 'coach-d@example.test'),
  ('eeeeeeee-0000-4000-8000-000000000005', 'coach-e@example.test');
INSERT INTO public.players (id, name, user_id) VALUES
  ('20000000-0000-4000-8000-0000000000d1', 'Player D1', 'dddddddd-0000-4000-8000-000000000004'),
  ('10000000-0000-4000-8000-0000000000f1', 'Probe Template', NULL);
INSERT INTO public.matches (id, user_id, player_id, status, input_path) VALUES
  ('40000000-0000-4000-8000-0000000000d1', 'dddddddd-0000-4000-8000-000000000004', NULL, 'done',
   '40000000-0000-4000-8000-0000000000d1/d.mp4'),
  ('40000000-0000-4000-8000-0000000000e1', 'eeeeeeee-0000-4000-8000-000000000005',
   '10000000-0000-4000-8000-0000000000f1', 'done', '40000000-0000-4000-8000-0000000000e1/e.mp4');

CREATE TEMP TABLE account_deletion_probe (line text);

DO $$
DECLARE
  u record;
  v_outcome text;
  v_constraint text;
  v_templates_before bigint;
BEGIN
  FOR u IN SELECT id, email FROM auth.users ORDER BY email LOOP
    SELECT count(*) INTO v_templates_before FROM public.players WHERE user_id IS NULL;
    BEGIN
      DELETE FROM auth.users WHERE id = u.id;
      v_outcome := format('deleted; recordings left=%s, own players left=%s, players turned into templates=%s',
        (SELECT count(*) FROM public.matches WHERE user_id = u.id),
        (SELECT count(*) FROM public.players WHERE user_id = u.id),
        (SELECT count(*) FROM public.players WHERE user_id IS NULL) - v_templates_before);
      -- Undo this account's deletion; local variables survive the rollback.
      RAISE EXCEPTION USING ERRCODE = 'P0001', MESSAGE = 'probe rollback';
    EXCEPTION
      WHEN raise_exception THEN NULL;
      WHEN foreign_key_violation THEN
        GET STACKED DIAGNOSTICS v_constraint = CONSTRAINT_NAME;
        v_outcome := 'blocked by ' || v_constraint;
    END;
    INSERT INTO account_deletion_probe VALUES (u.email || ': ' || v_outcome);
  END LOOP;
END
$$;

SELECT line FROM account_deletion_probe ORDER BY line;

ROLLBACK;
