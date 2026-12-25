-- Canonical, order-independent description of the CourtCheck-managed schema.
-- run_db_tests.sh compares fingerprints to prove that (a) a fresh build and the
-- production replica converge, (b) re-applying migrations changes nothing, and
-- (c) the rollback scripts restore the pre-migration schema.
\pset format unaligned
\pset tuples_only on

WITH tables(t) AS (
  VALUES ('public.matches'::regclass), ('public.players'::regclass),
         ('public.audit_log'::regclass), ('public.rate_limit_events'::regclass),
         ('public.swing_labels'::regclass)
),
lines(line) AS (
  SELECT format('column %s.%s %s notnull=%s default=%s', a.attrelid::regclass, a.attname,
                format_type(a.atttypid, a.atttypmod), a.attnotnull,
                coalesce(pg_get_expr(d.adbin, d.adrelid), '-'))
    FROM pg_attribute a
    JOIN tables ON tables.t = a.attrelid
    LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
   WHERE a.attnum > 0 AND NOT a.attisdropped
     AND a.attname NOT IN (SELECT unnest(string_to_array(:'exclude_columns', ',')))
  UNION ALL
  SELECT format('constraint %s.%s %s', c.conrelid::regclass, c.conname, pg_get_constraintdef(c.oid))
    FROM pg_constraint c JOIN tables ON tables.t = c.conrelid
  UNION ALL
  SELECT format('index %s', pg_get_indexdef(i.indexrelid))
    FROM pg_index i JOIN tables ON tables.t = i.indrelid
  UNION ALL
  SELECT format('rls %s enabled=%s', c.oid::regclass, c.relrowsecurity)
    FROM pg_class c JOIN tables ON tables.t = c.oid
  UNION ALL
  SELECT format('policy %s.%s %s %s roles=%s using=%s check=%s', p.schemaname, p.tablename, p.policyname,
                p.cmd, p.roles, coalesce(p.qual, '-'), coalesce(p.with_check, '-'))
    FROM pg_policies p WHERE p.schemaname = 'public'
  UNION ALL
  SELECT format('trigger %s', pg_get_triggerdef(tg.oid))
    FROM pg_trigger tg JOIN tables ON tables.t = tg.tgrelid WHERE NOT tg.tgisinternal
  UNION ALL
  SELECT format('function %s(%s) secdef=%s md5=%s acl=%s', p.oid::regproc, pg_get_function_identity_arguments(p.oid),
                p.prosecdef, md5(p.prosrc), coalesce(p.proacl::text, '-'))
    FROM pg_proc p
   WHERE p.pronamespace = 'public'::regnamespace AND p.proname <> 'rls_auto_enable'
  UNION ALL
  SELECT format('grant %s %s %s', g.table_name, g.grantee, string_agg(g.privilege_type, ',' ORDER BY g.privilege_type))
    FROM information_schema.role_table_grants g
   WHERE g.table_schema = 'public' AND g.table_name = 'matches' AND g.grantee IN ('anon', 'authenticated', 'service_role')
   GROUP BY g.table_name, g.grantee
)
SELECT line FROM lines ORDER BY line;
