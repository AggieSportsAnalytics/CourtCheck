-- Read-only snapshot of the production database state that the 2026-12-23 and
-- later migrations depend on or must preserve. Run it before and after
-- applying migrations and keep both outputs (supabase/README.md, "Applying
-- migrations to production"):
--
--   supabase db query --remote --read-only -o csv -f supabase/ops/inspect_production.sql > before.csv
--
-- One SELECT, no psql meta-commands, so any SQL client works. Optional objects
-- (pg_cron, the CLI's migration history) are read with query_to_xml only when
-- they exist. Prints counts and definitions, never personal data.
WITH
telemetry(cols) AS (
  SELECT ARRAY['progress', 'processing_stage', 'processing_heartbeat_at', 'updated_at']
),
optional(name, value) AS (
  SELECT 'migration history (supabase_migrations.schema_migrations)',
         CASE WHEN to_regclass('supabase_migrations.schema_migrations') IS NULL THEN 'absent'
              ELSE coalesce((xpath('//v/text()', query_to_xml(
                $q$SELECT string_agg(version, ' ' ORDER BY version) AS v FROM supabase_migrations.schema_migrations$q$,
                false, false, '')))[1]::text, 'empty') END
  UNION ALL
  SELECT 'pg_cron jobs',
         CASE WHEN to_regclass('cron.job') IS NULL THEN 'pg_cron not installed'
              ELSE coalesce((xpath('//v/text()', query_to_xml(
                $q$SELECT string_agg(jobname || ' [' || schedule || '] active=' || active || ' :: ' || command, '; ') AS v FROM cron.job$q$,
                false, false, '')))[1]::text, 'no jobs') END
),
checks(section, name, value) AS (
  SELECT '01 server', 'postgres', current_setting('server_version')
  UNION ALL
  SELECT '01 server', 'extension ' || extname, extversion FROM pg_catalog.pg_extension
   WHERE extname IN ('pg_cron', 'pgcrypto', 'uuid-ossp', 'pg_net')
  UNION ALL
  SELECT '02 history', name, value FROM optional
  UNION ALL
  -- Account deletion is decided by these foreign keys; they must be identical
  -- before and after migrating (the policy is undecided).
  SELECT '03 foreign keys', c.conrelid::regclass || '.' || c.conname, pg_get_constraintdef(c.oid)
    FROM pg_catalog.pg_constraint c
   WHERE c.contype = 'f' AND c.conrelid IN ('public.matches'::regclass, 'public.players'::regclass)
  UNION ALL
  SELECT '04 constraints', c.conrelid::regclass || '.' || c.conname,
         pg_get_constraintdef(c.oid) || CASE WHEN c.convalidated THEN '' ELSE ' (NOT VALIDATED)' END
    FROM pg_catalog.pg_constraint c
   WHERE c.contype IN ('c', 'u') AND c.conrelid = 'public.matches'::regclass
  UNION ALL
  SELECT '05 columns', 'matches.' || a.attname,
         format_type(a.atttypid, a.atttypmod) || CASE WHEN a.attnotnull THEN ' not null' ELSE '' END
    FROM pg_catalog.pg_attribute a
   WHERE a.attrelid = 'public.matches'::regclass AND a.attnum > 0 AND NOT a.attisdropped
  UNION ALL
  SELECT '06 rls', c.relname, 'enabled=' || c.relrowsecurity
    FROM pg_catalog.pg_class c
   WHERE c.oid IN ('public.matches'::regclass, 'public.players'::regclass, 'public.audit_log'::regclass)
  UNION ALL
  SELECT '06 rls', p.schemaname || '.' || p.tablename || '.' || p.policyname,
         p.cmd || ' to ' || array_to_string(p.roles, ',') || ' using ' || coalesce(p.qual, '-')
         || ' check ' || coalesce(p.with_check, '-')
    FROM pg_catalog.pg_policies p
   WHERE (p.schemaname = 'public' AND p.tablename IN ('matches', 'players'))
      OR (p.schemaname = 'storage' AND p.tablename = 'objects')
  UNION ALL
  SELECT '07 functions', p.proname || '(' || pg_get_function_identity_arguments(p.oid) || ')',
         'service_role=' || has_function_privilege('service_role', p.oid, 'EXECUTE')
         || ' authenticated=' || has_function_privilege('authenticated', p.oid, 'EXECUTE')
         || CASE WHEN p.proname = 'complete_match_processing'
                 THEN ' per-run paths enforced=' || (p.prosrc LIKE '%/runs/%') ELSE '' END
    FROM pg_catalog.pg_proc p
   WHERE p.pronamespace = 'public'::regnamespace
     AND p.proname IN ('claim_match_processing', 'report_match_progress', 'complete_match_processing',
                       'fail_match_processing', 'reap_stale_processing', 'expire_stale_pending',
                       'delete_player', 'run_courtcheck_maintenance', 'purge_audit_telemetry_noise',
                       'rate_limit_prune', 'audit_trigger', 'set_updated_at')
  UNION ALL
  SELECT '08 data', 'matches status=' || status, count(*)::text FROM public.matches GROUP BY status
  UNION ALL
  SELECT '08 data', 'players (own / template)',
         count(*) FILTER (WHERE user_id IS NOT NULL) || ' / ' || count(*) FILTER (WHERE user_id IS NULL)
    FROM public.players
  UNION ALL
  SELECT '08 data', 'auth.users', count(*)::text FROM auth.users
  UNION ALL
  SELECT '08 data', 'recordings whose owner no longer exists', count(*)::text
    FROM public.matches m WHERE NOT EXISTS (SELECT 1 FROM auth.users u WHERE u.id = m.user_id)
  UNION ALL
  SELECT '08 data', 'recordings bound to a missing player', count(*)::text
    FROM public.matches m
   WHERE m.player_id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM public.players p WHERE p.id = m.player_id)
  UNION ALL
  SELECT '08 data', 'recordings with a result path outside their folder', count(*)::text
    FROM public.matches m
   WHERE (m.results_path IS NOT NULL AND NOT starts_with(m.results_path, m.id::text || '/'))
      OR (m.input_path IS NOT NULL AND NOT starts_with(m.input_path, m.id::text || '/'))
  UNION ALL
  -- 7,402 progress-only rows on 2026-12-24: they must never decrease.
  SELECT '09 audit', 'audit_log rows (total / max id)', count(*) || ' / ' || coalesce(max(id)::text, '-')
    FROM public.audit_log
  UNION ALL
  SELECT '09 audit', 'audit_log progress-only matches updates', count(*)::text
    FROM public.audit_log a, telemetry t
   WHERE a.table_name = 'matches' AND a.op = 'UPDATE' AND (a.old_row - t.cols) = (a.new_row - t.cols)
  UNION ALL
  SELECT '09 audit', 'rate_limit_events (total / older than 24 h)',
         count(*) || ' / ' || count(*) FILTER (WHERE at < now() - interval '24 hours')
    FROM public.rate_limit_events
  UNION ALL
  SELECT '10 storage', 'objects in ' || bucket_id, count(*)::text
    FROM storage.objects WHERE bucket_id IN ('raw-videos', 'results') GROUP BY bucket_id
)
SELECT section, name, value FROM checks ORDER BY section, name;
