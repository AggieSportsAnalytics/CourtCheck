#!/usr/bin/env bash
# Database migration tests for CourtCheck.
#
# Builds two disposable databases and checks the 2026-12-23 migrations on both:
#   fresh    every file in supabase/migrations, in order, from an empty database,
#            then the synthetic seed
#   replica  production's history: the dashboard-made matches table
#            (harness/prod_replica_base.sql) plus the legacy migrations production
#            received (all except 20260914000000_add_camera_id.sql), seeded BEFORE
#            the 2026-12-23 migrations run
# Then: assertions on both, schema convergence (replica == fresh), unchanged
# foreign keys and account-deletion behaviour, preserved audit history,
# idempotent re-apply, concurrent claims, delete-vs-upload locking, rollback to
# the exact pre-migration schema, and re-apply after rollback.
#
# Local: needs PostgreSQL 15+ (initdb, pg_ctl, psql, createdb) on PATH and starts a
# throwaway server in a temp dir. CI: set PGHOST/PGPORT/PGUSER/PGPASSWORD for a
# server where that user may create roles and databases.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MIGRATIONS="$ROOT/supabase/migrations"
ROLLBACK="$ROOT/supabase/rollback"
TESTS="$ROOT/supabase/tests"
WORK="$(mktemp -d)"
NEW_MIGRATIONS=(
  20261223000000_matches_integrity.sql
  20261223000001_processing_attempts.sql
  20261223000002_maintenance.sql
  20261224000000_processing_run_storage.sql
)
BASELINE=20260401000000_baseline_matches.sql
NOT_IN_PRODUCTION=20260914000000_add_camera_id.sql

cleanup() {
  if [[ -n "${STARTED_SERVER:-}" ]]; then
    pg_ctl -D "$WORK/data" stop -m fast >/dev/null 2>&1 || true
  fi
  rm -rf "$WORK"
}
trap cleanup EXIT

if [[ -z "${PGHOST:-}" ]]; then
  initdb -D "$WORK/data" -A trust -U postgres >/dev/null
  pg_ctl -D "$WORK/data" -l "$WORK/postgres.log" \
    -o "-k $WORK -c listen_addresses='' -p 54329" start >/dev/null
  STARTED_SERVER=1
  export PGHOST="$WORK" PGPORT=54329 PGUSER=postgres
fi
export PGDATABASE=postgres
export PGOPTIONS="-c client_min_messages=warning"

step() { printf '\n== %s\n' "$*"; }
run() { psql -X -q -v ON_ERROR_STOP=1 "$@"; }
new_db() {
  dropdb --if-exists "$1"
  createdb "$1"
  run -d "$1" -f "$TESTS/harness/supabase_stubs.sql"
}
apply() {
  local db=$1
  shift
  for f in "$@"; do run -d "$db" -f "$f" >/dev/null; done
}
fingerprint() { run -d "$1" -v exclude_columns="$2" -f "$TESTS/harness/fingerprint.sql" >"$WORK/$3"; }
same() {
  if ! diff -u "$WORK/$1" "$WORK/$2"; then
    echo "FAIL: $3" >&2
    exit 1
  fi
  echo "ok: $3"
}
foreign_keys() {
  run -d "$1" -Atc "SELECT conrelid::regclass || ' ' || conname || ' ' || pg_get_constraintdef(oid)
                      FROM pg_constraint WHERE contype = 'f'
                       AND conrelid IN ('public.matches'::regclass, 'public.players'::regclass)
                     ORDER BY 1" >"$WORK/$2"
}
# Every audit row up to id $2, byte for byte.
audit_history() {
  echo "SELECT count(*) || ' rows, md5 ' || md5(string_agg(row(a.*)::text, ',' ORDER BY a.id))
          FROM public.audit_log a WHERE a.id <= $1"
}
assertions() {
  local out="$WORK/assertions_$2.log"
  if ! PGOPTIONS="-c client_min_messages=notice" run -d "$1" -v scenario="$2" \
    -f "$TESTS/assertions.sql" >"$out" 2>&1; then
    cat "$out" >&2
    echo "FAIL: assertions ($2)" >&2
    exit 1
  fi
  sed -n 's/^.*NOTICE:  //p; /assertions passed/p' "$out"
}

new_migrations=()
for f in "${NEW_MIGRATIONS[@]}"; do new_migrations+=("$MIGRATIONS/$f"); done

step "fresh: build every migration from an empty database"
new_db cc_fresh
apply cc_fresh "$MIGRATIONS"/*.sql
run -d cc_fresh -f "$TESTS/seed.sql"
assertions cc_fresh fresh
fingerprint cc_fresh "" fresh.txt
run -d cc_fresh -f "$ROOT/supabase/ops/inspect_production.sql" >"$WORK/inspect_fresh.txt"
grep -q 'per-run paths enforced=true' "$WORK/inspect_fresh.txt"
echo "ok: supabase/ops/inspect_production.sql runs on the migrated schema"

step "fresh: re-applying the 2026-12-23 and later migrations changes nothing"
apply cc_fresh "${new_migrations[@]}"
fingerprint cc_fresh "" fresh_reapplied.txt
same fresh.txt fresh_reapplied.txt "idempotent re-apply"

step "replica: production history, seeded before migrating"
new_db cc_replica
run -d cc_replica -f "$TESTS/harness/prod_replica_base.sql"
legacy=()
for f in "$MIGRATIONS"/*.sql; do
  name=$(basename "$f")
  case "$name" in
    "$BASELINE" | "$NOT_IN_PRODUCTION") continue ;;
  esac
  [[ " ${NEW_MIGRATIONS[*]} " == *" $name "* ]] && continue
  legacy+=("$f")
done
apply cc_replica "${legacy[@]}"
run -d cc_replica -f "$TESTS/seed.sql"
fingerprint cc_replica "camera_id,camera_match" replica_before.txt
foreign_keys cc_replica fks_before.txt
run -d cc_replica -f "$ROOT/supabase/ops/inspect_production.sql" >/dev/null
echo "ok: supabase/ops/inspect_production.sql runs on production's pre-migration schema"
run -d cc_replica -f "$TESTS/harness/account_deletion_probe.sql" >"$WORK/deletion_before.txt"
audit_max=$(run -d cc_replica -Atc "SELECT max(id) FROM public.audit_log")
run -d cc_replica -Atc "$(audit_history "$audit_max")" >"$WORK/audit_before.txt"
apply cc_replica "$MIGRATIONS/$BASELINE" "${new_migrations[@]}"
assertions cc_replica replica
fingerprint cc_replica "" replica_after.txt
same fresh.txt replica_after.txt "production replica converges to the fresh schema"

step "replica: account deletion and audit history are untouched by the migrations"
foreign_keys cc_replica fks_after.txt
same fks_before.txt fks_after.txt "foreign keys on matches and players unchanged"
run -d cc_replica -f "$TESTS/harness/account_deletion_probe.sql" >"$WORK/deletion_after.txt"
same deletion_before.txt deletion_after.txt "deleting an account does exactly what it did before"
sed 's/^/     /' "$WORK/deletion_after.txt"
run -d cc_replica -qAt -c "BEGIN" -c "SELECT public.run_courtcheck_maintenance()" \
  -c "$(audit_history "$audit_max")" -c "ROLLBACK" | tail -1 >"$WORK/audit_after.txt"
same audit_before.txt audit_after.txt "every pre-existing audit row kept, also after a maintenance run"

step "concurrency: 8 simultaneous claims on one recording"
for i in $(seq 1 8); do
  psql -X -qAt -d cc_replica -c "
    BEGIN;
    SET LOCAL ROLE service_role;
    SELECT count(*) FROM public.claim_match_processing(
      '30000000-0000-4000-8000-000000000009', 'bbbbbbbb-0000-4000-8000-000000000002');
    SELECT pg_sleep(0.5);
    COMMIT;" >"$WORK/claim_$i.out" &
done
wait
winners=$(cat "$WORK"/claim_*.out | grep -c '^1$' || true)
if [[ "$winners" != 1 ]]; then
  echo "FAIL: expected exactly one winning claim, got $winners" >&2
  exit 1
fi
echo "ok: exactly one of 8 concurrent claims started an attempt"

step "concurrency: an upload bound to a player being deleted cannot slip in"
psql -X -qAt -d cc_replica -c "
  BEGIN;
  SET LOCAL ROLE service_role;
  SELECT count(*) FROM public.delete_player(
    '20000000-0000-4000-8000-0000000000b1', 'bbbbbbbb-0000-4000-8000-000000000002');
  SELECT pg_sleep(1);
  COMMIT;" >"$WORK/delete.out" &
sleep 0.3
if psql -X -q -v ON_ERROR_STOP=1 -d cc_replica -c "
  INSERT INTO public.matches (id, user_id, player_id, input_path)
  VALUES ('40000000-0000-4000-8000-000000000001', 'bbbbbbbb-0000-4000-8000-000000000002',
          '20000000-0000-4000-8000-0000000000b1', '40000000-0000-4000-8000-000000000001/late.mp4');" \
  >"$WORK/insert.out" 2>&1; then
  echo "FAIL: insert referencing a deleted player succeeded" >&2
  exit 1
fi
wait
grep -q 'foreign key' "$WORK/insert.out" || { cat "$WORK/insert.out" >&2; exit 1; }
echo "ok: the concurrent upload failed its foreign key instead of orphaning a recording"

step "rollback restores the pre-migration schema"
apply cc_replica \
  "$ROLLBACK/20261224000000_processing_run_storage.down.sql" \
  "$ROLLBACK/20261223000002_maintenance.down.sql" \
  "$ROLLBACK/20261223000001_processing_attempts.down.sql" \
  "$ROLLBACK/20261223000000_matches_integrity.down.sql"
fingerprint cc_replica "camera_id,camera_match" replica_rolled_back.txt
same replica_before.txt replica_rolled_back.txt "rollback is exact (camera columns intentionally kept)"
run -d cc_replica -Atc "SELECT format_type(atttypid, atttypmod) FROM pg_attribute
  WHERE attrelid = 'public.matches'::regclass AND attname = 'notes'" | grep -qx text
echo "ok: notes is text again after rollback"

step "re-apply after rollback"
apply cc_replica "${new_migrations[@]}"
fingerprint cc_replica "" replica_reapplied.txt
same fresh.txt replica_reapplied.txt "re-applied schema matches"

printf '\nAll database tests passed.\n'
