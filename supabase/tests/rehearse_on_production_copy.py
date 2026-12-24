"""Rehearse the 2026-12-23 migrations on a copy of production data, locally.

Read-only against production. Copies matches, players (names replaced with
placeholders, photo URLs dropped), the referenced auth user ids (ids only),
raw-video object keys, rate-limit events, and audit_log into a throwaway local
Postgres that mirrors production's schema history, then:

  1. snapshots every recording row,
  2. applies the baseline + 2026-12-23 migrations,
  3. verifies every row survived unchanged (notes compared as JSON),
  4. reports exactly what the first maintenance run will change, and how many
     audit_log rows purge_audit_telemetry_noise() would remove,
  5. rolls back and verifies the data again.

The local database lives in a temp directory and is deleted on exit; nothing is
written anywhere else. Needs PostgreSQL 15+ binaries on PATH and
SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY (read from backend/.env if present).

    python supabase/tests/rehearse_on_production_copy.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIGRATIONS = ROOT / "supabase" / "migrations"
ROLLBACK = ROOT / "supabase" / "rollback"
HARNESS = ROOT / "supabase" / "tests" / "harness"
NEW = [
    "20261223000000_matches_integrity.sql",
    "20261223000001_processing_attempts.sql",
    "20261223000002_maintenance.sql",
    "20261224000000_processing_run_storage.sql",
]
BASELINE = "20260401000000_baseline_matches.sql"
NOT_IN_PRODUCTION = "20260914000000_add_camera_id.sql"
# Columns production has today (PostgREST schema, 2026-12-23). camera_* are absent there.
MATCH_COLUMNS = [
    "id", "status", "input_path", "results_path", "created_at", "progress", "error", "fps",
    "num_frames", "user_id", "bounce_heatmap_path", "player_heatmap_path", "bounce_count",
    "shot_count", "rally_count", "forehand_count", "backhand_count", "serve_count",
    "in_bounds_bounces", "out_bounds_bounces", "scouting_report", "name", "player_id",
    "keypoints", "notes", "player_shot_map_path", "shots", "coverage_grid", "match_date",
    "processing_stage", "position_summary", "net_approach_summary", "error_summary",
    "rallies", "rally_summary", "favorited",
]
JSON_COLUMNS = {"keypoints", "shots", "coverage_grid", "position_summary", "net_approach_summary",
                "error_summary", "rallies", "rally_summary"}


def _supabase():
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / "backend" / ".env")
    except ImportError:
        pass
    from supabase import create_client
    url, key = os.environ.get("SUPABASE_URL"), os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        sys.exit("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are required.")
    return create_client(url, key)


def _fetch_all(sb, table: str, columns: str) -> list[dict]:
    rows, start = [], 0
    while True:
        page = sb.table(table).select(columns).range(start, start + 999).execute().data or []
        rows += page
        if len(page) < 1000:
            return rows
        start += 1000


class LocalPostgres:
    def __init__(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="cc-rehearsal-"))
        subprocess.run(["initdb", "-D", str(self.dir / "data"), "-A", "trust", "-U", "postgres"],
                       check=True, capture_output=True)
        subprocess.run(["pg_ctl", "-D", str(self.dir / "data"), "-l", str(self.dir / "pg.log"),
                        "-o", f"-k {self.dir} -c listen_addresses='' -p 54330", "start"],
                       check=True, capture_output=True)
        self.env = {**os.environ, "PGHOST": str(self.dir), "PGPORT": "54330", "PGUSER": "postgres",
                    "PGDATABASE": "postgres", "PGOPTIONS": "-c client_min_messages=warning"}

    def close(self) -> None:
        subprocess.run(["pg_ctl", "-D", str(self.dir / "data"), "stop", "-m", "fast"], capture_output=True)
        shutil.rmtree(self.dir, ignore_errors=True)

    def file(self, path: Path) -> None:
        subprocess.run(["psql", "-X", "-q", "-v", "ON_ERROR_STOP=1", "-f", str(path)],
                       env=self.env, check=True, stdout=subprocess.DEVNULL)

    def sql(self, statement: str) -> str:
        out = subprocess.run(["psql", "-X", "-qAt", "-v", "ON_ERROR_STOP=1", "-c", statement],
                             env=self.env, check=True, capture_output=True, text=True)
        return out.stdout.strip()

    def copy_in(self, table: str, columns: list[str], rows: list[dict]) -> None:
        # CSV COPY reads an unquoted empty field as NULL and "" as an empty string.
        def field(column: str, value) -> str:
            if value is None:
                return ""
            if isinstance(value, (dict, list)) or column in JSON_COLUMNS or column in ("old_row", "new_row"):
                value = json.dumps(value)
            return '"' + str(value).replace('"', '""') + '"'

        data = "".join(",".join(field(c, r.get(c)) for c in columns) + "\n" for r in rows)
        cmd = f"\\copy {table} ({', '.join(columns)}) FROM STDIN WITH (FORMAT csv)"
        subprocess.run(["psql", "-X", "-q", "-v", "ON_ERROR_STOP=1", "-c", cmd],
                       env=self.env, check=True, input=data, text=True)


def main() -> int:
    sb = _supabase()
    print("Reading production (read-only)...")
    matches = _fetch_all(sb, "matches", ",".join(MATCH_COLUMNS))
    players = _fetch_all(sb, "players", "id,name,position,year,team_id,created_at,handedness,user_id")
    events = _fetch_all(sb, "rate_limit_events", "id,user_id,ip,bucket,at")
    audit = _fetch_all(sb, "audit_log", "id,at,actor,schema_name,table_name,op,row_id,old_row,new_row")
    raw_keys = []
    for folder in {m["input_path"].split("/", 1)[0] for m in matches if m.get("input_path")}:
        for obj in sb.storage.from_("raw-videos").list(folder) or []:
            raw_keys.append({"bucket_id": "raw-videos", "name": f"{folder}/{obj['name']}"})
    for i, p in enumerate(sorted(players, key=lambda p: p["id"])):
        p["name"] = f"Player {i + 1}"
    owners = sorted({r["user_id"] for r in matches + players if r.get("user_id")})
    print(f"  {len(matches)} recordings, {len(players)} players, {len(owners)} owners, "
          f"{len(audit)} audit rows, {len(events)} rate-limit events, {len(raw_keys)} raw objects")

    pg = LocalPostgres()
    try:
        pg.file(HARNESS / "supabase_stubs.sql")
        pg.file(HARNESS / "prod_replica_base.sql")
        for f in sorted(MIGRATIONS.glob("*.sql")):
            if f.name in (BASELINE, NOT_IN_PRODUCTION) or f.name in NEW:
                continue
            pg.file(f)
        pg.sql("ALTER TABLE public.matches DISABLE TRIGGER USER; ALTER TABLE public.players DISABLE TRIGGER USER")
        pg.copy_in("auth.users", ["id"], [{"id": o} for o in owners])
        pg.copy_in("public.players", ["id", "name", "position", "year", "team_id", "created_at",
                                       "handedness", "user_id"], players)
        pg.copy_in("public.matches", MATCH_COLUMNS, matches)
        pg.copy_in("storage.objects", ["bucket_id", "name"], raw_keys)
        pg.copy_in("public.rate_limit_events", ["id", "user_id", "ip", "bucket", "at"], events)
        pg.copy_in("public.audit_log", ["id", "at", "actor", "schema_name", "table_name", "op", "row_id",
                                         "old_row", "new_row"], audit)
        pg.sql("ALTER TABLE public.matches ENABLE TRIGGER USER; ALTER TABLE public.players ENABLE TRIGGER USER; "
               "SELECT setval('public.audit_log_id_seq', (SELECT max(id) FROM public.audit_log))")

        snapshot_cols = [c for c in MATCH_COLUMNS if c != "notes"]
        row_hash = ("SELECT md5(string_agg(md5(row(" + ", ".join(snapshot_cols) +
                    ")::text) || coalesce(notes::jsonb::text, ''), '' ORDER BY id)) FROM public.matches")
        before = pg.sql(row_hash)
        status_before = pg.sql("SELECT string_agg(status || '=' || n, ' ' ORDER BY status) "
                               "FROM (SELECT status, count(*) n FROM public.matches GROUP BY 1) s")

        print("Applying baseline + 2026-12-23 migrations...")
        for name in [BASELINE, *NEW]:
            pg.file(MIGRATIONS / name)
        after = pg.sql(row_hash)
        assert after == before, "recording data changed during migration"
        assert pg.sql("SELECT format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = "
                      "'public.matches'::regclass AND attname = 'notes'") == "jsonb"
        print(f"  OK: all {len(matches)} recordings unchanged (statuses {status_before}); notes now jsonb")

        noise = pg.sql("SELECT public.purge_audit_telemetry_noise()")
        print(f"  purge_audit_telemetry_noise() would delete {noise} of {len(audit)} audit rows (not run)")

        # What the first scheduled run (>= 20 minutes after deploy) will change.
        pg.sql("BEGIN; SET LOCAL session_replication_role = replica; "
               "UPDATE public.matches SET updated_at = now() - interval '21 minutes'; COMMIT;")
        result = pg.sql("SELECT public.run_courtcheck_maintenance()")
        changed = pg.sql("SELECT coalesce(string_agg(error || ': ' || n, '; '), 'none') FROM ("
                         "SELECT error, count(*) n FROM public.matches WHERE error IN ("
                         "'Processing stopped responding. Press Reprocess to try again.', "
                         "'The upload did not finish. Upload the recording again.', "
                         "'Processing never started. Press Reprocess to try again.') GROUP BY 1) s")
        print(f"  first maintenance run: {result}")
        print(f"    resulting messages: {changed}")

        print("Rolling back...")
        for name in ["20261224000000_processing_run_storage.down.sql",
                     "20261223000002_maintenance.down.sql", "20261223000001_processing_attempts.down.sql",
                     "20261223000000_matches_integrity.down.sql"]:
            pg.file(ROLLBACK / name)
        assert pg.sql("SELECT format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = "
                      "'public.matches'::regclass AND attname = 'notes'") == "text"
        assert pg.sql("SELECT count(*) FROM public.matches") == str(len(matches))
        print(f"  OK: rollback kept all {len(matches)} recordings; notes is text again")
        print("Rehearsal passed.")
        return 0
    finally:
        pg.close()


if __name__ == "__main__":
    sys.exit(main())
