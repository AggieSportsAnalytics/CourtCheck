"""Check that a Supabase project's schema is what the application expects.

Read-only. Fetches the PostgREST OpenAPI description (tables, columns, types,
RPC functions) with the service-role key and compares it with the columns and
functions the API routes and the Modal worker use. Run it before deploying code
that depends on a migration, and after applying migrations:

    python -m backend.tools.check_schema            # uses SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY

Exits 1 and lists every difference when the schema is behind. This replaces the
"column may not exist" fallbacks the application used to carry: drift is caught
before a deploy instead of being silently absorbed at runtime.
"""

from __future__ import annotations

import os
import sys

import httpx

# Columns the code reads or writes, with the PostgREST "format" of each.
EXPECTED_COLUMNS: dict[str, dict[str, str]] = {
    "matches": {
        "id": "uuid", "user_id": "uuid", "player_id": "uuid", "status": "text",
        "progress": "real", "processing_stage": "text", "error": "text", "name": "text",
        "match_date": "date", "favorited": "boolean",
        "input_path": "text", "results_path": "text", "bounce_heatmap_path": "text",
        "player_heatmap_path": "text", "player_shot_map_path": "text",
        "fps": "real", "num_frames": "integer", "bounce_count": "integer", "shot_count": "integer",
        "rally_count": "integer", "forehand_count": "integer", "backhand_count": "integer",
        "serve_count": "integer", "in_bounds_bounces": "integer", "out_bounds_bounces": "integer",
        "scouting_report": "text", "keypoints": "jsonb", "notes": "jsonb", "shots": "jsonb",
        "coverage_grid": "jsonb", "position_summary": "jsonb", "net_approach_summary": "jsonb",
        "error_summary": "jsonb", "rallies": "jsonb", "rally_summary": "jsonb",
        "camera_id": "text", "camera_match": "jsonb",
        "created_at": "timestamp with time zone", "updated_at": "timestamp with time zone",
        "processing_attempt_id": "uuid", "processing_attempts": "integer",
        "processing_started_at": "timestamp with time zone",
        "processing_heartbeat_at": "timestamp with time zone",
        "processing_finished_at": "timestamp with time zone",
    },
    "players": {
        "id": "uuid", "name": "text", "position": "text", "year": "text", "photo_url": "text",
        "handedness": "text", "user_id": "uuid", "created_at": "timestamp with time zone",
    },
    "rate_limit_events": {"id": "uuid", "user_id": "uuid", "ip": "text", "bucket": "text",
                          "at": "timestamp with time zone"},
}

EXPECTED_FUNCTIONS = [
    "claim_match_processing", "report_match_progress", "complete_match_processing",
    "fail_match_processing", "reap_stale_processing", "expire_stale_pending",
    "delete_player", "run_courtcheck_maintenance",
]

# PostgREST reports int4 as "integer" and float4 as "real"; normalize aliases.
_FORMAT_ALIASES = {"int32": "integer", "int64": "bigint", "float": "real", "double": "double precision"}


def compare(spec: dict) -> list[str]:
    """Return human-readable differences between an OpenAPI spec and expectations."""
    problems: list[str] = []
    definitions = spec.get("definitions", {})
    for table, columns in EXPECTED_COLUMNS.items():
        props = (definitions.get(table) or {}).get("properties")
        if props is None:
            problems.append(f"table {table} is missing")
            continue
        for column, expected in columns.items():
            if column not in props:
                problems.append(f"column {table}.{column} is missing")
                continue
            actual = props[column].get("format", "")
            actual = _FORMAT_ALIASES.get(actual, actual)
            if actual != expected:
                problems.append(f"column {table}.{column} is {actual}, expected {expected}")
    paths = spec.get("paths", {})
    for fn in EXPECTED_FUNCTIONS:
        if f"/rpc/{fn}" not in paths:
            problems.append(f"function {fn}() is missing (or not executable by service_role)")
    return problems


def fetch_spec(url: str, key: str) -> dict:
    resp = httpx.get(
        f"{url.rstrip('/')}/rest/v1/",
        headers={"apikey": key, "Authorization": f"Bearer {key}", "Accept": "application/openapi+json"},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def main() -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    url, key = os.environ.get("SUPABASE_URL"), os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        print("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set.")
        return 2
    problems = compare(fetch_spec(url, key))
    if problems:
        print("Schema is behind the code. Apply the pending migrations in supabase/migrations:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("Schema matches what the code expects.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
