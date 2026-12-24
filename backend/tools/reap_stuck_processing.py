"""Reap stale 'processing' recordings — runs Modal started but never finished
(container timeout at 1800s, OOM, preemption), leaving the row wedged at
status='processing' while the UI polls it forever.

A hard container kill never runs run_pipeline's except block, so the pipeline
cannot self-heal these. The database does it: public.reap_stale_processing()
(supabase/migrations/20261223000001_processing_attempts.sql) fails any
processing row nothing has written to for the stale window, and pg_cron runs it
every 15 minutes via public.run_courtcheck_maintenance(). This CLI is for
inspecting stale rows and for databases without pg_cron.

Liveness is judged by updated_at, which moves on every progress write the
worker makes, so a live run (first run or reprocess) is never reaped; the
longest silent phase in the pipeline is the 15-minute encode budget. The old
created_at-based check could not tell a reprocess from a stuck run.

Usage:
    python -m backend.tools.reap_stuck_processing                     # dry run
    python -m backend.tools.reap_stuck_processing --apply
    python -m backend.tools.reap_stuck_processing --stale-minutes 30 --apply
    python -m backend.tools.reap_stuck_processing --match-id <uuid> --apply
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timedelta, timezone
from typing import Iterable, Optional

from supabase import create_client

# Must exceed the longest stretch the pipeline goes without a progress write
# (the 15-minute encode budget). Matches the SQL function's default.
DEFAULT_STALE_MINUTES = 20
MIN_STALE_MINUTES = 10


def _get_supabase():
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        print("ERROR: SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set.")
        sys.exit(1)
    return create_client(url, key)


def _parse_ts(ts: Optional[str]) -> Optional[datetime]:
    """Parse a Supabase timestamp into an aware UTC datetime, or None if unusable."""
    if not ts:
        return None
    s = ts.strip()
    # Python < 3.11 fromisoformat rejects a trailing 'Z'; normalise it.
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def is_stale(updated_at: Optional[str], now: datetime, stale_minutes: int) -> bool:
    """True if nothing has written to the row for longer than the stale window."""
    last_write = _parse_ts(updated_at)
    if last_write is None:
        return False
    return (now - last_write) > timedelta(minutes=stale_minutes)


def reap(match_ids: Optional[Iterable[str]], apply: bool, stale_minutes: int) -> None:
    supabase = _get_supabase()
    now = datetime.now(timezone.utc)

    query = (
        supabase.table("matches")
        .select("id, name, updated_at, progress, processing_attempt_id")
        .eq("status", "processing")
    )
    if match_ids:
        query = query.in_("id", list(match_ids))
    rows = query.execute().data or []
    stale = [r for r in rows if is_stale(r.get("updated_at"), now, stale_minutes)]

    if not stale:
        print(f"No stale 'processing' rows (window: {stale_minutes} min). Nothing to reap.")
        return

    print(f"Found {len(stale)} stale row(s). Mode: {'APPLY' if apply else 'DRY RUN'}\n")
    for row in stale:
        print(f"- {row['id']} {row.get('name') or '(unnamed)'!r} "
              f"(last write {row.get('updated_at')}, progress {row.get('progress')})")
    if not apply:
        print(f"\nWould mark {len(stale)} row(s) failed. Re-run with --apply.")
        return

    # The function re-checks staleness under a row lock, so a run that wrote a
    # heartbeat since the listing above is left alone.
    reaped = []
    targets = [r["id"] for r in stale] if match_ids else [None]
    for match_id in targets:
        resp = supabase.rpc(
            "reap_stale_processing",
            {"p_stale_after": f"{stale_minutes} minutes", "p_match_id": match_id},
        ).execute()
        reaped += resp.data or []
    print()
    for row in reaped:
        print(f"  marked failed: {row['match_id']} (last activity {row['last_activity_at']})")
    print(f"Reaped {len(reaped)} · skipped {len(stale) - len(reaped)} (became active or finished)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true",
                        help="Actually mark rows failed. Without this flag the script does a dry run.")
    parser.add_argument("--stale-minutes", type=int, default=DEFAULT_STALE_MINUTES,
                        help=f"Minutes without any write before a processing row is stale. Default {DEFAULT_STALE_MINUTES}.")
    parser.add_argument("--match-id", action="append", dest="match_ids",
                        help="Restrict to one or more match ids. Repeatable. The stale check still applies.")
    args = parser.parse_args()
    if args.stale_minutes < MIN_STALE_MINUTES:
        parser.error(f"--stale-minutes must be at least {MIN_STALE_MINUTES}; "
                     "shorter windows would fail live runs during encoding.")
    reap(match_ids=args.match_ids, apply=args.apply, stale_minutes=args.stale_minutes)


if __name__ == "__main__":
    main()
