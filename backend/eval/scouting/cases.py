"""Evaluation cases for the scouting report.

Two sources:
  * SYNTHETIC_CASES — edge cases checked into the repo (short, incomplete,
    missing, invalid, and very large inputs).
  * Production cases — every processed recording that has a stored report,
    exported read-only by `python -m backend.eval.scouting.cases --export` into
    backend/eval/scouting/.cache/ (gitignored: this repository is public). Each
    case keeps only the pipeline outputs the report is built from plus the
    stored GPT-4o-mini report; names, dates and paths are dropped, and the
    recording id is replaced by a short one-way hash (`ref`) so a finding can
    be traced back by someone who already has the ids.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent / ".cache"
PRODUCTION_CASES = CACHE_DIR / "production_cases.json"

INPUT_KEYS = ("stats", "fps", "num_frames", "position_summary", "net_approach_summary",
              "error_summary", "rally_summary", "shots")


def _shots(n_in: int, n_out: int, stroke: str = "forehand", x: float = 6.0) -> list[dict]:
    return ([{"player": 1, "stroke": stroke, "in": True, "court_x": x, "court_y": 18.0}] * n_in
            + [{"player": 1, "stroke": stroke, "in": False, "court_x": x, "court_y": -4.0}] * n_out)


SYNTHETIC_CASES: list[dict] = [
    {
        "id": "synthetic-short-recording",
        "note": "40-second clip: 2 rallies, 5 shots. Must call the sample small.",
        "inputs": {
            "stats": {"forehand_count": 3, "backhand_count": 1, "serve_count": 1, "rally_count": 2, "handedness": "right"},
            "fps": 30, "num_frames": 1200,
            "position_summary": {"inside_pct": 10, "on_pct": 40, "behind_5_10_pct": 45, "behind_10_plus_pct": 5},
            "net_approach_summary": {"approaches": 0, "win_pct": 0},
            "error_summary": {"total": 1, "long": 1, "wide": 0, "net_err": 0, "missed_return": 0},
            "rally_summary": {"total": 2, "avg_length": 2.5, "p1_win_rate": 50, "end_reasons": {"p1_error": 1, "p2_error": 1}},
            "shots": _shots(4, 1),
        },
    },
    {
        "id": "synthetic-missing-summaries",
        "note": "Recording processed before coach-insight summaries existed: counts only.",
        "inputs": {
            "stats": {"forehand_count": 31, "backhand_count": 17, "serve_count": 9, "rally_count": 14, "handedness": "right"},
            "fps": 30, "num_frames": 18000,
            "position_summary": {}, "net_approach_summary": {}, "error_summary": {}, "rally_summary": {},
            "shots": [],
        },
    },
    {
        "id": "synthetic-missing-everything",
        "note": "Pipeline produced no usable statistics.",
        "inputs": {"stats": {}, "fps": None, "num_frames": None, "position_summary": None,
                   "net_approach_summary": None, "error_summary": None, "rally_summary": None, "shots": None},
    },
    {
        "id": "synthetic-invalid-values",
        "note": "Corrupt values: NaN fps, negative and string counts, malformed shots.",
        "inputs": {
            "stats": {"forehand_count": None, "backhand_count": "12", "serve_count": -4, "rally_count": 9, "handedness": "unknown"},
            "fps": float("nan"), "num_frames": 9000,
            "position_summary": {"inside_pct": 140, "on_pct": "x", "behind_5_10_pct": 55, "behind_10_plus_pct": None},
            "net_approach_summary": {"approaches": 2, "win_pct": 50},
            "error_summary": {"total": 6, "long": 3, "wide": 2, "net_err": 1, "missed_return": 0},
            "rally_summary": {"total": 9, "avg_length": 3.4, "p1_win_rate": 44, "end_reasons": {"p1_error": 5, "p2_error": 4}},
            "shots": [None, "bad", {"player": 1, "stroke": "lob", "court_x": "?"}] + _shots(10, 4, "backhand", 20),
        },
    },
    {
        "id": "synthetic-large-recording",
        "note": "90-minute session with 1,500 player shots and 310 rallies.",
        "inputs": {
            "stats": {"forehand_count": 820, "backhand_count": 540, "serve_count": 140, "rally_count": 310, "handedness": "right"},
            "fps": 29.97, "num_frames": 161838,
            "position_summary": {"inside_pct": 6, "on_pct": 24, "behind_5_10_pct": 58, "behind_10_plus_pct": 12},
            "net_approach_summary": {"approaches": 41, "win_pct": 63},
            "error_summary": {"total": 212, "long": 88, "wide": 71, "net_err": 39, "missed_return": 14},
            "rally_summary": {"total": 310, "avg_length": 4.8, "p1_win_rate": 52,
                              "end_reasons": {"p1_error": 150, "p2_error": 141, "unknown": 19}},
            "shots": _shots(700, 120) + _shots(380, 160, "backhand", 21) + _shots(120, 20, "serve", 13),
        },
    },
    {
        "id": "synthetic-lefty-backhand-errors",
        "note": "Left-handed player whose backhand misses long; tests handedness and error interpretation.",
        "inputs": {
            "stats": {"forehand_count": 40, "backhand_count": 26, "serve_count": 12, "rally_count": 22, "handedness": "left"},
            "fps": 30, "num_frames": 36000,
            "position_summary": {"inside_pct": 4, "on_pct": 18, "behind_5_10_pct": 66, "behind_10_plus_pct": 12},
            "net_approach_summary": {"approaches": 5, "win_pct": 80},
            "error_summary": {"total": 19, "long": 11, "wide": 5, "net_err": 2, "missed_return": 1},
            "rally_summary": {"total": 22, "avg_length": 3.9, "p1_win_rate": 41,
                              "end_reasons": {"p1_error": 13, "p2_error": 9}},
            "shots": _shots(34, 6) + _shots(14, 12, "backhand", 21) + _shots(10, 2, "serve", 14),
        },
    },
]


def load_cases(include_production: bool = True) -> list[dict]:
    cases = [dict(c, source="synthetic") for c in SYNTHETIC_CASES]
    if include_production and PRODUCTION_CASES.exists():
        cases += [dict(c, source="production") for c in json.loads(PRODUCTION_CASES.read_text())]
    return cases


def export_production_cases() -> int:
    """Read-only export of every done recording that has a stored report."""
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    except ImportError:
        pass
    from supabase import create_client
    url, key = os.environ.get("SUPABASE_URL"), os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        sys.exit("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are required (backend/.env).")
    sb = create_client(url, key)
    cols = ("id, fps, num_frames, rally_count, shot_count, bounce_count, in_bounds_bounces, out_bounds_bounces, "
            "forehand_count, backhand_count, serve_count, position_summary, net_approach_summary, "
            "error_summary, rally_summary, shots, scouting_report, player_id, created_at")
    rows = (sb.table("matches").select(cols).eq("status", "done").not_.is_("scouting_report", "null")
            .order("created_at").execute().data or [])
    handedness = {p["id"]: p.get("handedness") for p in sb.table("players").select("id, handedness").execute().data or []}
    cases = []
    for i, r in enumerate(rows, start=1):
        stats = {k: r.get(k) for k in ("forehand_count", "backhand_count", "serve_count", "rally_count",
                                       "shot_count", "bounce_count", "in_bounds_bounces", "out_bounds_bounces")}
        stats["handedness"] = handedness.get(r.get("player_id")) or "right"
        cases.append({
            "id": f"production-{i:02d}",
            "ref": hashlib.sha256(r["id"].encode()).hexdigest()[:8],
            "inputs": {"stats": stats, "fps": r.get("fps"), "num_frames": r.get("num_frames"),
                       "position_summary": r.get("position_summary"), "net_approach_summary": r.get("net_approach_summary"),
                       "error_summary": r.get("error_summary"), "rally_summary": r.get("rally_summary"),
                       "shots": r.get("shots")},
            "historical_report": r["scouting_report"],
        })
    CACHE_DIR.mkdir(exist_ok=True)
    PRODUCTION_CASES.write_text(json.dumps(cases))
    print(f"Wrote {len(cases)} production cases to {PRODUCTION_CASES} (gitignored).")
    return len(cases)


if __name__ == "__main__":
    if "--export" in sys.argv:
        export_production_cases()
    else:
        print(__doc__)
