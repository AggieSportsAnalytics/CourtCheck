"""backend/tools/cleanup_storage.py --safe: sweep result files a recording no
longer references, without touching referenced files or an in-flight run."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from backend.tools import cleanup_storage

NOW = datetime.now(timezone.utc)
OLD = (NOW - timedelta(days=3)).isoformat().replace("+00:00", "Z")
YOUNG = (NOW - timedelta(hours=2)).isoformat().replace("+00:00", "Z")
DONE, BUSY, GONE = "d" * 8, "p" * 8, "x" * 8


class FakeClient:
    def __init__(self, matches, results):
        self.matches, self.results = matches, results

    def call(self, method, path, body=None, extra=None):
        assert method == "GET" and path.startswith("/rest/v1/matches?select=")
        for column in ("processing_attempt_id", "results_path", "player_shot_map_path"):
            assert column in path
        return self.matches

    def list_objects(self, bucket, prefix=""):
        return self.results if bucket == "results" else []


def _row(match_id, status, attempt=None, **paths):
    return {"id": match_id, "status": status, "created_at": OLD, "updated_at": OLD, "name": None,
            "input_path": None, "processing_attempt_id": attempt, "results_path": None,
            "bounce_heatmap_path": None, "player_heatmap_path": None, "player_shot_map_path": None, **paths}


def _plan(matches, results):
    args = SimpleNamespace(safe=True, raw_older=None, match=None)
    return cleanup_storage._plan(FakeClient(matches, results), args)


def test_safe_sweeps_only_unreferenced_files_of_existing_recordings():
    matches = [
        _row(DONE, "done", "b", results_path=f"{DONE}/runs/b/processed.mp4",
             bounce_heatmap_path=f"{DONE}/runs/b/bounce_heatmap.png"),
        _row(BUSY, "processing", "c", results_path=f"{BUSY}/processed.mp4"),
    ]
    results = [
        (f"{DONE}/runs/b/processed.mp4", 10, OLD),        # referenced
        (f"{DONE}/runs/b/bounce_heatmap.png", 1, OLD),    # referenced
        (f"{DONE}/processed.mp4", 20, OLD),               # legacy file a reprocess replaced
        (f"{DONE}/runs/a/processed.mp4", 30, OLD),        # superseded run left behind
        (f"{DONE}/runs/z/processed.mp4", 40, YOUNG),      # too young: an upload may be finishing
        (f"{BUSY}/processed.mp4", 50, OLD),               # referenced by the processing row
        (f"{BUSY}/runs/c/processed.mp4", 60, OLD),        # the in-flight run's own upload
        (f"{BUSY}/runs/old/processed.mp4", 70, OLD),      # an earlier abandoned run
        (f"{GONE}/runs/q/processed.mp4", 80, OLD),        # no row: the orphan rule
    ]
    actions = {a["why"]: a for a in _plan(matches, results) if a["kind"] == "delete_objects"}
    unreferenced = next(a for why, a in actions.items() if why.startswith("result files their recording"))
    assert sorted(unreferenced["names"]) == sorted([
        f"{DONE}/processed.mp4", f"{DONE}/runs/a/processed.mp4", f"{BUSY}/runs/old/processed.mp4"])
    assert unreferenced["bytes"] == 20 + 30 + 70
    orphan = actions["result files whose match row no longer exists"]
    assert orphan["names"] == [f"{GONE}/runs/q/processed.mp4"]


@pytest.mark.parametrize("value,expected", [
    ("2026-12-24T17:42:14.920Z", datetime(2026, 12, 24, 17, 42, 14, 920000, tzinfo=timezone.utc)),
    ("2026-12-24T17:42:14.92012345+00:00", datetime(2026, 12, 24, 17, 42, 14, 920123, tzinfo=timezone.utc)),
    ("2026-12-24T17:42:14+00:00", datetime(2026, 12, 24, 17, 42, 14, tzinfo=timezone.utc)),
    ("", None),
    ("not a date", None),
])
def test_parse_ts_accepts_any_fraction_precision(value, expected):
    assert cleanup_storage._parse_ts(value) == expected
