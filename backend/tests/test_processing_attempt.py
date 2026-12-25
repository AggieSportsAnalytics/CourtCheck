"""Unit tests for backend/pipeline/attempts.py — the worker's only path to the
database. A run may write only while its attempt is current; transient errors
must not fail a run; completion must survive a lost response."""

import math

import numpy as np
import pytest

from backend.pipeline.attempts import AttemptSuperseded, ProcessingAttempt, json_safe


class _Resp:
    def __init__(self, data):
        self.data = data


class _Call:
    def __init__(self, result):
        self._result = result

    def execute(self):
        if isinstance(self._result, Exception):
            raise self._result
        return _Resp(self._result)


class _Table:
    def __init__(self, db):
        self.db = db
        self.ops = []

    def select(self, cols):
        self.ops.append(("select", cols))
        return self

    def update(self, values):
        self.ops.append(("update", values))
        return self

    def eq(self, col, val):
        self.ops.append(("eq", col, val))
        return self

    def maybe_single(self):
        return self

    def execute(self):
        self.db.table_calls.append(self.ops)
        return _Resp(self.db.row)


class FakeDb:
    def __init__(self, *results, row=None):
        self.results = list(results)
        self.row = row
        self.rpc_calls = []
        self.table_calls = []

    def rpc(self, name, params):
        self.rpc_calls.append((name, params))
        return _Call(self.results.pop(0))

    def table(self, name):
        assert name == "matches"
        return _Table(self)


def _attempt(db):
    return ProcessingAttempt(db, "match-1", "attempt-1", sleep=lambda s: None)


def test_report_passes_attempt_and_rounded_progress():
    db = FakeDb(True)
    _attempt(db).report(0.123456, "Rendering")
    assert db.rpc_calls == [("report_match_progress", {
        "p_match_id": "match-1", "p_attempt_id": "attempt-1", "p_progress": 0.123, "p_stage": "Rendering"})]


def test_report_raises_when_attempt_is_no_longer_current():
    with pytest.raises(AttemptSuperseded):
        _attempt(FakeDb(False)).report(0.5)


def test_report_tolerates_transient_errors(capsys):
    _attempt(FakeDb(ConnectionError("blip"))).report(0.5)
    assert "progress write failed" in capsys.readouterr().out


def test_complete_sends_json_safe_results():
    db = FakeDb(True)
    assert _attempt(db).complete({"results_path": "match-1/processed.mp4", "fps": np.float32(29.5),
                                  "num_frames": np.int64(900), "shots": [{"x": float("nan")}]}) is True
    name, params = db.rpc_calls[0]
    assert name == "complete_match_processing"
    assert params["p_results"] == {"results_path": "match-1/processed.mp4", "fps": 29.5,
                                   "num_frames": 900, "shots": [{"x": None}]}
    assert type(params["p_results"]["num_frames"]) is int


def test_complete_reports_superseded_attempt():
    db = FakeDb(False, row={"status": "processing", "processing_attempt_id": "attempt-2"})
    assert _attempt(db).complete({"results_path": "match-1/processed.mp4"}) is False


def test_complete_retry_after_lost_response_is_success():
    # First call committed but the response was lost; the retry finds the row
    # already done by this attempt and must not misreport it as superseded.
    db = FakeDb(TimeoutError("read timeout"), False, row={"status": "done", "processing_attempt_id": "attempt-1"})
    assert _attempt(db).complete({"results_path": "match-1/processed.mp4"}) is True
    assert len(db.rpc_calls) == 2


def test_complete_raises_after_repeated_failures():
    db = FakeDb(*[ConnectionError("down")] * 3)
    with pytest.raises(ConnectionError):
        _attempt(db).complete({"results_path": "match-1/processed.mp4"})
    assert len(db.rpc_calls) == 3


def test_fail_returns_whether_row_changed_and_never_raises():
    assert _attempt(FakeDb(True)).fail("Processing failed. Please try again.") is True
    assert _attempt(FakeDb(False)).fail("late") is False
    assert _attempt(FakeDb(ConnectionError("down"))).fail("x") is False


def test_update_metadata_is_scoped_to_the_attempt():
    db = FakeDb()
    _attempt(db).update_metadata({"camera_id": "court2", "camera_match": {"best": float("inf")}})
    assert db.table_calls[0] == [
        ("update", {"camera_id": "court2", "camera_match": {"best": None}}),
        ("eq", "id", "match-1"),
        ("eq", "processing_attempt_id", "attempt-1"),
    ]


def test_artifact_paths_reads_the_rows_storage_keys():
    db = FakeDb(row={"results_path": "match-1/runs/a/processed.mp4", "bounce_heatmap_path": None,
                     "player_heatmap_path": "match-1/player_heatmap.png", "player_shot_map_path": None})
    assert _attempt(db).artifact_paths() == {"match-1/runs/a/processed.mp4", "match-1/player_heatmap.png"}
    assert db.table_calls[0] == [
        ("select", "results_path, bounce_heatmap_path, player_heatmap_path, player_shot_map_path"),
        ("eq", "id", "match-1"),
    ]


def test_artifact_paths_is_empty_when_the_recording_was_deleted():
    assert _attempt(FakeDb(row=None)).artifact_paths() == set()


def test_json_safe_handles_nested_numpy_and_non_finite_values():
    value = {"a": np.array([1.5, np.nan]), "b": (np.int32(3), math.inf), "c": {"d": np.bool_(True)}, "e": "text"}
    assert json_safe(value) == {"a": [1.5, None], "b": [3, None], "c": {"d": True}, "e": "text"}
