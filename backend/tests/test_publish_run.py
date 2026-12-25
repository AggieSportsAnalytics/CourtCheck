"""Per-run result storage: a run that is superseded while uploading must never
overwrite, replace, or delete the files of the run that took its place
(backend/pipeline/publish.py, backend/pipeline/artifacts.py,
supabase/migrations/20261224000000_processing_run_storage.sql).

FakeSupabase mirrors the guarded SQL functions closely enough to drive the real
ProcessingAttempt: complete() succeeds only for the current attempt of a
`processing` row and rejects result paths outside that attempt's folder.
"""

from __future__ import annotations

import threading

import pytest

from backend.pipeline import artifacts
from backend.pipeline.attempts import AttemptSuperseded, ProcessingAttempt
from backend.pipeline.publish import publish_run

MATCH = "11111111-1111-4111-8111-111111111111"
LEGACY = {
    "results_path": f"{MATCH}/processed.mp4",
    "bounce_heatmap_path": f"{MATCH}/bounce_heatmap.png",
    "player_heatmap_path": f"{MATCH}/player_heatmap.png",
    "player_shot_map_path": f"{MATCH}/player_shot_map.png",
}
FILES = {
    "results_path": "processed.mp4",
    "bounce_heatmap_path": "bounce_heatmap.png",
    "player_heatmap_path": "player_heatmap.png",
    "player_shot_map_path": "player_shot_map.png",
}


class _Resp:
    def __init__(self, data):
        self.data = data


class FakeBucket:
    def __init__(self, store: "FakeStorage", name: str):
        self.store, self.name = store, name

    def list(self, folder, options=None):
        with self.store.lock:
            prefix = folder.rstrip("/") + "/"
            names = sorted({k[len(prefix):].split("/")[0] for k in self.store.objects if k.startswith(prefix)})
            return [{"name": n, "id": None if any(k.startswith(prefix + n + "/") for k in self.store.objects)
                     else "file"} for n in names]

    def remove(self, keys):
        with self.store.lock:
            if self.store.fail_remove:
                raise ConnectionError("storage unavailable")
            self.store.removed += list(keys)
            for k in keys:
                self.store.objects.pop(k, None)
        return [{"name": k} for k in keys]


class FakeStorage:
    def __init__(self):
        self.objects: dict[str, str] = {}
        self.removed: list[str] = []
        self.lock = threading.Lock()
        self.fail_remove = False

    def from_(self, bucket):
        assert bucket == "results"
        return FakeBucket(self, bucket)

    def put(self, key, content):
        with self.lock:
            self.objects[key] = content


class FakeSupabase:
    """One matches row plus the guarded RPCs the worker calls."""

    def __init__(self, row):
        self.row = row
        self.lock = threading.Lock()
        self.storage = FakeStorage()
        self.lose_complete_responses = 0

    # --- the API side: claim/reap/delete --------------------------------
    def claim(self, attempt_id):
        with self.lock:
            assert self.row["status"] != "processing"
            self.row.update(status="processing", processing_attempt_id=attempt_id)

    def reap(self):
        with self.lock:
            self.row["status"] = "failed"

    def delete_row(self):
        with self.lock:
            self.row = None

    # --- PostgREST surface used by ProcessingAttempt ---------------------
    def rpc(self, name, params):
        assert name == "complete_match_processing"
        return _Call(lambda: self._complete(params))

    def _complete(self, params):
        folder = f"{params['p_match_id']}/runs/{params['p_attempt_id']}/"
        results = params["p_results"]
        for column in artifacts.ARTIFACT_COLUMNS:
            path = results.get(column)
            if path is not None and (not path.startswith(folder) or "/" in path[len(folder):] or ".." in path):
                raise ValueError(f"{column} must be a file in this attempt's folder")
        with self.lock:
            row = self.row
            current = bool(row) and row["processing_attempt_id"] == params["p_attempt_id"] \
                and row["status"] == "processing"
            if current:
                row.update(status="done", **{c: results.get(c) for c in artifacts.ARTIFACT_COLUMNS})
        if self.lose_complete_responses:
            self.lose_complete_responses -= 1
            raise TimeoutError("response lost after the statement ran")
        return current

    def table(self, name):
        assert name == "matches"
        return _Select(self)


class _Call:
    def __init__(self, fn):
        self.fn = fn

    def execute(self):
        return _Resp(self.fn())


class _Select:
    def __init__(self, db):
        self.db = db

    def select(self, columns):
        self.columns = [c.strip() for c in columns.split(",")]
        return self

    def eq(self, column, value):
        assert column == "id" and value == MATCH
        return self

    def maybe_single(self):
        return self

    def execute(self):
        with self.db.lock:
            row = self.db.row
            return None if row is None else _Resp({c: row.get(c) for c in self.columns})


def _db(status="done", attempt_id="prev", paths=LEGACY, stored=True):
    db = FakeSupabase({"id": MATCH, "status": status, "processing_attempt_id": attempt_id, **paths})
    if stored:
        for key in paths.values():
            if key:
                db.storage.put(key, "previous run")
    return db


def _attempt(db, attempt_id):
    return ProcessingAttempt(db, MATCH, attempt_id, sleep=lambda s: None)


def _uploader(db, run, before_return=None, fail_video=False, heatmaps=True):
    """Upload every artifact into `folder`, as upload_results_parallel does."""
    def upload(folder):
        keys = {}
        for column, name in FILES.items():
            if column != "results_path" and not heatmaps:
                continue
            if column == "results_path" and fail_video:
                continue
            db.storage.put(f"{folder}/{name}", run)
            keys[column] = f"{folder}/{name}"
        if before_return:
            before_return()
        if fail_video:
            raise RuntimeError("video upload failed")
        return keys
    return upload


def _referenced_contents(db):
    return {db.row[c]: db.storage.objects.get(db.row[c]) for c in artifacts.ARTIFACT_COLUMNS if db.row[c]}


def test_run_uploads_into_its_own_folder_and_replaces_the_previous_files():
    db = _db()
    db.claim("run-b")
    published = publish_run(db.storage, _attempt(db, "run-b"), _uploader(db, "run b"), results={"fps": 30})
    folder = f"{MATCH}/runs/run-b"
    assert published == {c: f"{folder}/{name}" for c, name in FILES.items()}
    assert db.row["status"] == "done"
    assert set(_referenced_contents(db).values()) == {"run b"}
    assert sorted(db.storage.objects) == sorted(published.values())  # legacy files removed
    assert sorted(db.storage.removed) == sorted(LEGACY.values())


def test_delayed_upload_from_a_superseded_run_cannot_touch_the_newer_run():
    # Run A is reaped mid-upload, the coach reprocesses (run B) and B finishes
    # first; A's upload then completes late.
    db = _db()
    db.claim("run-a")
    b_done = threading.Event()

    def b_runs_while_a_uploads():
        db.reap()
        db.claim("run-b")
        publish_run(db.storage, _attempt(db, "run-b"), _uploader(db, "run b"), results={})
        b_done.set()

    with pytest.raises(AttemptSuperseded):
        publish_run(db.storage, _attempt(db, "run-a"), _uploader(db, "run a", before_return=b_runs_while_a_uploads),
                    results={})
    assert b_done.is_set()
    assert db.row["processing_attempt_id"] == "run-b" and db.row["status"] == "done"
    assert set(_referenced_contents(db).values()) == {"run b"}
    assert not any(k.startswith(f"{MATCH}/runs/run-a/") for k in db.storage.objects), "superseded run cleaned up"


def test_concurrent_uploads_only_the_current_attempt_is_published():
    db = _db()
    db.claim("run-a")
    db.reap()
    db.claim("run-b")  # A is now stale but still running
    barrier = threading.Barrier(2)
    outcomes = {}

    def run(name):
        def sync():
            barrier.wait(timeout=5)  # both uploads are in Storage before either completes
        try:
            publish_run(db.storage, _attempt(db, name), _uploader(db, name, before_return=sync), results={})
            outcomes[name] = "published"
        except AttemptSuperseded:
            outcomes[name] = "superseded"

    threads = [threading.Thread(target=run, args=(n,)) for n in ("run-a", "run-b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert outcomes == {"run-a": "superseded", "run-b": "published"}
    assert set(_referenced_contents(db).values()) == {"run-b"}
    assert all(k.startswith(f"{MATCH}/runs/run-b/") for k in db.storage.objects)


def test_failed_video_upload_removes_only_this_runs_files():
    db = _db()
    db.claim("run-b")
    with pytest.raises(RuntimeError, match="video upload failed"):
        publish_run(db.storage, _attempt(db, "run-b"), _uploader(db, "run b", fail_video=True), results={})
    assert db.row["status"] == "processing", "the caller marks the attempt failed"
    assert db.row["results_path"] == LEGACY["results_path"], "row still points at the previous run"
    assert sorted(db.storage.objects) == sorted(LEGACY.values()), "previous files kept, heatmaps removed"


def test_recording_deleted_mid_run_leaves_nothing_behind():
    db = _db()
    db.claim("run-b")
    with pytest.raises(AttemptSuperseded):
        publish_run(db.storage, _attempt(db, "run-b"), _uploader(db, "run b", before_return=db.delete_row),
                    results={})
    assert not any(k.startswith(f"{MATCH}/runs/") for k in db.storage.objects)


def test_lost_completion_response_still_publishes_and_replaces():
    db = _db()
    db.claim("run-b")
    db.lose_complete_responses = 1
    published = publish_run(db.storage, _attempt(db, "run-b"), _uploader(db, "run b"), results={})
    assert db.row["results_path"] == published["results_path"]
    assert set(_referenced_contents(db).values()) == {"run b"}
    assert not any(k in db.storage.objects for k in LEGACY.values())


def test_cleanup_never_deletes_files_the_row_references():
    # Every completion response is lost although the first one committed: the
    # run reports failure, but its files are what the row now points at.
    db = _db()
    db.claim("run-b")
    db.lose_complete_responses = 3
    with pytest.raises(TimeoutError):
        publish_run(db.storage, _attempt(db, "run-b"), _uploader(db, "run b"), results={})
    assert db.row["status"] == "done"
    assert all(content == "run b" for content in _referenced_contents(db).values())


def test_paths_outside_the_attempt_folder_are_rejected_and_cleaned_up():
    db = _db()
    db.claim("run-b")

    def upload_elsewhere(folder):
        db.storage.put(f"{MATCH}/runs/run-a/processed.mp4", "wrong folder")
        return {"results_path": f"{MATCH}/runs/run-a/processed.mp4"}

    with pytest.raises(ValueError):
        publish_run(db.storage, _attempt(db, "run-b"), upload_elsewhere, results={})
    assert db.row["results_path"] == LEGACY["results_path"]


def test_missing_heatmaps_are_stored_as_null_and_old_ones_removed():
    db = _db()
    db.claim("run-b")
    published = publish_run(db.storage, _attempt(db, "run-b"), _uploader(db, "run b", heatmaps=False), results={})
    assert published["bounce_heatmap_path"] is None and db.row["bounce_heatmap_path"] is None
    assert sorted(db.storage.objects) == [f"{MATCH}/runs/run-b/processed.mp4"]


def test_storage_errors_during_cleanup_do_not_fail_a_published_run(capsys):
    db = _db()
    db.claim("run-b")
    db.storage.fail_remove = True
    published = publish_run(db.storage, _attempt(db, "run-b"), _uploader(db, "run b"), results={})
    assert db.row["results_path"] == published["results_path"]
    assert "cleanup_storage --safe will sweep" in capsys.readouterr().out


def test_first_run_of_a_new_recording_has_nothing_to_replace():
    db = _db(status="pending", attempt_id=None, paths=dict.fromkeys(LEGACY), stored=False)
    db.claim("run-a")
    publish_run(db.storage, _attempt(db, "run-a"), _uploader(db, "run a"), results={})
    assert db.storage.removed == []


@pytest.mark.parametrize("match_id,attempt_id", [("", "a"), ("m", ""), ("m/x", "a"), ("m", "a/../b")])
def test_run_folder_rejects_ids_that_could_escape_the_layout(match_id, attempt_id):
    with pytest.raises(ValueError):
        artifacts.run_folder(match_id, attempt_id)
