"""Unit tests for backend/pipeline/storage.py upload orchestration.

Focus: H1 — a failed processed-video upload must raise (so the pipeline marks the
match failed) instead of silently returning results_path=None, which previously let
a match be marked "done" with no playable video. Heatmap uploads stay optional.
"""
import pytest
import httpx

from backend.pipeline import storage


def test_video_upload_failure_raises(monkeypatch):
    """If the processed video fails to upload, the call must raise."""

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated video upload failure")

    monkeypatch.setattr(storage, "upload_processed_video", _boom)

    with pytest.raises(RuntimeError):
        storage.upload_results_parallel(
            local_video_path="/tmp/does_not_matter.mp4",
            storage_dir="match-123/runs/attempt-1",
        )


def test_heatmap_failure_is_tolerated(monkeypatch, tmp_path):
    """A failed heatmap upload is non-fatal: video path returned, heatmap key None."""
    monkeypatch.setattr(
        storage, "upload_processed_video", lambda *a, **k: "match-123/runs/attempt-1/processed.mp4"
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated heatmap upload failure")

    monkeypatch.setattr(storage, "upload_heatmap_png", _boom)

    bounce = tmp_path / "bounce.png"
    bounce.write_bytes(b"x")

    result = storage.upload_results_parallel(
        local_video_path="/tmp/does_not_matter.mp4",
        storage_dir="match-123/runs/attempt-1",
        local_bounce_path=str(bounce),
    )

    assert result["results_path"] == "match-123/runs/attempt-1/processed.mp4"
    assert result["bounce_heatmap_path"] is None


def test_all_uploads_succeed(monkeypatch, tmp_path):
    """Happy path: video + heatmaps all return their remote paths."""
    monkeypatch.setattr(
        storage, "upload_processed_video", lambda *a, **k: "match-123/runs/attempt-1/processed.mp4"
    )
    monkeypatch.setattr(
        storage,
        "upload_heatmap_png",
        lambda local_path, storage_dir, filename, bucket="results": f"{storage_dir}/{filename}",
    )

    bounce = tmp_path / "bounce.png"
    bounce.write_bytes(b"x")
    player = tmp_path / "player.png"
    player.write_bytes(b"x")

    result = storage.upload_results_parallel(
        local_video_path="/tmp/does_not_matter.mp4",
        storage_dir="match-123/runs/attempt-1",
        local_bounce_path=str(bounce),
        local_player_path=str(player),
    )

    assert result["results_path"] == "match-123/runs/attempt-1/processed.mp4"
    assert result["bounce_heatmap_path"] == "match-123/runs/attempt-1/bounce_heatmap.png"
    assert result["player_heatmap_path"] == "match-123/runs/attempt-1/player_heatmap.png"


def test_upload_retries_transient_then_succeeds(monkeypatch):
    """A transient error (timeout/connection blip) is retried, not fatal."""
    monkeypatch.setattr(storage.time, "sleep", lambda *_: None)
    calls = {"n": 0}

    def _flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise httpx.ConnectError("transient blip")
        return "done"

    assert storage._upload_with_retry(_flaky, "test", storage.time.monotonic() + 60) == "done"
    assert calls["n"] == 3


def test_upload_does_not_retry_permanent_4xx(monkeypatch):
    """A 413 (file over the project size limit) is permanent — fail on first try."""
    monkeypatch.setattr(storage.time, "sleep", lambda *_: None)
    calls = {"n": 0}

    def _too_big():
        calls["n"] += 1
        request = httpx.Request("POST", "http://example/storage")
        response = httpx.Response(413, request=request)
        raise httpx.HTTPStatusError("payload too large", request=request, response=response)

    with pytest.raises(httpx.HTTPStatusError):
        storage._upload_with_retry(_too_big, "test", storage.time.monotonic() + 60)
    assert calls["n"] == 1


def test_upload_does_not_retry_permanent_storage_api_error(monkeypatch):
    """A storage-SDK 4xx (e.g. 413 on a heatmap) is permanent — not retried."""
    monkeypatch.setattr(storage.time, "sleep", lambda *_: None)
    from storage3.exceptions import StorageApiError
    calls = {"n": 0}

    def _too_big():
        calls["n"] += 1
        raise StorageApiError("payload too large", "Payload too large", 413)

    with pytest.raises(StorageApiError):
        storage._upload_with_retry(_too_big, "test", storage.time.monotonic() + 60)
    assert calls["n"] == 1


def test_upload_stops_at_time_budget(monkeypatch):
    """Retries stop once the overall deadline has passed, even for transient errors."""
    monkeypatch.setattr(storage.time, "sleep", lambda *_: None)
    calls = {"n": 0}

    def _always_fails():
        calls["n"] += 1
        raise httpx.ConnectError("transient blip")

    # Deadline already in the past -> one attempt, then stop (not all four).
    with pytest.raises(httpx.ConnectError):
        storage._upload_with_retry(_always_fails, "test", storage.time.monotonic() - 1)
    assert calls["n"] == 1


def test_encode_timeout_raises(monkeypatch, tmp_path):
    """A hung encode raises rather than returning the unencoded original file."""
    def _timeout_run(*a, **k):
        raise storage.subprocess.TimeoutExpired(cmd="ffmpeg", timeout=1)

    monkeypatch.setattr(storage.subprocess, "run", _timeout_run)
    src = tmp_path / "in.avi"
    src.write_bytes(b"x")

    with pytest.raises(RuntimeError):
        storage.make_streamable_mp4(str(src))


def test_video_failure_does_not_wait_for_heatmaps(monkeypatch, tmp_path):
    """A video-upload failure raises promptly without awaiting slow heatmap retries."""
    import threading
    import time as _time

    release = threading.Event()

    def _boom_video(*a, **k):
        raise RuntimeError("video boom")

    def _slow_heatmap(*a, **k):
        release.wait(timeout=30)  # would block ~30s if the caller waited on it
        return "late"

    monkeypatch.setattr(storage, "upload_processed_video", _boom_video)
    monkeypatch.setattr(storage, "upload_heatmap_png", _slow_heatmap)

    bounce = tmp_path / "bounce.png"
    bounce.write_bytes(b"x")

    t0 = _time.monotonic()
    with pytest.raises(RuntimeError):
        storage.upload_results_parallel(
            local_video_path="/tmp/x.mp4",
            storage_dir="m/runs/a",
            local_bounce_path=str(bounce),
        )
    elapsed = _time.monotonic() - t0
    release.set()  # unblock the lingering worker thread
    assert elapsed < 5, f"video failure waited {elapsed:.1f}s on the heatmap"


def test_uploads_are_keyed_inside_the_run_folder(monkeypatch, tmp_path):
    """Both uploaders write only under the folder they are given (the run's own)."""
    video_keys, png_keys = [], []
    monkeypatch.setattr(storage, "_upload_resumable",
                        lambda local, bucket, remote, ctype, deadline: video_keys.append((bucket, remote)))

    class _Bucket:
        def upload(self, remote, f, file_options):
            png_keys.append(remote)

    class _Client:
        class storage:
            @staticmethod
            def from_(bucket):
                return _Bucket()

    monkeypatch.setattr(storage, "get_supabase", lambda: _Client())
    png = tmp_path / "bounce.png"
    png.write_bytes(b"x")

    assert storage.upload_processed_video("/tmp/v.mp4", "m/runs/a") == "m/runs/a/processed.mp4"
    assert storage.upload_heatmap_png(str(png), "m/runs/a", "bounce_heatmap.png") == "m/runs/a/bounce_heatmap.png"
    assert video_keys == [("results", "m/runs/a/processed.mp4")]
    assert png_keys == ["m/runs/a/bounce_heatmap.png"]
