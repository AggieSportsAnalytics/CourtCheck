"""Tests for backend/app.py. The webhook (process_video) authenticates,
validates, and queues the GPU job; the job (process_recording) writes the
early-stage heartbeats as the claimed attempt, hands off to run_pipeline, and
handles the superseded/failure paths. Modal, Supabase, the download, and the
pipeline are faked."""

import asyncio
import inspect
import json
import sys
import types
import uuid
from types import SimpleNamespace

import pytest
import requests

MATCH = str(uuid.uuid4())
ATTEMPT = str(uuid.uuid4())
SECRET = "test-webhook-secret"


class FakeRequest:
    def __init__(self, payload, secret=SECRET):
        self.headers = {"Authorization": f"Bearer {secret}"}
        self._payload = payload

    async def json(self):
        return self._payload


class FakeSupabase:
    def __init__(self, current=True):
        self.current = current
        self.rpc_calls = []
        bucket = SimpleNamespace(create_signed_url=lambda key, expires_in: {"signedUrl": "https://storage.test/raw"})
        self.storage = SimpleNamespace(from_=lambda name: bucket)

    def rpc(self, name, params):
        self.rpc_calls.append((name, params))
        data = self.current if name == "report_match_progress" else True
        return SimpleNamespace(execute=lambda: SimpleNamespace(data=data))


class FakeDownload:
    def raise_for_status(self):
        pass

    def iter_content(self, size):
        return [b"video-bytes"]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def job(monkeypatch, tmp_path):
    pytest.importorskip("modal")
    import supabase as supabase_module
    import backend.app as app_module

    state = SimpleNamespace(db=FakeSupabase(), pipeline_calls=[])
    monkeypatch.setenv("MODAL_WEBHOOK_SECRET", SECRET)
    monkeypatch.setenv("SUPABASE_URL", "https://project.supabase.test")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "service-key")
    monkeypatch.setattr(supabase_module, "create_client", lambda url, key: state.db)
    monkeypatch.setattr(app_module.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(app_module.requests, "get", lambda *a, **k: FakeDownload())
    fake_run = types.ModuleType("backend.pipeline.run")

    def run_pipeline(video_path, match_id, attempt_id=None):
        state.pipeline_calls.append((video_path, match_id, attempt_id))
        return {"status": "done"}

    fake_run.run_pipeline = run_pipeline
    monkeypatch.setitem(sys.modules, "backend.pipeline.run", fake_run)

    # .local() calls the undecorated function in this process (Modal SDK 1.5 and 1.6+).
    raw = app_module.process_recording.local
    state.call = lambda file_key=f"{MATCH}/clip.mp4": raw(MATCH, file_key, ATTEMPT)
    return state


@pytest.fixture
def webhook(monkeypatch):
    pytest.importorskip("modal")
    import backend.app as app_module

    state = SimpleNamespace(spawned=[], spawn_error=None)

    async def spawn(*args):
        if state.spawn_error:
            raise state.spawn_error
        state.spawned.append(args)
        return SimpleNamespace(object_id="fc-test-call")

    monkeypatch.setenv("MODAL_WEBHOOK_SECRET", SECRET)
    monkeypatch.setattr(app_module, "process_recording", SimpleNamespace(spawn=SimpleNamespace(aio=spawn)))
    raw = app_module.process_video.local

    def call(payload, secret=SECRET):
        result = raw(FakeRequest(payload, secret))
        return asyncio.run(result) if inspect.isawaitable(result) else result

    state.call = call
    return state


def _payload(**overrides):
    return {"match_id": MATCH, "file_key": f"{MATCH}/clip.mp4", "attempt_id": ATTEMPT, **overrides}


def test_webhook_queues_the_gpu_job_and_answers_202(webhook):
    response = webhook.call(_payload())
    assert response.status_code == 202
    assert json.loads(response.body) == {"status": "queued", "call_id": "fc-test-call"}
    assert webhook.spawned == [(MATCH, f"{MATCH}/clip.mp4", ATTEMPT)]


@pytest.mark.parametrize("payload", [
    _payload(attempt_id=None),
    _payload(attempt_id="not-a-uuid"),
    _payload(file_key="someone-else/clip.mp4"),
    _payload(file_key=f"{MATCH}/../x.mp4"),
    ["not", "an", "object"],
])
def test_webhook_rejects_invalid_payloads(webhook, payload):
    response = webhook.call(payload)
    assert response.status_code == 400
    assert webhook.spawned == []


def test_webhook_rejects_wrong_secret(webhook):
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as err:
        webhook.call(_payload(), secret="wrong")
    assert err.value.status_code == 401
    assert webhook.spawned == []


def test_webhook_reports_503_when_the_job_cannot_be_queued(webhook):
    webhook.spawn_error = ConnectionError("Modal control plane unavailable")
    response = webhook.call(_payload())
    assert response.status_code == 503
    assert b"Modal control plane" not in response.body  # no internals leak to the caller


def test_job_reports_stages_as_the_attempt_and_hands_it_to_the_pipeline(job, tmp_path):
    assert job.call() == {"status": "done"}
    progress = [(params["p_progress"], params["p_stage"]) for name, params in job.db.rpc_calls]
    assert progress == [(0.008, "Downloading recording"), (0.012, "Loading models")]
    assert all(params["p_attempt_id"] == ATTEMPT for _, params in job.db.rpc_calls)
    assert job.pipeline_calls == [(str(tmp_path / "clip.mp4"), MATCH, ATTEMPT)]


def test_superseded_attempt_never_starts_the_pipeline(job):
    job.db.current = False  # reprocessed or reaped before this container started
    assert job.call() == {"status": "superseded", "results_path": None}
    assert [name for name, _ in job.db.rpc_calls] == ["report_match_progress"]
    assert job.pipeline_calls == []


def test_startup_failure_fails_only_this_attempt(job, monkeypatch):
    import backend.app as app_module

    def missing(*args, **kwargs):
        raise requests.exceptions.HTTPError(response=SimpleNamespace(status_code=404))

    monkeypatch.setattr(app_module.requests, "get", missing)
    with pytest.raises(requests.exceptions.HTTPError):
        job.call()
    name, params = job.db.rpc_calls[-1]
    assert name == "fail_match_processing"
    assert params["p_attempt_id"] == ATTEMPT
    assert params["p_error"].startswith("Processing could not start")
    assert job.pipeline_calls == []
