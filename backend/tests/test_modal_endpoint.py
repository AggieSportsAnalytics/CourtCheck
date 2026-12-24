"""Tests for the Modal webhook in backend/app.py: validation, the early-stage
heartbeats written as the claimed attempt, the hand-off to run_pipeline, and the
superseded/failure paths. Supabase, the download, and the pipeline are faked."""

import asyncio
import inspect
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
def endpoint(monkeypatch, tmp_path):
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

    raw = app_module.process_video.get_raw_f()

    def call(payload, secret=SECRET):
        result = raw(FakeRequest(payload, secret))
        return asyncio.run(result) if inspect.isawaitable(result) else result

    state.call = call
    return state


def _payload(**overrides):
    return {"match_id": MATCH, "file_key": f"{MATCH}/clip.mp4", "attempt_id": ATTEMPT, **overrides}


def test_reports_stages_as_the_attempt_and_hands_it_to_the_pipeline(endpoint, tmp_path):
    assert endpoint.call(_payload()) == {"status": "done"}
    progress = [(params["p_progress"], params["p_stage"]) for name, params in endpoint.db.rpc_calls]
    assert progress == [(0.008, "Downloading recording"), (0.012, "Loading models")]
    assert all(params["p_attempt_id"] == ATTEMPT for _, params in endpoint.db.rpc_calls)
    assert endpoint.pipeline_calls == [(str(tmp_path / "clip.mp4"), MATCH, ATTEMPT)]


@pytest.mark.parametrize("payload", [
    _payload(attempt_id=None),
    _payload(attempt_id="not-a-uuid"),
    _payload(file_key="someone-else/clip.mp4"),
    _payload(file_key=f"{MATCH}/../x.mp4"),
])
def test_rejects_invalid_payloads(endpoint, payload):
    response = endpoint.call(payload)
    assert response.status_code == 400
    assert endpoint.db.rpc_calls == [] and endpoint.pipeline_calls == []


def test_rejects_wrong_secret(endpoint):
    from fastapi import HTTPException
    with pytest.raises(HTTPException):
        endpoint.call(_payload(), secret="wrong")


def test_superseded_attempt_never_starts_the_pipeline(endpoint):
    endpoint.db.current = False  # reprocessed or reaped before this container started
    assert endpoint.call(_payload()) == {"status": "superseded", "results_path": None}
    assert [name for name, _ in endpoint.db.rpc_calls] == ["report_match_progress"]
    assert endpoint.pipeline_calls == []


def test_startup_failure_fails_only_this_attempt(endpoint, monkeypatch):
    import backend.app as app_module

    def missing(*args, **kwargs):
        raise requests.exceptions.HTTPError(response=SimpleNamespace(status_code=404))

    monkeypatch.setattr(app_module.requests, "get", missing)
    with pytest.raises(requests.exceptions.HTTPError):
        endpoint.call(_payload())
    name, params = endpoint.db.rpc_calls[-1]
    assert name == "fail_match_processing"
    assert params["p_attempt_id"] == ATTEMPT
    assert params["p_error"].startswith("Processing could not start")
    assert endpoint.pipeline_calls == []
