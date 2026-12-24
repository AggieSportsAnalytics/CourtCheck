"""The local worker runs the GPU job's code with a service-role key, so it must
refuse any Supabase project that is not a local stack."""

import pytest

from backend.tools import local_worker


@pytest.fixture
def local_env(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "http://127.0.0.1:54321")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "local-service-key")
    monkeypatch.setenv("MODAL_WEBHOOK_SECRET", "local-secret")
    return monkeypatch


@pytest.mark.parametrize("url", [
    "https://abcdefghijklmnop.supabase.co",
    "http://db.example.com:54321",
    "http://127.0.0.1.example.com:54321",
    "",
])
def test_refuses_a_hosted_or_missing_project(local_env, url):
    local_env.setenv("SUPABASE_URL", url)
    with pytest.raises(SystemExit):
        local_worker._require_local_environment()


@pytest.mark.parametrize("missing", ["SUPABASE_SERVICE_ROLE_KEY", "MODAL_WEBHOOK_SECRET"])
def test_refuses_to_start_without_credentials(local_env, missing):
    local_env.delenv(missing)
    with pytest.raises(SystemExit):
        local_worker._require_local_environment()


@pytest.mark.parametrize("url", ["http://127.0.0.1:54321", "http://localhost:54321"])
def test_accepts_a_local_stack(local_env, url):
    local_env.setenv("SUPABASE_URL", url)
    assert local_worker._require_local_environment() == "local-secret"
