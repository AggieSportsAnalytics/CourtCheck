"""Unit tests for backend/tools/reap_stuck_processing.py.

Staleness is judged by the last write to the row (updated_at), not by when the
recording was uploaded, so a live reprocess of an old recording is never reaped.
A missing/blank/unparseable timestamp is never stale; Supabase 'Z'-suffixed and
offset timestamps parse correctly. Applying goes through the guarded SQL
function, which re-checks staleness under a row lock.
"""
from datetime import datetime, timedelta, timezone

import backend.tools.reap_stuck_processing as reap_module
from backend.tools.reap_stuck_processing import is_stale, _parse_ts


NOW = datetime(2026, 9, 11, 12, 0, 0, tzinfo=timezone.utc)


def _ago(minutes: int) -> str:
    return (NOW - timedelta(minutes=minutes)).isoformat()


def test_recently_written_row_is_not_stale():
    assert is_stale(_ago(5), NOW, stale_minutes=20) is False


def test_old_row_is_stale():
    assert is_stale(_ago(30), NOW, stale_minutes=20) is True


def test_boundary_is_not_stale():
    # Exactly at the window is not "older than" the window.
    assert is_stale(_ago(20), NOW, stale_minutes=20) is False


def test_missing_timestamp_is_not_stale():
    assert is_stale(None, NOW, stale_minutes=20) is False
    assert is_stale("", NOW, stale_minutes=20) is False


def test_unparseable_timestamp_is_not_stale():
    assert is_stale("not-a-timestamp", NOW, stale_minutes=20) is False


def test_parse_ts_handles_z_suffix():
    assert _parse_ts("2026-09-11T11:00:00Z") == datetime(
        2026, 9, 11, 11, 0, 0, tzinfo=timezone.utc
    )


def test_parse_ts_handles_offset_and_micros():
    dt = _parse_ts("2026-09-11T11:00:00.123456+00:00")
    assert dt is not None
    assert dt.tzinfo is not None


def test_naive_timestamp_assumed_utc():
    assert _parse_ts("2026-09-11T11:00:00") == datetime(
        2026, 9, 11, 11, 0, 0, tzinfo=timezone.utc
    )


# --- reap() coverage with a mocked Supabase client -------------------------


def _row(mid, minutes_since_write, name="clip"):
    written = (datetime.now(timezone.utc) - timedelta(minutes=minutes_since_write)).isoformat()
    return {"id": mid, "name": name, "updated_at": written, "progress": 0.5,
            "processing_attempt_id": "attempt-" + mid}


class _FakeResp:
    def __init__(self, data):
        self.data = data


class _FakeQuery:
    def __init__(self, rows, log):
        self._rows, self._log = rows, log

    def select(self, *a, **k):
        return self

    def eq(self, col, val):
        self._log.append(("eq", col, val))
        return self

    def in_(self, col, vals):
        self._log.append(("in", col, list(vals)))
        return self

    def execute(self):
        return _FakeResp(list(self._rows))


class _FakeRpc:
    def __init__(self, fake, name, params):
        self._fake, self._name, self._params = fake, name, params

    def execute(self):
        self._fake.rpc_calls.append((self._name, self._params))
        return _FakeResp(self._fake.rpc_result)


class _FakeSupabase:
    def __init__(self, rows, rpc_result):
        self.rows, self.rpc_result = rows, rpc_result
        self.rpc_calls, self.filters = [], []

    def table(self, name):
        assert name == "matches"
        return _FakeQuery(self.rows, self.filters)

    def rpc(self, name, params):
        return _FakeRpc(self, name, params)


def _patch(monkeypatch, rows, rpc_result=None):
    fake = _FakeSupabase(rows, [] if rpc_result is None else rpc_result)
    monkeypatch.setattr(reap_module, "_get_supabase", lambda: fake)
    return fake


def _reaped(mid):
    return {"match_id": mid, "attempt_id": "attempt-" + mid, "last_activity_at": "2026-12-23T00:00:00+00:00"}


def test_reap_lists_only_processing_rows(monkeypatch):
    fake = _patch(monkeypatch, [])
    reap_module.reap(match_ids=None, apply=True, stale_minutes=20)
    assert ("eq", "status", "processing") in fake.filters
    assert fake.rpc_calls == []


def test_reap_dry_run_does_not_write(monkeypatch):
    fake = _patch(monkeypatch, [_row("a", 90)])
    reap_module.reap(match_ids=None, apply=False, stale_minutes=20)
    assert fake.rpc_calls == []


def test_reap_apply_uses_guarded_sql_function(monkeypatch, capsys):
    fake = _patch(monkeypatch, [_row("a", 90)], rpc_result=[_reaped("a")])
    reap_module.reap(match_ids=None, apply=True, stale_minutes=20)
    assert fake.rpc_calls == [("reap_stale_processing", {"p_stale_after": "20 minutes", "p_match_id": None})]
    assert "Reaped 1" in capsys.readouterr().out


def test_reap_skips_recently_written_rows(monkeypatch):
    # An old upload being reprocessed right now: recent writes, so not stale.
    fake = _patch(monkeypatch, [_row("a", 5)])
    reap_module.reap(match_ids=None, apply=True, stale_minutes=20)
    assert fake.rpc_calls == []


def test_reap_match_id_targets_each_row_and_keeps_stale_check(monkeypatch):
    fake = _patch(monkeypatch, [_row("a", 90), _row("b", 2)], rpc_result=[_reaped("a")])
    reap_module.reap(match_ids=["a", "b"], apply=True, stale_minutes=20)
    assert ("in", "id", ["a", "b"]) in fake.filters
    assert fake.rpc_calls == [("reap_stale_processing", {"p_stale_after": "20 minutes", "p_match_id": "a"})]


def test_reap_row_that_became_active_counts_as_skipped(monkeypatch, capsys):
    fake = _patch(monkeypatch, [_row("a", 90)], rpc_result=[])
    reap_module.reap(match_ids=None, apply=True, stale_minutes=20)
    out = capsys.readouterr().out
    assert "Reaped 0 · skipped 1" in out
    assert len(fake.rpc_calls) == 1


def test_cli_rejects_windows_shorter_than_encode_budget(monkeypatch):
    import pytest
    monkeypatch.setattr("sys.argv", ["reap", "--stale-minutes", "5"])
    with pytest.raises(SystemExit):
        reap_module.main()
