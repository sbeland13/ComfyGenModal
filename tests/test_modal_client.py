from __future__ import annotations

import types

from comfy_gen import modal_client


class _OutputExpiredError(Exception):
    pass


def _modal():
    return types.SimpleNamespace(
        exception=types.SimpleNamespace(OutputExpiredError=_OutputExpiredError),
    )


def test_status_treats_empty_call_exception_as_in_progress(monkeypatch):
    monkeypatch.setattr(modal_client, "_modal", _modal)
    monkeypatch.setattr(modal_client, "get_job_store", lambda: types.SimpleNamespace(get=lambda _job_id: None))

    def raise_empty(_job_id, timeout=0):
        raise RuntimeError()

    monkeypatch.setattr(modal_client, "_get_call_result", raise_empty)

    assert modal_client.status("fc-test") == {"job_id": "fc-test", "status": "in_progress"}


def test_status_preserves_real_call_exception_as_failed(monkeypatch):
    monkeypatch.setattr(modal_client, "_modal", _modal)
    monkeypatch.setattr(modal_client, "get_job_store", lambda: types.SimpleNamespace(get=lambda _job_id: None))

    def raise_real(_job_id, timeout=0):
        raise RuntimeError("boom")

    monkeypatch.setattr(modal_client, "_get_call_result", raise_real)

    assert modal_client.status("fc-test") == {
        "job_id": "fc-test",
        "status": "failed",
        "error": "boom",
    }


def test_cancel_uses_non_terminating_function_call_cancel(monkeypatch):
    calls: list[bool] = []
    stored: dict = {}

    class FunctionCall:
        @staticmethod
        def from_id(_job_id):
            return FunctionCall()

        def cancel(self, terminate_containers=False):
            calls.append(terminate_containers)

    monkeypatch.setattr(
        modal_client,
        "_modal",
        lambda: types.SimpleNamespace(
            FunctionCall=FunctionCall,
            exception=types.SimpleNamespace(OutputExpiredError=_OutputExpiredError),
        ),
    )
    monkeypatch.setattr(
        modal_client,
        "get_job_store",
        lambda: types.SimpleNamespace(put=lambda job_id, state: stored.update({job_id: state})),
    )

    assert modal_client.cancel("fc-test") == {"job_id": "fc-test", "status": "cancelled"}
    assert calls == [False]
    assert stored == {"fc-test": {"job_id": "fc-test", "status": "cancelled"}}
