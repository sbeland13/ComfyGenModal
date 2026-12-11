"""A batch reports each item as it finishes, so a caller can show results one
by one instead of waiting for the whole batch.

The ComfyUI handler and the Modal job store are faked at their boundaries;
the batch runner, the poller and the CLI printer under test are real.
"""

from __future__ import annotations

import json

import pytest

from comfy_gen import modal_app, modal_client, serverless

API_WORKFLOW = {"6": {"class_type": "CLIPTextEncode", "inputs": {"text": "x"}}}


@pytest.fixture
def job_store(monkeypatch):
    """Stand-in for the Modal Dict: `_put_state` merges updates per job."""
    store: dict[str, dict] = {}
    snapshots: list[list] = []

    def put_state(job_id, **updates):
        state = store.setdefault(job_id, {})
        state.update(updates)
        snapshots.append(list(state.get("batch_done") or []))

    monkeypatch.setattr(modal_app, "_put_state", put_state)
    return {"store": store, "snapshots": snapshots}


def _run_batch(items, handler):
    return modal_app._run_batch_jobs(
        job_id="fc-batch",
        started=0.0,
        job_input={"batch_jobs": [{"workflow": API_WORKFLOW, **item} for item in items]},
        handler=handler,
        node_installer=None,
        download_handler=None,
    )


def test_each_finished_item_is_published_before_the_next_one_starts(job_store):
    seen_when_starting: list[int] = []

    def handler(job):
        seen_when_starting.append(len(job_store["store"]["fc-batch"].get("batch_done") or []))
        text = job["input"]["overrides"]["6"]["text"]
        return {
            "ok": True,
            "output": {
                "url": f"https://cdn/{text}.png",
                "images": [{"url": f"https://cdn/{text}.png"}],
                "seed": len(text),
                "model_hashes": {"unet": "abc"},
            },
        }

    result = _run_batch([{"overrides": {"6": {"text": "one"}}}, {"overrides": {"6": {"text": "three"}}}], handler)

    assert result["ok"] is True
    assert seen_when_starting == [0, 1]
    done = job_store["store"]["fc-batch"]["batch_done"]
    assert [d["batch_index"] for d in done] == [0, 1]
    assert done[0]["ok"] is True
    assert done[0]["output"]["url"] == "https://cdn/one.png"
    assert done[0]["output"]["seed"] == 3
    assert done[0]["output"]["model_hashes"] == {"unet": "abc"}
    assert done[1]["output"]["url"] == "https://cdn/three.png"


def test_failed_items_are_published_with_their_error(job_store):
    def handler(job):
        text = job["input"]["overrides"]["6"]["text"]
        if text == "boom":
            raise RuntimeError("PidNet size mismatch")
        if text == "invalid":
            return {"ok": False, "error_message": "Node 4 failed validation"}
        return {"ok": True, "output": {"url": "https://cdn/ok.png"}}

    result = _run_batch(
        [{"overrides": {"6": {"text": t}}} for t in ("boom", "invalid", "fine")],
        handler,
    )

    assert result["ok"] is False
    done = job_store["store"]["fc-batch"]["batch_done"]
    assert [(d["batch_index"], d["ok"]) for d in done] == [(0, False), (1, False), (2, True)]
    assert done[0]["error_message"] == "RuntimeError: PidNet size mismatch"
    assert done[1]["error_message"] == "Node 4 failed validation"
    assert done[2]["output"]["url"] == "https://cdn/ok.png"


def test_an_item_missing_models_is_published_with_the_models(job_store):
    def handler(_job):
        return {
            "ok": False,
            "error_type": "missing_models",
            "error_message": "Missing models",
            "missing_models": [{"filename": "qwen_image_pid.pth", "class_type": "UNETLoader"}],
        }

    _run_batch([{"overrides": {}}], handler)

    done = job_store["store"]["fc-batch"]["batch_done"][0]
    assert done["error_type"] == "missing_models"
    assert done["missing_models"] == [{"filename": "qwen_image_pid.pth", "class_type": "UNETLoader"}]


def test_published_items_keep_only_the_tail_of_long_logs(job_store):
    long_logs = "start\n" + "x" * 20_000 + "\nFailed to validate prompt"

    def handler(_job):
        return {"ok": True, "output": {"logs": long_logs}}

    _run_batch([{"overrides": {}}], handler)

    logs = job_store["store"]["fc-batch"]["batch_done"][0]["output"]["logs"]
    assert len(logs) <= 4000
    assert logs.endswith("Failed to validate prompt")


# ---- Polling notices a newly finished item --------------------------------

def test_poll_reports_a_newly_finished_item_even_when_the_message_is_unchanged(monkeypatch):
    base = {"status": "in_progress", "stage": "batch", "message": "Running", "percent": 50}
    states = iter([
        {**base, "batch_done": []},
        {**base, "batch_done": [{"batch_index": 0, "ok": True}]},
        {"status": "completed", "ok": True, "output": {}},
    ])
    monkeypatch.setattr(modal_client, "status", lambda _job_id: next(states))
    monkeypatch.setattr(modal_client.time, "sleep", lambda _s: None)
    calls: list[int] = []

    modal_client.poll_job("fc-batch", timeout=60, progress_fn=lambda _e, _s, state: calls.append(len(state["batch_done"])))

    assert calls == [0, 1]


# ---- The CLI prints one line per finished item ----------------------------

def _batch_lines(stderr: str) -> list[dict]:
    prefix = serverless.BATCH_ITEM_PREFIX
    return [json.loads(line[len(prefix):]) for line in stderr.splitlines() if line.startswith(prefix)]


def test_submit_batch_prints_each_finished_item_once(monkeypatch, tmp_path, capsys):
    workflow_path = tmp_path / "workflow.json"
    workflow_path.write_text(json.dumps(API_WORKFLOW))
    first = {"batch_index": 0, "ok": True, "output": {"url": "https://cdn/a.png", "seed": 1}}
    second = {"batch_index": 1, "ok": False, "error_message": "boom"}
    monkeypatch.setattr(modal_client, "submit_job", lambda job_input, app_name=None: "fc-batch")

    def poll_job(job_id, timeout, poll_interval, progress_fn):
        progress_fn(3, "in_progress", {"stage": "batch", "message": "Running batch item 1/2", "batch_done": []})
        progress_fn(9, "in_progress", {"stage": "batch", "message": "Running batch item 2/2", "batch_done": [first]})
        progress_fn(12, "in_progress", {"stage": "batch", "message": "Running batch item 2/2", "batch_done": [first]})
        progress_fn(15, "in_progress", {"stage": "batch", "message": "Finishing", "batch_done": [first, second]})
        return {"ok": False, "output": {"items": [first, second]}}

    monkeypatch.setattr(modal_client, "poll_job", poll_job)

    serverless.submit_batch(str(workflow_path), [{"overrides": {}}, {"overrides": {}}], timeout=60)

    assert _batch_lines(capsys.readouterr().err) == [first, second]
