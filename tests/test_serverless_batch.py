from __future__ import annotations

import json

from comfy_gen import serverless


def test_submit_batch_sends_many_workflow_inputs_in_one_modal_job(monkeypatch, tmp_path):
    workflow_path = tmp_path / "workflow.json"
    workflow_path.write_text(json.dumps({
        "2": {"class_type": "KSampler", "inputs": {"seed": 1}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "old"}},
    }))
    captured = {}

    from comfy_gen import modal_client

    def fake_submit_job(job_input, app_name=None):
        captured["job_input"] = job_input
        captured["app_name"] = app_name
        return "fc-batch"

    monkeypatch.setattr(modal_client, "submit_job", fake_submit_job)
    monkeypatch.setattr(
        modal_client,
        "poll_job",
        lambda **kwargs: {
            "ok": True,
            "output": {"images": [{"url": "https://example.com/1.png"}, {"url": "https://example.com/2.png"}]},
            "elapsed_seconds": 3,
        },
    )

    result = serverless.submit_batch(
        str(workflow_path),
        [
            {"overrides": {"6": {"text": "first"}, "2": {"seed": 11}}},
            {"overrides": {"6": {"text": "second"}, "2": {"seed": 12}}},
        ],
        timeout=99,
        app_name="app-1",
    )

    assert result["ok"] is True
    assert captured["app_name"] == "app-1"
    assert captured["job_input"]["timeout"] == 99
    assert len(captured["job_input"]["batch_jobs"]) == 2
    assert captured["job_input"]["batch_jobs"][0]["workflow"] is not captured["job_input"]["batch_jobs"][1]["workflow"]
    assert captured["job_input"]["batch_jobs"][0]["overrides"]["6"]["text"] == "first"
    assert captured["job_input"]["batch_jobs"][1]["overrides"]["2"]["seed"] == 12
