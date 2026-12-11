"""Tests for `comfy-gen prepare`: install a workflow's nodes and models on the
Modal Volume (and convert UI workflows to API format) without generating.

The ComfyUI worker, node installer, download handler and Modal SDK are faked at
their boundaries; the prepare logic under test is real.
"""

from __future__ import annotations

import json
import sys
import types

import pytest

from comfy_gen import modal_app, modal_client, prepare

API_WORKFLOW = {
    "1": {"class_type": "KSampler", "inputs": {}},
    "2": {"class_type": "CustomNode", "inputs": {}},
    "3": {"class_type": "LoraLoader", "inputs": {"lora_name": "style.safetensors"}},
}

UI_WORKFLOW = {"nodes": [{"id": 1, "type": "KSampler"}], "links": []}


class FakeVolume:
    def __init__(self, events):
        self.events = events

    def commit(self):
        self.events.append("commit")


@pytest.fixture
def worker_env(monkeypatch):
    """Fake worker-side boundaries; returns a dict to tune and inspect them."""
    events: list[str] = []
    env = {
        "events": events,
        "object_info": [{"KSampler": {}, "LoraLoader": {}}, {"KSampler": {}, "LoraLoader": {}, "CustomNode": {}}],
        "installed": ["ComfyUI-Custom"],
        "missing_models": [],
        "download_in_check": [],
    }
    monkeypatch.setattr(modal_app, "volume", FakeVolume(events))
    monkeypatch.setattr(modal_app, "_put_state", lambda *_a, **_k: None)

    def fetch_object_info():
        infos = env["object_info"]
        return infos.pop(0) if len(infos) > 1 else infos[0]

    monkeypatch.setattr(modal_app, "_fetch_object_info", fetch_object_info)

    def download_url(url, dest_dir, filename=None, **_kwargs):
        events.append(f"download:{filename}")
        return {"filename": filename, "path": f"{dest_dir}/{filename}"}

    download_handler = types.SimpleNamespace(_download_url=download_url)

    def ensure_nodes(workflow, progress_fn=None):
        events.append("ensure_nodes")
        return list(env["installed"])

    node_installer = types.SimpleNamespace(ensure_nodes=ensure_nodes)

    def check_models_exist(workflow):
        # Mirrors the patched worker check: download known models, then
        # return what is still missing.
        for filename in env["download_in_check"]:
            download_handler._download_url(f"https://example.com/{filename}", "/v/loras", filename=filename)
        return env["missing_models"]

    worker = types.SimpleNamespace(_check_models_exist=check_models_exist)
    env.update(worker=worker, node_installer=node_installer, download_handler=download_handler,
               original_download=download_url)
    return env


def _prepare(env, job_input):
    return modal_app._prepare_workflow(
        "job-1", job_input, env["worker"], env["node_installer"], env["download_handler"],
    )


def test_prepare_api_workflow_installs_missing_nodes_and_downloads_models(worker_env):
    worker_env["download_in_check"] = ["style.safetensors"]
    worker_env["missing_models"] = (
        [{"filename": "gone.safetensors", "class_type": "VAELoader", "download_url": ""}],
        [],
    )

    result = _prepare(worker_env, {"command": "prepare", "workflow": API_WORKFLOW})

    assert result == {
        "ok": True,
        "command": "prepare",
        "source_format": "api",
        "converted": False,
        "workflow": API_WORKFLOW,
        "installed_nodes": ["ComfyUI-Custom"],
        "missing_node_types": [],
        "downloaded_models": ["style.safetensors"],
        "missing_models": [{"filename": "gone.safetensors", "class_type": "VAELoader", "download_url": ""}],
    }
    assert worker_env["events"][:2] == ["ensure_nodes", "commit"]
    assert worker_env["download_handler"]._download_url is worker_env["original_download"]


def test_prepare_skips_node_install_when_every_node_type_is_known(worker_env):
    worker_env["object_info"] = [{"KSampler": {}, "LoraLoader": {}, "CustomNode": {}}]

    result = _prepare(worker_env, {"command": "prepare", "workflow": API_WORKFLOW})

    assert "ensure_nodes" not in worker_env["events"]
    assert result["installed_nodes"] == []
    assert result["missing_node_types"] == []
    assert result["missing_models"] == []


def test_prepare_reports_node_types_still_missing_after_install(worker_env):
    worker_env["object_info"] = [{"KSampler": {}, "LoraLoader": {}}]
    worker_env["installed"] = []

    result = _prepare(worker_env, {"command": "prepare", "workflow": API_WORKFLOW})

    assert result["ok"] is True
    assert result["missing_node_types"] == ["CustomNode"]
    assert "commit" not in worker_env["events"]


def test_prepare_ui_workflow_converts_and_tracks_downloads(worker_env, monkeypatch):
    calls = []

    def fake_convert(job_id, job_input, node_installer, download_handler=None):
        calls.append((job_id, job_input))
        download_handler._download_url("https://example.com/ui.safetensors", "/v/vae", filename="ui.safetensors")
        return {"workflow": API_WORKFLOW, "workflow_format": "api", "installed_nodes": ["ComfyUI-UI-Pack"]}

    monkeypatch.setattr(modal_app, "_convert_ui_workflow_for_handler", fake_convert)
    worker_env["object_info"] = [{"KSampler": {}, "LoraLoader": {}, "CustomNode": {}}]

    result = _prepare(worker_env, {"command": "prepare", "workflow": UI_WORKFLOW})

    assert calls == [("job-1", {"workflow": UI_WORKFLOW, "workflow_format": "ui"})]
    assert result["source_format"] == "ui"
    assert result["converted"] is True
    assert result["workflow"] == API_WORKFLOW
    assert result["installed_nodes"] == ["ComfyUI-UI-Pack"]
    assert result["downloaded_models"] == ["ui.safetensors"]


def test_prepare_restores_download_handler_when_install_fails(worker_env):
    def broken_ensure_nodes(workflow, progress_fn=None):
        raise RuntimeError("git clone failed")

    worker_env["node_installer"].ensure_nodes = broken_ensure_nodes

    with pytest.raises(RuntimeError, match="git clone failed"):
        _prepare(worker_env, {"command": "prepare", "workflow": API_WORKFLOW})

    assert worker_env["download_handler"]._download_url is worker_env["original_download"]


@pytest.mark.parametrize("workflow", [None, [], "text", {"no": "nodes"}])
def test_prepare_rejects_payloads_that_are_not_comfyui_workflows(worker_env, workflow):
    with pytest.raises(ValueError, match="ComfyUI"):
        _prepare(worker_env, {"command": "prepare", "workflow": workflow})


def test_convert_ui_workflow_records_the_nodes_it_installed(monkeypatch):
    from comfy_gen import workflow_format

    events: list[str] = []
    infos = [{"KSampler": {}, "LoraLoader": {}}, {"KSampler": {}, "LoraLoader": {}, "CustomNode": {}}]
    monkeypatch.setattr(modal_app, "volume", FakeVolume(events))
    monkeypatch.setattr(modal_app, "_put_state", lambda *_a, **_k: None)
    monkeypatch.setattr(modal_app, "_fetch_object_info", lambda: infos.pop(0) if len(infos) > 1 else infos[0])
    monkeypatch.setattr(workflow_format, "ui_workflow_skeleton", lambda wf: API_WORKFLOW)
    monkeypatch.setattr(workflow_format, "ui_to_api_workflow", lambda wf, info: {"9": {"class_type": "KSampler", "inputs": {}}})
    node_installer = types.SimpleNamespace(ensure_nodes=lambda wf, progress_fn=None: ["ComfyUI-Custom"])

    result = modal_app._convert_ui_workflow_for_handler("job-1", {"workflow": UI_WORKFLOW}, node_installer)

    assert result["workflow"] == {"9": {"class_type": "KSampler", "inputs": {}}}
    assert result["installed_nodes"] == ["ComfyUI-Custom"]


def test_execute_job_runs_prepare_without_queueing_a_generation(monkeypatch):
    events: list[str] = []
    monkeypatch.setattr(modal_app.modal, "current_function_call_id", lambda: "fc-1")
    monkeypatch.setattr(modal_app, "volume", FakeVolume(events))
    monkeypatch.setattr(modal_app, "_put_state", lambda *_a, **_k: None)
    monkeypatch.setattr(modal_app, "_apply_job_tokens", lambda _job_input: None)
    monkeypatch.setattr(modal_app, "_start_comfyui", lambda: events.append("start_comfyui"))

    def handler(_job):
        raise AssertionError("prepare must not queue a generation")

    monkeypatch.setattr(modal_app, "_load_worker_handler", lambda: handler)
    for name in ("worker", "node_installer", "download_handler"):
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(name=name))
    seen = {}

    def fake_prepare(job_id, job_input, worker, node_installer, download_handler):
        seen.update(job_id=job_id, worker=worker.name, node_installer=node_installer.name,
                    download_handler=download_handler.name)
        return {"ok": True, "command": "prepare", "workflow": API_WORKFLOW}

    monkeypatch.setattr(modal_app, "_prepare_workflow", fake_prepare)

    result = modal_app._execute_job({"command": "prepare", "workflow": API_WORKFLOW})

    assert seen == {"job_id": "fc-1", "worker": "worker", "node_installer": "node_installer",
                    "download_handler": "download_handler"}
    assert result["ok"] is True
    assert result["job_id"] == "fc-1"
    assert events[0] == "start_comfyui"
    assert events[-1] == "commit"


def test_prepare_job_input_always_runs_prepare():
    assert modal_app._prepare_job_input({"command": "submit", "workflow": API_WORKFLOW}) == {
        "command": "prepare",
        "workflow": API_WORKFLOW,
    }


def test_prepare_function_uses_a_small_gpu_by_default():
    assert modal_app.PREPARE_GPU_TYPE == "L4"
    assert modal_app.PREPARE_FUNCTION_NAME == "prepare_job"


# ---- client side ----


def test_submit_prepare_spawns_the_prepare_function_and_polls(monkeypatch, tmp_path):
    path = tmp_path / "wf.json"
    path.write_text(json.dumps(UI_WORKFLOW), encoding="utf-8")
    spawned = {}

    def fake_submit_job(job_input, app_name=None, function_name=None):
        spawned.update(job_input=job_input, app_name=app_name, function_name=function_name)
        return "fc-9"

    def fake_poll(job_id, timeout, poll_interval, progress_fn=None):
        spawned.update(poll=(job_id, timeout, poll_interval))
        return {"ok": True, "status": "completed", "workflow": API_WORKFLOW}

    monkeypatch.setattr(modal_client, "submit_job", fake_submit_job)
    monkeypatch.setattr(modal_client, "poll_job", fake_poll)

    result = prepare.submit_prepare(str(path), timeout=900, poll_interval=2, app_name="my-app")

    assert spawned == {
        "job_input": {"command": "prepare", "workflow": UI_WORKFLOW, "workflow_format": "ui"},
        "app_name": "my-app",
        "function_name": "prepare_job",
        "poll": ("fc-9", 900, 2),
    }
    assert result["workflow"] == API_WORKFLOW


def test_submit_prepare_rejects_files_that_are_not_comfyui_workflows(monkeypatch, tmp_path):
    path = tmp_path / "wf.json"
    path.write_text(json.dumps({"hello": "world"}), encoding="utf-8")
    monkeypatch.setattr(modal_client, "submit_job", lambda *a, **k: pytest.fail("must not submit"))

    with pytest.raises(ValueError, match="ComfyUI API or UI format"):
        prepare.submit_prepare(str(path))


class _FakeFunction:
    calls: list[tuple[str, str]] = []

    @classmethod
    def from_name(cls, app_name, function_name):
        cls.calls.append((app_name, function_name))
        if function_name == "missing_fn":
            raise Exception("not found")
        return types.SimpleNamespace(name=function_name)


def _fake_modal(monkeypatch):
    _FakeFunction.calls = []
    monkeypatch.setattr(modal_client, "_modal", lambda: types.SimpleNamespace(Function=_FakeFunction))
    from comfy_gen import config

    monkeypatch.setattr(config, "load", lambda: {"modal_app_name": "comfy-gen"})


def test_get_function_looks_up_the_requested_function(monkeypatch):
    _fake_modal(monkeypatch)

    fn = modal_client.get_function("my-app", function_name="prepare_job")
    default = modal_client.get_function()

    assert fn.name == "prepare_job"
    assert default.name == "run_job"
    assert _FakeFunction.calls == [("my-app", "prepare_job"), ("comfy-gen", "run_job")]


def test_get_function_names_the_missing_function_and_how_to_redeploy(monkeypatch):
    _fake_modal(monkeypatch)

    with pytest.raises(RuntimeError, match="function 'missing_fn'.*comfy-gen init"):
        modal_client.get_function(function_name="missing_fn")


@pytest.mark.parametrize("ok, code", [(True, 0), (False, 1)])
def test_cli_prepare_prints_json_and_sets_exit_code(monkeypatch, capsys, ok, code):
    from comfy_gen import cli

    seen = {}

    def fake_submit_prepare(workflow_path, timeout=3600, poll_interval=5, app_name=None):
        seen.update(path=workflow_path, timeout=timeout, app_name=app_name)
        return {"ok": ok, "workflow": API_WORKFLOW}

    monkeypatch.setattr(prepare, "submit_prepare", fake_submit_prepare)
    monkeypatch.setattr(sys, "argv", ["comfy-gen", "prepare", "wf.json", "--timeout", "120", "--endpoint-id", "my-app"])

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == code
    assert seen == {"path": "wf.json", "timeout": 120, "app_name": "my-app"}
    assert json.loads(capsys.readouterr().out)["workflow"] == API_WORKFLOW


# ---- UI workflow conversion: editor-only nodes, bypass, subgraphs ----------

def _loader(node_id, filename, mode=0, links=(1,)):
    return {
        "id": node_id, "type": "UNETLoader", "mode": mode,
        "outputs": [{"name": "MODEL", "type": "MODEL", "links": list(links)}],
        "widgets_values": [filename, "default"],
        "properties": {"models": [{
            "name": filename, "directory": "diffusion_models",
            "url": f"https://huggingface.co/x/y/resolve/main/{filename}",
        }]},
    }


def test_ui_model_metadata_reads_loaders_inside_subgraphs_and_skips_bypassed_ones():
    ui = {
        "nodes": [
            _loader(1, "bypassed.safetensors", mode=4),
            {"id": 2, "type": "sub-1", "inputs": [], "outputs": [{"name": "MODEL", "type": "MODEL", "links": [5]}]},
            {"id": 3, "type": "ModelSink", "inputs": [{"name": "model", "type": "MODEL", "link": 5}]},
        ],
        "links": [[5, 2, 0, 3, 0, "MODEL"]],
        "definitions": {"subgraphs": [{
            "id": "sub-1", "inputs": [], "outputs": [{"name": "MODEL", "type": "MODEL", "linkIds": [9]}],
            "nodes": [_loader(7, "inside.safetensors", links=(9,))],
            "links": [{"id": 9, "origin_id": 7, "origin_slot": 0, "target_id": -20, "target_slot": 0}],
        }]},
    }

    names = [m["filename"] for m in modal_app._ui_model_metadata(ui)]

    assert names == ["inside.safetensors"]


def _convert_with(monkeypatch, ui, object_info):
    monkeypatch.setattr(modal_app, "volume", FakeVolume([]))
    monkeypatch.setattr(modal_app, "_put_state", lambda *_a, **_k: None)
    monkeypatch.setattr(modal_app, "_fetch_object_info", lambda: object_info)
    node_installer = types.SimpleNamespace(ensure_nodes=lambda wf, progress_fn=None: [])
    return modal_app._convert_ui_workflow_for_handler("job-1", {"workflow": ui}, node_installer)


_SINK_INFO = {"UNETLoader": {"input": {"required": {"unet_name": [["a"], {}]}}},
              "ModelSink": {"input": {"required": {"model": ["MODEL"]}}}}


def test_convert_ui_workflow_ignores_unknown_nodes_wired_to_nothing(monkeypatch):
    ui = {
        "nodes": [
            {"id": 1, "type": "UNETLoader", "outputs": [{"name": "MODEL", "type": "MODEL", "links": [5]}],
             "widgets_values": ["a"]},
            {"id": 2, "type": "ModelSink", "inputs": [{"name": "model", "type": "MODEL", "link": 5}]},
            {"id": 3, "type": "Note", "widgets_values": ["just a note"]},
            {"id": 4, "type": "Mystery Display Widget", "widgets_values": []},
        ],
        "links": [[5, 1, 0, 2, 0, "MODEL"]],
    }

    result = _convert_with(monkeypatch, ui, _SINK_INFO)

    assert set(result["workflow"]) == {"1", "2"}


def test_convert_ui_workflow_still_fails_for_an_unknown_node_that_is_wired_in(monkeypatch):
    ui = {
        "nodes": [
            {"id": 1, "type": "UNETLoader", "outputs": [{"name": "MODEL", "type": "MODEL", "links": [5]}],
             "widgets_values": ["a"]},
            {"id": 2, "type": "Mystery Sampler", "inputs": [{"name": "model", "type": "MODEL", "link": 5}]},
        ],
        "links": [[5, 1, 0, 2, 0, "MODEL"]],
    }

    with pytest.raises(RuntimeError, match="Mystery Sampler"):
        _convert_with(monkeypatch, ui, _SINK_INFO)
