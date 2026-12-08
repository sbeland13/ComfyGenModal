"""Tests for `comfy-gen inventory`: list models straight from the Modal Volume.

Unlike `comfy-gen list` (a worker job that boots a GPU container), inventory
reads the Volume through Modal's API, so it costs nothing and starts no
container. The Modal Volume boundary is faked; the grouping/filtering logic
under test is real.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass

import modal
import pytest
from modal.volume import FileEntryType

from comfy_gen import config, inventory

MB = 1024 * 1024


@dataclass
class FakeEntry:
    path: str
    type: FileEntryType
    mtime: int = 1_784_064_898  # 2026-07-14T21:34:58Z
    size: int = 0


class FakeVolume:
    def __init__(self, entries=None, *, missing_volume=False, missing_root=False):
        self.entries = entries or []
        self.missing_volume = missing_volume
        self.missing_root = missing_root
        self.listdir_calls: list[tuple[str, bool]] = []

    def hydrate(self):
        if self.missing_volume:
            raise modal.exception.NotFoundError("Volume 'gone' not found in environment 'main'")
        return self

    def listdir(self, path, recursive=False):
        self.listdir_calls.append((path, recursive))
        if self.missing_root:
            raise modal.exception.NotFoundError("No such file or directory")
        return list(self.entries)


def _dir(path):
    return FakeEntry(path=path, type=FileEntryType.DIRECTORY)


def _file(path, size=MB):
    return FakeEntry(path=path, type=FileEntryType.FILE, size=size)


@pytest.fixture
def fake_volume(monkeypatch):
    """Install a FakeVolume behind modal.Volume.from_name; record requested names."""
    state = {"names": [], "volume": FakeVolume()}

    def from_name(name, *args, **kwargs):
        state["names"].append(name)
        return state["volume"]

    monkeypatch.setattr(modal.Volume, "from_name", from_name)
    monkeypatch.setattr(config, "load", lambda: {"modal_volume_name": "cfg-volume"})
    return state


def test_groups_files_by_models_folder_and_keeps_subfolder_paths(fake_volume):
    fake_volume["volume"] = FakeVolume([
        _dir("ComfyUI/models/loras"),
        _dir("ComfyUI/models/loras/styles"),
        _file("ComfyUI/models/loras/top.safetensors", size=3 * MB),
        _file("ComfyUI/models/loras/styles/ink.safetensors", size=MB // 2),
        _dir("ComfyUI/models/unet"),
        _file("ComfyUI/models/unet/flux-Q8.gguf", size=12 * MB),
        _dir("ComfyUI/models/controlnet"),
    ])

    result = inventory.list_inventory()

    assert fake_volume["volume"].listdir_calls == [("ComfyUI/models", True)]
    assert result["ok"] is True
    assert result["volume"] == "cfg-volume"
    assert result["root"] == "ComfyUI/models"
    assert list(result["folders"]) == ["controlnet", "loras", "unet"]
    assert result["folders"]["controlnet"] == []
    assert result["folders"]["loras"] == [
        {
            "filename": "styles/ink.safetensors",
            "path": "/runpod-volume/ComfyUI/models/loras/styles/ink.safetensors",
            "size_bytes": MB // 2,
            "size_mb": 0.5,
            "modified_at": "2026-07-14T21:34:58+00:00",
        },
        {
            "filename": "top.safetensors",
            "path": "/runpod-volume/ComfyUI/models/loras/top.safetensors",
            "size_bytes": 3 * MB,
            "size_mb": 3.0,
            "modified_at": "2026-07-14T21:34:58+00:00",
        },
    ]
    assert [f["filename"] for f in result["folders"]["unet"]] == ["flux-Q8.gguf"]


def test_skips_non_model_files_and_files_at_models_root(fake_volume):
    fake_volume["volume"] = FakeVolume([
        _dir("ComfyUI/models/checkpoints"),
        _file("ComfyUI/models/checkpoints/model.SAFETENSORS"),
        _file("ComfyUI/models/checkpoints/notes.txt"),
        _file("ComfyUI/models/checkpoints/preview.png"),
        _file("ComfyUI/models/extra_model_paths.yaml"),
        _file("ComfyUI/models/stray.safetensors"),
    ])

    result = inventory.list_inventory()

    assert list(result["folders"]) == ["checkpoints"]
    assert [f["filename"] for f in result["folders"]["checkpoints"]] == ["model.SAFETENSORS"]


@pytest.mark.parametrize("ext", [".safetensors", ".gguf", ".ckpt", ".pth", ".pt", ".bin", ".onnx"])
def test_accepts_every_worker_model_extension(fake_volume, ext):
    fake_volume["volume"] = FakeVolume([_file(f"ComfyUI/models/detection/m{ext}")])

    result = inventory.list_inventory()

    assert [f["filename"] for f in result["folders"]["detection"]] == [f"m{ext}"]


def test_keeps_unicode_filenames(fake_volume):
    fake_volume["volume"] = FakeVolume([_file("ComfyUI/models/loras/café ✨/日本.safetensors")])

    result = inventory.list_inventory()

    row = result["folders"]["loras"][0]
    assert row["filename"] == "café ✨/日本.safetensors"
    assert row["path"] == "/runpod-volume/ComfyUI/models/loras/café ✨/日本.safetensors"


def test_missing_models_root_on_existing_volume_is_an_empty_inventory(fake_volume):
    fake_volume["volume"] = FakeVolume(missing_root=True)

    result = inventory.list_inventory()

    assert result == {"ok": True, "volume": "cfg-volume", "root": "ComfyUI/models", "folders": {}}


def test_missing_volume_raises_with_the_volume_name(fake_volume):
    fake_volume["volume"] = FakeVolume(missing_volume=True)

    with pytest.raises(RuntimeError, match="Modal volume 'cfg-volume' not found"):
        inventory.list_inventory()


def test_volume_name_explicit_beats_config_beats_default(fake_volume, monkeypatch):
    inventory.list_inventory("explicit-volume")
    inventory.list_inventory()
    monkeypatch.setattr(config, "load", lambda: {"modal_volume_name": ""})
    inventory.list_inventory()

    assert fake_volume["names"] == ["explicit-volume", "cfg-volume", "comfy-gen-comfyui"]


def _run_cli(monkeypatch, *argv):
    from comfy_gen import cli

    monkeypatch.setattr(sys, "argv", ["comfy-gen", *argv])
    cli.main()


def test_cli_inventory_prints_json(fake_volume, monkeypatch, capsys):
    fake_volume["volume"] = FakeVolume([_file("ComfyUI/models/vae/ae.safetensors", size=2 * MB)])

    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, "inventory", "--volume", "cli-volume")

    assert exc.value.code == 0
    data = json.loads(capsys.readouterr().out)
    assert fake_volume["names"] == ["cli-volume"]
    assert data["ok"] is True
    assert data["volume"] == "cli-volume"
    assert data["folders"]["vae"][0]["filename"] == "ae.safetensors"


def test_cli_inventory_reports_missing_volume_as_error(fake_volume, monkeypatch, capsys):
    fake_volume["volume"] = FakeVolume(missing_volume=True)

    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, "inventory")

    assert exc.value.code == 1
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == "error"
    assert "Modal volume 'cfg-volume' not found" in data["error"]


def test_model_extensions_match_the_worker():
    from comfy_gen import modal_app

    assert inventory.MODEL_EXTENSIONS == modal_app.MODEL_EXTENSIONS
