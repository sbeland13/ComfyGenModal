"""CivitAI downloads land at the filename the caller asked for.

A preset entry like `dest: checkpoints/mopPro_v21.safetensors` reaches the
download handler as `{source: civitai, version_id, dest: checkpoints,
filename: mopPro_v21.safetensors}`, and the workflow loads that exact name.
CivitAI's API may report a different file name (`Checkpoint.safetensors`);
the file must still be saved under the requested name, or the workflow fails
with "Missing model(s) on Modal Volume" right after a successful install.
"""

from __future__ import annotations

import hashlib
import os
import types

from comfy_gen import modal_app
from comfy_gen.modal_app import _download_civitai_model_entry, _patch_modal_civitai_auth

PRESET_BYTES = b"mopPro weights"
PRESET_SHA = hashlib.sha256(PRESET_BYTES).hexdigest()
API_NAME = "Checkpoint.safetensors"
PRESET_NAME = "mopPro_v21.safetensors"
SIGNED = "https://b2.civitai.com/file/x/Checkpoint.safetensors?Authorization=3_signed"


def _handler(api_filename: str = API_NAME, sha: str = PRESET_SHA):
    seen: dict = {"downloads": [], "hash_cache": []}

    def fake_metadata(version_id, token=None):
        return {"filename": api_filename, "sha256": sha, "download_url": SIGNED}

    def fake_find_file_by_sha(dest_dir, expected_sha, hint_name=None):
        # Mirrors the real helper: checks only dest_dir/hint_name.
        if not hint_name:
            return None
        candidate = os.path.join(dest_dir, hint_name)
        if not os.path.isfile(candidate):
            return None
        with open(candidate, "rb") as f:
            return candidate if hashlib.sha256(f.read()).hexdigest() == expected_sha.lower() else None

    def fake_download_url(**kwargs):
        seen["downloads"].append(kwargs)
        path = os.path.join(kwargs["dest_dir"], kwargs["filename"])
        with open(path, "wb") as f:
            f.write(PRESET_BYTES)
        return {"filename": kwargs["filename"], "path": path, "size_mb": 0.0}

    handler = types.SimpleNamespace(
        _MODAL_CIVITAI_AUTH_PATCHED=False,
        CIVITAI_DOWNLOAD_BASE="https://civitai.com/api/download/models",
        CivitaiMetadataError=RuntimeError,
        _civitai_version_metadata=fake_metadata,
        _find_file_by_sha=fake_find_file_by_sha,
        _download_url=fake_download_url,
        _record_hash_cache=lambda path, sha256: seen["hash_cache"].append((path, sha256)),
    )
    _patch_modal_civitai_auth(handler)
    return handler, seen


def _write(path, data: bytes = PRESET_BYTES) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def test_saves_under_the_requested_filename_not_civitais(tmp_path):
    handler, seen = _handler()

    info = handler._download_civitai("2960578", str(tmp_path), fallback_filename=PRESET_NAME)

    assert [d["filename"] for d in seen["downloads"]] == [PRESET_NAME]
    assert info["filename"] == PRESET_NAME
    assert (tmp_path / PRESET_NAME).read_bytes() == PRESET_BYTES
    assert not (tmp_path / API_NAME).exists()


def test_keeps_civitais_filename_when_none_is_requested(tmp_path):
    handler, seen = _handler()

    info = handler._download_civitai("2960578", str(tmp_path))

    assert [d["filename"] for d in seen["downloads"]] == [API_NAME]
    assert info["filename"] == API_NAME


def test_requested_file_already_present_is_a_cache_hit(tmp_path):
    handler, seen = _handler()
    _write(str(tmp_path / PRESET_NAME))

    info = handler._download_civitai(
        "2960578", str(tmp_path), expected_sha=PRESET_SHA, fallback_filename=PRESET_NAME,
    )

    assert seen["downloads"] == []
    assert info["cached"] is True
    assert info["filename"] == PRESET_NAME


def test_renames_a_copy_saved_under_civitais_name_instead_of_redownloading(tmp_path):
    # Volumes installed before this fix hold the right bytes under the wrong name.
    handler, seen = _handler()
    _write(str(tmp_path / API_NAME))

    info = handler._download_civitai(
        "2960578", str(tmp_path), expected_sha=PRESET_SHA, fallback_filename=PRESET_NAME,
    )

    assert seen["downloads"] == []
    assert info["cached"] is True
    assert info["filename"] == PRESET_NAME
    assert info["path"] == str(tmp_path / PRESET_NAME)
    assert (tmp_path / PRESET_NAME).read_bytes() == PRESET_BYTES
    assert not (tmp_path / API_NAME).exists()
    assert seen["hash_cache"] == [(str(tmp_path / PRESET_NAME), PRESET_SHA)]


def test_leaves_a_different_file_under_civitais_name_alone(tmp_path):
    handler, seen = _handler()
    _write(str(tmp_path / API_NAME), b"some other model")

    info = handler._download_civitai(
        "2960578", str(tmp_path), expected_sha=PRESET_SHA, fallback_filename=PRESET_NAME,
    )

    assert [d["filename"] for d in seen["downloads"]] == [PRESET_NAME]
    assert info["filename"] == PRESET_NAME
    assert (tmp_path / API_NAME).read_bytes() == b"some other model"


def test_ignores_a_requested_filename_that_is_not_a_plain_name(tmp_path):
    handler, seen = _handler()

    for i, unsafe in enumerate(("../escape.safetensors", "sub/dir.safetensors", "..")):
        dest = tmp_path / str(i)
        dest.mkdir()
        handler._download_civitai("2960578", str(dest), fallback_filename=unsafe)

    assert [d["filename"] for d in seen["downloads"]] == [API_NAME] * 3


def test_workflow_auto_download_keeps_the_workflows_filename(tmp_path, monkeypatch):
    # The workflow names mopPro_v21; CivitAI lists only Checkpoint.safetensors,
    # so the entry falls through to _download_civitai with the workflow's name.
    handler, seen = _handler()
    monkeypatch.setattr(
        modal_app,
        "_civitai_version_files",
        lambda version_id, token: [{"filename": API_NAME, "download_url": SIGNED, "primary": True}],
    )

    _download_civitai_model_entry(
        {"source": "civitai", "filename": PRESET_NAME, "version_id": "2960578"},
        str(tmp_path),
        handler,
        {"filename": PRESET_NAME, "job": {"id": "job-1", "input": {}}, "item_index": 0, "total_items": 1},
        {},
    )

    assert [d["filename"] for d in seen["downloads"]] == [PRESET_NAME]
    assert (tmp_path / PRESET_NAME).exists()
