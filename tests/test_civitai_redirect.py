"""CivitAI downloads must reach aria2c as the signed storage URL.

aria2c gets HTTP 403 from b2-large.civitai.com when it follows CivitAI's
/api/download redirect itself (reproduced on Modal, where curl and aria2c on
the pre-resolved URL both succeed). So the worker resolves the redirect in
Python and hands aria2c the signed URL. The CivitAI token is sent only as a
bearer header to CivitAI's own domains and must never appear in a URL or a
log line.
"""

from __future__ import annotations

import os
import types
import urllib.error

import pytest

from comfy_gen import modal_app
from comfy_gen.modal_app import _patch_modal_civitai_auth
from tests.conftest import SIGNED_STORAGE_URL

TOKEN = "secret-tok-9f3a"


def test_resolves_civitai_download_to_signed_storage_url(fake_civitai):
    url = "https://civitai.com/api/download/models/2932204?fileId=2822317"

    assert modal_app._resolve_civitai_download_url(url, TOKEN) == SIGNED_STORAGE_URL

    assert len(fake_civitai.requests) == 1
    request = fake_civitai.requests[0]
    assert request["url"] == url
    assert request["headers"]["Authorization"] == f"Bearer {TOKEN}"


def test_www_host_is_resolved_too(fake_civitai):
    url = "https://www.civitai.com/api/download/models/7"

    assert modal_app._resolve_civitai_download_url(url, TOKEN) == SIGNED_STORAGE_URL
    assert fake_civitai.requests[0]["url"] == url


# CivitAI's own domains since April 2026: civitai.com (SFW), civitai.red
# (mature content), civitai.green (redirects to civitai.com). One account
# works on all three, so the token goes to each of them, and only to them.
@pytest.mark.parametrize(
    "url",
    [
        "https://civitai.red/api/download/models/3191538?fileId=3072276",
        "https://www.civitai.red/api/download/models/7",
        "https://civitai.green/api/download/models/7",
    ],
)
def test_other_civitai_domains_are_resolved_with_the_token(fake_civitai, url):
    assert modal_app._resolve_civitai_download_url(url, TOKEN) == SIGNED_STORAGE_URL

    request = fake_civitai.requests[0]
    assert request["url"] == url
    assert request["headers"]["Authorization"] == f"Bearer {TOKEN}"


def test_public_download_without_token_sends_no_authorization(fake_civitai):
    url = "https://civitai.com/api/download/models/7"

    assert modal_app._resolve_civitai_download_url(url, None) == SIGNED_STORAGE_URL
    assert "Authorization" not in fake_civitai.requests[0]["headers"]


def test_token_pasted_into_the_url_moves_to_the_header(fake_civitai):
    url = f"https://civitai.com/api/download/models/7?type=Model&token={TOKEN}"

    assert modal_app._resolve_civitai_download_url(url, None) == SIGNED_STORAGE_URL

    request = fake_civitai.requests[0]
    assert request["url"] == "https://civitai.com/api/download/models/7?type=Model"
    assert request["headers"]["Authorization"] == f"Bearer {TOKEN}"


def test_relative_location_is_joined_to_civitai(fake_civitai):
    fake_civitai.response = "/files/m.safetensors?sig=1"

    resolved = modal_app._resolve_civitai_download_url("https://civitai.com/api/download/models/7", TOKEN)

    assert resolved == "https://civitai.com/files/m.safetensors?sig=1"


@pytest.mark.parametrize(
    "url",
    [
        "https://huggingface.co/org/repo/resolve/main/m.safetensors",
        SIGNED_STORAGE_URL,
        "https://civitai.com/models/123/some-model",
        "https://example.com/api/download/models/7",
        "https://notcivitai.com/api/download/models/7",
        "https://civitai.red.example.org/api/download/models/7",
    ],
)
def test_other_urls_pass_through_without_a_request(fake_civitai, url):
    assert modal_app._resolve_civitai_download_url(url, TOKEN) == url
    assert fake_civitai.requests == []


def test_direct_response_keeps_the_original_url(fake_civitai):
    fake_civitai.response = 200
    url = "https://civitai.com/api/download/models/7"

    assert modal_app._resolve_civitai_download_url(url, TOKEN) == url


def test_rejected_download_raises_without_leaking_the_token(fake_civitai):
    fake_civitai.response = 401

    with pytest.raises(RuntimeError) as excinfo:
        modal_app._resolve_civitai_download_url("https://civitai.com/api/download/models/7", TOKEN)

    message = str(excinfo.value)
    assert "401" in message
    assert "models/7" in message
    assert TOKEN not in message


def test_network_failure_raises_runtime_error(fake_civitai):
    fake_civitai.response = urllib.error.URLError("dns failure")

    with pytest.raises(RuntimeError, match="dns failure"):
        modal_app._resolve_civitai_download_url("https://civitai.com/api/download/models/7", TOKEN)


def _handler_stub(seen: dict) -> types.SimpleNamespace:
    def fake_download_url(**kwargs):
        seen["downloads"].append(kwargs)
        path = os.path.join(kwargs["dest_dir"], kwargs["filename"])
        os.makedirs(kwargs["dest_dir"], exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"x")
        return {"filename": kwargs["filename"], "path": path, "size_mb": 0.0}

    return types.SimpleNamespace(
        _MODAL_CIVITAI_AUTH_PATCHED=False,
        CIVITAI_DOWNLOAD_BASE="https://civitai.com/api/download/models",
        CivitaiMetadataError=RuntimeError,
        _civitai_version_metadata=lambda version_id, token=None: {
            "filename": "gonzalomoZPop_v40_AIO_UF_FP8.safetensors",
            "sha256": "a" * 64,
            "download_url": f"https://civitai.com/api/download/models/{version_id}?fileId=2822317",
        },
        _find_file_by_sha=lambda *_args, **_kwargs: None,
        _download_url=fake_download_url,
    )


def test_preset_civitai_download_hands_aria2c_the_signed_url(fake_civitai, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("CIVITAI_TOKEN", TOKEN)
    seen: dict = {"downloads": []}
    handler = _handler_stub(seen)

    _patch_modal_civitai_auth(handler)
    handler._download_civitai("2932204", str(tmp_path))

    call = seen["downloads"][0]
    assert call["url"] == SIGNED_STORAGE_URL
    assert call["filename"] == "gonzalomoZPop_v40_AIO_UF_FP8.safetensors"
    assert call["extra_aria_args"] == []
    assert fake_civitai.requests[0]["url"] == (
        "https://civitai.com/api/download/models/2932204?fileId=2822317"
    )
    assert TOKEN not in capsys.readouterr().out


def test_cached_preset_file_skips_the_redirect_request(fake_civitai, monkeypatch, tmp_path):
    monkeypatch.setenv("CIVITAI_TOKEN", TOKEN)
    seen: dict = {"downloads": []}
    handler = _handler_stub(seen)
    cached = tmp_path / "gonzalomoZPop_v40_AIO_UF_FP8.safetensors"
    cached.write_bytes(b"x")
    handler._find_file_by_sha = lambda *_args, **_kwargs: str(cached)

    _patch_modal_civitai_auth(handler)
    info = handler._download_civitai("2932204", str(tmp_path))

    assert info["cached"] is True
    assert seen["downloads"] == []
    assert fake_civitai.requests == []


def _workflow_with(model: dict) -> dict:
    return {"extra": {"comfy_gen": {"models": [model]}}}


def _patch_volume(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(modal_app, "VOLUME_MODELS", tmp_path / "models")
    monkeypatch.setattr(modal_app, "COMFYUI_DIR", tmp_path / "comfy")
    monkeypatch.setattr(modal_app, "volume", types.SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(modal_app, "_put_state", lambda *_args, **_kwargs: None)


def test_workflow_model_with_plain_civitai_url_is_resolved(fake_civitai, monkeypatch, tmp_path):
    monkeypatch.setenv("CIVITAI_TOKEN", TOKEN)
    _patch_volume(monkeypatch, tmp_path)
    urls: list[str] = []

    def download_url(url, dest_dir, filename=None, **_kwargs):
        urls.append(url)
        return {"filename": filename, "path": f"{dest_dir}/{filename}", "size_mb": 0}

    modal_app._download_ui_model_metadata(
        "job-id",
        _workflow_with({
            "filename": "m.safetensors",
            "url": "https://civitai.com/api/download/models/789",
            "dest": "loras",
        }),
        types.SimpleNamespace(_download_url=download_url),
    )

    assert urls == [SIGNED_STORAGE_URL]
    assert fake_civitai.requests[0]["headers"]["Authorization"] == f"Bearer {TOKEN}"


def test_missing_model_download_resolves_civitai_redirect(fake_civitai, monkeypatch, tmp_path):
    monkeypatch.setenv("CIVITAI_TOKEN", TOKEN)
    _patch_volume(monkeypatch, tmp_path)
    monkeypatch.setattr(modal_app.modal, "current_function_call_id", lambda: "fc-test")
    urls: list[str] = []
    missing = [{
        "filename": "m.safetensors",
        "download_url": "https://civitai.com/api/download/models/321",
        "save_path": "loras",
    }]
    checks = iter([missing, []])

    def download_url(url, dest_dir, filename=None, **_kwargs):
        urls.append(url)
        return {"filename": filename, "path": f"{dest_dir}/{filename}", "size_mb": 0}

    worker = types.SimpleNamespace(_check_models_exist=lambda _workflow: next(checks))
    node_installer = types.SimpleNamespace(ensure_nodes=lambda *_args, **_kwargs: [])
    modal_app._patch_handler_modules(
        worker, node_installer, types.SimpleNamespace(_download_url=download_url),
    )

    worker._check_models_exist({})

    assert urls == [SIGNED_STORAGE_URL]
