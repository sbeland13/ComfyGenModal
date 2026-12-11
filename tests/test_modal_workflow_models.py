from __future__ import annotations

import types

import pytest

from comfy_gen import modal_app
from tests.conftest import SIGNED_STORAGE_URL


def test_scan_workflow_model_refs_includes_nested_rgthree_loras():
    workflow = {
        "77": {
            "class_type": "Power Lora Loader (rgthree)",
            "inputs": {
                "model": ["69", 0],
                "lora_1": {
                    "on": True,
                    "lora": "lightx2v_I2V_14B_480p_cfg_step_distill_rank16_bf16.safetensors",
                    "strength": 3.5,
                },
            },
        },
        "69": {
            "class_type": "LoaderGGUF",
            "inputs": {"gguf_name": "wan2.2_i2v_high_noise_14B_Q6_K.gguf"},
        },
    }

    refs = modal_app._scan_workflow_model_refs(workflow)

    assert refs == [
        {
            "filename": "lightx2v_I2V_14B_480p_cfg_step_distill_rank16_bf16.safetensors",
            "input_field": "lora_name",
            "node_id": "77",
            "class_type": "Power Lora Loader (rgthree)",
        },
        {
            "filename": "wan2.2_i2v_high_noise_14B_Q6_K.gguf",
            "input_field": "gguf_name",
            "node_id": "69",
            "class_type": "LoaderGGUF",
        },
    ]


def test_scan_workflow_model_refs_keeps_base_refs_deduped():
    workflow = {
        "1": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": "wan_2.1_vae.safetensors"},
        }
    }
    base_refs = [
        {
            "filename": "wan_2.1_vae.safetensors",
            "input_field": "vae_name",
            "node_id": "1",
            "class_type": "VAELoader",
        }
    ]

    assert modal_app._scan_workflow_model_refs(workflow, base_refs) == base_refs


def test_scan_workflow_model_refs_skips_disabled_rgthree_loras():
    workflow = {
        "77": {
            "class_type": "Power Lora Loader (rgthree)",
            "inputs": {
                "lora_1": {
                    "on": False,
                    "lora": "disabled.safetensors",
                    "strength": 1.0,
                },
                "lora_2": {
                    "on": True,
                    "lora": "zero_strength.safetensors",
                    "strength": 0,
                    "strengthTwo": None,
                },
            },
        }
    }

    assert modal_app._scan_workflow_model_refs(workflow) == []


def test_ui_model_metadata_extracts_downloadable_model_urls():
    workflow = {
        "extra": {
            "comfy_gen": {
                "models": [
                    {
                        "filename": "clip_vision_h.safetensors",
                        "url": "https://huggingface.co/org/repo/resolve/main/clip_vision_h.safetensors",
                        "dest": "clip_vision",
                    }
                ]
            }
        },
        "nodes": [
            {
                "id": 39,
                "type": "VAELoader",
                "properties": {
                    "models": [
                        {
                            "name": "wan_2.1_vae.safetensors",
                            "url": "https://huggingface.co/org/repo/resolve/main/wan_2.1_vae.safetensors",
                            "directory": "vae",
                        }
                    ]
                },
            }
        ]
    }

    assert modal_app._ui_model_metadata(workflow) == [
        {
            "filename": "clip_vision_h.safetensors",
            "url": "https://huggingface.co/org/repo/resolve/main/clip_vision_h.safetensors",
            "directory": "clip_vision",
        },
        {
            "filename": "wan_2.1_vae.safetensors",
            "url": "https://huggingface.co/org/repo/resolve/main/wan_2.1_vae.safetensors",
            "directory": "vae",
        }
    ]


def test_hf_aria2_args_adds_bearer_header_for_huggingface_urls(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-secret")

    assert modal_app._hf_aria2_args("https://huggingface.co/org/repo/resolve/main/model.safetensors") == [
        "--header=Authorization: Bearer hf-secret"
    ]
    assert modal_app._hf_aria2_args("https://example.com/model.safetensors") == []


def test_hf_download_auth_wraps_handlers_that_already_support_timeouts(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    seen: dict = {}

    def download_url(url, dest_dir, filename=None, timeout_sec=None, extra_aria_args=None, **_kwargs):
        seen["url"] = url
        seen["extra_aria_args"] = extra_aria_args
        return {"filename": filename or "model.safetensors", "path": dest_dir, "size_mb": 0}

    handler = types.SimpleNamespace(_download_url=download_url)

    modal_app._patch_download_timeouts(handler)
    modal_app._patch_hf_download_auth(handler)
    handler._download_url(
        "https://huggingface.co/org/repo/resolve/main/model.safetensors",
        "/tmp",
        extra_aria_args=["--existing"],
    )

    assert seen["extra_aria_args"] == [
        "--header=Authorization: Bearer hf-secret",
        "--existing",
    ]


def test_ui_model_metadata_extracts_active_markdown_hf_model_links():
    workflow = {
        "nodes": [
            {
                "id": 77,
                "type": "Power Lora Loader (rgthree)",
                "widgets_values": [
                    {},
                    {"type": "PowerLoraLoaderHeaderWidget"},
                    {
                        "on": True,
                        "lora": "lightx2v_I2V_14B_480p_cfg_step_distill_rank16_bf16.safetensors",
                        "strength": 1.0,
                    },
                    {
                        "on": False,
                        "lora": "disabled.safetensors",
                        "strength": 1.0,
                    },
                ],
            },
            {
                "id": 5,
                "type": "MarkdownNote",
                "widgets_values": [
                    "**LoRAs**\n"
                    "- [lightx2v_I2V_14B_480p_cfg_step_distill_rank16_bf16.safetensors]"
                    "(https://huggingface.co/Kijai/WanVideo_comfy/blob/main/Lightx2v/"
                    "lightx2v_I2V_14B_480p_cfg_step_distill_rank16_bf16.safetensors)\n"
                    "- [disabled.safetensors](https://huggingface.co/org/repo/blob/main/disabled.safetensors)\n"
                ],
            },
        ]
    }

    assert modal_app._ui_model_metadata(workflow) == [
        {
            "filename": "lightx2v_I2V_14B_480p_cfg_step_distill_rank16_bf16.safetensors",
            "url": (
                "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/Lightx2v/"
                "lightx2v_I2V_14B_480p_cfg_step_distill_rank16_bf16.safetensors"
            ),
            "directory": "loras",
        }
    ]


def test_ui_model_metadata_extracts_civitai_version_candidates_from_markdown():
    workflow = {
        "nodes": [
            {
                "id": 77,
                "type": "Power Lora Loader (rgthree)",
                "widgets_values": [
                    {},
                    {"type": "PowerLoraLoaderHeaderWidget"},
                    {"on": True, "lora": "DR34ML4Y_I2V_14B_HIGH_V2.safetensors", "strength": 1.0},
                    {"on": True, "lora": "DR34ML4Y_I2V_14B_LOW_V2.safetensors", "strength": 1.0},
                ],
            },
            {
                "id": 5,
                "type": "MarkdownNote",
                "widgets_values": [
                    "**LoRAs**\n"
                    "- [DR34ML4Y_I2V_14B_V2](https://civitai.com/models/1811313?modelVersionId=2553151)\n"
                ],
            },
        ]
    }

    assert modal_app._ui_model_metadata(workflow) == [
        {
            "filename": "DR34ML4Y_I2V_14B_HIGH_V2.safetensors",
            "url": "https://civitai.com/api/download/models/2553151",
            "directory": "loras",
            "source": "civitai",
            "version_id": "2553151",
            "model_id": "1811313",
        },
        {
            "filename": "DR34ML4Y_I2V_14B_LOW_V2.safetensors",
            "url": "https://civitai.com/api/download/models/2553151",
            "directory": "loras",
            "source": "civitai",
            "version_id": "2553151",
            "model_id": "1811313",
        },
    ]


def test_ui_model_metadata_extracts_civitai_model_page_for_exact_filename():
    workflow = {
        "nodes": [
            {
                "id": 77,
                "type": "Power Lora Loader (rgthree)",
                "widgets_values": [
                    {},
                    {"type": "PowerLoraLoaderHeaderWidget"},
                    {"on": True, "lora": "genitals_helper_v1.0_e219.safetensors", "strength": 1.0},
                ],
            },
            {
                "id": 5,
                "type": "MarkdownNote",
                "widgets_values": [
                    "**LoRAs**\n"
                    "- [genitals_helper_v1.0_e219.safetensors]"
                    "(https://civitai.com/models/1434650/nsfwfemale-genitals-helper-for-wan-t2vi2v)\n"
                ],
            },
        ]
    }

    assert modal_app._ui_model_metadata(workflow) == [
        {
            "filename": "genitals_helper_v1.0_e219.safetensors",
            "url": "https://civitai.com/models/1434650/nsfwfemale-genitals-helper-for-wan-t2vi2v",
            "directory": "loras",
            "source": "civitai",
            "model_id": "1434650",
        }
    ]


def test_civitai_url_parsers():
    assert modal_app._civitai_version_id_from_url(
        "https://civitai.com/models/1811313?modelVersionId=2553151"
    ) == "2553151"
    assert modal_app._civitai_version_id_from_url(
        "https://civitai.com/api/download/models/2668710?type=Model"
    ) == "2668710"
    assert modal_app._civitai_model_id_from_url(
        "https://civitai.com/models/1434650/some-model"
    ) == "1434650"


def test_model_dest_maps_gguf_fields_to_unet():
    assert modal_app._model_dest({"input_field": "gguf_name"}) == "unet"
    assert modal_app._model_dest({"input_field": "unet_name"}) == "unet"
    assert modal_app._model_dest({"model_type": "gguf"}) == "unet"
    assert modal_app._model_dest({"class_type": "CLIPLoader", "input_field": "clip_name"}) == "text_encoders"
    assert modal_app._model_dest({"class_type": "CLIPVisionLoader", "input_field": "clip_name"}) == "clip_vision"


def test_extra_model_paths_block_adds_unet_and_detection_to_existing_modal_block():
    original = (
        "other:\n"
        "  base_path: /tmp\n"
        "modal_volume:\n"
        "  base_path: /runpod-volume/ComfyUI\n"
        "  checkpoints: models/checkpoints\n"
        "next:\n"
        "  base_path: /next\n"
    )

    patched = modal_app._ensure_modal_extra_paths_block(
        original,
        modal_app._modal_extra_model_paths_block(),
    )

    modal_block = patched.split("next:", 1)[0]
    assert "  unet: models/unet\n" in modal_block
    assert "  detection: models/detection\n" in modal_block
    assert patched.count("modal_volume:") == 1


def test_node_installer_preferred_repos_override_ambiguous_node_map():
    seen: dict[str, str] = {}

    def resolve_repos(missing_types: set[str], node_to_repo: dict) -> dict[str, list[str]]:
        seen.update({class_type: node_to_repo[class_type] for class_type in missing_types})
        return {
            node_to_repo[class_type]: [class_type]
            for class_type in missing_types
            if class_type in node_to_repo
        }

    node_installer = types.SimpleNamespace(resolve_repos=resolve_repos)

    modal_app._patch_node_installer_preferred_repos(node_installer)
    repos = node_installer.resolve_repos(
        {"LoaderGGUF", "Power Lora Loader (rgthree)", "SimpleMath+", "RTXVideoSuperResolution", "OtherNode"},
        {
            "LoaderGGUF": "https://github.com/WarpedAnimation/ComfyUI-WarpedToolset",
            "SimpleMath+": "https://github.com/bollerdominik/ComfyUI-load-lora-from-url",
            "RTXVideoSuperResolution": "https://github.com/BetaDoggo/comfyui-rtx-simple",
            "OtherNode": "https://github.com/example/other",
        },
    )

    assert seen["LoaderGGUF"] == modal_app.PREFERRED_NODE_REPOS["LoaderGGUF"]
    assert seen["Power Lora Loader (rgthree)"] == modal_app.PREFERRED_NODE_REPOS["Power Lora Loader (rgthree)"]
    assert seen["SimpleMath+"] == modal_app.PREFERRED_NODE_REPOS["SimpleMath+"]
    assert seen["RTXVideoSuperResolution"] == modal_app.PREFERRED_NODE_REPOS["RTXVideoSuperResolution"]
    assert seen["OtherNode"] == "https://github.com/example/other"
    assert repos[modal_app.PREFERRED_NODE_REPOS["LoaderGGUF"]] == ["LoaderGGUF"]


def test_health_result_reports_worker_version(monkeypatch):
    monkeypatch.setenv("COMFY_GEN_WORKER_VERSION", "9.8.7")

    assert modal_app._is_health_command({"command": "health"})
    assert not modal_app._is_health_command({"command": "object_info"})
    result = modal_app._health_result("fc-test", started=0)

    assert result["ok"] is True
    assert result["version"] == "9.8.7"
    assert result["job_id"] == "fc-test"
    assert isinstance(result["elapsed_seconds"], int)


def test_download_ui_model_metadata_commits_after_each_download(monkeypatch, tmp_path):
    events: list[str] = []
    workflow = {
        "extra": {
            "comfy_gen": {
                "models": [
                    {"filename": "a.safetensors", "url": "https://example.com/a.safetensors", "dest": "vae"},
                    {"filename": "b.safetensors", "url": "https://example.com/b.safetensors", "dest": "unet"},
                ]
            }
        }
    }

    def download_url(url, dest_dir, filename=None, **_kwargs):
        events.append(f"download:{filename}")
        return {"filename": filename, "path": f"{dest_dir}/{filename}", "size_mb": 1}

    monkeypatch.setattr(modal_app, "VOLUME_MODELS", tmp_path / "models")
    monkeypatch.setattr(modal_app, "COMFYUI_DIR", tmp_path / "comfy")
    monkeypatch.setattr(
        modal_app,
        "volume",
        types.SimpleNamespace(commit=lambda: events.append("commit")),
    )
    monkeypatch.setattr(modal_app, "_put_state", lambda *_args, **_kwargs: None)

    modal_app._download_ui_model_metadata(
        "job-id",
        workflow,
        types.SimpleNamespace(_download_url=download_url),
    )

    assert events[:4] == ["download:a.safetensors", "commit", "download:b.safetensors", "commit"]


def test_download_ui_model_metadata_resolves_civitai_model_page_file(fake_civitai, monkeypatch, tmp_path):
    events: list[str] = []
    workflow = {
        "extra": {
            "comfy_gen": {
                "models": [
                    {
                        "source": "civitai",
                        "model_id": "123",
                        "filename": "exact.safetensors",
                        "url": "https://civitai.com/models/123/example",
                        "dest": "loras",
                    }
                ]
            }
        }
    }

    def download_url(url, dest_dir, filename=None, **kwargs):
        events.append(f"{url}|{filename}|{kwargs.get('expected_sha')}")
        path = tmp_path / filename
        path.write_bytes(b"x")
        return {"filename": filename, "path": str(path), "size_mb": 0}

    monkeypatch.setenv("CIVITAI_TOKEN", "tok")
    monkeypatch.setattr(modal_app, "VOLUME_MODELS", tmp_path / "models")
    monkeypatch.setattr(modal_app, "COMFYUI_DIR", tmp_path / "comfy")
    monkeypatch.setattr(
        modal_app,
        "volume",
        types.SimpleNamespace(commit=lambda: events.append("commit")),
    )
    monkeypatch.setattr(modal_app, "_put_state", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        modal_app,
        "_civitai_model_files",
        lambda model_id, token=None: [
            {
                "filename": "exact.safetensors",
                "download_url": "https://civitai.com/api/download/models/456",
                "sha256": "a" * 64,
                "primary": True,
                "version_id": "456",
            }
        ],
    )

    modal_app._download_ui_model_metadata(
        "job-id",
        workflow,
        types.SimpleNamespace(_download_url=download_url),
    )

    assert events[0] == f"{SIGNED_STORAGE_URL}|exact.safetensors|{'a' * 64}"
    assert fake_civitai.requests[0]["url"] == "https://civitai.com/api/download/models/456"
    assert fake_civitai.requests[0]["headers"]["Authorization"] == "Bearer tok"



@pytest.mark.parametrize(
    "url",
    [
        "https://civitai.red/models/123?modelVersionId=456",
        "https://civitai.red/api/download/models/456?fileId=789",
        "https://www.civitai.green/api/download/models/456",
    ],
)
def test_links_on_every_civitai_domain_name_their_version(url):
    assert modal_app._civitai_version_id_from_url(url) == "456"
    assert modal_app._normalise_model_download_url(url) == "https://civitai.com/api/download/models/456"


def test_model_page_on_civitai_red_names_its_model():
    assert modal_app._civitai_model_id_from_url("https://civitai.red/models/123/some-lora") == "123"


@pytest.mark.parametrize(
    "url",
    ["https://notcivitai.com/models/123?modelVersionId=456", "https://civitai.red.example.org/models/123"],
)
def test_look_alike_hosts_are_not_civitai(url):
    assert modal_app._civitai_version_id_from_url(url) == ""
    assert modal_app._civitai_model_id_from_url(url) == ""
