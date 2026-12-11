from __future__ import annotations

import pytest

from comfy_gen import workflow_format


OBJECT_INFO = {
    "CheckpointLoaderSimple": {
        "input": {
            "required": {
                "ckpt_name": [["model.safetensors"], {}],
            }
        }
    },
    "KSampler": {
        "input": {
            "required": {
                "model": ["MODEL"],
                "seed": ["INT", {}],
                "steps": ["INT", {}],
                "cfg": ["FLOAT", {}],
                "sampler_name": [["euler"], {}],
                "scheduler": [["normal"], {}],
                "positive": ["CONDITIONING"],
                "negative": ["CONDITIONING"],
                "latent_image": ["LATENT"],
                "denoise": ["FLOAT", {}],
            }
        }
    },
    "LoadImage": {
        "input": {
            "required": {
                "image": ["STRING", {}],
            },
            "optional": {
                "upload": ["STRING", {}],
            },
        }
    },
}


def test_detects_api_and_ui_workflows():
    assert workflow_format.workflow_format({"1": {"class_type": "KSampler", "inputs": {}}}) == "api"
    assert workflow_format.workflow_format({"nodes": []}) == "ui"
    assert workflow_format.workflow_format({"hello": "world"}) == "unknown"


def test_ui_to_api_maps_links_and_ksampler_widget_values():
    ui = {
        "nodes": [
            {
                "id": 4,
                "type": "CheckpointLoaderSimple",
                "widgets_values": ["model.safetensors"],
            },
            {
                "id": 3,
                "type": "KSampler",
                "title": "Sampler",
                "inputs": [
                    {"name": "model", "link": 10},
                    {"name": "positive", "link": 11},
                    {"name": "negative", "link": 12},
                    {"name": "latent_image", "link": 13},
                ],
                "widgets_values": [123, "randomize", 20, 7.5, "euler", "normal", 0.8],
            },
        ],
        "links": [
            [10, 4, 0, 3, 0, "MODEL"],
            [11, 6, 0, 3, 1, "CONDITIONING"],
            [12, 7, 0, 3, 2, "CONDITIONING"],
            [13, 5, 0, 3, 3, "LATENT"],
        ],
    }

    api = workflow_format.ui_to_api_workflow(ui, OBJECT_INFO)

    assert api["4"]["inputs"]["ckpt_name"] == "model.safetensors"
    assert api["3"]["class_type"] == "KSampler"
    assert api["3"]["_meta"] == {"title": "Sampler"}
    assert api["3"]["inputs"] == {
        "model": ["4", 0],
        "positive": ["6", 0],
        "negative": ["7", 0],
        "latent_image": ["5", 0],
        "seed": 123,
        "steps": 20,
        "cfg": 7.5,
        "sampler_name": "euler",
        "scheduler": "normal",
        "denoise": 0.8,
    }


def test_ui_file_input_detection_uses_load_image_widget_path(tmp_path):
    image = tmp_path / "input.png"
    image.write_bytes(b"png")
    ui = {
        "nodes": [
            {
                "id": 9,
                "type": "LoadImage",
                "widgets_values": [str(image), "image"],
            }
        ]
    }

    assert workflow_format.detect_file_inputs(ui) == {
        "9": {
            "field": "image",
            "local_path": str(image),
            "filename": "input.png",
        }
    }


def test_ui_to_api_preserves_rgthree_power_lora_widgets():
    ui = {
        "nodes": [
            {
                "id": 77,
                "type": "Power Lora Loader (rgthree)",
                "inputs": [
                    {"name": "model", "link": 1},
                    {"name": "clip", "link": 2},
                ],
                "widgets_values": [
                    {},
                    {"type": "PowerLoraLoaderHeaderWidget"},
                    {
                        "on": True,
                        "lora": "lightx2v_I2V_14B_480p_cfg_step_distill_rank16_bf16.safetensors",
                        "strength": 3.5,
                        "strengthTwo": None,
                    },
                    {
                        "on": False,
                        "lora": "example_disabled.safetensors",
                        "strength": 0.25,
                    },
                    {},
                    "",
                ],
            }
        ],
        "links": [
            [1, 69, 0, 77, 0, "MODEL"],
            [2, 173, 0, 77, 1, "CLIP"],
        ],
    }
    object_info = {
        "Power Lora Loader (rgthree)": {
            "input": {
                "required": {},
                "optional": {
                    "model": ["MODEL"],
                    "clip": ["CLIP"],
                },
            }
        }
    }

    api = workflow_format.ui_to_api_workflow(ui, object_info)

    assert api["77"]["inputs"] == {
        "model": ["69", 0],
        "clip": ["173", 0],
        "lora_1": {
            "on": True,
            "lora": "lightx2v_I2V_14B_480p_cfg_step_distill_rank16_bf16.safetensors",
            "strength": 3.5,
            "strengthTwo": None,
        },
        "lora_2": {
            "on": False,
            "lora": "example_disabled.safetensors",
            "strength": 0.25,
        },
    }


def test_ui_to_api_keeps_widget_value_alignment_when_widget_input_is_connected():
    ui = {
        "nodes": [
            {
                "id": 63,
                "type": "WanImageToVideo",
                "inputs": [
                    {"name": "width", "link": 1},
                    {"name": "height", "link": 2},
                ],
                "widgets_values": [480, 960, 17, 1],
            }
        ],
        "links": [
            [1, 165, 0, 63, 0, "INT"],
            [2, 165, 1, 63, 1, "INT"],
        ],
    }
    object_info = {
        "WanImageToVideo": {
            "input": {
                "required": {
                    "width": ["INT", {}],
                    "height": ["INT", {}],
                    "length": ["INT", {}],
                    "batch_size": ["INT", {}],
                },
            }
        }
    }

    api = workflow_format.ui_to_api_workflow(ui, object_info)

    assert api["63"]["inputs"] == {
        "width": ["165", 0],
        "height": ["165", 1],
        "length": 17,
        "batch_size": 1,
    }


def test_ui_to_api_omits_notes_reroutes_and_inlines_primitive_values():
    ui = {
        "nodes": [
            {"id": 1, "type": "LoadImage", "widgets_values": ["input.png", "image"]},
            {
                "id": 2,
                "type": "Reroute",
                "inputs": [{"name": "", "link": 10}],
                "outputs": [{"name": "", "links": [11]}],
            },
            {"id": 3, "type": "PrimitiveInt", "widgets_values": [7, "fixed"]},
            {
                "id": 4,
                "type": "Consumer",
                "inputs": [
                    {"name": "image", "link": 11},
                    {"name": "steps", "link": 12},
                ],
                "widgets_values": [1],
            },
            {"id": 5, "type": "MarkdownNote", "widgets_values": ["ignored"]},
        ],
        "links": [
            [10, 1, 0, 2, 0, "IMAGE"],
            [11, 2, 0, 4, 0, "IMAGE"],
            [12, 3, 0, 4, 1, "INT"],
        ],
    }
    object_info = {
        "LoadImage": OBJECT_INFO["LoadImage"],
        "Consumer": {
            "input": {
                "required": {
                    "image": ["IMAGE"],
                    "steps": ["INT", {}],
                }
            }
        },
    }

    api = workflow_format.ui_to_api_workflow(ui, object_info)

    assert set(api) == {"1", "4"}
    assert api["4"]["inputs"] == {"image": ["1", 0], "steps": 7}
    assert set(workflow_format.ui_workflow_skeleton(ui)) == {"1", "4"}


def test_ui_to_api_inlines_literal_subgraph_outputs():
    subgraph_type = "dc693700-5fbb-428e-aa76-d40c786e6171"
    ui = {
        "nodes": [
            {
                "id": 128,
                "type": subgraph_type,
                "outputs": [
                    {"name": "float_value", "type": "FLOAT", "links": [231]},
                    {"name": "INT", "type": "INT", "links": [232]},
                ],
                "properties": {"proxyWidgets": [["125", "value"]]},
            },
            {
                "id": 74,
                "type": "VideoCombine",
                "inputs": [{"name": "frame_rate", "link": 231}],
                "widgets_values": [0],
            },
            {
                "id": 121,
                "type": "SimpleMath+",
                "inputs": [{"name": "a", "link": 232}],
                "widgets_values": ["a/16"],
            },
        ],
        "links": [
            [231, 128, 0, 74, 0, "FLOAT"],
            [232, 128, 1, 121, 0, "INT,FLOAT"],
        ],
        "definitions": {
            "subgraphs": [
                {
                    "id": subgraph_type,
                    "outputs": [
                        {"name": "float_value", "type": "FLOAT", "linkIds": [228]},
                        {"name": "INT", "type": "INT", "linkIds": [222]},
                    ],
                    "nodes": [
                        {
                            "id": 125,
                            "type": "PrimitiveInt",
                            "widgets_values": [32, "fixed"],
                            "outputs": [{"name": "INT", "links": [222, 227]}],
                        },
                        {
                            "id": 127,
                            "type": "FL_IntToFloat",
                            "inputs": [{"name": "int_value", "link": 227}],
                            "outputs": [{"name": "float_value", "links": [228]}],
                        },
                    ],
                    "links": [
                        {"id": 227, "origin_id": 125, "origin_slot": 0, "target_id": 127, "target_slot": 0},
                        {"id": 228, "origin_id": 127, "origin_slot": 0, "target_id": -20, "target_slot": 0},
                        {"id": 222, "origin_id": 125, "origin_slot": 0, "target_id": -20, "target_slot": 1},
                    ],
                }
            ]
        },
    }
    object_info = {
        "VideoCombine": {"input": {"required": {"frame_rate": ["FLOAT", {}]}}},
        "SimpleMath+": {
            "input": {
                "required": {"value": ["STRING", {}]},
                "optional": {"a": ["FLOAT", {}], "b": ["FLOAT", {}], "c": ["FLOAT", {}]},
            }
        },
    }

    api = workflow_format.ui_to_api_workflow(ui, object_info)

    assert set(api) == {"74", "121"}
    assert api["74"]["inputs"]["frame_rate"] == 32.0
    assert api["121"]["inputs"] == {"a": 32, "value": "a/16"}
    assert set(workflow_format.ui_workflow_skeleton(ui)) == {"74", "121"}


def test_ui_to_api_keeps_ksampler_advanced_alignment_after_noise_seed_control():
    ui = {
        "nodes": [
            {"id": 117, "type": "PrimitiveNode", "widgets_values": [5, "fixed"]},
            {
                "id": 57,
                "type": "KSamplerAdvanced",
                "inputs": [{"name": "steps", "link": 218}],
                "widgets_values": [
                    "enable",
                    1826,
                    "increment",
                    5,
                    1,
                    "lcm",
                    "beta",
                    0,
                    2,
                    "enable",
                ],
            },
        ],
        "links": [[218, 117, 0, 57, 4, "INT"]],
    }
    object_info = {
        "KSamplerAdvanced": {
            "input": {
                "required": {
                    "model": ["MODEL"],
                    "add_noise": [["enable", "disable"], {}],
                    "noise_seed": ["INT", {}],
                    "steps": ["INT", {}],
                    "cfg": ["FLOAT", {}],
                    "sampler_name": [["lcm"], {}],
                    "scheduler": [["beta"], {}],
                    "positive": ["CONDITIONING"],
                    "negative": ["CONDITIONING"],
                    "latent_image": ["LATENT"],
                    "start_at_step": ["INT", {}],
                    "end_at_step": ["INT", {}],
                    "return_with_leftover_noise": [["enable", "disable"], {}],
                }
            }
        }
    }

    api = workflow_format.ui_to_api_workflow(ui, object_info)

    assert api["57"]["inputs"] == {
        "steps": 5,
        "add_noise": "enable",
        "noise_seed": 1826,
        "cfg": 1,
        "sampler_name": "lcm",
        "scheduler": "beta",
        "start_at_step": 0,
        "end_at_step": 2,
        "return_with_leftover_noise": "enable",
    }


# ---- Editor-only nodes, bypass/mute and subgraphs --------------------------
#
# These mirror what ComfyUI's own "Export (API)" does, and the structure of a
# real workflow that failed to prepare (krea-2-turbo-pid): a plain Note,
# bypassed LoRA loaders, and subgraphs holding real nodes.

MODEL_CHAIN_INFO = {
    "UNETLoader": {"input": {"required": {"unet_name": [["unet.safetensors"], {}], "weight_dtype": [["default"], {}]}}},
    "LoraLoaderModelOnly": {
        "input": {"required": {"model": ["MODEL"], "lora_name": [["a.safetensors"], {}], "strength_model": ["FLOAT", {}]}}
    },
    "ModelSink": {"input": {"required": {"model": ["MODEL"]}}},
    "VAELoader": {"input": {"required": {"vae_name": [["vae.safetensors"], {}]}}},
    "VAEDecode": {"input": {"required": {"samples": ["LATENT"], "vae": ["VAE"]}}},
}


def _model_chain(lora_modes):
    """UNETLoader(1) -> LoRA(2) -> LoRA(3) -> ModelSink(4), LoRA modes given."""
    return {
        "nodes": [
            {"id": 1, "type": "UNETLoader", "outputs": [{"name": "MODEL", "type": "MODEL", "links": [10]}],
             "widgets_values": ["unet.safetensors", "default"]},
            {"id": 2, "type": "LoraLoaderModelOnly", "mode": lora_modes[0],
             "inputs": [{"name": "model", "type": "MODEL", "link": 10}],
             "outputs": [{"name": "MODEL", "type": "MODEL", "links": [11]}],
             "widgets_values": ["a.safetensors", 1]},
            {"id": 3, "type": "LoraLoaderModelOnly", "mode": lora_modes[1],
             "inputs": [{"name": "model", "type": "MODEL", "link": 11}],
             "outputs": [{"name": "MODEL", "type": "MODEL", "links": [12]}],
             "widgets_values": ["b.safetensors", 0.65]},
            {"id": 4, "type": "ModelSink", "inputs": [{"name": "model", "type": "MODEL", "link": 12}]},
        ],
        "links": [
            [10, 1, 0, 2, 0, "MODEL"],
            [11, 2, 0, 3, 0, "MODEL"],
            [12, 3, 0, 4, 0, "MODEL"],
        ],
    }


def test_ui_to_api_omits_plain_notes_and_other_editor_only_nodes():
    ui = _model_chain([0, 0])
    ui["nodes"] += [
        {"id": 7, "type": "Note", "widgets_values": ["DO NOT change the aspect ratio"]},
        {"id": 8, "type": "Label (rgthree)", "widgets_values": []},
        {"id": 9, "type": "Fast Groups Bypasser (rgthree)", "outputs": [{"name": "OPT_CONNECTION", "links": None}]},
    ]

    api = workflow_format.ui_to_api_workflow(ui, MODEL_CHAIN_INFO)

    assert set(api) == {"1", "2", "3", "4"}
    assert set(workflow_format.ui_workflow_skeleton(ui)) == {"1", "2", "3", "4"}


def test_ui_to_api_passes_bypassed_nodes_through_to_their_input():
    ui = _model_chain([4, 4])

    api = workflow_format.ui_to_api_workflow(ui, MODEL_CHAIN_INFO)

    assert set(api) == {"1", "4"}
    assert api["4"]["inputs"] == {"model": ["1", 0]}
    assert set(workflow_format.ui_workflow_skeleton(ui)) == {"1", "4"}


def test_ui_to_api_bypasses_only_the_switched_off_node():
    ui = _model_chain([0, 4])

    api = workflow_format.ui_to_api_workflow(ui, MODEL_CHAIN_INFO)

    assert set(api) == {"1", "2", "4"}
    assert api["4"]["inputs"] == {"model": ["2", 0]}


def test_ui_to_api_drops_an_input_when_a_bypassed_node_has_no_matching_input():
    ui = {
        "nodes": [
            {"id": 1, "type": "UNETLoader", "outputs": [{"name": "MODEL", "type": "MODEL", "links": [10]}],
             "widgets_values": ["unet.safetensors", "default"]},
            {"id": 2, "type": "VAELoader", "mode": 4,
             "inputs": [{"name": "model", "type": "MODEL", "link": 10}],
             "outputs": [{"name": "VAE", "type": "VAE", "links": [11]}], "widgets_values": ["vae.safetensors"]},
            {"id": 3, "type": "VAEDecode", "inputs": [{"name": "vae", "type": "VAE", "link": 11}]},
        ],
        "links": [[10, 1, 0, 2, 0, "MODEL"], [11, 2, 0, 3, 1, "VAE"]],
    }

    api = workflow_format.ui_to_api_workflow(ui, MODEL_CHAIN_INFO)

    assert set(api) == {"1", "3"}
    assert "vae" not in api["3"]["inputs"]


def test_ui_to_api_leaves_muted_nodes_out():
    ui = {
        "nodes": [
            {"id": 1, "type": "VAELoader", "mode": 2, "outputs": [{"name": "VAE", "type": "VAE", "links": [11]}],
             "widgets_values": ["vae.safetensors"]},
            {"id": 2, "type": "VAEDecode", "inputs": [{"name": "vae", "type": "VAE", "link": 11}]},
        ],
        "links": [[11, 1, 0, 2, 1, "VAE"]],
    }

    api = workflow_format.ui_to_api_workflow(ui, MODEL_CHAIN_INFO)

    assert set(api) == {"2"}
    assert api["2"]["inputs"] == {}
    assert set(workflow_format.ui_workflow_skeleton(ui)) == {"2"}


def test_ui_to_api_skips_unknown_nodes_that_connect_to_nothing():
    ui = _model_chain([0, 0])
    ui["nodes"] += [
        {"id": 20, "type": "Some Display Widget", "widgets_values": ["x"]},
        {"id": 21, "type": "Unknown Custom Node", "inputs": [{"name": "model", "type": "MODEL", "link": 13}]},
    ]
    ui["links"].append([13, 1, 0, 21, 0, "MODEL"])

    api = workflow_format.ui_to_api_workflow(ui, MODEL_CHAIN_INFO)

    # The loose display node can't affect the result; the wired one can, so it
    # stays and the caller's missing-node check still catches it.
    assert "20" not in api
    assert "21" in api
    assert workflow_format.disconnected_ui_types(ui) == {"Some Display Widget"}


def test_ui_to_api_resolves_kjnodes_set_and_get_nodes():
    ui = {
        "nodes": [
            {"id": 1, "type": "UNETLoader", "outputs": [{"name": "MODEL", "type": "MODEL", "links": [10]}],
             "widgets_values": ["unet.safetensors", "default"]},
            {"id": 2, "type": "SetNode", "inputs": [{"name": "MODEL", "type": "MODEL", "link": 10}],
             "widgets_values": ["base_model"]},
            {"id": 3, "type": "GetNode", "outputs": [{"name": "MODEL", "type": "MODEL", "links": [11]}],
             "widgets_values": ["base_model"]},
            {"id": 4, "type": "ModelSink", "inputs": [{"name": "model", "type": "MODEL", "link": 11}]},
        ],
        "links": [[10, 1, 0, 2, 0, "MODEL"], [11, 3, 0, 4, 0, "MODEL"]],
    }

    api = workflow_format.ui_to_api_workflow(ui, MODEL_CHAIN_INFO)

    assert set(api) == {"1", "4"}
    assert api["4"]["inputs"] == {"model": ["1", 0]}


SUBGRAPH_INFO = {
    **MODEL_CHAIN_INFO,
    "PrimitiveStringMultiline": {"input": {"required": {"value": ["STRING", {"multiline": True}]}}},
    "CLIPLoader": {"input": {"required": {"clip_name": [["clip.safetensors"], {}], "type": [["krea2"], {}]}}},
    "CLIPTextEncode": {"input": {"required": {"text": ["STRING", {"multiline": True}], "clip": ["CLIP"]}}},
    "PiDConditioning": {"input": {"required": {"positive": ["CONDITIONING"], "model": ["MODEL"]}}},
    "SaveImage": {"input": {"required": {"images": ["IMAGE"], "filename_prefix": ["STRING", {}]}}},
}

PID_SUBGRAPH_ID = "be65316b-d17b-4000-b677-2e10d7c0b036"


def _pid_subgraph():
    """Inside: CLIPLoader(1) + text from input 1 -> CLIPTextEncode(2);
    model from input 0 + 2 -> PiDConditioning(3); VAELoader(4) + 3 -> VAEDecode(5) -> output 0."""
    return {
        "id": PID_SUBGRAPH_ID,
        "name": "PiD",
        "inputs": [
            {"name": "model", "type": "MODEL", "linkIds": [101]},
            {"name": "text", "type": "STRING", "linkIds": [102]},
        ],
        "outputs": [{"name": "IMAGE", "type": "IMAGE", "linkIds": [106]}],
        "nodes": [
            {"id": 1, "type": "CLIPLoader", "outputs": [{"name": "CLIP", "type": "CLIP", "links": [103]}],
             "widgets_values": ["clip.safetensors", "krea2"]},
            {"id": 2, "type": "CLIPTextEncode",
             "inputs": [{"name": "clip", "type": "CLIP", "link": 103},
                        {"name": "text", "type": "STRING", "widget": {"name": "text"}, "link": 102}],
             "outputs": [{"name": "CONDITIONING", "type": "CONDITIONING", "links": [104]}],
             "widgets_values": [""]},
            {"id": 3, "type": "PiDConditioning",
             "inputs": [{"name": "positive", "type": "CONDITIONING", "link": 104},
                        {"name": "model", "type": "MODEL", "link": 101}],
             "outputs": [{"name": "LATENT", "type": "LATENT", "links": [105]}]},
            {"id": 4, "type": "VAELoader", "outputs": [{"name": "VAE", "type": "VAE", "links": [107]}],
             "widgets_values": ["pixel_space"]},
            {"id": 5, "type": "VAEDecode",
             "inputs": [{"name": "samples", "type": "LATENT", "link": 105},
                        {"name": "vae", "type": "VAE", "link": 107}],
             "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [106]}]},
        ],
        "links": [
            {"id": 101, "origin_id": -10, "origin_slot": 0, "target_id": 3, "target_slot": 1, "type": "MODEL"},
            {"id": 102, "origin_id": -10, "origin_slot": 1, "target_id": 2, "target_slot": 1, "type": "STRING"},
            {"id": 103, "origin_id": 1, "origin_slot": 0, "target_id": 2, "target_slot": 0, "type": "CLIP"},
            {"id": 104, "origin_id": 2, "origin_slot": 0, "target_id": 3, "target_slot": 0, "type": "CONDITIONING"},
            {"id": 105, "origin_id": 3, "origin_slot": 0, "target_id": 5, "target_slot": 0, "type": "LATENT"},
            {"id": 107, "origin_id": 4, "origin_slot": 0, "target_id": 5, "target_slot": 1, "type": "VAE"},
            {"id": 106, "origin_id": 5, "origin_slot": 0, "target_id": -20, "target_slot": 0, "type": "IMAGE"},
        ],
    }


def _pid_workflow(text_link=True, wrapper_mode=0):
    """UNETLoader(10) and PrimitiveStringMultiline(11) feed PiD wrapper(20) -> SaveImage(30)."""
    return {
        "nodes": [
            {"id": 10, "type": "UNETLoader", "outputs": [{"name": "MODEL", "type": "MODEL", "links": [1]}],
             "widgets_values": ["unet.safetensors", "default"]},
            {"id": 11, "type": "PrimitiveStringMultiline",
             "outputs": [{"name": "STRING", "type": "STRING", "links": [2] if text_link else []}],
             "widgets_values": ["a raw photo"]},
            {"id": 20, "type": PID_SUBGRAPH_ID, "mode": wrapper_mode,
             "inputs": [{"name": "model", "type": "MODEL", "link": 1},
                        {"label": "Pos Prompt", "name": "text", "type": "STRING", "widget": {"name": "text"},
                         "link": 2 if text_link else None}],
             "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [3]}],
             "widgets_values": ["typed on the wrapper"]},
            {"id": 30, "type": "SaveImage", "inputs": [{"name": "images", "type": "IMAGE", "link": 3}],
             "widgets_values": ["ComfyUI"]},
        ],
        "links": [
            [1, 10, 0, 20, 0, "MODEL"],
            *([[2, 11, 0, 20, 1, "STRING"]] if text_link else []),
            [3, 20, 0, 30, 0, "IMAGE"],
        ],
        "definitions": {"subgraphs": [_pid_subgraph()]},
    }


def test_ui_to_api_unpacks_subgraphs_into_their_real_nodes():
    ui = _pid_workflow()

    api = workflow_format.ui_to_api_workflow(ui, SUBGRAPH_INFO)

    # Same ids ComfyUI's own export gives: "<wrapper id>:<inner id>".
    assert set(api) == {"10", "11", "30", "20:1", "20:2", "20:3", "20:4", "20:5"}
    assert api["20:2"]["class_type"] == "CLIPTextEncode"
    assert api["20:2"]["inputs"] == {"clip": ["20:1", 0], "text": ["11", 0]}
    assert api["20:3"]["inputs"] == {"positive": ["20:2", 0], "model": ["10", 0]}
    assert api["20:4"]["inputs"] == {"vae_name": "pixel_space"}
    assert api["20:5"]["inputs"] == {"samples": ["20:3", 0], "vae": ["20:4", 0]}
    assert api["30"]["inputs"] == {"images": ["20:5", 0], "filename_prefix": "ComfyUI"}
    skeleton = workflow_format.ui_workflow_skeleton(ui)
    assert skeleton["20:3"]["class_type"] == "PiDConditioning"
    assert PID_SUBGRAPH_ID not in {n["class_type"] for n in skeleton.values()}


def test_ui_to_api_uses_the_wrapper_widget_when_a_subgraph_input_is_not_wired():
    ui = _pid_workflow(text_link=False)

    api = workflow_format.ui_to_api_workflow(ui, SUBGRAPH_INFO)

    assert api["20:2"]["inputs"]["text"] == "typed on the wrapper"


def test_ui_to_api_bypassed_subgraph_wrapper_passes_its_matching_input_through():
    ui = _pid_workflow()
    # Make the wrapper IMAGE -> IMAGE so a bypass has something to pass on.
    wrapper = next(n for n in ui["nodes"] if n["id"] == 20)
    wrapper["inputs"][0] = {"name": "image", "type": "IMAGE", "link": 1}
    ui["nodes"][0]["outputs"][0]["type"] = "IMAGE"
    wrapper["mode"] = 4

    api = workflow_format.ui_to_api_workflow(ui, SUBGRAPH_INFO)

    assert not any(key.startswith("20:") for key in api)
    assert api["30"]["inputs"]["images"] == ["10", 0]


def test_ui_to_api_unpacks_nested_subgraphs_with_full_paths():
    outer_id = "outer-sub"
    ui = _pid_workflow()
    wrapper = next(n for n in ui["nodes"] if n["id"] == 20)
    wrapper["type"] = outer_id
    # The outer subgraph just wraps the PiD subgraph as its node 7.
    ui["definitions"]["subgraphs"].append({
        "id": outer_id,
        "inputs": [{"name": "model", "type": "MODEL"}, {"name": "text", "type": "STRING"}],
        "outputs": [{"name": "IMAGE", "type": "IMAGE", "linkIds": [203]}],
        "nodes": [{
            "id": 7, "type": PID_SUBGRAPH_ID,
            "inputs": [{"name": "model", "type": "MODEL", "link": 201},
                       {"name": "text", "type": "STRING", "widget": {"name": "text"}, "link": 202}],
            "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [203]}],
        }],
        "links": [
            {"id": 201, "origin_id": -10, "origin_slot": 0, "target_id": 7, "target_slot": 0},
            {"id": 202, "origin_id": -10, "origin_slot": 1, "target_id": 7, "target_slot": 1},
            {"id": 203, "origin_id": 7, "origin_slot": 0, "target_id": -20, "target_slot": 0},
        ],
    })

    api = workflow_format.ui_to_api_workflow(ui, SUBGRAPH_INFO)

    assert api["20:7:2"]["inputs"]["text"] == ["11", 0]
    assert api["20:7:3"]["inputs"]["model"] == ["10", 0]
    assert api["30"]["inputs"]["images"] == ["20:7:5", 0]


def test_ui_to_api_rejects_a_subgraph_that_contains_itself():
    ui = _pid_workflow()
    sub = ui["definitions"]["subgraphs"][0]
    sub["nodes"].append({"id": 9, "type": PID_SUBGRAPH_ID})

    with pytest.raises(ValueError, match="contains itself"):
        workflow_format.ui_to_api_workflow(ui, SUBGRAPH_INFO)
