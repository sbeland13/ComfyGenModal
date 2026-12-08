from __future__ import annotations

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
