"""Workflow format detection and conversion helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


PRIMITIVE_WIDGET_TYPES = {
    "BOOLEAN",
    "COMBO",
    "FLOAT",
    "INT",
    "STRING",
}

CONTROL_AFTER_GENERATE_VALUES = {
    "fixed",
    "increment",
    "decrement",
    "randomize",
}

OMITTED_UI_NODE_TYPES = {
    "MarkdownNote",
    "PrimitiveInt",
    "PrimitiveNode",
    "Reroute",
}

_UNRESOLVED = object()


def is_api_workflow(workflow: Any) -> bool:
    """Return True for ComfyUI API-format, node-id-keyed workflows."""
    return (
        isinstance(workflow, dict)
        and not isinstance(workflow.get("nodes"), list)
        and any(isinstance(node, dict) and "class_type" in node for node in workflow.values())
    )


def is_ui_workflow(workflow: Any) -> bool:
    """Return True for ComfyUI UI-format workflows."""
    return isinstance(workflow, dict) and isinstance(workflow.get("nodes"), list)


def workflow_format(workflow: Any) -> str:
    if is_api_workflow(workflow):
        return "api"
    if is_ui_workflow(workflow):
        return "ui"
    return "unknown"


def detect_file_inputs(workflow: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Find local file inputs in API or UI workflows.

    Returns a mapping keyed by node id, matching the worker's `file_inputs`
    contract.
    """
    fmt = workflow_format(workflow)
    if fmt == "api":
        return _detect_api_file_inputs(workflow)
    if fmt == "ui":
        return _detect_ui_file_inputs(workflow)
    return {}


def _detect_api_file_inputs(workflow: dict[str, Any]) -> dict[str, dict[str, str]]:
    file_inputs: dict[str, dict[str, str]] = {}
    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            continue
        class_type = node.get("class_type", "")
        field = _file_input_field(class_type)
        if not field:
            continue
        value = node.get("inputs", {}).get(field, "")
        if isinstance(value, str) and value and os.path.isfile(value):
            file_inputs[str(node_id)] = {
                "field": field,
                "local_path": value,
                "filename": Path(value).name,
            }
    return file_inputs


def _detect_ui_file_inputs(workflow: dict[str, Any]) -> dict[str, dict[str, str]]:
    file_inputs: dict[str, dict[str, str]] = {}
    for node in workflow.get("nodes", []):
        if not isinstance(node, dict):
            continue
        class_type = str(node.get("type") or "")
        field = _file_input_field(class_type)
        if not field:
            continue
        values = _widget_values(node)
        value = values.get(field)
        if value is None and isinstance(node.get("widgets_values"), list) and node["widgets_values"]:
            value = node["widgets_values"][0]
        if isinstance(value, str) and value and os.path.isfile(value):
            file_inputs[str(node.get("id"))] = {
                "field": field,
                "local_path": value,
                "filename": Path(value).name,
            }
    return file_inputs


def _file_input_field(class_type: str) -> str | None:
    if class_type == "LoadImage":
        return "image"
    if class_type in ("VHS_LoadVideo", "LoadVideo"):
        return "video"
    return None


def _widget_values(node: dict[str, Any]) -> dict[str, Any]:
    raw = node.get("widgets_values")
    if isinstance(raw, dict):
        return raw
    values: dict[str, Any] = {}
    widgets = node.get("widgets")
    if isinstance(widgets, list) and isinstance(raw, list):
        for widget, value in zip(widgets, raw):
            if isinstance(widget, dict) and isinstance(widget.get("name"), str):
                values[widget["name"]] = value
    return values


def ui_workflow_skeleton(workflow: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return a class_type-only API workflow for custom-node preinstall."""
    api: dict[str, dict[str, Any]] = {}
    subgraphs = _subgraph_definitions(workflow)
    for node in workflow.get("nodes", []):
        if not isinstance(node, dict):
            continue
        node_id = node.get("id")
        class_type = node.get("type")
        if node_id is None or not class_type:
            continue
        if _is_omitted_ui_node(node, subgraphs):
            continue
        api[str(node_id)] = {"class_type": str(class_type), "inputs": {}}
    return api


def ui_to_api_workflow(
    workflow: dict[str, Any],
    object_info: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Convert a ComfyUI UI workflow into API format.

    The conversion uses live ComfyUI `object_info` to map widget values to input
    names, which is why this runs inside the Modal worker after ComfyUI starts.
    """
    if not is_ui_workflow(workflow):
        raise ValueError("Workflow is not ComfyUI UI format")

    node_by_id = _nodes_by_id(workflow.get("nodes", []))
    link_map = _build_link_map(workflow.get("links", []))
    subgraphs = _subgraph_definitions(workflow)
    api: dict[str, dict[str, Any]] = {}

    for node in workflow.get("nodes", []):
        if not isinstance(node, dict):
            continue
        node_id = node.get("id")
        class_type = node.get("type")
        if node_id is None or not class_type:
            continue

        node_id_str = str(node_id)
        class_type_str = str(class_type)
        if _is_omitted_ui_node(node, subgraphs):
            continue

        inputs: dict[str, Any] = {}

        for ui_input in node.get("inputs", []) or []:
            if not isinstance(ui_input, dict):
                continue
            name = ui_input.get("name")
            link_id = ui_input.get("link")
            if not isinstance(name, str) or link_id in (None, -1):
                continue
            source = _resolve_ui_link(str(link_id), node_by_id, link_map, subgraphs, set())
            if source is not _UNRESOLVED:
                inputs[name] = source

        _apply_widget_inputs(inputs, node, object_info.get(class_type_str, {}))

        api_node: dict[str, Any] = {
            "inputs": inputs,
            "class_type": class_type_str,
        }
        title = node.get("title")
        if isinstance(title, str) and title:
            api_node["_meta"] = {"title": title}
        api[node_id_str] = api_node

    if not api:
        raise ValueError("UI workflow did not contain any convertible nodes")
    return api


def _nodes_by_id(nodes: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(nodes, list):
        return {}
    return {
        str(node["id"]): node
        for node in nodes
        if isinstance(node, dict) and node.get("id") is not None
    }


def _subgraph_definitions(workflow: dict[str, Any]) -> dict[str, dict[str, Any]]:
    definitions = workflow.get("definitions", {})
    if not isinstance(definitions, dict):
        return {}
    subgraphs = definitions.get("subgraphs", [])
    if not isinstance(subgraphs, list):
        return {}
    return {
        str(subgraph["id"]): subgraph
        for subgraph in subgraphs
        if isinstance(subgraph, dict) and subgraph.get("id")
    }


def _is_omitted_ui_node(node: dict[str, Any], subgraphs: dict[str, dict[str, Any]]) -> bool:
    class_type = str(node.get("type") or "")
    return class_type in OMITTED_UI_NODE_TYPES or class_type in subgraphs


def _build_link_map(links: Any) -> dict[str, list[Any]]:
    link_map: dict[str, list[Any]] = {}
    if not isinstance(links, list):
        return link_map
    for link in links:
        if isinstance(link, list) and len(link) >= 3:
            link_id, origin_id, origin_slot = link[0], link[1], link[2]
        elif isinstance(link, dict):
            link_id = link.get("id")
            origin_id = link.get("origin_id")
            origin_slot = link.get("origin_slot")
        else:
            continue
        if link_id is None or origin_id is None or origin_slot is None:
            continue
        link_map[str(link_id)] = [str(origin_id), int(origin_slot)]
    return link_map


def _resolve_ui_link(
    link_id: str,
    node_by_id: dict[str, dict[str, Any]],
    link_map: dict[str, list[Any]],
    subgraphs: dict[str, dict[str, Any]],
    seen: set[tuple[int, str]],
) -> Any:
    key = (id(link_map), str(link_id))
    if key in seen:
        return _UNRESOLVED
    source = link_map.get(str(link_id))
    if not source:
        return _UNRESOLVED

    seen = set(seen)
    seen.add(key)
    return _resolve_ui_node_output(source[0], int(source[1]), node_by_id, link_map, subgraphs, seen)


def _resolve_ui_node_output(
    node_id: str,
    output_slot: int,
    node_by_id: dict[str, dict[str, Any]],
    link_map: dict[str, list[Any]],
    subgraphs: dict[str, dict[str, Any]],
    seen: set[tuple[int, str]],
) -> Any:
    node = node_by_id.get(str(node_id))
    if not node:
        return [str(node_id), int(output_slot)]

    class_type = str(node.get("type") or "")
    if class_type == "Reroute":
        input_link = _first_input_link(node)
        if input_link is None:
            return _UNRESOLVED
        return _resolve_ui_link(str(input_link), node_by_id, link_map, subgraphs, seen)

    primitive_value = _primitive_node_value(node)
    if primitive_value is not _UNRESOLVED:
        return primitive_value

    converted_value = _known_literal_node_output(node, output_slot, node_by_id, link_map, subgraphs, seen)
    if converted_value is not _UNRESOLVED:
        return converted_value

    subgraph = subgraphs.get(class_type)
    if subgraph:
        return _resolve_subgraph_output(node, subgraph, output_slot, subgraphs, seen)

    return [str(node_id), int(output_slot)]


def _first_input_link(node: dict[str, Any], name: str | None = None) -> Any:
    for ui_input in node.get("inputs", []) or []:
        if not isinstance(ui_input, dict):
            continue
        if name is not None and ui_input.get("name") != name:
            continue
        link_id = ui_input.get("link")
        if link_id not in (None, -1):
            return link_id
    return None


def _primitive_node_value(node: dict[str, Any]) -> Any:
    if str(node.get("type") or "") not in {"PrimitiveInt", "PrimitiveNode"}:
        return _UNRESOLVED

    raw_values = node.get("widgets_values")
    if isinstance(raw_values, list) and raw_values:
        return raw_values[0]
    if isinstance(raw_values, dict):
        return raw_values.get("value", _UNRESOLVED)
    return _UNRESOLVED


def _known_literal_node_output(
    node: dict[str, Any],
    output_slot: int,
    node_by_id: dict[str, dict[str, Any]],
    link_map: dict[str, list[Any]],
    subgraphs: dict[str, dict[str, Any]],
    seen: set[tuple[int, str]],
) -> Any:
    if str(node.get("type") or "") != "FL_IntToFloat" or output_slot != 0:
        return _UNRESOLVED

    input_link = _first_input_link(node, "int_value")
    if input_link is None:
        return _UNRESOLVED
    value = _resolve_ui_link(str(input_link), node_by_id, link_map, subgraphs, seen)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _UNRESOLVED
    return float(value)


def _resolve_subgraph_output(
    wrapper_node: dict[str, Any],
    subgraph: dict[str, Any],
    output_slot: int,
    subgraphs: dict[str, dict[str, Any]],
    seen: set[tuple[int, str]],
) -> Any:
    output_info = _subgraph_output_info(subgraph, output_slot)
    link_ids = _subgraph_output_link_ids(subgraph, output_slot)
    subgraph_node_by_id = _nodes_by_id(subgraph.get("nodes", []))
    subgraph_link_map = _build_link_map(subgraph.get("links", []))

    for link_id in link_ids:
        source = _resolve_ui_link(str(link_id), subgraph_node_by_id, subgraph_link_map, subgraphs, seen)
        if source is not _UNRESOLVED and not _is_api_link(source):
            return _cast_subgraph_output_value(source, output_info)

    proxy_value = _subgraph_proxy_widget_value(wrapper_node, subgraph)
    if proxy_value is not _UNRESOLVED:
        return _cast_subgraph_output_value(proxy_value, output_info)
    return _UNRESOLVED


def _subgraph_output_info(subgraph: dict[str, Any], output_slot: int) -> dict[str, Any]:
    outputs = subgraph.get("outputs", [])
    if isinstance(outputs, list) and 0 <= output_slot < len(outputs) and isinstance(outputs[output_slot], dict):
        return outputs[output_slot]
    return {}


def _subgraph_output_link_ids(subgraph: dict[str, Any], output_slot: int) -> list[Any]:
    output_info = _subgraph_output_info(subgraph, output_slot)
    link_ids = output_info.get("linkIds")
    if isinstance(link_ids, list) and link_ids:
        return link_ids

    found: list[Any] = []
    for link in subgraph.get("links", []) or []:
        if not isinstance(link, dict):
            continue
        if str(link.get("target_id")) == "-20" and link.get("target_slot") == output_slot:
            found.append(link.get("id"))
    return [link_id for link_id in found if link_id is not None]


def _subgraph_proxy_widget_value(wrapper_node: dict[str, Any], subgraph: dict[str, Any]) -> Any:
    properties = wrapper_node.get("properties", {})
    proxy_widgets = properties.get("proxyWidgets") if isinstance(properties, dict) else None
    if not isinstance(proxy_widgets, list) or len(proxy_widgets) != 1:
        return _UNRESOLVED
    proxy = proxy_widgets[0]
    if not isinstance(proxy, list) or not proxy:
        return _UNRESOLVED
    subgraph_node = _nodes_by_id(subgraph.get("nodes", [])).get(str(proxy[0]))
    if not subgraph_node:
        return _UNRESOLVED
    return _primitive_node_value(subgraph_node)


def _cast_subgraph_output_value(value: Any, output_info: dict[str, Any]) -> Any:
    output_type = f"{output_info.get('type') or ''} {output_info.get('name') or ''}".upper()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    if "FLOAT" in output_type:
        return float(value)
    if "INT" in output_type:
        return int(value)
    return value


def _is_api_link(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], str)
        and isinstance(value[1], int)
    )


def _apply_widget_inputs(inputs: dict[str, Any], node: dict[str, Any], class_info: dict[str, Any]) -> None:
    _apply_rgthree_power_loras(inputs, node)

    values_by_name = _widget_values(node)
    connected_names = set(inputs)
    candidates = _input_candidates(class_info, connected_names)

    if values_by_name:
        for name, _spec in candidates:
            if name in values_by_name:
                inputs[name] = values_by_name[name]
        return

    raw_values = node.get("widgets_values")
    if not isinstance(raw_values, list):
        return

    values = list(raw_values)
    all_candidates = _input_candidates(class_info, set())
    unconnected_candidates = _input_candidates(class_info, connected_names)
    unconnected_widget_count = sum(1 for _name, spec in unconnected_candidates if _is_widget_input(spec))
    candidates = unconnected_candidates if len(values) <= unconnected_widget_count else all_candidates
    value_index = 0
    previous_name = ""
    for name, spec in candidates:
        if value_index >= len(values):
            break
        if not _is_widget_input(spec):
            continue

        value = values[value_index]
        if (
            previous_name.endswith("seed")
            and name != "control_after_generate"
            and isinstance(value, str)
            and value in CONTROL_AFTER_GENERATE_VALUES
        ):
            value_index += 1
            if value_index >= len(values):
                break
            value = values[value_index]

        if name not in connected_names:
            inputs[name] = value
        previous_name = name
        value_index += 1


def _apply_rgthree_power_loras(inputs: dict[str, Any], node: dict[str, Any]) -> None:
    """Convert rgthree's dynamic LoRA widget list into API prompt inputs."""
    class_type = str(node.get("type") or node.get("class_type") or "")
    if class_type != "Power Lora Loader (rgthree)":
        return

    raw_values = node.get("widgets_values")
    if not isinstance(raw_values, list):
        return

    lora_index = 1
    for value in raw_values:
        if not isinstance(value, dict):
            continue
        if "lora" not in value or "strength" not in value:
            continue

        lora_input = {
            "on": bool(value.get("on", True)),
            "lora": value.get("lora"),
            "strength": value.get("strength", 1.0),
        }
        if "strengthTwo" in value:
            lora_input["strengthTwo"] = value.get("strengthTwo")
        inputs[f"lora_{lora_index}"] = lora_input
        lora_index += 1


def _input_candidates(class_info: dict[str, Any], connected_names: set[str]) -> list[tuple[str, Any]]:
    input_info = class_info.get("input", {}) if isinstance(class_info, dict) else {}
    candidates: list[tuple[str, Any]] = []
    for section in ("required", "optional"):
        fields = input_info.get(section, {})
        if not isinstance(fields, dict):
            continue
        for name, spec in fields.items():
            if name not in connected_names:
                candidates.append((name, spec))
    return candidates


def _is_widget_input(spec: Any) -> bool:
    if not isinstance(spec, list) or not spec:
        return False
    input_type = spec[0]
    if isinstance(input_type, list):
        return True
    if not isinstance(input_type, str):
        return False
    return input_type.upper() in PRIMITIVE_WIDGET_TYPES
