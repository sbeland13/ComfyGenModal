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

# Nodes that only exist in the ComfyUI editor. ComfyUI's own API export never
# sends them: notes and labels carry no data, group/bypass controllers act on
# the editor, Reroute and KJNodes Set/Get nodes are wiring that resolves to the
# real source, and Primitive nodes are inlined as literal values.
OMITTED_UI_NODE_TYPES = {
    "Note",
    "MarkdownNote",
    "Note Plus (mtb)",
    "PrimitiveInt",
    "PrimitiveNode",
    "Reroute",
    "Reroute (rgthree)",
    "SetNode",
    "GetNode",
    "Label (rgthree)",
    "Bookmark (rgthree)",
    "Fast Groups Bypasser (rgthree)",
    "Fast Groups Muter (rgthree)",
    "Fast Bypasser (rgthree)",
    "Fast Muter (rgthree)",
    "Fast Actions Button (rgthree)",
    "Node Collector (rgthree)",
}

# Wiring nodes whose output is just their (first) input.
_PASS_THROUGH_UI_NODE_TYPES = {"Reroute", "Reroute (rgthree)", "SetNode"}

# LiteGraph node modes: 0 = always, 2 = never (muted), 4 = bypass.
UI_MODE_MUTED = 2
UI_MODE_BYPASSED = 4

# Inside a subgraph definition, links into it start at this pseudo node.
_SUBGRAPH_INPUT_NODE_ID = "-10"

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


class _Scope:
    """One graph level: the top workflow, or one instance of a subgraph.

    Nodes inside a subgraph get the API id "<wrapper id>:<inner id>" (nested
    subgraphs chain further), the same ids ComfyUI's own export produces.
    """

    def __init__(
        self,
        nodes: Any,
        links: Any,
        *,
        prefix: str = "",
        wrapper: dict[str, Any] | None = None,
        parent: _Scope | None = None,
        subgraph: dict[str, Any] | None = None,
        path: tuple[str, ...] = (),
    ) -> None:
        self.node_list = [node for node in nodes if isinstance(node, dict)] if isinstance(nodes, list) else []
        self.nodes = _nodes_by_id(self.node_list)
        self.link_map = _build_link_map(links)
        self.prefix = prefix
        self.wrapper = wrapper
        self.parent = parent
        self.subgraph = subgraph
        self.path = path

    @classmethod
    def top(cls, workflow: dict[str, Any]) -> _Scope:
        return cls(workflow.get("nodes", []), workflow.get("links", []))

    def api_id(self, node_id: Any) -> str:
        return f"{self.prefix}{node_id}"

    def enter(self, wrapper: dict[str, Any], subgraph: dict[str, Any]) -> _Scope:
        subgraph_id = str(subgraph.get("id"))
        if subgraph_id in self.path:
            raise ValueError(f"Subgraph {subgraph.get('name') or subgraph_id} contains itself")
        return _Scope(
            subgraph.get("nodes", []),
            subgraph.get("links", []),
            prefix=f"{self.prefix}{wrapper.get('id')}:",
            wrapper=wrapper,
            parent=self,
            subgraph=subgraph,
            path=(*self.path, subgraph_id),
        )


def _is_inactive(node: dict[str, Any]) -> bool:
    return node.get("mode") in (UI_MODE_MUTED, UI_MODE_BYPASSED)


def _is_disconnected(node: dict[str, Any]) -> bool:
    for ui_input in node.get("inputs", []) or []:
        if isinstance(ui_input, dict) and ui_input.get("link") not in (None, -1):
            return False
    for ui_output in node.get("outputs", []) or []:
        if isinstance(ui_output, dict) and ui_output.get("links"):
            return False
    return True


def _walk_executable(
    scope: _Scope,
    subgraphs: dict[str, dict[str, Any]],
):
    """Yield (scope, node) for each node ComfyUI would run, subgraphs unpacked."""
    for node in scope.node_list:
        if node.get("id") is None or not node.get("type"):
            continue
        if _is_inactive(node):
            continue
        class_type = str(node["type"])
        subgraph = subgraphs.get(class_type)
        if subgraph is not None:
            yield from _walk_executable(scope.enter(node, subgraph), subgraphs)
            continue
        if class_type in OMITTED_UI_NODE_TYPES:
            continue
        # Nodes that fold into a constant (e.g. FL_IntToFloat fed by a
        # primitive) are inlined into their consumers instead.
        if _known_literal_node_output(scope, node, 0, subgraphs, set()) is not _UNRESOLVED:
            continue
        yield scope, node


def iter_executable_ui_nodes(workflow: dict[str, Any]):
    """Yield (api_id, node) for every node ComfyUI would run.

    Skips editor-only, muted and bypassed nodes, and unpacks subgraphs into
    their inner nodes.
    """
    subgraphs = _subgraph_definitions(workflow)
    for scope, node in _walk_executable(_Scope.top(workflow), subgraphs):
        yield scope.api_id(node["id"]), node


def iter_all_ui_nodes(workflow: dict[str, Any]):
    """Yield every node dict, top level and inside subgraph definitions."""
    for node in workflow.get("nodes", []) or []:
        if isinstance(node, dict):
            yield node
    for subgraph in _subgraph_definitions(workflow).values():
        for node in subgraph.get("nodes", []) or []:
            if isinstance(node, dict):
                yield node


def disconnected_ui_types(workflow: dict[str, Any]) -> set[str]:
    """Node types whose every instance is wired to nothing.

    Such nodes can't change the result, so an unknown one (a display or
    editor-helper node from some custom pack) is skipped rather than failing
    the whole conversion.
    """
    connected: set[str] = set()
    loose: set[str] = set()
    for _api_id, node in iter_executable_ui_nodes(workflow):
        (loose if _is_disconnected(node) else connected).add(str(node["type"]))
    return loose - connected


def ui_workflow_skeleton(workflow: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return a class_type-only API workflow for custom-node preinstall."""
    return {
        api_id: {"class_type": str(node["type"]), "inputs": {}}
        for api_id, node in iter_executable_ui_nodes(workflow)
    }


def ui_to_api_workflow(
    workflow: dict[str, Any],
    object_info: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Convert a ComfyUI UI workflow into API format.

    The conversion uses live ComfyUI `object_info` to map widget values to input
    names, which is why this runs inside the Modal worker after ComfyUI starts.
    It follows ComfyUI's own API export: editor-only and muted nodes are left
    out, a bypassed node hands its matching input straight through, and
    subgraphs are unpacked into their real nodes.
    """
    if not is_ui_workflow(workflow):
        raise ValueError("Workflow is not ComfyUI UI format")

    subgraphs = _subgraph_definitions(workflow)
    api: dict[str, dict[str, Any]] = {}

    for scope, node in _walk_executable(_Scope.top(workflow), subgraphs):
        class_type = str(node["type"])
        if object_info and class_type not in object_info and _is_disconnected(node):
            continue

        inputs: dict[str, Any] = {}
        for ui_input in node.get("inputs", []) or []:
            if not isinstance(ui_input, dict):
                continue
            name = ui_input.get("name")
            link_id = ui_input.get("link")
            if not isinstance(name, str) or link_id in (None, -1):
                continue
            source = _resolve_link(scope, link_id, subgraphs, set())
            if source is not _UNRESOLVED:
                inputs[name] = source

        _apply_widget_inputs(inputs, node, object_info.get(class_type, {}))

        api_node: dict[str, Any] = {
            "inputs": inputs,
            "class_type": class_type,
        }
        title = node.get("title")
        if isinstance(title, str) and title:
            api_node["_meta"] = {"title": title}
        api[scope.api_id(node["id"])] = api_node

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


def _resolve_link(
    scope: _Scope,
    link_id: Any,
    subgraphs: dict[str, dict[str, Any]],
    seen: set[tuple[str, str, int]],
) -> Any:
    source = scope.link_map.get(str(link_id))
    if not source:
        return _UNRESOLVED
    return _resolve_node_output(scope, source[0], int(source[1]), subgraphs, seen)


def _resolve_node_output(
    scope: _Scope,
    node_id: Any,
    output_slot: int,
    subgraphs: dict[str, dict[str, Any]],
    seen: set[tuple[str, str, int]],
) -> Any:
    key = (scope.prefix, str(node_id), int(output_slot))
    if key in seen:
        return _UNRESOLVED
    seen = seen | {key}

    if str(node_id) == _SUBGRAPH_INPUT_NODE_ID:
        return _resolve_subgraph_input(scope, output_slot, subgraphs, seen)

    node = scope.nodes.get(str(node_id))
    if not node:
        return [scope.api_id(node_id), int(output_slot)]
    if node.get("mode") == UI_MODE_MUTED:
        return _UNRESOLVED
    if node.get("mode") == UI_MODE_BYPASSED:
        return _resolve_bypassed_output(scope, node, output_slot, subgraphs, seen)

    class_type = str(node.get("type") or "")
    if class_type in _PASS_THROUGH_UI_NODE_TYPES:
        input_link = _first_input_link(node)
        if input_link is None:
            return _UNRESOLVED
        return _resolve_link(scope, input_link, subgraphs, seen)
    if class_type == "GetNode":
        return _resolve_get_node(scope, node, subgraphs, seen)

    primitive_value = _primitive_node_value(node)
    if primitive_value is not _UNRESOLVED:
        return primitive_value

    converted_value = _known_literal_node_output(scope, node, output_slot, subgraphs, seen)
    if converted_value is not _UNRESOLVED:
        return converted_value

    subgraph = subgraphs.get(class_type)
    if subgraph:
        return _resolve_subgraph_output(scope.enter(node, subgraph), node, subgraph, output_slot, subgraphs, seen)

    if class_type in OMITTED_UI_NODE_TYPES:
        return _UNRESOLVED
    return [scope.api_id(node_id), int(output_slot)]


def _types_match(output_type: Any, input_type: Any) -> bool:
    if not output_type or not input_type:
        return True
    if output_type == "*" or input_type == "*":
        return True
    return bool(set(str(output_type).split(",")) & set(str(input_type).split(",")))


def _resolve_bypassed_output(
    scope: _Scope,
    node: dict[str, Any],
    output_slot: int,
    subgraphs: dict[str, dict[str, Any]],
    seen: set[tuple[str, str, int]],
) -> Any:
    """A bypassed node passes on its first linked input of the output's type,
    trying the input in the same position first (ComfyUI's own rule)."""
    outputs = node.get("outputs", []) or []
    output = outputs[output_slot] if 0 <= output_slot < len(outputs) else None
    output_type = output.get("type") if isinstance(output, dict) else None
    inputs = node.get("inputs", []) or []
    for index in (output_slot, *range(len(inputs))):
        if not 0 <= index < len(inputs) or not isinstance(inputs[index], dict):
            continue
        link_id = inputs[index].get("link")
        if link_id in (None, -1):
            continue
        if _types_match(output_type, inputs[index].get("type")):
            return _resolve_link(scope, link_id, subgraphs, seen)
    return _UNRESOLVED


def _first_widget_value(node: dict[str, Any]) -> Any:
    values = node.get("widgets_values")
    if isinstance(values, list) and values:
        return values[0]
    return None


def _resolve_get_node(
    scope: _Scope,
    node: dict[str, Any],
    subgraphs: dict[str, dict[str, Any]],
    seen: set[tuple[str, str, int]],
) -> Any:
    """KJNodes GetNode reads the SetNode that shares its name."""
    name = _first_widget_value(node)
    current: _Scope | None = scope
    while current is not None:
        for candidate in current.node_list:
            if str(candidate.get("type") or "") != "SetNode" or _first_widget_value(candidate) != name:
                continue
            input_link = _first_input_link(candidate)
            if input_link is None:
                return _UNRESOLVED
            return _resolve_link(current, input_link, subgraphs, seen)
        current = current.parent
    return _UNRESOLVED


def _resolve_subgraph_input(
    scope: _Scope,
    input_slot: int,
    subgraphs: dict[str, dict[str, Any]],
    seen: set[tuple[str, str, int]],
) -> Any:
    """Follow subgraph input `input_slot` out to what feeds the wrapper node."""
    wrapper, parent, subgraph = scope.wrapper, scope.parent, scope.subgraph
    if wrapper is None or parent is None or subgraph is None:
        return _UNRESOLVED

    sub_inputs = subgraph.get("inputs", []) or []
    sub_input = sub_inputs[input_slot] if 0 <= input_slot < len(sub_inputs) else None
    name = sub_input.get("name") if isinstance(sub_input, dict) else None
    wrapper_inputs = [item for item in wrapper.get("inputs", []) or [] if isinstance(item, dict)]
    ui_input = next((item for item in wrapper_inputs if name is not None and item.get("name") == name), None)
    if ui_input is None and 0 <= input_slot < len(wrapper_inputs):
        ui_input = wrapper_inputs[input_slot]
    if ui_input is None:
        return _UNRESOLVED

    link_id = ui_input.get("link")
    if link_id not in (None, -1):
        return _resolve_link(parent, link_id, subgraphs, seen)

    # Not wired: a promoted widget on the wrapper holds the value. Wrapper
    # widget values follow the order of its widget-backed inputs.
    if isinstance(ui_input.get("widget"), dict):
        widget_inputs = [item for item in wrapper_inputs if isinstance(item.get("widget"), dict)]
        index = next(i for i, item in enumerate(widget_inputs) if item is ui_input)
        values = wrapper.get("widgets_values")
        if isinstance(values, list) and index < len(values):
            return values[index]
    return _UNRESOLVED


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
    scope: _Scope,
    node: dict[str, Any],
    output_slot: int,
    subgraphs: dict[str, dict[str, Any]],
    seen: set[tuple[str, str, int]],
) -> Any:
    if str(node.get("type") or "") != "FL_IntToFloat" or output_slot != 0:
        return _UNRESOLVED

    input_link = _first_input_link(node, "int_value")
    if input_link is None:
        return _UNRESOLVED
    value = _resolve_link(scope, input_link, subgraphs, seen)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _UNRESOLVED
    return float(value)


def _resolve_subgraph_output(
    inner: _Scope,
    wrapper_node: dict[str, Any],
    subgraph: dict[str, Any],
    output_slot: int,
    subgraphs: dict[str, dict[str, Any]],
    seen: set[tuple[str, str, int]],
) -> Any:
    output_info = _subgraph_output_info(subgraph, output_slot)
    for link_id in _subgraph_output_link_ids(subgraph, output_slot):
        source = _resolve_link(inner, link_id, subgraphs, seen)
        if source is _UNRESOLVED:
            continue
        if _is_api_link(source):
            return source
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
