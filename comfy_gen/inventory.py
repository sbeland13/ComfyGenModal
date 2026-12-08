"""List every model on the Modal Volume without starting a worker.

`comfy-gen list` runs inside the Modal app, so each call boots a GPU container
and ComfyUI. This module reads the Volume through Modal's storage API instead:
no container starts and it costs nothing. It sees only the Volume, not models
baked into the worker image.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import modal
from modal.volume import FileEntryType

from comfy_gen import config

DEFAULT_VOLUME_NAME = "comfy-gen-comfyui"
MODELS_ROOT = "ComfyUI/models"
WORKER_MOUNT = "/runpod-volume"

# Keep in step with comfy_gen.modal_app.MODEL_EXTENSIONS (a test checks it).
# Not imported: modal_app builds the worker image at import time.
MODEL_EXTENSIONS = (".safetensors", ".gguf", ".ckpt", ".pth", ".pt", ".bin", ".onnx")


def _volume_name(explicit: str | None) -> str:
    if explicit:
        return explicit
    return config.load().get("modal_volume_name") or DEFAULT_VOLUME_NAME


def _file_row(folder: str, filename: str, entry: Any) -> dict[str, Any]:
    size = int(entry.size or 0)
    return {
        "filename": filename,
        "path": f"{WORKER_MOUNT}/{MODELS_ROOT}/{folder}/{filename}",
        "size_bytes": size,
        "size_mb": round(size / (1024 * 1024), 2),
        "modified_at": datetime.fromtimestamp(entry.mtime, tz=timezone.utc).isoformat(),
    }


def list_inventory(volume_name: str | None = None) -> dict[str, Any]:
    """Return the model files under ComfyUI/models on the Volume, by folder.

    Every top-level folder is listed, empty ones too. Files deeper down keep
    their subfolder in ``filename`` (``styles/ink.safetensors``), as ComfyUI
    shows them. Raises RuntimeError when the Volume itself does not exist.
    """
    name = _volume_name(volume_name)
    volume = modal.Volume.from_name(name)
    try:
        volume.hydrate()
    except modal.exception.NotFoundError as e:
        raise RuntimeError(f"Modal volume '{name}' not found: {e}") from e

    result: dict[str, Any] = {"ok": True, "volume": name, "root": MODELS_ROOT, "folders": {}}
    try:
        entries = volume.listdir(MODELS_ROOT, recursive=True)
    except modal.exception.NotFoundError:
        return result

    prefix = MODELS_ROOT + "/"
    folders: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        rel = entry.path.lstrip("/")
        if not rel.startswith(prefix):
            continue
        parts = rel[len(prefix):].split("/")
        folder = parts[0]
        if not folder:
            continue
        if entry.type == FileEntryType.DIRECTORY:
            if len(parts) == 1:
                folders.setdefault(folder, [])
            continue
        if entry.type != FileEntryType.FILE or len(parts) < 2:
            continue
        filename = "/".join(parts[1:])
        if not filename.lower().endswith(MODEL_EXTENSIONS):
            continue
        folders.setdefault(folder, []).append(_file_row(folder, filename, entry))

    result["folders"] = {
        folder: sorted(files, key=lambda f: f["filename"].lower())
        for folder, files in sorted(folders.items())
    }
    return result
