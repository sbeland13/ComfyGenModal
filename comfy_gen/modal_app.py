"""Modal deployment for the ComfyGen ComfyUI runner."""

from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import types
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import modal


APP_NAME = os.environ.get("COMFY_GEN_MODAL_APP_NAME", "comfy-gen")
VOLUME_NAME = os.environ.get("COMFY_GEN_MODAL_VOLUME_NAME", "comfy-gen-comfyui")
SECRET_NAME = os.environ.get("COMFY_GEN_MODAL_SECRET_NAME", "comfy-gen-storage")
JOBS_NAME = os.environ.get("COMFY_GEN_MODAL_JOBS_NAME", "comfy-gen-jobs")
GPU_TYPE = os.environ.get("COMFY_GEN_MODAL_GPU", "RTX-PRO-6000")
# `comfy-gen prepare` only installs nodes/models and converts workflows, so it
# runs on a small GPU; ComfyUI still needs one to start.
PREPARE_GPU_TYPE = os.environ.get("COMFY_GEN_MODAL_PREPARE_GPU", "L4")
PREPARE_FUNCTION_NAME = "prepare_job"
SINGLE_USE_CONTAINERS = os.environ.get("COMFY_GEN_MODAL_SINGLE_USE_CONTAINERS", "false").lower() not in ("0", "false", "no")
MAX_CONTAINERS = int(os.environ.get("COMFY_GEN_MODAL_MAX_CONTAINERS", "3"))
SCALEDOWN_WINDOW = int(os.environ.get("COMFY_GEN_MODAL_SCALEDOWN_WINDOW", "60"))
DOWNLOAD_TIMEOUT = int(os.environ.get("COMFY_GEN_DOWNLOAD_TIMEOUT", "3600"))
FUNCTION_TIMEOUT = int(os.environ.get("COMFY_GEN_MODAL_FUNCTION_TIMEOUT", "7200"))
COMFYUI_STARTUP_TIMEOUT = int(os.environ.get("COMFY_GEN_COMFYUI_STARTUP_TIMEOUT", "600"))

BASE_IMAGE = os.environ.get("COMFY_GEN_BASE_IMAGE", "hearmeman/comfyui-serverless:v17")
HANDLER_REPO = os.environ.get(
    "COMFY_GEN_HANDLER_REPO",
    "https://github.com/Hearmeman24/remote-comfy-gen-handler.git",
)
HANDLER_REF = os.environ.get("COMFY_GEN_HANDLER_REF", "main")

COMFYUI_DIR = Path(os.environ.get("COMFYUI_DIR", "/ComfyUI"))
VOLUME_MOUNT = Path("/runpod-volume")
VOLUME_COMFYUI = VOLUME_MOUNT / "ComfyUI"
VOLUME_MODELS = VOLUME_COMFYUI / "models"
VOLUME_CUSTOM_NODES = VOLUME_COMFYUI / "custom_nodes"
HANDLER_DIR = Path("/opt/remote-comfy-gen-handler")
COMFY_LOG = Path("/tmp/comfyui_startup.log")
COMFYUI_PORT = int(os.environ.get("COMFYUI_PORT", "8188"))
COMFY_HOST = f"127.0.0.1:{COMFYUI_PORT}"


def _local_worker_version() -> str:
    try:
        return importlib.metadata.version("comfy-gen")
    except importlib.metadata.PackageNotFoundError:
        pass

    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if pyproject.exists():
        for line in pyproject.read_text(errors="ignore").splitlines():
            line = line.strip()
            if line.startswith("version"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return "0.0.0"


WORKER_VERSION = os.environ.get("COMFY_GEN_WORKER_VERSION") or _local_worker_version()


app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
job_state = modal.Dict.from_name(JOBS_NAME, create_if_missing=True)

image = (
    modal.Image.from_registry(BASE_IMAGE)
    .entrypoint([])
    .run_commands(
        (
            f"if [ -d {COMFYUI_DIR}/.git ]; then "
            f"cd {COMFYUI_DIR} && git fetch --depth 1 origin master && git reset --hard origin/master; "
            f"else mv {COMFYUI_DIR} {COMFYUI_DIR}.baked && "
            f"git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git {COMFYUI_DIR} && "
            f"if [ -d {COMFYUI_DIR}.baked/custom_nodes ]; then "
            f"mkdir -p {COMFYUI_DIR}/custom_nodes && cp -a {COMFYUI_DIR}.baked/custom_nodes/. {COMFYUI_DIR}/custom_nodes/; "
            f"fi; fi"
        ),
        f"python3 -m pip install -r {COMFYUI_DIR}/requirements.txt",
        f"rm -rf {HANDLER_DIR}",
        f"git clone --depth 1 --branch {HANDLER_REF} {HANDLER_REPO} {HANDLER_DIR}",
        f"python3 -m pip install -r {HANDLER_DIR}/requirements.txt",
        "python3 -m pip install 'modal>=1.2.6'",
    )
    .env(
        {
            "COMFY_HOST": COMFY_HOST,
            "COMFYUI_DIR": str(COMFYUI_DIR),
            "COMFYUI_PORT": str(COMFYUI_PORT),
            "COMFY_GEN_WORKER_VERSION": WORKER_VERSION,
            "PIP_CACHE_DIR": str(VOLUME_MOUNT / ".pip-cache"),
        }
    )
    .add_local_python_source("comfy_gen")
)

_COMFY_STARTED = False
_COMFY_PROC: subprocess.Popen | None = None

MODEL_EXTENSIONS = (".safetensors", ".gguf", ".ckpt", ".pth", ".pt", ".bin", ".onnx")
MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")

HF_TOKEN_ENV_VARS = (
    "HF_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "COMFY_GEN_HF_TOKEN",
)

EXTRA_MODEL_PATHS = {
    "checkpoints": "models/checkpoints",
    "loras": "models/loras",
    "vae": "models/vae",
    "clip": "models/clip",
    "clip_vision": "models/clip_vision",
    "controlnet": "models/controlnet",
    "diffusion_models": "models/diffusion_models",
    "unet": "models/unet",
    "text_encoders": "models/text_encoders",
    "upscale_models": "models/upscale_models",
    "embeddings": "models/embeddings",
    "detection": "models/detection",
}

PREFERRED_NODE_REPOS = {
    "ConditioningKrea2Rebalance": "https://github.com/nova452/ComfyUI-ConditioningKrea2Rebalance",
    "LoaderGGUF": "https://github.com/calcuis/gguf",
    "MultiLoRAStackModelOnly": "https://github.com/ShmuelRonen/multi-lora-stack",
    "Power Lora Loader (rgthree)": "https://github.com/rgthree/rgthree-comfy",
    "RTXVideoSuperResolution": "https://github.com/Comfy-Org/Nvidia_RTX_Nodes_ComfyUI",
    "SimpleMath+": "https://github.com/cubiq/ComfyUI_essentials",
}


def _now() -> float:
    return round(time.time(), 3)


def _put_state(job_id: str, **updates: Any) -> None:
    state: dict[str, Any] = {"job_id": job_id, "updated_at": _now()}
    try:
        existing = job_state.get(job_id)
        if isinstance(existing, dict):
            state.update(existing)
    except Exception:
        pass
    state.update(updates)
    state["job_id"] = job_id
    state["updated_at"] = _now()
    job_state.put(job_id, state)


def _patch_legacy_handler_module() -> None:
    """Replace legacy handler progress hooks with Modal Dict updates."""

    class _Serverless:
        @staticmethod
        def progress_update(job: dict, data: dict) -> None:
            job_id = job.get("id", "unknown")
            _put_state(job_id, status="in_progress", **data)

        @staticmethod
        def start(_config: dict) -> None:
            return None

    fake = types.ModuleType("runpod")
    fake.serverless = _Serverless()
    sys.modules["runpod"] = fake


def _ensure_volume_layout() -> None:
    VOLUME_MODELS.mkdir(parents=True, exist_ok=True)
    VOLUME_CUSTOM_NODES.mkdir(parents=True, exist_ok=True)
    (VOLUME_MOUNT / ".pip-cache").mkdir(parents=True, exist_ok=True)
    for folder in EXTRA_MODEL_PATHS:
        (VOLUME_MODELS / folder).mkdir(parents=True, exist_ok=True)

    baked_custom_nodes = COMFYUI_DIR / "custom_nodes"
    seed_stamp = VOLUME_MOUNT / ".custom-nodes-seeded"
    if baked_custom_nodes.exists() and not baked_custom_nodes.is_symlink() and not seed_stamp.exists():
        shutil.copytree(baked_custom_nodes, VOLUME_CUSTOM_NODES, dirs_exist_ok=True, symlinks=True)
        seed_stamp.write_text("seeded\n")
        volume.commit()

    if baked_custom_nodes.is_symlink():
        return

    backup = COMFYUI_DIR / "custom_nodes.baked"
    if baked_custom_nodes.exists() and not backup.exists():
        baked_custom_nodes.rename(backup)
    elif baked_custom_nodes.exists():
        shutil.rmtree(baked_custom_nodes)
    baked_custom_nodes.symlink_to(VOLUME_CUSTOM_NODES, target_is_directory=True)


def _patch_manager_config() -> None:
    manager_config_dir = COMFYUI_DIR / "user" / "__manager"
    manager_config_dir.mkdir(parents=True, exist_ok=True)
    config_file = manager_config_dir / "config.ini"
    if not config_file.exists() or "network_mode = offline" not in config_file.read_text(errors="ignore"):
        config_file.write_text("[default]\nnetwork_mode = offline\nsecurity_level = normal\n")


def _patch_extra_model_paths() -> None:
    extra_paths = COMFYUI_DIR / "extra_model_paths.yaml"
    modal_block = _modal_extra_model_paths_block()
    if not extra_paths.exists():
        extra_paths.write_text(modal_block)
        return

    text = extra_paths.read_text(errors="ignore")
    patched = _ensure_modal_extra_paths_block(text, modal_block)
    if patched != text:
        extra_paths.write_text(patched)


def _modal_extra_model_paths_block() -> str:
    lines = [
        "modal_volume:",
        "  base_path: /runpod-volume/ComfyUI",
    ]
    lines.extend(f"  {key}: {path}" for key, path in EXTRA_MODEL_PATHS.items())
    return "\n".join(lines) + "\n"


def _ensure_modal_extra_paths_block(text: str, modal_block: str) -> str:
    if "modal_volume:" not in text:
        return text.rstrip() + "\n\n" + modal_block

    lines = text.splitlines()
    start = next((idx for idx, line in enumerate(lines) if line.strip() == "modal_volume:"), -1)
    if start < 0:
        return text.rstrip() + "\n\n" + modal_block

    end = len(lines)
    for idx in range(start + 1, len(lines)):
        line = lines[idx]
        if line and not line.startswith((" ", "\t")):
            end = idx
            break

    block = lines[start:end]
    existing = {
        match.group(1)
        for line in block
        if (match := re.match(r"\s{2}([A-Za-z0-9_]+)\s*:", line))
    }
    insertions = [
        f"  {key}: {path}"
        for key, path in EXTRA_MODEL_PATHS.items()
        if key not in existing
    ]
    if not insertions:
        return text

    lines[end:end] = insertions
    trailing_newline = "\n" if text.endswith("\n") else ""
    return "\n".join(lines) + trailing_newline


def _comfy_command() -> list[str]:
    cmd = [
        "python3",
        "main.py",
        "--listen",
        "0.0.0.0",
        "--port",
        str(COMFYUI_PORT),
        "--disable-auto-launch",
        "--disable-metadata",
    ]
    extra_paths = COMFYUI_DIR / "extra_model_paths.yaml"
    if extra_paths.exists():
        cmd += ["--extra-model-paths-config", str(extra_paths)]
    if os.environ.get("EXPERIMENTAL") == "true":
        cmd += ["--fast", "cublas_ops", "--use-flash-attention"]
    return cmd


def _wait_for_comfy(max_wait: int = COMFYUI_STARTUP_TIMEOUT) -> None:
    import urllib.request

    deadline = time.time() + max_wait
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://{COMFY_HOST}/system_stats", timeout=3) as r:
                r.read()
            return
        except Exception:
            time.sleep(2)
    raise RuntimeError(f"ComfyUI failed to start within {max_wait}s")


def _start_process() -> subprocess.Popen:
    log_file = open(COMFY_LOG, "w")
    return subprocess.Popen(
        _comfy_command(),
        cwd=COMFYUI_DIR,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _broken_nodes_from_log() -> list[str]:
    if not COMFY_LOG.exists():
        return []
    text = COMFY_LOG.read_text(errors="ignore")
    names = set()
    for match in re.finditer(r"IMPORT FAILED.*custom_nodes/([^\"'\s]+)", text):
        names.add(match.group(1).split("/")[0])
    return sorted(names)


def _install_broken_node_deps() -> bool:
    changed = False
    for node_name in _broken_nodes_from_log():
        req_file = VOLUME_CUSTOM_NODES / node_name / "requirements.txt"
        if req_file.exists():
            subprocess.run(
                ["python3", "-m", "pip", "install", "-q", "-r", str(req_file)],
                capture_output=True,
                text=True,
                timeout=300,
            )
            changed = True
    return changed


def _start_comfyui() -> None:
    global _COMFY_PROC, _COMFY_STARTED
    if _COMFY_STARTED:
        return

    volume.reload()
    _ensure_volume_layout()
    _patch_manager_config()
    _patch_extra_model_paths()

    _COMFY_PROC = _start_process()
    _wait_for_comfy()

    if _install_broken_node_deps():
        _COMFY_PROC.terminate()
        try:
            _COMFY_PROC.wait(timeout=15)
        except subprocess.TimeoutExpired:
            _COMFY_PROC.kill()
        _COMFY_PROC = _start_process()
        _wait_for_comfy()

    _COMFY_STARTED = True


TYPE_TO_FOLDER = {
    "checkpoint": "checkpoints",
    "clip": "clip",
    "clip_vision": "clip_vision",
    "controlnet": "controlnet",
    "diffusion_model": "diffusion_models",
    "embeddings": "embeddings",
    "gguf": "unet",
    "lora": "loras",
    "upscale": "upscale_models",
    "vae": "vae",
    "text_encoder": "text_encoders",
    "unet": "unet",
    "unet_gguf": "unet",
}

FIELD_TO_FOLDER = {
    "ckpt_name": "checkpoints",
    "clip_vision_name": "clip_vision",
    "lora_name": "loras",
    "vae_name": "vae",
    "clip_name": "text_encoders",
    "clip_l_name": "clip",
    "clip_g_name": "clip",
    "gguf_name": "unet",
    "unet_name": "unet",
    "model_name": "checkpoints",
}

CLASS_FIELD_TO_FOLDER = {
    ("CLIPLoader", "clip_name"): "text_encoders",
    ("CLIPVisionLoader", "clip_name"): "clip_vision",
}


def _env_token(names: tuple[str, ...]) -> str:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def _is_huggingface_url(url: str) -> bool:
    host = urllib.parse.urlsplit(url).netloc.lower()
    return host == "huggingface.co" or host.endswith(".hf.co")


def _hf_aria2_args(url: str) -> list[str]:
    token = _env_token(HF_TOKEN_ENV_VARS)
    if not token or not _is_huggingface_url(url):
        return []
    return [f"--header=Authorization: Bearer {token}"]


def _set_hf_env(token: str) -> None:
    if not token:
        return
    for name in HF_TOKEN_ENV_VARS:
        os.environ[name] = token


def _apply_job_tokens(job_input: dict[str, Any]) -> None:
    civitai_token = str(job_input.get("civitai_token") or "").strip()
    if civitai_token:
        os.environ["CIVITAI_TOKEN"] = civitai_token
    _set_hf_env(str(job_input.get("hf_token") or "").strip())


def _signature_accepts(parameters: Any, name: str) -> bool:
    return name in parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in parameters.values()
    )


def _patch_download_timeouts(download_handler) -> None:
    if getattr(download_handler, "_MODAL_TIMEOUT_PATCHED", False):
        return

    params = inspect.signature(download_handler._download_url).parameters
    if "timeout_sec" in params:
        download_handler._MODAL_TIMEOUT_PATCHED = True
        return

    parse_progress = download_handler._parse_aria2c_progress

    def _send_download_progress(job: dict | None, message: str, percent: float) -> None:
        if not job:
            return
        try:
            sys.modules["runpod"].serverless.progress_update(
                job,
                {"stage": "download", "percent": round(percent, 1), "message": message},
            )
        except Exception:
            pass

    def _download_url(
        url: str,
        dest_dir: str,
        filename: str | None = None,
        job: dict | None = None,
        item_index: int = 0,
        total_items: int = 1,
        extra_aria_args: list[str] | None = None,
        **_kwargs,
    ) -> dict:
        os.makedirs(dest_dir, exist_ok=True)
        if not filename:
            filename = url.rstrip("/").rsplit("/", 1)[-1]
            if "?" in filename:
                filename = filename.split("?")[0]

        aria_args = [*_hf_aria2_args(url), *(extra_aria_args or [])]
        proc = subprocess.Popen(
            [
                "aria2c",
                "-d",
                dest_dir,
                "-o",
                filename,
                "--allow-overwrite=true",
                "--summary-interval=3",
                "--console-log-level=notice",
                *aria_args,
                url,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        output_lines = []
        last_progress_time = 0.0
        if proc.stdout:
            for line in proc.stdout:
                output_lines.append(line)
                parsed = parse_progress(line)
                if parsed and job:
                    dl_pct, speed = parsed
                    now = time.time()
                    if now - last_progress_time >= 3:
                        last_progress_time = now
                        base_pct = (item_index / total_items) * 100
                        item_pct = (dl_pct / 100) * (100 / total_items)
                        overall_pct = base_pct + item_pct
                        speed_str = f" ({speed}/s)" if speed else ""
                        _send_download_progress(
                            job,
                            f"Downloading {item_index + 1}/{total_items}: {filename} {dl_pct}%{speed_str}",
                            overall_pct,
                        )

        proc.wait(timeout=DOWNLOAD_TIMEOUT)
        if proc.returncode != 0:
            full_output = "".join(output_lines).strip()
            raise RuntimeError(f"aria2c download failed (exit {proc.returncode}): {full_output}")

        filepath = os.path.join(dest_dir, filename)
        if not os.path.isfile(filepath):
            raise RuntimeError(f"Download completed but file not found: {filepath}")
        size_mb = round(os.path.getsize(filepath) / (1024 * 1024), 1)
        return {"filename": filename, "path": filepath, "size_mb": size_mb}

    def _download_civitai(version_id: str, dest_dir: str, **_kwargs) -> dict:
        os.makedirs(dest_dir, exist_ok=True)
        before = set(os.listdir(dest_dir)) if os.path.isdir(dest_dir) else set()
        result = subprocess.run(
            ["python3", download_handler.CIVITAI_SCRIPT, "-m", str(version_id), "-o", dest_dir],
            capture_output=True,
            text=True,
            timeout=DOWNLOAD_TIMEOUT,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"CivitAI download failed (exit {result.returncode}): "
                f"{result.stderr.strip() or result.stdout.strip()}"
            )
        after = set(os.listdir(dest_dir)) if os.path.isdir(dest_dir) else set()
        new_files = after - before
        if not new_files:
            raise RuntimeError(f"CivitAI download produced no new files. stdout: {result.stdout.strip()}")
        filename = sorted(new_files)[0]
        filepath = os.path.join(dest_dir, filename)
        size_mb = round(os.path.getsize(filepath) / (1024 * 1024), 1)
        return {"filename": filename, "path": filepath, "size_mb": size_mb}

    download_handler._download_url = _download_url
    download_handler._download_civitai = _download_civitai
    download_handler._MODAL_TIMEOUT_PATCHED = True
    download_handler._MODAL_HF_AUTH_PATCHED = True


def _patch_hf_download_auth(download_handler) -> None:
    if getattr(download_handler, "_MODAL_HF_AUTH_PATCHED", False):
        return

    original_download_url = getattr(download_handler, "_download_url", None)
    if not callable(original_download_url):
        return
    params = inspect.signature(original_download_url).parameters
    if not _signature_accepts(params, "extra_aria_args"):
        return

    def _download_url(*args, **kwargs):
        url = str(kwargs.get("url") or (args[0] if args else ""))
        hf_args = _hf_aria2_args(url)
        if hf_args:
            kwargs["extra_aria_args"] = [*hf_args, *list(kwargs.get("extra_aria_args") or [])]
        return original_download_url(*args, **kwargs)

    download_handler._download_url = _download_url
    download_handler._MODAL_HF_AUTH_PATCHED = True


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Surface redirects as HTTPError so their Location can be read."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# CivitAI's own domains since April 2026: civitai.com (SFW), civitai.red
# (mature content) and civitai.green (redirects to civitai.com). One account
# and one set of model ids across all three.
_CIVITAI_HOSTS = ("civitai.com", "civitai.red", "civitai.green")


def _is_civitai_host(host: str) -> bool:
    """A CivitAI domain or subdomain, never a look-alike (notcivitai.com,
    civitai.com.example.org)."""
    host = host.lower()
    return any(host == h or host.endswith("." + h) for h in _CIVITAI_HOSTS)


def _resolve_civitai_download_url(url: str, token: str | None) -> str:
    """Return the signed storage URL behind a CivitAI download endpoint.

    aria2c gets HTTP 403 from CivitAI's storage host when it follows the
    /api/download redirect itself, so take that hop here and hand aria2c the
    signed URL. The token goes only to CivitAI's own domains, as a bearer
    header, so it never lands in a URL, an aria2c error or a log line. Other
    URLs pass through untouched.
    """
    parsed = urllib.parse.urlsplit(url)
    if not _is_civitai_host(parsed.hostname or ""):
        return url
    if not parsed.path.startswith("/api/download/models/"):
        return url

    query = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    url_tokens = [value for key, value in query if key == "token"]
    if url_tokens:
        token = token or url_tokens[0]
        query = [(key, value) for key, value in query if key != "token"]
        url = urllib.parse.urlunsplit(parsed._replace(query=urllib.parse.urlencode(query)))

    headers = {"User-Agent": "comfy-gen-handler/0.2"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=30):
            return url
    except urllib.error.HTTPError as exc:
        location = exc.headers.get("Location") if exc.code in (301, 302, 303, 307, 308) else None
        if location:
            return urllib.parse.urljoin(url, location)
        raise RuntimeError(
            f"CivitAI refused the download for {url}: HTTP {exc.code} {exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach CivitAI for {url}: {exc.reason}") from exc


def _normalise_huggingface_download_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.netloc.lower() != "huggingface.co":
        return url
    parts = parsed.path.split("/")
    try:
        blob_index = parts.index("blob")
    except ValueError:
        return url
    parts[blob_index] = "resolve"
    return urllib.parse.urlunsplit(parsed._replace(path="/".join(parts)))


def _civitai_version_id_from_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    if not _is_civitai_host(parsed.hostname or ""):
        return ""
    query = urllib.parse.parse_qs(parsed.query)
    for key in ("modelVersionId", "modelVersionID", "versionId"):
        value = query.get(key)
        if value and value[0].isdigit():
            return value[0]
    for pattern in (
        r"^/api/download/models/(\d+)",
        r"^/api/v1/model-versions/(\d+)",
    ):
        if match := re.match(pattern, parsed.path):
            return match.group(1)
    return ""


def _civitai_model_id_from_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    if not _is_civitai_host(parsed.hostname or ""):
        return ""
    if match := re.match(r"^/models/(\d+)", parsed.path):
        return match.group(1)
    if match := re.match(r"^/api/v1/models/(\d+)", parsed.path):
        return match.group(1)
    return ""


def _normalise_model_download_url(url: str) -> str:
    url = url.strip()
    if not url:
        return ""
    version_id = _civitai_version_id_from_url(url)
    if version_id:
        return f"https://civitai.com/api/download/models/{version_id}"
    return _normalise_huggingface_download_url(url)


def _plain_filename(name: str | None) -> str | None:
    """`name` if it is a bare file name, else None (no directories, no `..`)."""
    if not name or name in (".", "..") or os.path.basename(name) != name or "\\" in name:
        return None
    return name


def _adopt_civitai_named_copy(
    download_handler,
    dest_dir: str,
    sha256: str,
    api_filename: str,
    target_filename: str,
    job_tag: str,
) -> str | None:
    """Rename a verified copy saved under CivitAI's name to the requested name.

    Installs made before downloads honored the requested filename left the
    right bytes under CivitAI's name, where the workflow can't find them.
    Moving the file avoids re-downloading many GB; it is only touched when its
    SHA256 matches the expected one.
    """
    stray = download_handler._find_file_by_sha(dest_dir, sha256, hint_name=api_filename)
    if not stray:
        return None
    target = os.path.join(dest_dir, target_filename)
    os.replace(stray, target)
    if hasattr(download_handler, "_record_hash_cache"):
        download_handler._record_hash_cache(target, sha256)
    print(
        f"[job {job_tag}] civitai: renamed {api_filename} to {target_filename} "
        "(sha256 match) instead of downloading again",
        flush=True,
    )
    return target


def _patch_modal_civitai_auth(download_handler) -> None:
    """Download CivitAI files via their signed storage URL, never a token URL."""
    if getattr(download_handler, "_MODAL_CIVITAI_AUTH_PATCHED", False):
        return

    required = (
        "_civitai_version_metadata",
        "_find_file_by_sha",
        "_download_url",
        "CivitaiMetadataError",
        "CIVITAI_DOWNLOAD_BASE",
    )
    if not all(hasattr(download_handler, name) for name in required):
        return

    def _download_civitai(
        version_id: str,
        dest_dir: str,
        timeout_sec: int = 600,
        job: dict | None = None,
        item_index: int = 0,
        total_items: int = 1,
        progress_callback=None,
        expected_sha: str | None = None,
        fallback_filename: str | None = None,
    ) -> dict:
        job_tag = (job.get("id", "")[:8] if job else "") or "civitai"
        print(
            f"[job {job_tag}] civitai: entering _download_civitai for version {version_id}",
            flush=True,
        )
        os.makedirs(dest_dir, exist_ok=True)

        token = os.environ.get("CIVITAI_TOKEN") or None
        try:
            meta = download_handler._civitai_version_metadata(version_id, token=token)
        except download_handler.CivitaiMetadataError as exc:
            if not (expected_sha and fallback_filename):
                raise RuntimeError(
                    f"CivitAI API metadata lookup failed for version {version_id}: {exc}"
                ) from exc
            print(
                f"[job {job_tag}] civitai: metadata lookup failed for version "
                f"{version_id}: {exc}; using caller filename+sha fallback",
                flush=True,
            )
            meta = {
                "filename": fallback_filename,
                "sha256": expected_sha.lower(),
                "download_url": f"{download_handler.CIVITAI_DOWNLOAD_BASE}/{version_id}",
            }
        if meta is None:
            raise RuntimeError(
                f"CivitAI API metadata lookup failed for version {version_id}: "
                "no metadata returned"
            )

        api_filename = meta["filename"]
        api_sha = meta["sha256"]
        download_url = meta["download_url"]
        effective_sha = (expected_sha or api_sha).lower()
        # The caller's filename is the one the workflow loads (a preset's
        # `dest`, a workflow's model reference); CivitAI's name is only the
        # default when none was given.
        target_filename = _plain_filename(fallback_filename) or api_filename
        print(
            f"[job {job_tag}] civitai: api reports {api_filename} "
            f"sha256={effective_sha[:12]}... url={download_url}"
            + (f"; saving as {target_filename}" if target_filename != api_filename else ""),
            flush=True,
        )

        cached_hit = download_handler._find_file_by_sha(
            dest_dir,
            effective_sha,
            hint_name=target_filename,
        )
        if not cached_hit and target_filename != api_filename:
            cached_hit = _adopt_civitai_named_copy(
                download_handler, dest_dir, effective_sha, api_filename, target_filename, job_tag,
            )
        if cached_hit:
            size_mb = round(os.path.getsize(cached_hit) / (1024 * 1024), 1)
            print(
                f"[job {job_tag}] civitai: cached hit - sha256 match for "
                f"{os.path.basename(cached_hit)}; skipping download.",
                flush=True,
            )
            if progress_callback:
                progress_callback({
                    "type": "download_done",
                    "file_index": item_index,
                    "file": os.path.basename(cached_hit),
                    "cached": True,
                    "bytes": os.path.getsize(cached_hit),
                    "sha256": effective_sha,
                })
            return {
                "filename": os.path.basename(cached_hit),
                "path": cached_hit,
                "size_mb": size_mb,
                "cached": True,
                "sha256": effective_sha,
            }

        info = download_handler._download_url(
            url=_resolve_civitai_download_url(download_url, token),
            dest_dir=dest_dir,
            filename=target_filename,
            job=job,
            item_index=item_index,
            total_items=total_items,
            progress_callback=progress_callback,
            timeout_sec=timeout_sec,
            expected_sha=effective_sha,
            extra_aria_args=[],
        )
        info["sha256"] = effective_sha
        return info

    download_handler._download_civitai = _download_civitai
    download_handler._MODAL_CIVITAI_AUTH_PATCHED = True


def _looks_like_model_filename(value: str) -> bool:
    return value.lower().endswith(MODEL_EXTENSIONS)


def _append_model_ref(
    refs: list[dict[str, Any]],
    seen: set[str],
    *,
    filename: str,
    input_field: str,
    node_id: str,
    class_type: str,
) -> None:
    if filename in seen:
        return
    seen.add(filename)
    refs.append(
        {
            "filename": filename,
            "input_field": input_field,
            "node_id": node_id,
            "class_type": class_type,
        }
    )


def _scan_workflow_model_refs(
    workflow: dict[str, Any],
    base_refs: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Find model references missed by the upstream handler's shallow scan."""
    refs = list(base_refs or [])
    seen = {
        str(ref.get("filename"))
        for ref in refs
        if isinstance(ref, dict) and ref.get("filename")
    }

    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            continue
        class_type = str(node.get("class_type") or "")
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        for field, value in inputs.items():
            field_name = str(field)
            if isinstance(value, str) and _looks_like_model_filename(value):
                _append_model_ref(
                    refs,
                    seen,
                    filename=value,
                    input_field=field_name,
                    node_id=str(node_id),
                    class_type=class_type,
                )
            elif isinstance(value, dict):
                lora = value.get("lora")
                if value.get("on") is False:
                    continue
                strength = value.get("strength", 1)
                strength_two = value.get("strengthTwo")
                if strength in (0, 0.0) and strength_two in (None, 0, 0.0):
                    continue
                if isinstance(lora, str) and _looks_like_model_filename(lora):
                    _append_model_ref(
                        refs,
                        seen,
                        filename=lora,
                        input_field="lora_name",
                        node_id=str(node_id),
                        class_type=class_type,
                    )
    return refs


def _iter_model_strings(value: Any, *, class_type: str = "", active: bool = True) -> list[tuple[str, str]]:
    refs: list[tuple[str, str]] = []
    if isinstance(value, str):
        if active and _looks_like_model_filename(value):
            refs.append((value, _infer_model_directory(value, class_type=class_type)))
        return refs
    if isinstance(value, list):
        for item in value:
            refs.extend(_iter_model_strings(item, class_type=class_type, active=active))
        return refs
    if not isinstance(value, dict):
        return refs

    if isinstance(value.get("lora"), str):
        enabled = value.get("on") is not False
        strength = value.get("strength", 1)
        strength_two = value.get("strengthTwo")
        nonzero = not (strength in (0, 0.0) and strength_two in (None, 0, 0.0))
        if active and enabled and nonzero and _looks_like_model_filename(value["lora"]):
            refs.append((value["lora"], "loras"))
        return refs

    for item in value.values():
        refs.extend(_iter_model_strings(item, class_type=class_type, active=active))
    return refs


def _ui_referenced_model_filenames(workflow: dict[str, Any]) -> dict[str, str]:
    from comfy_gen import workflow_format

    refs: dict[str, str] = {}
    if workflow.get("nodes") and isinstance(workflow.get("nodes"), list):
        for _api_id, node in workflow_format.iter_executable_ui_nodes(workflow):
            class_type = str(node.get("type") or "")
            for filename, directory in _iter_model_strings(
                node.get("widgets_values"),
                class_type=class_type,
            ):
                refs.setdefault(filename, directory)
    else:
        for ref in _scan_workflow_model_refs(workflow):
            filename = str(ref.get("filename") or "")
            if filename:
                refs.setdefault(filename, _model_dest(ref))
    return refs


def _markdown_texts(workflow: dict[str, Any]) -> list[str]:
    from comfy_gen import workflow_format

    texts: list[str] = []
    if not isinstance(workflow.get("nodes"), list):
        return texts
    for node in workflow_format.iter_all_ui_nodes(workflow):
        if str(node.get("type") or "") != "MarkdownNote":
            continue
        for value in node.get("widgets_values", []) or []:
            if isinstance(value, str) and value.strip():
                texts.append(value)
    return texts


def _link_context(text: str, start: int, end: int, radius: int = 240) -> str:
    return text[max(0, start - radius): min(len(text), end + radius)]


def _download_link_filename(label: str, url: str) -> str:
    clean_label = label.strip().strip("`").strip()
    label_name = urllib.parse.unquote(clean_label.rsplit("/", 1)[-1])
    if _looks_like_model_filename(label_name):
        return label_name

    parsed = urllib.parse.urlsplit(url)
    path_name = urllib.parse.unquote(parsed.path.rstrip("/").rsplit("/", 1)[-1])
    if _looks_like_model_filename(path_name):
        return path_name
    return ""


def _model_match_key(value: str) -> str:
    value = urllib.parse.unquote(value.rsplit("/", 1)[-1]).lower()
    for ext in MODEL_EXTENSIONS:
        if value.endswith(ext):
            value = value[: -len(ext)]
            break
    parts = [part for part in re.split(r"[^a-z0-9]+", value) if part]
    parts = [part for part in parts if part not in {"high", "low"}]
    return "".join(parts)


def _candidate_filenames_for_link(
    label: str,
    filename: str,
    active_refs: dict[str, str],
) -> list[str]:
    active_names = set(active_refs)
    if filename:
        if not active_names or filename in active_names:
            return [filename]
        return []

    if not active_names:
        return []

    label_key = _model_match_key(label)
    if not label_key:
        return []
    return [
        active_name
        for active_name in sorted(active_names)
        if _model_match_key(active_name) == label_key
    ]


def _folder_hints_from_text(text: str) -> dict[str, str]:
    hints: dict[str, str] = {}
    current_folder = ""
    known_folders = set(EXTRA_MODEL_PATHS)
    for line in text.splitlines():
        clean = line.lower().replace("\\", "/")
        for folder in known_folders:
            if re.search(rf"(^|[^a-z0-9_]){re.escape(folder)}([^a-z0-9_]|$)", clean):
                current_folder = folder
                break
        for match in re.finditer(r"[\w .+\-()]+(?:\.safetensors|\.gguf|\.ckpt|\.pth|\.pt|\.bin|\.onnx)", line):
            filename = match.group(0).strip().rsplit("/", 1)[-1]
            if current_folder and _looks_like_model_filename(filename):
                hints.setdefault(filename, current_folder)
    return hints


def _infer_model_directory(
    filename: str,
    label: str = "",
    context: str = "",
    class_type: str = "",
) -> str:
    blob = " ".join([filename, label, context, class_type]).lower()
    name = filename.lower()
    if "clip_vision" in blob:
        return "clip_vision"
    if "text_encoder" in blob or "text encoders" in blob or name.startswith("umt5"):
        return "text_encoders"
    if "vae" in blob:
        return "vae"
    if name.endswith(".gguf") or "loadergguf" in blob or "/unet/" in blob or " unet" in blob:
        return "unet"
    if "controlnet" in blob:
        return "controlnet"
    if "upscale" in blob:
        return "upscale_models"
    if "embedding" in blob:
        return "embeddings"
    if "lora" in blob or "loras" in blob:
        return "loras"
    return "checkpoints"


def _markdown_model_metadata(
    workflow: dict[str, Any],
    active_refs: dict[str, str],
) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    for text in _markdown_texts(workflow):
        folder_hints = _folder_hints_from_text(text)
        for match in MARKDOWN_LINK_RE.finditer(text):
            label = match.group(1).strip()
            raw_url = match.group(2).strip()
            version_id = _civitai_version_id_from_url(raw_url)
            model_id = _civitai_model_id_from_url(raw_url)
            filename = _download_link_filename(label, raw_url)
            candidates = _candidate_filenames_for_link(label, filename, active_refs)
            if not candidates:
                continue

            normalised_url = _normalise_model_download_url(raw_url)
            is_downloadable = (
                _is_huggingface_url(normalised_url)
                or bool(version_id)
                or bool(model_id and filename)
                or _looks_like_model_filename(filename)
            )
            if not is_downloadable:
                continue

            context = _link_context(text, match.start(), match.end())
            for candidate in candidates:
                entry: dict[str, Any] = {
                    "filename": candidate,
                    "url": normalised_url,
                    "directory": (
                        folder_hints.get(candidate)
                        or active_refs.get(candidate)
                        or _infer_model_directory(candidate, label=label, context=context)
                    ),
                }
                if version_id or model_id:
                    entry["source"] = "civitai"
                if version_id:
                    entry["version_id"] = version_id
                if model_id:
                    entry["model_id"] = model_id
                models.append(entry)
    return models


def _patch_worker_model_scanner(worker) -> None:
    if getattr(worker, "_MODAL_MODEL_SCANNER_PATCHED", False):
        return

    original_scan = getattr(worker, "_scan_all_model_refs", None)

    def _scan_all_model_refs(workflow: dict) -> list[dict[str, Any]]:
        base_refs: list[dict[str, Any]] = []
        if callable(original_scan):
            base_refs = list(original_scan(workflow) or [])
        return _scan_workflow_model_refs(workflow, base_refs)

    worker._scan_all_model_refs = _scan_all_model_refs
    worker._MODAL_MODEL_SCANNER_PATCHED = True


def _patch_node_installer_preferred_repos(node_installer) -> None:
    if getattr(node_installer, "_MODAL_PREFERRED_REPOS_PATCHED", False):
        return

    original_resolve_repos = getattr(node_installer, "resolve_repos", None)
    if not callable(original_resolve_repos):
        return

    def _resolve_repos(missing_types: set[str], node_to_repo: dict) -> dict[str, list[str]]:
        patched_node_to_repo = dict(node_to_repo or {})
        for class_type, repo_url in PREFERRED_NODE_REPOS.items():
            if class_type in missing_types:
                patched_node_to_repo[class_type] = repo_url
        return original_resolve_repos(missing_types, patched_node_to_repo)

    node_installer.resolve_repos = _resolve_repos
    node_installer._MODAL_PREFERRED_REPOS_PATCHED = True


def _model_dest(missing_model: dict[str, Any]) -> str:
    save_path = str(missing_model.get("save_path") or "").strip().replace("\\", "/")
    model_type = str(missing_model.get("model_type") or "").lower()
    input_field = str(missing_model.get("input_field") or "")
    class_type = str(missing_model.get("class_type") or "")

    if not save_path or save_path == "default":
        save_path = (
            TYPE_TO_FOLDER.get(model_type)
            or CLASS_FIELD_TO_FOLDER.get((class_type, input_field))
            or FIELD_TO_FOLDER.get(input_field, "checkpoints")
        )
    for prefix in (
        "/runpod-volume/ComfyUI/models/",
        "runpod-volume/ComfyUI/models/",
        "/ComfyUI/models/",
        "ComfyUI/models/",
        "models/",
    ):
        if save_path.startswith(prefix):
            save_path = save_path[len(prefix) :]
    parts = [part for part in save_path.split("/") if part not in ("", ".", "..")]
    return "/".join(parts) or "checkpoints"


def _ui_model_metadata(workflow: dict[str, Any]) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _add_model(model: dict[str, Any]) -> None:
        if not isinstance(model, dict):
            return
        filename = str(model.get("name") or model.get("filename") or "").strip()
        version_id = str(model.get("version_id") or "").strip()
        model_id = str(model.get("model_id") or "").strip()
        url = model.get("url") or model.get("download_url")
        if isinstance(url, list):
            url = url[0] if url else ""
        url = str(url or "").strip()
        if not url and version_id:
            url = f"https://civitai.com/api/download/models/{version_id}"
        if not filename or not url:
            return
        directory = str(model.get("directory") or model.get("save_path") or model.get("dest") or "").strip()
        key = (filename, url)
        if key in seen:
            return
        seen.add(key)
        entry = {
            "filename": filename,
            "url": url,
            "directory": directory,
        }
        for hash_key in ("sha256", "hash"):
            if model.get(hash_key):
                entry[hash_key] = str(model[hash_key])
        for extra_key in ("source", "version_id", "model_id"):
            if model.get(extra_key):
                entry[extra_key] = str(model[extra_key])
        models.append(entry)

    extra = workflow.get("extra", {})
    if isinstance(extra, dict):
        comfy_gen_extra = extra.get("comfy_gen", {})
        if isinstance(comfy_gen_extra, dict):
            for key in ("models", "model_downloads"):
                extra_models = comfy_gen_extra.get(key)
                if isinstance(extra_models, list):
                    for model in extra_models:
                        _add_model(model)

    active_refs = _ui_referenced_model_filenames(workflow)
    for model in _markdown_model_metadata(workflow, active_refs):
        _add_model(model)

    from comfy_gen import workflow_format

    for _api_id, node in workflow_format.iter_executable_ui_nodes(workflow):
        properties = node.get("properties", {})
        node_models = properties.get("models") if isinstance(properties, dict) else None
        if not isinstance(node_models, list):
            continue
        for model in node_models:
            _add_model(model)
    return models


def _find_existing_model(filename: str, dest: str = "") -> Path | None:
    search_roots = [VOLUME_MODELS / dest] if dest else [VOLUME_MODELS]
    search_roots.append(COMFYUI_DIR / "models")
    for root in search_roots:
        if not root.exists():
            continue
        candidate = root / filename
        if candidate.is_file():
            return candidate
        for found in root.rglob(filename):
            if found.is_file():
                return found
    return None


def _civitai_api_json(url: str, token: str | None = None) -> dict[str, Any]:
    import urllib.request

    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.loads(response.read())
    return data if isinstance(data, dict) else {}


def _civitai_file_record(file_info: dict[str, Any], version_id: str) -> dict[str, Any] | None:
    filename = str(file_info.get("name") or "").strip()
    if not filename:
        return None
    hashes = file_info.get("hashes")
    sha256 = ""
    if isinstance(hashes, dict):
        sha256 = str(hashes.get("SHA256") or hashes.get("sha256") or "").strip().lower()
    return {
        "filename": filename,
        "download_url": str(file_info.get("downloadUrl") or "").strip(),
        "sha256": sha256,
        "primary": bool(file_info.get("primary")),
        "version_id": str(version_id),
    }


def _civitai_version_files(version_id: str, token: str | None = None) -> list[dict[str, Any]]:
    data = _civitai_api_json(f"https://civitai.com/api/v1/model-versions/{version_id}", token)
    files = data.get("files")
    if not isinstance(files, list):
        return []
    records = [
        record
        for item in files
        if isinstance(item, dict)
        if (record := _civitai_file_record(item, str(data.get("id") or version_id)))
    ]
    return sorted(records, key=lambda item: not item.get("primary"))


def _civitai_model_files(model_id: str, token: str | None = None) -> list[dict[str, Any]]:
    data = _civitai_api_json(f"https://civitai.com/api/v1/models/{model_id}", token)
    records: list[dict[str, Any]] = []
    versions = data.get("modelVersions")
    if not isinstance(versions, list):
        return records
    for version in versions:
        if not isinstance(version, dict):
            continue
        version_id = str(version.get("id") or "")
        files = version.get("files")
        if not isinstance(files, list):
            continue
        for item in files:
            if not isinstance(item, dict):
                continue
            record = _civitai_file_record(item, version_id)
            if record:
                records.append(record)
    return sorted(records, key=lambda item: not item.get("primary"))


def _select_civitai_file(files: list[dict[str, Any]], filename: str) -> dict[str, Any] | None:
    if not files:
        return None
    filename_lower = filename.lower()
    if _looks_like_model_filename(filename):
        for record in files:
            if str(record.get("filename") or "").lower() == filename_lower:
                return record
        return None
    return next((record for record in files if record.get("primary")), files[0])


def _download_civitai_model_entry(
    model: dict[str, Any],
    dest_dir: str,
    download_handler,
    download_url_kwargs: dict[str, Any],
    download_params: Any,
) -> dict[str, Any]:
    token = os.environ.get("CIVITAI_TOKEN") or None
    filename = str(model.get("filename") or "").strip()
    version_id = str(model.get("version_id") or "").strip()
    model_id = str(model.get("model_id") or "").strip()
    files: list[dict[str, Any]] = []

    try:
        if model_id:
            files = _civitai_model_files(model_id, token)
        elif version_id:
            files = _civitai_version_files(version_id, token)
    except Exception:
        if not version_id:
            raise
        files = []

    selected = _select_civitai_file(files, filename)
    if selected and selected.get("download_url"):
        kwargs = dict(download_url_kwargs)
        kwargs["filename"] = selected["filename"]
        if selected.get("sha256") and _signature_accepts(download_params, "expected_sha"):
            kwargs["expected_sha"] = selected["sha256"]
        url = _resolve_civitai_download_url(str(selected["download_url"]), token)
        return download_handler._download_url(url, dest_dir, **kwargs)

    if version_id and hasattr(download_handler, "_download_civitai"):
        civitai_params = inspect.signature(download_handler._download_civitai).parameters
        kwargs = {
            key: value
            for key, value in download_url_kwargs.items()
            if key in civitai_params and key != "filename"
        }
        if filename and "fallback_filename" in civitai_params:
            kwargs["fallback_filename"] = filename
        expected_sha = model.get("sha256") or model.get("hash")
        if expected_sha and "expected_sha" in civitai_params:
            kwargs["expected_sha"] = str(expected_sha)
        return download_handler._download_civitai(version_id, dest_dir, **kwargs)

    raise RuntimeError(
        "Could not resolve CivitAI model file"
        + (f" '{filename}'" if filename else "")
        + (f" from model {model_id}" if model_id else "")
        + (f" version {version_id}" if version_id else "")
    )


def _download_ui_model_metadata(job_id: str, workflow: dict[str, Any], download_handler) -> None:
    models = _ui_model_metadata(workflow)
    if not models:
        return

    downloaded = False
    download_params = inspect.signature(download_handler._download_url).parameters
    total = len(models)
    for index, model in enumerate(models):
        filename = model["filename"]
        dest = _model_dest(
            {
                "save_path": model.get("directory", ""),
                "filename": filename,
            }
        )
        if _find_existing_model(filename, dest):
            continue

        _put_state(
            job_id,
            status="in_progress",
            stage="model_download",
            message=f"Downloading workflow model {index + 1}/{total}: {filename}",
            percent=9 + (index / max(total, 1)) * 3,
        )
        kwargs: dict[str, Any] = {
            "filename": filename,
            "job": {"id": job_id, "input": {}},
            "item_index": index,
            "total_items": total,
        }
        if _signature_accepts(download_params, "timeout_sec"):
            kwargs["timeout_sec"] = DOWNLOAD_TIMEOUT
        expected_sha = model.get("sha256") or model.get("hash")
        if expected_sha and _signature_accepts(download_params, "expected_sha"):
            kwargs["expected_sha"] = expected_sha
        dest_dir = str(VOLUME_MODELS / dest)
        if str(model.get("source") or "").lower() == "civitai":
            _download_civitai_model_entry(
                model,
                dest_dir,
                download_handler,
                kwargs,
                download_params,
            )
        else:
            url = _resolve_civitai_download_url(model["url"], os.environ.get("CIVITAI_TOKEN"))
            download_handler._download_url(url, dest_dir, **kwargs)
        downloaded = True
        volume.commit()

    if downloaded:
        volume.commit()


def _patch_handler_modules(worker, node_installer, download_handler) -> None:
    if getattr(worker, "_MODAL_PATCHED", False):
        return

    _patch_worker_model_scanner(worker)
    original_check_models = worker._check_models_exist
    original_ensure_nodes = node_installer.ensure_nodes

    def _check_models_exist_and_download(workflow: dict) -> Any:
        job_id = modal.current_function_call_id()
        missing_result = original_check_models(workflow)
        if isinstance(missing_result, tuple):
            missing_models = list(missing_result[0] or [])
        else:
            missing_models = list(missing_result or [])

        downloadable = [m for m in missing_models if m.get("download_url")]
        if not downloadable:
            return missing_result

        total = len(downloadable)
        download_params = inspect.signature(download_handler._download_url).parameters
        for index, model in enumerate(downloadable):
            url = model.get("download_url")
            if isinstance(url, list):
                url = url[0] if url else ""
            if not isinstance(url, str) or not url:
                continue

            url = _resolve_civitai_download_url(url, os.environ.get("CIVITAI_TOKEN"))
            filename = model["filename"]
            dest = _model_dest(model)
            dest_dir = str(VOLUME_MODELS / dest)
            _put_state(
                job_id,
                status="in_progress",
                stage="model_download",
                message=f"Downloading missing model {index + 1}/{total}: {filename}",
                percent=12 + (index / max(total, 1)) * 6,
            )
            kwargs: dict[str, Any] = {
                "filename": filename,
                "job": {"id": job_id, "input": {}},
                "item_index": index,
                "total_items": total,
            }
            if _signature_accepts(download_params, "timeout_sec"):
                kwargs["timeout_sec"] = DOWNLOAD_TIMEOUT
            expected_sha = model.get("sha256") or model.get("hash")
            if expected_sha and _signature_accepts(download_params, "expected_sha"):
                kwargs["expected_sha"] = expected_sha
            download_handler._download_url(url, dest_dir, **kwargs)
            volume.commit()

        volume.commit()
        return original_check_models(workflow)

    def _ensure_nodes_and_commit(workflow: dict, *args, **kwargs) -> list[str]:
        installed = original_ensure_nodes(workflow, *args, **kwargs)
        if installed:
            volume.commit()
        return installed

    worker._check_models_exist = _check_models_exist_and_download
    node_installer.ensure_nodes = _ensure_nodes_and_commit
    worker._MODAL_PATCHED = True


def _load_worker_handler():
    if str(HANDLER_DIR) not in sys.path:
        sys.path.insert(0, str(HANDLER_DIR))
    _patch_legacy_handler_module()
    _patch_worker_output_lists()
    worker = importlib.import_module("worker")
    node_installer = importlib.import_module("node_installer")
    download_handler = importlib.import_module("download_handler")
    _patch_download_timeouts(download_handler)
    _patch_hf_download_auth(download_handler)
    _patch_modal_civitai_auth(download_handler)
    _patch_node_installer_preferred_repos(node_installer)
    _patch_handler_modules(worker, node_installer, download_handler)
    return worker.handler


def _patch_worker_output_lists() -> None:
    """Expose all uploaded outputs from the upstream handler.

    The upstream worker uploads every ComfyUI output, but historically returned
    only the first URL. Batch consumers need the full ordered list.
    """
    worker_path = HANDLER_DIR / "worker.py"
    if not worker_path.exists():
        return
    text = worker_path.read_text(errors="ignore")
    if '"images": output_images' in text and '"videos": output_videos' in text:
        return

    patched = text
    patched = patched.replace(
        'output_images.append({"url": url, "size_bytes": img["size_bytes"]})',
        'output_images.append({"url": url, "size_bytes": img["size_bytes"], "filename": img.get("filename", "")})',
    )
    patched = patched.replace(
        'output_videos.append({"url": url, "size_bytes": vid["size_bytes"]})',
        'output_videos.append({"url": url, "size_bytes": vid["size_bytes"], "filename": vid.get("filename", "")})',
    )
    patched = patched.replace(
        'output = {"url": primary["url"] if primary else None}',
        'output = {"url": primary["url"] if primary else None, "images": output_images, "videos": output_videos}',
    )
    if patched != text:
        worker_path.write_text(patched)


def _fetch_object_info() -> dict[str, Any]:
    import urllib.request

    with urllib.request.urlopen(f"http://{COMFY_HOST}/object_info", timeout=30) as r:
        data = json.loads(r.read())
    return data if isinstance(data, dict) else {}


def _class_types_from_api_workflow(workflow: dict[str, Any]) -> set[str]:
    return {
        str(node.get("class_type"))
        for node in workflow.values()
        if isinstance(node, dict) and node.get("class_type")
    }


def _convert_ui_workflow_for_handler(
    job_id: str,
    job_input: dict[str, Any],
    node_installer,
    download_handler=None,
) -> dict[str, Any]:
    from comfy_gen import workflow_format

    workflow = job_input.get("workflow")
    if job_input.get("workflow_format") != "ui" and not workflow_format.is_ui_workflow(workflow):
        return job_input
    if not isinstance(workflow, dict):
        raise ValueError("UI workflow payload must be a JSON object")
    if node_installer is None:
        raise RuntimeError("Cannot convert UI workflow because node_installer is not loaded")
    if download_handler is not None:
        _download_ui_model_metadata(job_id, workflow, download_handler)

    _put_state(
        job_id,
        status="in_progress",
        stage="workflow_convert",
        message="Converting UI workflow to API format",
        percent=4,
    )

    object_info = _fetch_object_info()
    skeleton = workflow_format.ui_workflow_skeleton(workflow)
    missing_types = sorted(_class_types_from_api_workflow(skeleton) - set(object_info.keys()))
    installed: list[str] = []
    if missing_types:
        _put_state(
            job_id,
            status="in_progress",
            stage="node_check",
            message=f"Installing {len(missing_types)} missing custom node(s) for UI conversion",
            percent=6,
        )

        def _node_progress(msg: str) -> None:
            _put_state(job_id, status="in_progress", stage="node_check", message=msg, percent=7)

        installed = list(node_installer.ensure_nodes(skeleton, progress_fn=_node_progress) or [])
        if installed:
            volume.commit()
        object_info = _fetch_object_info()

    still_missing = sorted(
        _class_types_from_api_workflow(skeleton)
        - set(object_info.keys())
        # Loose display/helper nodes from an unknown pack can't change the
        # result; ui_to_api_workflow leaves them out.
        - workflow_format.disconnected_ui_types(workflow)
    )
    if still_missing:
        names = ", ".join(still_missing)
        raise RuntimeError(
            "Cannot convert UI workflow because ComfyUI does not expose "
            f"object_info for: {names}"
        )

    converted = workflow_format.ui_to_api_workflow(workflow, object_info)
    converted_input = dict(job_input)
    converted_input["workflow"] = converted
    converted_input["workflow_format"] = "api"
    converted_input["ui_workflow_converted"] = True
    converted_input["installed_nodes"] = installed
    _put_state(
        job_id,
        status="in_progress",
        stage="workflow_convert",
        message=f"Converted UI workflow ({len(converted)} nodes)",
        percent=8,
    )
    return converted_input


def _is_prepare_command(job_input: dict[str, Any]) -> bool:
    return isinstance(job_input, dict) and job_input.get("command") == "prepare"


def _prepare_job_input(job_input: dict[str, Any]) -> dict[str, Any]:
    """The prepare function only ever prepares, whatever command it is sent."""
    return {**job_input, "command": "prepare"}


def _missing_model_list(missing_result: Any) -> list[dict[str, Any]]:
    if isinstance(missing_result, tuple):
        missing_result = missing_result[0] if missing_result else []
    return [dict(m) for m in (missing_result or []) if isinstance(m, dict)]


def _prepare_workflow(
    job_id: str,
    job_input: dict[str, Any],
    worker,
    node_installer,
    download_handler,
) -> dict[str, Any]:
    """Install a workflow's custom nodes and models on the Volume; queue nothing.

    UI workflows are converted to API format (installing their nodes and any
    models their metadata links). API workflows get missing node types
    installed. Both then go through the worker's model check, which downloads
    Manager-known models to the Volume. Returns the API workflow and what was
    installed, downloaded, and is still missing.
    """
    from comfy_gen import workflow_format

    workflow = job_input.get("workflow")
    source_format = workflow_format.workflow_format(workflow)
    if job_input.get("workflow_format") == "ui" and workflow_format.is_ui_workflow(workflow):
        source_format = "ui"
    if source_format not in ("api", "ui"):
        raise ValueError("prepare needs a ComfyUI API or UI format workflow")

    downloaded: list[str] = []
    original_download = download_handler._download_url

    def _tracking_download(url, dest_dir, *args, **kwargs):
        result = original_download(url, dest_dir, *args, **kwargs)
        name = kwargs.get("filename") or (result.get("filename") if isinstance(result, dict) else None)
        if name and name not in downloaded:
            downloaded.append(str(name))
        return result

    download_handler._download_url = _tracking_download
    try:
        installed: list[str] = []
        missing_node_types: list[str] = []
        if source_format == "ui":
            converted = _convert_ui_workflow_for_handler(
                job_id, {"workflow": workflow, "workflow_format": "ui"}, node_installer, download_handler,
            )
            api_workflow = converted["workflow"]
            installed = list(converted.get("installed_nodes") or [])
        else:
            api_workflow = workflow
            _put_state(job_id, status="in_progress", stage="node_check", message="Checking custom nodes", percent=5)
            object_info = _fetch_object_info()
            missing_types = sorted(_class_types_from_api_workflow(api_workflow) - set(object_info))
            if missing_types:
                _put_state(
                    job_id,
                    status="in_progress",
                    stage="node_check",
                    message=f"Installing {len(missing_types)} missing custom node type(s)",
                    percent=10,
                )

                def _node_progress(msg: str) -> None:
                    _put_state(job_id, status="in_progress", stage="node_check", message=msg, percent=15)

                installed = list(node_installer.ensure_nodes(api_workflow, progress_fn=_node_progress) or [])
                if installed:
                    volume.commit()
                object_info = _fetch_object_info()
            missing_node_types = sorted(_class_types_from_api_workflow(api_workflow) - set(object_info))

        _put_state(job_id, status="in_progress", stage="model_check", message="Checking models", percent=40)
        missing_models = _missing_model_list(worker._check_models_exist(api_workflow))
    finally:
        download_handler._download_url = original_download

    return {
        "ok": True,
        "command": "prepare",
        "source_format": source_format,
        "converted": source_format == "ui",
        "workflow": api_workflow,
        "installed_nodes": installed,
        "missing_node_types": missing_node_types,
        "downloaded_models": downloaded,
        "missing_models": missing_models,
    }


def _is_health_command(job_input: dict[str, Any]) -> bool:
    return isinstance(job_input, dict) and job_input.get("command") == "health"


def _health_result(job_id: str, started: float) -> dict[str, Any]:
    return {
        "ok": True,
        "version": os.environ.get("COMFY_GEN_WORKER_VERSION") or WORKER_VERSION,
        "job_id": job_id,
        "elapsed_seconds": int(time.time() - started),
    }


def _is_batch_job_input(job_input: dict[str, Any]) -> bool:
    return isinstance(job_input.get("batch_jobs"), list)


def _output_items(result: dict[str, Any], key: str) -> list[dict[str, Any]]:
    output = result.get("output") if isinstance(result.get("output"), dict) else {}
    items = output.get(key) if isinstance(output, dict) else None
    if isinstance(items, list):
        return [item for item in items if isinstance(item, dict) and item.get("url")]
    return []


def _output_url(result: dict[str, Any]) -> str:
    output = result.get("output") if isinstance(result.get("output"), dict) else {}
    if isinstance(output, dict) and output.get("url"):
        return str(output["url"])
    if result.get("url"):
        return str(result["url"])
    return ""


# A published batch item keeps only the end of the ComfyUI log: errors such
# as "Failed to validate prompt" land there, and the job store stays small.
_BATCH_ITEM_LOG_TAIL = 4000


def _batch_item_summary(index: int, item_result: dict[str, Any]) -> dict[str, Any]:
    """One finished batch item, as published in the job state while the rest
    of the batch still runs."""
    summary: dict[str, Any] = {"batch_index": index, "ok": bool(item_result.get("ok", True))}
    error = item_result.get("error_message") or item_result.get("error")
    if error:
        summary["error_message"] = str(error)
    for key in ("error_type", "missing_models"):
        if item_result.get(key):
            summary[key] = item_result[key]
    output = item_result.get("output")
    if isinstance(output, dict):
        trimmed = dict(output)
        if isinstance(trimmed.get("logs"), str):
            trimmed["logs"] = trimmed["logs"][-_BATCH_ITEM_LOG_TAIL:]
        summary["output"] = trimmed
    return summary


def _run_batch_jobs(
    *,
    job_id: str,
    started: float,
    job_input: dict[str, Any],
    handler,
    node_installer,
    download_handler,
) -> dict[str, Any]:
    batch_jobs = [item for item in job_input.get("batch_jobs", []) if isinstance(item, dict)]
    total = len(batch_jobs)
    if total <= 0:
        return {"ok": False, "error_message": "batch_jobs must contain at least one workflow input"}

    timeout = int(job_input.get("timeout") or max(int(item.get("timeout") or 0) for item in batch_jobs) or 600)
    item_results: list[dict[str, Any]] = []
    output_images: list[dict[str, Any]] = []
    output_videos: list[dict[str, Any]] = []
    batch_done: list[dict[str, Any]] = []
    ok = True

    for index, item_input in enumerate(batch_jobs):
        item_number = index + 1
        _put_state(
            job_id,
            status="in_progress",
            stage="batch",
            message=f"Running batch item {item_number}/{total}",
            percent=5 + (index / total) * 90,
            batch_index=index,
            batch_total=total,
        )
        try:
            current_input = dict(item_input)
            current_input.setdefault("timeout", timeout)
            current_input = _convert_ui_workflow_for_handler(job_id, current_input, node_installer, download_handler)
            item_result = handler({"id": job_id, "input": current_input})
            if not isinstance(item_result, dict):
                item_result = {"ok": True, "result": item_result}
            if isinstance(item_result.get("error_message"), str):
                item_result["error_message"] = item_result["error_message"].replace("network volume", "Modal Volume")
        except BaseException as exc:
            ok = False
            detail = str(exc)
            item_result = {
                "ok": False,
                "error_message": f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__,
            }

        item_result.setdefault("batch_index", index)
        item_results.append(item_result)
        if not item_result.get("ok", True):
            ok = False
        # Publish the item now, so the caller can show it before the batch ends.
        batch_done.append(_batch_item_summary(index, item_result))
        _put_state(job_id, batch_done=list(batch_done))

        images = _output_items(item_result, "images")
        videos = _output_items(item_result, "videos")
        if images:
            for image in images:
                output_images.append({**image, "batch_index": index})
        if videos:
            for video in videos:
                output_videos.append({**video, "batch_index": index})
        if not images and not videos:
            fallback_url = _output_url(item_result)
            if fallback_url:
                output_images.append({"url": fallback_url, "batch_index": index})

    first_url = (
        output_videos[0]["url"]
        if output_videos
        else output_images[0]["url"]
        if output_images
        else ""
    )
    return {
        "ok": ok,
        "output": {
            "url": first_url,
            "images": output_images,
            "videos": output_videos,
            "items": item_results,
            "urls": [item["url"] for item in [*output_images, *output_videos] if item.get("url")],
        },
        "job_id": job_id,
        "elapsed_seconds": int(time.time() - started),
    }


def _execute_job(job_input: dict[str, Any]) -> dict[str, Any]:
    """Run a ComfyGen command or workflow inside the current Modal container."""
    job_id = modal.current_function_call_id()
    started = time.time()
    _apply_job_tokens(job_input)
    _put_state(job_id, status="in_progress", stage="init", message="Preparing Modal worker", percent=0)

    try:
        if _is_health_command(job_input):
            result = _health_result(job_id, started)
            _put_state(job_id, status="completed", stage="completed", message="completed", percent=100, result=result)
            return result

        _start_comfyui()
        handler = _load_worker_handler()
        node_installer = sys.modules.get("node_installer")
        download_handler = sys.modules.get("download_handler")
        if _is_prepare_command(job_input):
            result = _prepare_workflow(
                job_id, job_input, sys.modules.get("worker"), node_installer, download_handler,
            )
        elif _is_batch_job_input(job_input):
            result = _run_batch_jobs(
                job_id=job_id,
                started=started,
                job_input=job_input,
                handler=handler,
                node_installer=node_installer,
                download_handler=download_handler,
            )
        else:
            job_input = _convert_ui_workflow_for_handler(job_id, job_input, node_installer, download_handler)
            result = handler({"id": job_id, "input": job_input})
        if not isinstance(result, dict):
            result = {"ok": True, "result": result}
        if isinstance(result.get("error_message"), str):
            result["error_message"] = result["error_message"].replace("network volume", "Modal Volume")
        result.setdefault("job_id", job_id)
        result.setdefault("elapsed_seconds", int(time.time() - started))
        status = "completed" if result.get("ok", True) else "failed"
        _put_state(job_id, status=status, stage=status, message=status, percent=100, result=result)
        volume.commit()
        return result
    except BaseException as e:
        detail = str(e)
        error = f"{type(e).__name__}: {detail}" if detail else type(e).__name__
        tb = traceback.format_exc()
        print(tb, flush=True)
        _put_state(
            job_id,
            status="failed",
            stage="failed",
            message=error,
            percent=100,
            error=error,
            traceback=tb[-4000:],
        )
        raise


@app.function(
    image=image,
    gpu=GPU_TYPE,
    volumes={str(VOLUME_MOUNT): volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    timeout=FUNCTION_TIMEOUT,
    startup_timeout=900,
    max_containers=MAX_CONTAINERS,
    scaledown_window=SCALEDOWN_WINDOW,
    single_use_containers=SINGLE_USE_CONTAINERS,
    name="run_job",
)
def run_job(job_input: dict[str, Any]) -> dict[str, Any]:
    """Run a ComfyGen command or workflow inside Modal."""
    return _execute_job(job_input)


# One container at a time: installs write the shared custom_nodes folder.
@app.function(
    image=image,
    gpu=PREPARE_GPU_TYPE,
    volumes={str(VOLUME_MOUNT): volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    timeout=FUNCTION_TIMEOUT,
    startup_timeout=900,
    max_containers=1,
    scaledown_window=SCALEDOWN_WINDOW,
    single_use_containers=SINGLE_USE_CONTAINERS,
    name=PREPARE_FUNCTION_NAME,
)
def prepare_job(job_input: dict[str, Any]) -> dict[str, Any]:
    """Install a workflow's nodes and models on the Volume, on a small GPU."""
    return _execute_job(_prepare_job_input(job_input))


@app.local_entrypoint()
def main() -> None:
    print(json.dumps({"app": APP_NAME, "functions": ["run_job", PREPARE_FUNCTION_NAME], "volume": VOLUME_NAME}))
