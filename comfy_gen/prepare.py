"""`comfy-gen prepare`: get a workflow ready to run, without generating.

Runs on the Modal app's small-GPU prepare function. It starts ComfyUI, installs
missing custom nodes to the Volume, downloads the models the workflow links
(UI metadata) or ComfyUI-Manager knows, and converts UI workflows to API
format. The result carries the API workflow plus what was installed,
downloaded, and is still missing.
"""

from __future__ import annotations

import json
from typing import Any

from comfy_gen import output

PREPARE_FUNCTION_NAME = "prepare_job"


def submit_prepare(
    workflow_path: str,
    timeout: int = 3600,
    poll_interval: int = 5,
    app_name: str | None = None,
) -> dict[str, Any]:
    """Prepare the workflow at ``workflow_path`` on Modal and return the result."""
    from comfy_gen import modal_client
    from comfy_gen import workflow_format as wf_format

    with open(workflow_path) as f:
        workflow = json.load(f)

    workflow_kind = wf_format.workflow_format(workflow)
    if workflow_kind == "unknown":
        raise ValueError(
            "Workflow is not recognized as ComfyUI API or UI format. "
            "Use an API workflow or a UI workflow saved from ComfyUI."
        )

    output.log(f"Preparing {workflow_kind.upper()} workflow on Modal (installs nodes and models)...")
    job_id = modal_client.submit_job(
        {"command": "prepare", "workflow": workflow, "workflow_format": workflow_kind},
        app_name=app_name,
        function_name=PREPARE_FUNCTION_NAME,
    )
    output.log(f"Job submitted: {job_id}")
    return modal_client.poll_job(job_id=job_id, timeout=timeout, poll_interval=poll_interval)
