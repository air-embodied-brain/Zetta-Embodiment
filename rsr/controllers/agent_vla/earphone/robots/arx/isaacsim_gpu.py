"""Resolve physical GPU selection before Isaac Sim initializes CUDA."""
from __future__ import annotations

import os
import re
import subprocess


def _gpu_index(selector: str) -> int:
    selector = selector.split(",", 1)[0].strip()
    if not selector:
        raise ValueError("GPU selector is empty")
    try:
        index = int(selector)
    except ValueError:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            text=True,
        )
        matches = []
        for line in output.splitlines():
            fields = [field.strip() for field in line.split(",", 1)]
            if len(fields) == 2 and (fields[1] == selector or fields[1].endswith(selector)):
                matches.append(int(fields[0]))
        if len(matches) != 1:
            raise ValueError(f"cannot resolve Isaac GPU selector {selector!r}")
        index = matches[0]
    if index < 0:
        raise ValueError(f"Isaac GPU index must be non-negative, got {index}")
    return index


def consume_isaac_gpu_selection(environ=None) -> int | None:
    """Select the host GPU and remove CUDA masking before Kit starts.

    Isaac Sim's Vulkan and CUDA device indices refer to the host device list.
    CUDA_VISIBLE_DEVICES instead renumbers a masked device to ordinal zero and
    can prevent Kit's GPU Foundation from discovering it, so the native
    selection must be resolved before removing that mask.
    """
    environ = os.environ if environ is None else environ
    explicit = environ.get("ARX_ISAAC_GPU")
    visible = environ.get("CUDA_VISIBLE_DEVICES")
    selector = explicit if explicit is not None else visible
    if selector is None:
        return None
    index = _gpu_index(selector)
    environ.pop("CUDA_VISIBLE_DEVICES", None)

    args = environ.get("OMNI_KIT_ARGS", "")
    args = re.sub(r"(?:^|\s)--/physics/cudaDevice=\S+", "", args)
    args = re.sub(r"(?:^|\s)--/renderer/activeGpu=\S+", "", args)
    environ["OMNI_KIT_ARGS"] = (
        f"{args.strip()} --/physics/cudaDevice={index} --/renderer/activeGpu={index}"
    ).strip()
    return index


def configure_isaac_app_gpu(app_config: dict, selected_gpu: int | None,
                            default_gpu: int | None = None) -> None:
    gpu = selected_gpu if selected_gpu is not None else default_gpu
    if gpu is not None:
        app_config.update(active_gpu=gpu, physics_gpu=gpu, multi_gpu=False)
