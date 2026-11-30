"""Free-memory-ranked GPU leases for short-lived offline PRM workers."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import tempfile
import time


def query_gpus() -> list[dict]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=10,
    )
    devices = []
    for line in result.stdout.splitlines():
        index, uuid, total, free, utilization = (part.strip() for part in line.split(","))
        devices.append({"index": index, "uuid": uuid, "total_mib": float(total),
                        "free_mib": float(free), "utilization": float(utilization)})
    if not devices:
        raise RuntimeError("no GPUs available for PRM")
    return devices


@contextmanager
def gpu_lease(config: dict, deadline: float):
    """Hold UUID-based host locks until the scoring subprocess and workers exit.

    PRM deliberately has a separate pool from the renderer's CUDA mask. An
    explicit gpu_devices list restricts it; otherwise all host GPUs are ranked.
    Locks coordinate this user's PRM jobs, including different campaigns.
    """
    lock_dir = Path(tempfile.gettempdir()) / f"arx-prm-gpus-{os.getuid()}"
    lock_dir.mkdir(mode=0o700, exist_ok=True)
    required_mib = (config["gpu_memory_gib"] + 1) * 1024
    requested = config.get("gpu_devices")
    announced = False
    while time.monotonic() < deadline:
        devices = query_gpus()
        if requested is not None:
            unknown = set(requested) - {value for gpu in devices for value in (gpu["index"], gpu["uuid"])}
            if unknown:
                raise ValueError(f"unknown PRM GPU devices: {sorted(unknown)}")
            devices = [gpu for gpu in devices if gpu["index"] in requested or gpu["uuid"] in requested]
        if len(devices) < config["tensor_parallel_size"]:
            raise ValueError("PRM GPU pool is smaller than tensor_parallel_size")
        devices.sort(key=lambda gpu: (-gpu["free_mib"], gpu["utilization"], gpu["index"]))
        locks, selected = [], []
        try:
            for gpu in devices:
                if gpu["free_mib"] < required_mib:
                    continue
                handle = (lock_dir / f"{gpu['uuid']}.lock").open("a")
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                    continue
                locks.append(handle)
                selected.append(gpu)
                if len(selected) == config["tensor_parallel_size"]:
                    # Recheck after locking in case another job just consumed VRAM.
                    current = {gpu["uuid"]: gpu for gpu in query_gpus()}
                    if all(current.get(gpu["uuid"], {}).get("free_mib", 0) >= required_mib for gpu in selected):
                        print(f"PRM GPUs={[gpu['index'] for gpu in selected]} "
                              f"budget={config['gpu_memory_gib']} GiB/device "
                              f"free_GiB={[round(current[gpu['uuid']]['free_mib'] / 1024, 2) for gpu in selected]}",
                              flush=True)
                        yield selected
                        return
                    break
        finally:
            for handle in locks:
                handle.close()
        if not announced:
            print("PRM waiting for a free GPU lease and sufficient VRAM", flush=True)
            announced = True
        time.sleep(min(2, max(0, deadline - time.monotonic())))
    raise TimeoutError("PRM timed out waiting for free GPUs")
