"""Manage project-owned Cosmos policy servers without modifying weight sources."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]

def confined(path):
    result = Path(path).resolve()
    if not result.is_relative_to(ROOT):
        raise ValueError(f"Output must remain under {ROOT}")
    result.mkdir(parents=True, exist_ok=True)
    return result

def runtime_env(output, gpu=None):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key, sub in {
        "XDG_CACHE_HOME": "cache", "HF_HOME": "cache/huggingface",
        "TORCH_HOME": "cache/torch", "TRITON_CACHE_DIR": "cache/triton",
        "TORCHINDUCTOR_CACHE_DIR": "cache/torchinductor",
        "CUDA_CACHE_PATH": "cache/cuda", "TMPDIR": "tmp",
        "IMAGINAIRE_OUTPUT_ROOT": "imaginaire",
    }.items():
        env[key] = str(confined(output / sub))
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", COSMOS_TRAINING="0", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
               WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return env

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["start", "status", "stop"])
    ap.add_argument("--config", type=Path, default=ROOT / "configs/local_runtime.json")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    root = confined(ROOT / cfg["server_output"])
    registry = root / "processes.json"
    entries = json.loads(registry.read_text()) if registry.exists() else []
    def alive(e):
        p = Path(f'/proc/{e["pid"]}/cmdline')
        return p.exists() and str(root / str(e["port"])).encode() in p.read_bytes()
    if args.command == "status":
        for e in entries:
            e = dict(e)
            e["alive"] = alive(e)
            e["ready"] = (root / str(e["port"]) / "ready.json").exists() and e["alive"]
            print(json.dumps(e))
        return
    if args.command == "stop":
        for e in entries:
            if alive(e):
                os.killpg(e["pid"], signal.SIGTERM)
        return
    if any(alive(e) for e in entries):
        raise RuntimeError("Owned policy servers already running; inspect status first")
    entries = []
    for gpu, port in zip(cfg["gpus"], cfg["ports"], strict=True):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
        out = confined(root / str(port))
        (out / "ready.json").unlink(missing_ok=True)
        env = runtime_env(out, gpu)
        env.update(EDGE_MODEL_PATH=cfg["checkpoint"], WAN_VAE_PATH=cfg["vae"])
        command = [
            cfg["policy_python"], "-m",
            "cosmos_framework.scripts.action_policy_server_arx_task7_edge",
            "--checkpoint-path", cfg["checkpoint"], "--config-file", cfg["policy_config"],
            "--action-normalization", "auto", "--output-dir", str(out),
            "--host", "127.0.0.1", "--port", str(port),
            "--seed", "42", "--deterministic-seed", "--action-chunk-size", "32",
            "--served-action-steps", "32", "--num-steps", "4",
            "--conditioning-fps", "15", "--guidance", "1.0",
            "--shift", "10.0", "--sigma-max", "80.0", "--resolution", "480",
            "--max-state-echo-error", "0.05", "--ready-file", str(out / "ready.json"),
        ]
        with (out / "process.log").open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT / cfg["framework"],
                env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        entries.append(dict(pid=process.pid, gpu=gpu, port=port, command=command,
                            started=time.time(), output=str(out)))
        temporary = registry.with_suffix(".tmp")
        temporary.write_text(json.dumps(entries, indent=2))
        temporary.replace(registry)
        print(json.dumps(dict(pid=process.pid, gpu=gpu, port=port)))

if __name__ == "__main__":
    main()
