from pathlib import Path
import concurrent.futures
import itertools
import hashlib
import json
import os
import socket
import subprocess
import time

run = Path(__file__).resolve().parent
repo = Path.cwd()
cohort = repo / "runs/pi05_multitask900_pen_physics_v1/water_finger20n_v1"
model = cohort.parent / "pi05-lift-rtc-v4-sim-pen20-water15-phone7-900"
isaac = "/home/user/miniconda3/envs/zetta-isaacsim/bin/python"
gateway = run / "gateway-python"
gateway.write_text('#!/bin/bash\nexport XDG_CACHE_HOME="$HOME/cache"\nexec ' + isaac + ' "$@"\n')
gateway.chmod(0o755)
batch = json.loads((cohort / "batch.json").read_text())
assert len(batch["episodes"]) == 10
free = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
compute = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
occupied = {line.split(",")[0].strip() for line in compute.splitlines()}
inventory = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
uuids = {int(index): uuid.strip() for index, uuid in (line.split(",") for line in inventory.splitlines())}
# Kit creates small discovery CUDA contexts on every GPU; accept only those
# from this exact workspace while this launcher's GPU 2 slot is idle.
gpus = [2]
mem = dict((int(i), int(m)) for i, m in (line.split(",") for line in free.splitlines()))
assert mem[2] < 8192
slot_applications = [int(line.split(",")[1]) for line in compute.splitlines()
                     if line.split(",")[0].strip() == uuids[2]]
accepted = {int(x) for x in (run / "gpu2_discovery_pids.txt").read_text().split()}
for pid in slot_applications:
    assert pid in accepted, (pid, "unexpected GPU 2 owner")
(run / "gpu_inventory_retry.txt").write_text(free + inventory + compute)
jobs = []
ports = set()
def available_port():
    while True:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            if port not in ports:
                ports.add(port)
                return port

shared_port = available_port()
for index, entry in enumerate(batch["episodes"]):
    name = entry["id"]
    if name[-3:] not in ("004", "005", "007"):
        continue
    assert (cohort / name / "READY.json").is_file()
    scene = cohort / name / "episode_000000"
    params = json.loads((scene / "task.yaml").read_text())["success"]
    assert params["evaluator"] == "water_pour_progress_v1"
    assert all(params["parameters"][key] == value for key, value in {"fluid_fraction_in_cup": 0.4, "max_spilled_fraction": 0.05, "kettle_lift_m": 0.05, "cup_lift_m": 0.05}.items())
    assert not (scene / "initialized_staging.json").exists()
    trial = json.loads((cohort / name / "trial.json").read_text())
    trial.update(trial_id=name + "-inspection-v3", mode="baseline")
    trial["environment"].update(scene=str(scene), mapping=str(scene / "mapping.json"), task=str(scene / "task.yaml"), model_contract=str(scene / "pi05_backend.json"))
    trial["vla"]["port"] = shared_port
    trial["gateway"].update(python=isaac, port=available_port(), runtime_limits=str(cohort / name / "runtime_limits.json"))
    settings = run / "inputs_retry" / name
    settings.mkdir(parents=True)
    (settings / "trial.json").write_text(json.dumps(trial, indent=2) + "\n")
    jobs.append({"id": name, "gpu": gpus[index % len(gpus)], "vla_port": trial["vla"]["port"], "gateway_port": trial["gateway"]["port"], "task_sha256": hashlib.sha256((scene / "task.yaml").read_bytes()).hexdigest(), "reset_seed": trial["environment"]["seed"], "inference_seed": trial["vla"]["inference_seed"]})
(run / "retry_manifest.json").write_text(json.dumps({"model": str(model), "jobs": jobs}, indent=2) + "\n")

env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="2",
           ARX_ISAAC_GPU="2", PI05_ARX_BUNDLE=str(model),
           PI05_OPENPI_SOURCE="/opt/external/pi05-lift-rtc-v4-18000/code/openpi",
           PORT=str(shared_port), ARX_ISAAC_GATEWAY_PYTHON=str(gateway),
           OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           PYTHONUNBUFFERED="1")
with (run / "policy_retry.log").open("wb") as policy_log:
    server = subprocess.Popen(["bash", "scripts/deployment/start_pi05_arx_server.sh"],
                              env=env, stdout=policy_log, stderr=subprocess.STDOUT)
    print("GPU 2 dedicated retry policy PID", server.pid, flush=True)
    try:
        deadline = time.monotonic() + 700
        while "Pi0.5 ready at" not in (run / "policy_retry.log").read_text(errors="replace"):
            if server.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("policy failed to become ready")
            time.sleep(1)
        for job in jobs:
            name = job["id"]
            settings = run / "inputs_retry" / name
            episode_env = env.copy()
            for key, part in [("HOME", "home"), ("XDG_CACHE_HOME", "home/cache"),
                              ("XDG_CONFIG_HOME", "home/config"), ("XDG_DATA_HOME", "home/data"),
                              ("XDG_RUNTIME_DIR", "home/runtime"), ("TMPDIR", "tmp")]:
                path = settings / part
                path.mkdir(parents=True, exist_ok=True)
                path.chmod(0o700)
                episode_env[key] = str(path)
            with (settings / "rollout.log").open("wb") as rollout_log:
                runner = subprocess.Popen([isaac, "-m", "scripts.deployment.run_arx_evolution_rollout",
                                           "--trial-config", str(settings / "trial.json"), "--output", str(run / name),
                                           "--sim-backend", "isaacsim", "--render-side-front", "right",
                                           "--side-front-resolution", "640", "360", "--record-arm-tracking"],
                                          env=episode_env, stdout=rollout_log, stderr=subprocess.STDOUT)
                print(name, "GPU 2 rollout PID", runner.pid, flush=True)
                code = runner.wait()
            (settings / "exit_status").write_text(str(code) + "\n")
            print(name, "done", code, flush=True)
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
