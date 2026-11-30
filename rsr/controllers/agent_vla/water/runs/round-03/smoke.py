from pathlib import Path
import hashlib
import json
import os
import socket
import subprocess
import sys
import time

run=Path(__file__).resolve().parent
runtime=run/"runtime"
name,mode,gpu,source=sys.argv[1:]
engine="/home/user/miniconda3/envs/zetta-isaacsim/bin/python"
target=run/"smoke"/name
target.mkdir(parents=True)
current=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used",
                                 "--format=csv,noheader,nounits"],text=True)
_,uuid,mem=next([i.strip() for i in x.split(",")] for x in current.splitlines() if x.split(",")[0].strip()==gpu)
apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader"],text=True)
verified = run/f"smoke-gpu{gpu}-check.txt"
discoveries={int(x.split()[0]) for x in verified.read_text().splitlines()} if verified.exists() else set()
occupants={int(x.split(",")[1]) for x in apps.splitlines() if x.startswith(uuid)}
assert occupants <= discoveries and int(mem) < 128 + 400 * len(discoveries), (gpu,current,apps)
def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        return s.getsockname()[1]
inputs=run.parent/"pi05_multitask900_pen_physics_v1"
model=inputs/"pi05-lift-rtc-v4-sim-pen20-water15-phone7-900"
source_trial = (run.parent/"round-02/prepared/layout-07/trial.json" if source=="round02-layout07"
                else inputs/"water_finger20n_v1"/f"pourwater--episode{source}"/"trial.json")
trial=json.loads(source_trial.read_text())
trial["trial_id"]=f"water-v3-smoke-{name}"
trial["vla"]["port"]=port()
trial["gateway"]["port"]=port()
assert trial["vla"]["port"]!=trial["gateway"]["port"]
if mode=="smoke-left-budget":
    trial["runner_limits"]["max_tool_attempts"]=5
if mode in {"smoke-left-elevated","smoke-left-replan","smoke-left-replan-challenge"}:
    # The measured fixture replays 474 points before gateway observations
    # start. Reserve room for the isolated return and a committed handback.
    # Scored trials keep their original task horizons.
    task=json.loads(Path(trial["environment"]["task"]).read_text())
    task["max_steps"]+=180 if mode=="smoke-left-elevated" else 450
    diagnostic_task=target/"task-smoke-with-return-budget.json"
    diagnostic_task.write_text(json.dumps(task,indent=2)+"\n")
    trial["environment"]["task"]=str(diagnostic_task)
    backend_path=Path(trial["environment"]["model_contract"])
    backend=json.loads(backend_path.read_text())
    execution_path=backend_path.parent/backend["execution_config"]
    execution=json.loads(execution_path.read_text())
    execution["task_sha256"]=hashlib.sha256(diagnostic_task.read_bytes()).hexdigest()
    execution["assumptions"].append("Isolated full-return smoke extends the task horizon after replay; scored trials are excluded.")
    diagnostic_execution=target/"diagnostic_execution.json"
    diagnostic_execution.write_text(json.dumps(execution,indent=2)+"\n")
    backend["execution_config"]=diagnostic_execution.name
    backend["execution_config_sha256"]=hashlib.sha256(diagnostic_execution.read_bytes()).hexdigest()
    diagnostic_backend=target/"diagnostic_backend.json"
    diagnostic_backend.write_text(json.dumps(backend,indent=2)+"\n")
    trial["environment"]["model_contract"]=str(diagnostic_backend)
config=target/"trial.json"
config.write_text(json.dumps(trial,indent=2)+"\n")
common=dict(os.environ,PYTHONPATH=str(runtime),CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=gpu,
            ARX_ISAAC_GPU=gpu,PI05_ARX_BUNDLE=str(model),
            PI05_OPENPI_SOURCE="/opt/external/pi05-lift-rtc-v4-18000/code/openpi",
            PORT=str(trial["vla"]["port"]),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",PYTHONUNBUFFERED="1")
for key,kind in (("HOME","home"),("TMPDIR","tmp"),("XDG_CACHE_HOME","home/cache"),("XDG_CONFIG_HOME","home/config"),("XDG_DATA_HOME","home/data"),("XDG_RUNTIME_DIR","home/runtime")):
    p=target/kind
    p.mkdir(parents=True,exist_ok=True)
    p.chmod(0o700)
    common[key]=str(p)
log=target/"policy.log"
with log.open("wb") as f:
    server=subprocess.Popen(["bash","scripts/deployment/start_pi05_arx_server.sh"],cwd=runtime,env=common,
                            stdout=f,stderr=subprocess.STDOUT)
print("policy",gpu,server.pid,flush=True)
try:
    deadline=time.monotonic()+700
    while "Pi0.5 ready at" not in log.read_text():
        if server.poll() is not None or time.monotonic()>deadline:
            raise RuntimeError("policy startup failed")
        time.sleep(.5)
    env=dict(common,POURWATER_V3_PROTOCOL=mode,POURWATER_V3_DEBUG_STACK="1")
    if name.endswith("-headless"):
        env.update(ARX_ISAAC_NO_CAMERAS="1",
                   POURWATER_V3_SMOKE_FIXTURE=str(run/"smoke/fixtures"/(f"{source}-screened.json" if ("screened" in name or "collider-frame" in name or "self-clearance" in name or "narrow" in name) else f"{source}-clearance.json" if "clearance" in name else f"{source}-approach.json" if "approach" in name else f"{source}.json")))
    if mode=="smoke-left-replan-challenge":
        env["POURWATER_V3_SMOKE_FIXTURE"]=str(run/"smoke/fixtures/004-screened.json")
    if mode=="smoke-left-replan":
        env["POURWATER_V3_SMOKE_FIXTURE"]=str(run/"smoke/fixtures/round02-layout07.json")
        env["POURWATER_V3_SMOKE_PREGRASP"]=str(run/"smoke/fixtures/round02-layout07-pregrasp.json")
    side = "none" if name.endswith("-headless") else "right"
    with (target/"rollout.log").open("wb") as f:
        runner=subprocess.Popen([engine,"-m","scripts.deployment.run_arx_evolution_rollout",
                                 "--trial-config",str(config),"--output",str(target/"rollout"),
                                 "--sim-backend","isaacsim","--render-side-front",side,"--side-front-resolution","640","360","--no-render-videos"],
                                cwd=runtime,env=env,stdout=f,stderr=subprocess.STDOUT)
        print("rollout",gpu,runner.pid,flush=True)
        code=runner.wait()
    print("done",code,flush=True)
    raise SystemExit(code)
finally:
    if server.poll() is None:
        server.terminate()
        try:
            server.wait(20)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
