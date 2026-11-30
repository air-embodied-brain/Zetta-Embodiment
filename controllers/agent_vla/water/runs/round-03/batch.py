"""Freeze and launch the ten matched PourWater Round 3 pairs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import time

RUN=Path(__file__).resolve().parent
RUNTIME=RUN/"runtime"
ISAAC="/home/user/miniconda3/envs/zetta-isaacsim/bin/python"
INPUTS=RUN.parent/"pi05_multitask900_pen_physics_v1"
MODEL=INPUTS/"pi05-lift-rtc-v4-sim-pen20-water15-phone7-900"
MODEL_IDENTITY=("MODEL_INFO.json","params/_METADATA","params/manifest.ocdbt",
                "params/ocdbt.process_0/manifest.ocdbt","assets/lift/norm_stats.json")

def read(path):
    return json.loads(path.read_text())

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def write(path,value):
    assert not path.exists(), path
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n")

def idle_gpus():
    query=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used,utilization.gpu",
                                   "--format=csv,noheader,nounits"],text=True)
    apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader"],text=True)
    occupied={line.split(",")[0].strip() for line in apps.splitlines()}
    return [int(i) for i,u,m,p in (map(str.strip,line.split(",")) for line in query.splitlines())
            if int(m)<128 and int(p)==0 and u not in occupied]

def freeze():
    smoke=read(RUN/"smoke/validation.json")
    if smoke["status"]!="both_paths_validated":
        raise RuntimeError("actual stock motion and fresh handback required for both smoke paths")
    gpus=idle_gpus()
    if not gpus:
        raise RuntimeError("no idle GPU slots")
    reserved=[]
    def port():
        s=socket.socket()
        s.bind(("127.0.0.1",0))
        reserved.append(s)
        return s.getsockname()[1]
    policy_ports={gpu:port() for gpu in gpus}
    rng=random.Random(20261118)
    jobs=[]
    layout_manifest=read(RUN/"layouts/layouts.json")
    layouts=layout_manifest["layouts"]
    model_metadata={member:sha(MODEL/member) for member in MODEL_IDENTITY}
    assert len(layouts)==10
    for idx,job in enumerate(layouts):
        gpu=gpus[idx%len(gpus)]
        name=job["id"]
        candidate=Path(job["bundle"])
        assert job["seal"]==sha(candidate/"execution.lock.json")
        verify_seal(candidate)
        reset=RUN/"layouts"/name/"reset.json"
        assert read(reset)["status"]=="validated"
        order=["pure","rules"]
        rng.shuffle(order)
        arms={}
        for arm in order:
            trial=read(candidate/"trial.json")
            trial["trial_id"]=f"pourwater-v3-round03-{name}-{arm}"
            trial["gateway"]["port"]=port()
            trial["vla"]["port"]=policy_ports[gpu]
            config=RUN/"trials"/name/(arm+".json")
            write(config,trial)
            arms[arm]={"trial":str(config),"sha256":sha(config)}
        jobs.append({**job,"gpu":gpu,"server_port":policy_ports[gpu],"order":order,"arms":arms,
                     "reset_receipt":str(reset),"reset_sha256":sha(reset),
                     "environment_seed":trial["environment"]["seed"],
                     "inference_seed":trial["vla"]["inference_seed"]})
    for s in reserved:
        s.close()
    dependencies=sorted([*RUNTIME.rglob("*.py"),*RUNTIME.rglob("*.sh"),*RUN.glob("*.py"),
                         *RUN.glob("frozen/*"), RUN/"smoke/validation.json", RUN/"smoke/changed_paths.json", RUN/"smoke/rtc_parity.json"])
    dependencies={str(x.relative_to(RUN)):sha(x) for x in dependencies if x.is_file()}
    write(RUN/"manifest.json",{"status":"frozen","phase":"round-03","matched_layouts":10,
                               "gpu_slots":gpus,"jobs":jobs,"frozen_sha256":dependencies,
                               "layout_sampling_seed":layout_manifest["sampling_seed"],
                               "assigned_scene_manifest_sha256":sha(INPUTS/"water_finger20n_v1/batch.json"),
                               "policy_bundle":str(MODEL.resolve()),"policy_metadata_sha256":model_metadata,
                               "evaluator":{"capture_min":.4,"cumulative_spill_strict_max":.05}})

def verify_seal(candidate):
    for member,checksum in read(candidate/"execution.lock.json")["files"].items():
        assert sha(candidate/member)==checksum, (candidate,member)

def environment(parent,gpu):
    env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=str(gpu),
             ARX_ISAAC_GPU=str(gpu),PYTHONPATH=str(RUNTIME),OPENBLAS_NUM_THREADS="1",
             OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONUNBUFFERED="1")
    for key,folder in (("HOME","home"),("TMPDIR","tmp"),("XDG_CACHE_HOME","home/cache"),
                       ("XDG_CONFIG_HOME","home/config"),("XDG_DATA_HOME","home/data"),
                       ("XDG_RUNTIME_DIR","home/runtime")):
        p=parent/folder
        p.mkdir(parents=True,exist_ok=True)
        p.chmod(0o700)
        env[key]=str(p)
    return env

def run_slot(gpu,jobs):
    time.sleep(gpu*4)
    parent=RUN/"logs"/f"gpu-{gpu}"
    env=environment(parent,gpu)
    env.update(PORT=str(jobs[0]["server_port"]),PI05_ARX_BUNDLE=str(MODEL),
               PI05_OPENPI_SOURCE="/opt/external/pi05-lift-rtc-v4-18000/code/openpi")
    log=parent/"policy.log"
    with log.open("wb") as output:
        server=subprocess.Popen(["bash","scripts/deployment/start_pi05_arx_server.sh"],cwd=RUNTIME,env=env,
                                stdout=output,stderr=subprocess.STDOUT)
    print("policy",gpu,server.pid,flush=True)
    try:
        deadline=time.monotonic()+700
        while "Pi0.5 ready at" not in log.read_text():
            if server.poll() is not None or time.monotonic()>=deadline:
                raise RuntimeError(f"policy startup failed on GPU {gpu}")
            time.sleep(.5)
        for job in jobs:
            for arm in job["order"]:
                name=job["id"]
                logging=RUN/"logs"/name/arm
                env=environment(logging,gpu)
                env["POURWATER_V3_PROTOCOL"] = "production" if arm=="rules" else "pure-control"
                output=RUN/"rollouts"/arm/name
                with (logging/"rollout.log").open("wb") as log:
                    p=subprocess.Popen([ISAAC,"-m","scripts.deployment.run_arx_evolution_rollout",
                                        "--trial-config",job["arms"][arm]["trial"],"--output",str(output),
                                        "--sim-backend","isaacsim","--render-side-front","right",
                                        "--side-front-resolution","640","360","--record-arm-tracking"],
                                       cwd=RUNTIME,env=env,stdout=log,stderr=subprocess.STDOUT)
                    print("rollout",gpu,arm,name,p.pid,flush=True)
                    ret=p.wait()
                write(logging/"exit.json",{"code":ret,"has_result":(output/"result.json").exists()})
                print("finished",gpu,arm,name,ret,flush=True)
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()

def launch():
    manifest=read(RUN/"manifest.json")
    assert manifest["status"]=="frozen"
    assert set(manifest["gpu_slots"])<=set(idle_gpus()),"a frozen slot is no longer idle"
    assert sha(INPUTS/"water_finger20n_v1/batch.json")==manifest["assigned_scene_manifest_sha256"]
    assert str(MODEL.resolve())==manifest["policy_bundle"]
    for path,digest in manifest["policy_metadata_sha256"].items():
        assert sha(MODEL/path)==digest, path
    for path,digest in manifest["frozen_sha256"].items():
        assert sha(RUN/path)==digest, path
    for job in manifest["jobs"]:
        candidate=Path(job["bundle"])
        verify_seal(candidate)
        assert sha(candidate/"execution.lock.json")==job["seal"]
        assert sha(Path(job["reset_receipt"]))==job["reset_sha256"]
        configs=[]
        for arm in job["arms"].values():
            p=Path(arm["trial"])
            assert sha(p)==arm["sha256"]
            t=read(p)
            t["trial_id"]="matched"
            t["gateway"]["port"]=0
            configs.append(t)
        assert len(configs)==2 and configs[0]==configs[1]
    print("manifest verified",sha(RUN/"manifest.json"),flush=True)
    with ThreadPoolExecutor(max_workers=len(manifest["gpu_slots"])) as pool:
        tasks=[pool.submit(run_slot,gpu,[j for j in manifest["jobs"] if j["gpu"]==gpu])
               for gpu in manifest["gpu_slots"]]
        for task in tasks:
            task.result()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","launch"))
    action=p.parse_args().action
    (freeze if action=="freeze" else launch)()
