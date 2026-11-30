from concurrent.futures import ThreadPoolExecutor
import json, os, subprocess
from pathlib import Path

run=Path(__file__).resolve().parent
runtime=run/"runtime"
jobs=json.loads((run/"layouts/layouts.json").read_text())["layouts"]
assert len(jobs)==10
gpus=[0,1,2,3]
current=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu",
                                 "--format=csv,noheader,nounits"],text=True)
compute=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader"],text=True)
free={int(g):int(m)<128 and int(u)==0 for g,m,u in (row.split(",") for row in current.splitlines())}
assert all(free[g] for g in gpus) and not compute.strip(), (current,compute)
def slot(gpu,i):
    for job in jobs[i::len(gpus)]:
        name=job["id"]
        output=run/"layouts"/name
        output.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,PYTHONPATH=str(runtime),ARX_ISAAC_GPU=str(gpu),
                 ARX_ISAAC_NO_CAMERAS="1",ARX_SIM_BACKEND="isaacsim",
                 OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 PYTHONUNBUFFERED="1")
        for key,part in (("HOME","home"),("TMPDIR","tmp"),("XDG_CACHE_HOME","cache"),("OPTIX_CACHE_PATH","optix")):
            p=output/part
            p.mkdir(exist_ok=True)
            env[key]=str(p)
        with (output/"reset.log").open("wb") as log:
            command=["/home/user/miniconda3/envs/zetta-isaacsim/bin/python",
                     str(runtime/"validate_reset.py"),job["bundle"],str(output/"reset.json")]
            p=subprocess.Popen(command,env=env,cwd=runtime,stdout=log,stderr=subprocess.STDOUT)
            print("validate",gpu,p.pid,name,flush=True)
            code=p.wait()
            print("finished",gpu,code,name,(output/"reset.json").exists(),flush=True)
with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
    list(pool.map(slot,gpus,range(len(gpus))))
