import json
import random
from pathlib import Path
from scripts.deployment.parameterize_native_scene import prepare, digest

run=Path(__file__).resolve().parent
cohort=run.parent/"pi05_multitask900_pen_physics_v1/water_finger20n_v1"
batch=json.loads((cohort/"batch.json").read_text())
seed=20261118
rng=random.Random(seed)
layouts=[]
for i,entry in enumerate(batch["episodes"]):
    name=f"layout-{i+1:02d}"
    changes={
        "kettle":{"translation_m":[round(rng.uniform(-.008,.008),5),round(rng.uniform(-.008,.008),5),0],
                  "rotation_deg":[0,0,round(rng.uniform(-3,3),4)]},
        "cup_red":{"translation_m":[round(rng.uniform(-.008,.008),5),round(rng.uniform(-.008,.008),5),0]}
    }
    out=prepare(cohort/entry["id"],run/"prepared"/name,changes,42900+i,43000+i,
                run/"frozen/scene_interface.json")
    layouts.append({"id":name,"source_episode":entry["id"],"changes":changes,
                    "bundle":str(out),"seal":digest(out/"execution.lock.json")})
    print(name,entry["id"],flush=True)
    (run/"layouts/layouts.json").write_text(json.dumps({"sampling_seed":seed,"layouts":layouts},indent=2)+"\n")
