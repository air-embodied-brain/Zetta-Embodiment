"""Read-only reset qualification against the prepared, randomized scene."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from robots.arx.gateway.backend import DirectBackend
from robots.arx.gateway.policy import load_policy_contract
from robots.arx.isaacsim_gpu import consume_isaac_gpu_selection
from robots.arx.pi05.execution import load_execution

candidate=Path(sys.argv[1])
scene=candidate/"episode_000000"
trial=json.loads((candidate/"trial.json").read_text())
consume_isaac_gpu_selection()
execution=load_execution(load_policy_contract(scene/"pi05_backend.json"))
backend=DirectBackend(scene=scene,mapping=scene/"mapping.json",task=scene/"task.yaml",
                      seed=trial["environment"]["seed"],backend="isaacsim",policy_execution=execution)
start=backend.reset()
last=start
max_motion={"kettle":0.0,"cup_red":0.0}
max_rotation={"kettle":0.0,"cup_red":0.0}
for _ in range(10):
    last=backend.step(start.command)
    for object_id in max_motion:
        a=start.geometry["task_objects"][object_id]
        b=last.geometry["task_objects"][object_id]
        disp=math.dist(a["position_m"],b["position_m"])
        dot=abs(np.dot(a["quaternion_wxyz"],b["quaternion_wxyz"]))
        deg=math.degrees(2*math.acos(min(1,dot)))
        max_motion[object_id]=max(max_motion[object_id],disp)
        max_rotation[object_id]=max(max_rotation[object_id],deg)
    water=last.private_evaluation["evaluation"]["criteria"]["fluid_in_cup_and_cup_upright"]
    if water["fluid_fraction"]!=0 or water["spilled_fraction"]>=.05 or not water["cup_upright"]:
        raise ValueError(f"unsettled physical reset {water}")
assert max(max_motion.values())<.001 and max(max_rotation.values())<1, (max_motion,max_rotation)
payload={"status":"validated","simulation_s":last.simulation_time_s,"seed":trial["environment"]["seed"],
         "max_motion_m":max_motion,"max_rotation_deg":max_rotation,"water":water,
         "reset_objects":start.geometry["task_objects"],"end_objects":last.geometry["task_objects"]}
outfile=Path(sys.argv[2])
outfile.write_text(json.dumps(payload,indent=2)+"\n")
backend.close()
# Running in an isolated validation subprocess. Isaac shutdown can hang.
os._exit(0)
