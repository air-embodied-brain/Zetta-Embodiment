"""Pose the smoke simulation from this study's recorded command prefixes."""
import json
from pathlib import Path

import numpy as np

def preposition(backend, path):
    original=backend.reset
    prefix=json.loads(Path(path).read_text())

    def reset():
        result=original()
        for step in prefix:
            result=backend.step(np.asarray(step,dtype=np.float32))
            if result.environment_ended:
                raise ValueError("smoke command prefix ended the episode")
        print("smoke fixture at",result.simulation_time_s,result.private_evaluation["evaluation"]["criteria"],flush=True)
        return result

    backend.reset=reset
