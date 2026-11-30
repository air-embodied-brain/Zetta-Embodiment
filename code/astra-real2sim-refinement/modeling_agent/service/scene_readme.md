# Pick Up Test Tube scene bundle

This package contains a shared MuJoCo scene, complete mesh/texture assets,
independent episode resets, material/light/camera/physics inventories and the
locked ARX controller. The episode IDs are listed in runtime_config.json.
All paths are relative to this folder. Keep the folder structure intact.

Install requirements.txt in an isolated environment. Rendering on a headless
NVIDIA server uses MUJOCO_GL=egl; select the physical device with
MUJOCO_EGL_DEVICE_ID before importing MuJoCo.

## Load one scene

Run from this folder:

```python
from load_scene import load_scene
model, data = load_scene(episode_id=0)
```

This restores the episode keyframe. Loading scene/scene.xml alone does not apply
an episode reset. Visual geoms are in group 2; collision geoms are separate.
Show group 2 for ordinary RGB rendering and enable collision groups explicitly
for contact inspection.

## Connect a policy

```python
from pathlib import Path
from bench_env import PickUpTestTubeEnv

env = PickUpTestTubeEnv(root=Path.cwd(), image_observations=True, max_steps=512)
obs, info = env.reset(options={"episode_id": 0})
# Supply your policy(obs) function; the package does not include VLA weights.
while True:
    action = policy(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
env.close()
```

Observations contain proprio, instruction, time and an images dictionary with
front/left/right RGB views. Actions have 14 entries: left six joints + gripper,
then right six joints + gripper. Joint targets are absolute radians. The left
seven action channels are ignored by this locked task. Right gripper commands
use [-3.4, 0], mapped to finger distance by -g * 0.044 / 3.4.
The environment applies the recorded controller rules at 15 Hz policy,
60 Hz command and 600 Hz physics rates. Do not bypass these rules by writing
qpos when evaluating actions.

runtime_config.json defines the success proxy, controller, horizon and source
frame counts. The pinned benchmark uses 10 fixed seeds for each of 10 episodes
and 32 chunks; use the project's evaluation runner to reproduce those exact
settings. A simulation success is not a measured real-world success.

## Payloads and limitations

- episodes contains standalone XMLs, initial state NPZs and pose/camera JSONs.
- scene contains the shared XML, meshes, textures and derived parameter metadata.
- reference contains recorded action inputs; these are next-state proxies in
  this dataset, not independently logged actuator commands.
- videos, when present, contains one synchronized real/MuJoCo comparison per
  episode (real above, simulated below; front/left/right columns).
- manifest.json contains SHA256 values for all payload files.

Robot parameters follow the supplied arx_physics.md contract. The known convex
gripper collision-hull versus visual-mesh gap is retained under that lock.
Object trajectories in the comparison videos come from solver integration;
recorded object poses are not injected after reset. Estimated scene properties
and development-set refinement do not establish a globally identified physical
model. The source repository records gate decisions and policy SR separately.
