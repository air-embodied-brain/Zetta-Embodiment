# Third-Party Notices

## RPent-derived agent framework code

Zetta includes agent-framework and integration code adapted from the
[RPent project](https://github.com/RLinf/RPent). The RPent source lineage is
preserved in this repository's initial commit `df7aaa3`; commit `6709d98`
renamed and adapted that code for Zetta. 

The package migration covers the corresponding files in these paths:

- `rpent/__init__.py` → `zetta/__init__.py`
- `rpent/{cli,context,dashboard,envs,evolution,memory,planner,tools,utils}/`
  → `zetta/{cli,context,dashboard,envs,evolution,memory,planner,tools,utils}/`

The migration covers 70 former `rpent/` package files and related references
throughout the repository. RPent-derived portions remain attributed to the
original RPent contributors. Because the imported snapshot contains no
explicit RPent license text, this notice records provenance only.

## RLinf-derived embodied runtime code

Zetta includes selectively adapted files from the Apache-2.0 licensed
[RLinf project](https://github.com/RLinf/RLinf), source commit `9ad44393`.

- `rlinf/envs/action_utils.py` and `rlinf/envs/utils.py` → `zetta/compat/`
- `rlinf/envs/venv/venv.py`, `rlinf/envs/libero/venv.py`,
  `rlinf/envs/libero/utils.py`, and `rlinf/envs/libero/libero_env.py` →
  `zetta/envs/libero/`
- `rlinf/envs/maniskill/maniskill_env.py` and `rlinf/envs/maniskill/utils.py` →
  `zetta/envs/maniskill/`
- `rlinf/models/embodiment/openpi/` → `zetta/policies/openpi/`
- `rlinf/models/embodiment/base_policy.py`, the OpenPI-referenced files in
  `rlinf/models/embodiment/modules/`, `rlinf/utils/{nested_dict_process,pytree,rot6d}.py`,
  and `rlinf/envs/robocasa365/utils.py` → `zetta/policies/openpi/_compat/`

The adaptations replace RLinf package imports and registries with Zetta-local
interfaces, narrow the supported model surface to OpenPI, and make optional
simulator imports lazy. Source files retain their original copyright and
Apache-2.0 notices where applicable. See `LICENSE` for Zetta's license; the
RLinf-derived portions remain subject to Apache License 2.0.


# Third-Party References

The scheduler architecture was informed by
[Zetta-Embodiment](https://github.com/air-embodied-brain/Zetta-Embodiment),
reviewed at commit `0435ba63a8964e9e65e3a3700664735d8f189ed5`, particularly its
supervisor, store, queue and Codex integration modules. This project is an
independent implementation using Codex CLI; it does not vendor Zetta source.

Runtime dependencies are installed from their distributions, not copied into
the repository. Their own license notices apply: psutil, pytest, setuptools,
build, NumPy, SciPy, Trimesh, MuJoCo, PyAV, OpenCV, imageio-ffmpeg, PyArrow and
PyBullet. Blender and Codex CLI are separately installed tools with their own
terms. FFmpeg builds may have different license configurations; check the
actual binary distribution when redistributing a runtime.

One owner-selected PickUpTestTube episode is bundled under `data/PickUpTestTube/`,
with three real camera videos, recorded telemetry, metadata and provenance.
No new data license is granted by this inclusion. No X5A URDF/STL files,
generated Blender scenes, simulation videos or physical caches are bundled.
A code repository does not grant additional dataset or robot asset rights.

The code owner has requested that this delivery include no open-source license.
No license file or package license declaration is added on their behalf.
