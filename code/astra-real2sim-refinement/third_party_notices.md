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
