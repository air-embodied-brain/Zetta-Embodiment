import importlib.util
import json
from pathlib import Path

episode = Path("/opt/zetta-rsr/code/rax/artifacts/charge-earphone-multitask-20261113/episode_000000")
manifest = episode / "isaacsim.json"
scene = json.loads(manifest.read_text())
calibration = json.loads((episode / scene["camera_calibration"]).read_text())
reference = calibration["shared_reference_rgb_intrinsics"]
spec = importlib.util.spec_from_file_location("observations", "/opt/zetta-rsr/code/Agentic-Embodied/export/observations.py")
observations = importlib.util.module_from_spec(spec)
spec.loader.exec_module(observations)
before = scene["camera_render_geometry"]
after = {f"{view}_rgb": observations.camera_render_geometry(camera, reference)
         for view, camera in calibration["cameras"].items()}
assert before.keys() == after.keys()
scene["camera_render_geometry"] = after
record = {"original": before, "derived": after, "calibration": scene["camera_calibration"]}
(episode / "CAMERA_RENDER_DERIVATION.json").write_text(json.dumps(record, indent=2) + "\n")
manifest.write_text(json.dumps(scene, indent=2) + "\n")
print(json.dumps(record))
