"""Managed server reuse and sealed scene variants for the staged workflow."""
import importlib.util
import fcntl
import hashlib
import json
import os
from pathlib import Path
from threading import Event
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.deployment import parameterize_native_scene as parameterizer
from zetta.evolution.jsonio import atomic_write_json

ROOT = Path(__file__).resolve().parents[2]
PEN = ROOT / "runs/pi05_pen_lerobot_new10_opposite300"
BASELINES = PEN / "rollouts/opposite300_no_arm_clip_scored"


def launcher():
    source = importlib.util.spec_from_file_location("pen_launcher", PEN / "run_parallel.py")
    module = importlib.util.module_from_spec(source)
    source.loader.exec_module(module)
    return module


def run_trial(trial_path, output, gpu, spec, job=None, render=True):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _run_trial(trial_path, output, gpu, spec, job, render)


def _run_trial(trial_path, output, gpu, spec, job, render):
    if (output / "result.json").is_file():
        return json.loads((output / "result.json").read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    launch = launcher()
    trial = launch.read(trial_path)
    if job:
        trial["runner_limits"]["max_tool_attempts"] = max(35, trial["runner_limits"]["max_tool_attempts"])
        job = {**job, "provenance": rollout_provenance(trial_path, spec)}
    model = launch.read(Path(trial["environment"]["model_contract"]))["model"]
    bundle = launch.BUNDLES.get(model)
    if bundle is None and model == "pi05-lift-rtc-v4-sim-pen20-water15-phone7-900":
        bundle = ROOT / "runs/pi05_multitask900_pen_physics_v1" / model
    if bundle is None:
        raise KeyError(f"No managed server bundle for model {model}")
    with launch.reserve_port() as server_port, launch.reserve_port() as gateway_port:
        port = server_port.getsockname()[1]
        trial["vla"].update(host=launch.HOST, port=port)
        trial["gateway"].update(host=launch.HOST, port=gateway_port.getsockname()[1])
        staged_trial = output.with_suffix(".trial.json")
        atomic_write_json(staged_trial, trial, overwrite=True)
        server_log = output.with_suffix(".server.log")
        server_port.close()
        command = ["bash", str(launch.SERVER)]
        with launch.launch(command, launch.server_env(gpu, port, bundle), server_log, 15) as server:
            launch.wait_for_server(server, server_log, port, 600, Event())
            env = dict(os.environ, ARX_ISAAC_GPU=str(gpu), OMNI_KIT_ACCEPT_EULA="Y",
                       ISAACSIM_ACCEPT_EULA="Y", ARX_STAGE_LEARNING_SPEC=str(spec),
                       PYTHONPATH=str(ROOT))
            env.pop("ARX_STAGE_LEARNING_JOB", None)
            env.pop("ARX_ENABLE_NATIVE_STAGING", None)
            if job:
                job_path = output.with_suffix(".stage-job.json")
                atomic_write_json(job_path, job, overwrite=True)
                env.update(ARX_STAGE_LEARNING_JOB=str(job_path), ARX_ENABLE_NATIVE_STAGING="1")
            gateway_port.close()
            command = launch.rollout_command(staged_trial, trial, output, render)
            with launch.launch(command, env, output.with_suffix(".log"), 60) as rollout:
                code = rollout.wait(timeout=trial["runner_limits"]["episode_timeout_s"] + 90)
            if code or not (output / "result.json").is_file():
                raise RuntimeError(f"rollout exited {code}; see {output.with_suffix('.log')}")
    return json.loads((output / "result.json").read_text())


def parallel(jobs, gpus, function):
    def queue(gpu, pending):
        result = []
        for job in pending:
            try:
                result.append(function(job, gpu))
            except Exception as exc:
                result.append({"episode": job["id"], "status": "infrastructure_error", "error": str(exc)})
        return result

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(queue, gpu, jobs[i::len(gpus)]) for i, gpu in enumerate(gpus)]
        return [value for future in futures for value in future.result()]


def manifest_entries(path):
    data = json.loads(Path(path).read_text())
    entries = data["episodes"]
    if not entries or len({row["id"] for row in entries}) != len(entries):
        raise ValueError("empty or duplicate episode IDs")
    return entries


def scene_config(entry):
    trial = json.loads(Path(entry["trial"]).read_text())
    return json.loads((Path(trial["environment"]["scene"]) / "isaacsim.json").read_text())


def rollout_provenance(trial_path, spec_path):
    trial = json.loads(Path(trial_path).read_text())
    env = trial["environment"]
    scene = Path(env["scene"])
    execution = json.loads((scene / "pi05_execution.json").read_text())
    model = json.loads(Path(env["model_contract"]).read_text())
    task = json.loads(Path(env["task"]).read_text())
    camera = json.loads((scene / "camera_calibration_provenance.json").read_text())
    cfg = json.loads((scene / "isaacsim.json").read_text())
    context = {
        "model": model["model"], "checkpoint": model["params_metadata_sha256"],
        "state_profile": model["state_profile"], "camera": camera["selected_sha256"],
        "controls": task["control"], "arm_control": cfg.get("arm_control"),
        "policy_hz": execution["policy_hz"], "command_hz": execution["command_hz"],
        "physics_dt": cfg["physics_dt"], "spec_sha256": hashlib.sha256(Path(spec_path).read_bytes()).hexdigest(),
    }
    context_id = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
    return {"context_id": context_id, "context": context, "scene_sha256": execution["simulator_files_sha256"]["scene.usd"],
            "source_trial": str(trial_path)}


def placements(entry, spec):
    cfg = scene_config(entry)
    names = cfg["task_object_prims"]
    result = {}
    for name in (spec.pen, spec.rack):
        pose = cfg["initial_object_poses"][names[name]]
        wxyz = pose["quaternion_wxyz"]
        yaw = Rotation.from_quat(wxyz[1:] + wxyz[:1]).as_euler("xyz", degrees=True)[2]
        result[name] = np.array([*pose["position"][:2], yaw])
    return result


def sample_jobs(entries, spec, seed, count):
    rng = np.random.default_rng(seed)
    by_id = {row["id"]: placements(row, spec) for row in entries}
    for name in (spec.pen, spec.rack):
        origin = by_id[entries[0]["id"]][name][2]
        for pose in by_id.values():
            pose[name][2] = origin + (pose[name][2] - origin + 180.) % 360. - 180.
    bounds = {key: np.array([pose[key] for pose in by_id.values()]) for key in (spec.pen, spec.rack)}
    for i in range(count):
        base = entries[i % len(entries)]
        changes = {}
        for name, observed in bounds.items():
            origin = by_id[base["id"]][name]
            low, high = observed.min(axis=0), observed.max(axis=0)
            cap = np.array([.025, .025, 8.])
            delta = rng.uniform(np.maximum(low - origin, -cap), np.minimum(high - origin, cap))
            changes[name] = {"translation_m": [*map(float, delta[:2]), 0.],
                             "rotation_deg": [0., 0., float(delta[2])]}
        yield {"id": f"{base['id']}-{i:03d}", "base": base, "changes": changes}


def variant(job, spec, parent):
    base = Path(job["base"]["trial"]).parent
    cfg = scene_config(job["base"])
    paths = cfg["task_object_prims"]
    interface = {"schema_version": "arx.scene_parameterization.v1",
                 "task_relevant_objects": [spec.pen, spec.rack], "objects": {
                     spec.pen: {"prim_paths": [paths[spec.pen]], "translate_axes": ["x", "y"],
                                "rotate_axes": ["z"], "attached_objects": []},
                     spec.rack: {"prim_paths": [paths[spec.rack]] + [
                         path for key, path in sorted(paths.items()) if key.startswith(spec.rack + "_")],
                         "translate_axes": ["x", "y"], "rotate_axes": ["z"], "attached_objects": []},
                 }}
    output = parent / job["id"]
    parent.mkdir(parents=True, exist_ok=True)
    spec_path = parent / (job["id"] + ".interface.json")
    atomic_write_json(spec_path, interface)
    base_trial = json.loads((base / "trial.json").read_text())
    reserved = {base_trial["gateway"]["port"], base_trial["vla"]["port"]}
    gateway, server = [p for p in (45001, 45002, 45003, 45004) if p not in reserved][:2]
    parameterizer.prepare(base, output, job["changes"], gateway, server, interface=spec_path)
    validate_layout(output / "episode_000000", paths, spec)
    marker = json.loads((output / "PARAMETERIZED.json").read_text())
    atomic_write_json(output / "READY.json", {**marker, "status": "ready"})
    return output / "trial.json"


def validate_layout(bundle, paths, spec):
    from pxr import Usd, UsdGeom, UsdPhysics
    from robots.arx.gateway.stage_clearance import overlaps, proxy

    stage = Usd.Stage.Open(str(bundle / "scene.usd"))
    cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                 UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide])
    bounds = {}
    for key, path in paths.items():
        bounds[key] = []
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if (not prim.HasAPI(UsdPhysics.CollisionAPI)
                    or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False):
                continue
            box = cache.ComputeLocalBound(prim).ComputeAlignedRange()
            matrix = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.)).T
            bounds[key].append(proxy(matrix, (np.array(box.GetMin()), np.array(box.GetMax()))))
        if not bounds[key]:
            raise ValueError(f"no initial collision geometry for {key}")
    for movable, others in ((spec.pen, paths.keys() - {spec.pen}),
                             (spec.rack, paths.keys() - {k for k in paths if k.startswith(spec.rack)})):
        for other in others:
            if any(overlaps(a, b, -.001) for a in bounds[movable] for b in bounds[other]):
                raise ValueError(f"initial overlap between {movable} and {other}")
