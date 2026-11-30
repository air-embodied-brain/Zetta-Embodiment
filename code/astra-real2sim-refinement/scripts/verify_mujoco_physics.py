"""Check free dynamics, replay reproducibility, finite effort and contacts."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from simulate_mujoco_physics import set_control


def verify(directory):
    description = json.loads((directory / "physics_model.json").read_text())
    report = json.loads((directory / "dynamics_report.json").read_text())
    model = mujoco.MjModel.from_xml_path(str(directory / "model.xml"))
    binary = mujoco.MjModel.from_binary_path(str(directory / "model.mjb"))
    assert (model.nq, model.nv, model.nu, model.ngeom) == (binary.nq, binary.nv, binary.nu, binary.ngeom)
    assert model.neq == 0, "Object binding/equality constraints are not permitted"
    assert model.opt.gravity[2] == -9.81
    assert model.nu > 0 and np.all(model.actuator_forcelimited)
    free_ids = [model.body(record["name"]).id for record in description["free_bodies"]]
    for body in free_ids:
        assert model.jnt_type[model.body_jntadr[body]] == mujoco.mjtJoint.mjJNT_FREE
        assert model.body_mass[body] > 0 and np.all(model.body_inertia[body] > 0)
        assert model.body_mocapid[body] == -1 and model.body_gravcomp[body] == 0
    for body in np.flatnonzero(model.body_mocapid >= 0):
        assert model.body_geomnum[body] == 0, "Only cameras may be mocap controlled"
    assert report["complete_episode"] and report["finite_state_checks_passed"]
    assert report["gravity_probe"]["passed"] and report["force_limits_respected"]
    assert not description["object_animation_used_as_control"]
    sequence = np.load(directory / "dynamics.npz")
    controls = np.load(directory / "controls.npz")
    assert sequence["qpos"].shape == (description["frames"], model.nq)
    assert sequence["qvel"].shape == (description["frames"], model.nv)
    assert np.all(np.isfinite(sequence["qpos"])) and np.all(np.isfinite(sequence["qvel"]))
    assert np.max(np.abs(sequence["timestamps"] - np.arange(description["frames"]) / description["fps"])) < 1e-9
    for actuator, name in enumerate(controls["joint_names"]):
        assert model.actuator_trnid[actuator, 0] == model.joint(str(name)).id
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    set_control(model, data, controls, 0)
    settling_penetration = 0.0
    settling_force = np.zeros(model.nu)
    for _ in range(round(.25 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        settling_penetration = max(settling_penetration, max((-float(c.dist) for c in data.contact), default=0))
        settling_force = np.maximum(settling_force, np.abs(data.actuator_force))
    data.time = 0
    errors = []
    substeps = round(1 / description["fps"] / model.opt.timestep)
    for index in range(min(12, description["frames"])):
        if index:
            for step in range(substeps):
                set_control(model, data, controls, index - 1, (step + 1) / substeps)
                mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        errors.append(float(np.max(np.abs(data.qpos - sequence["qpos"][index]))))
    assert max(errors) < 1e-5, (directory, "Cached dynamics mismatch", max(errors))
    assert np.all(settling_force <= model.actuator_forcerange[:, 1] + 1e-6)
    assert not any(w.number for w in data.warning)
    data.qpos[:] = sequence["qpos"][-1]
    data.qvel[:] = sequence["qvel"][-1]
    data.mocap_pos[:] = sequence["mocap_pos"][-1]
    data.mocap_quat[:] = sequence["mocap_quat"][-1]
    set_control(model, data, controls, description["frames"] - 1)
    mujoco.mj_forward(model, data)
    contacts = json.loads((directory / "dynamics_contacts.json").read_text())
    final = []
    for body in free_ids:
        name = model.body(body).name
        final.append({"body": name, "local_z_world_z": float(data.xmat[body, 8]),
                      "last_frame_contact_pairs_peak_normal_n": {pair: force for pair, force in contacts[-1].items() if name in pair.split(" / ")}})
    video_report = json.loads((directory / "video_verification.json").read_text())
    assert len(video_report["videos"]) == 4
    assert all(v["frames"] == description["frames"] for v in video_report["videos"])
    result = {"task": description["task"], "verified": True, "engine": mujoco.__version__,
              "frames": description["frames"], "free_bodies": len(free_ids), "motors": model.nu,
              "initial_12_frame_reintegration_max_qpos_error": max(errors),
              "settling_max_penetration_mm": settling_penetration * 1000,
              "episode_max_penetration_mm": report["maximum_penetration_m"] * 1000,
              "no_object_mocap_or_equality_constraints": True, "finite_force_limits": True,
              "final_body_contacts": final, "task_success_certified": False,
              "input_sha256": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                               for name in ("model.xml", "model.mjb", "controls.npz", "dynamics.npz")}}
    (directory / "physics_verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key not in ("final_body_contacts", "input_sha256")}), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-dir", type=Path, required=True)
    verify(parser.parse_args().task_dir)
