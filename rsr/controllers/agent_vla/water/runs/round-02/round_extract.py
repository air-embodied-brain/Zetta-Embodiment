"""Extract committed PourWater measurements and verify video alignment."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import sqlite3
import subprocess

ROOT = Path(__file__).resolve().parent
KINDS = ("ObservationPublished", "rollout_geometry", "private_evaluation", "step_commit", "step_intent")
CAMERAS = ("front_rgb", "left_rgb", "right_rgb", "three_view", "external_side_front")

def read(path):
    return json.loads(path.read_text())

def tuple3(pose):
    return tuple(pose["position_m"])

def offset(a, b):
    return tuple(x-y for x, y in zip(tuple3(a), tuple3(b)))

def angle(a, b=(1., 0., 0., 0.)):
    return 2 * math.degrees(math.acos(min(1, abs(sum(x*y for x, y in zip(a, b))) /
                                              math.hypot(*a) / math.hypot(*b))))

def rotate(q, v):
    w, x, y, z = (co / math.hypot(*q) for co in q)
    a, b, c = v
    u = 2*(y*c-z*b), 2*(z*a-x*c), 2*(x*b-y*a)
    return (a+w*u[0]+y*u[2]-z*u[1], b+w*u[1]+z*u[0]-x*u[2], c+w*u[2]+x*u[1]-y*u[0])

def local_offset(a, b):
    w, x, y, z = b["quaternion_wxyz"]
    return rotate((w, -x, -y, -z), offset(a, b))

def tilt(q):
    _, x, y, _ = (v / math.hypot(*q) for v in q)
    return math.degrees(math.acos(max(-1, min(1, 1-2*(x*x+y*y)))))

def rows_for(path):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30) as db:
        result = {name: {} for name in KINDS}
        for kind, payload in db.execute(
            f"SELECT kind,payload FROM records WHERE kind IN ({','.join('?' for _ in KINDS)}) ORDER BY sequence", KINDS
        ):
            row = json.loads(payload)
            step = row.get("step_index", row.get("step"))
            if isinstance(step, int):
                result[kind][step] = row
        return result

def probe(path):
    if not path.exists():
        return None
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                                   "-show_entries", "stream=nb_read_frames,avg_frame_rate,width,height",
                                   "-of", "json", str(path)], text=True)
    return json.loads(raw)["streams"][0]

def extract(ep, verify):
    dest = ROOT / "evidence" / ep.parent.name
    dest.mkdir(parents=True, exist_ok=True)
    path = ep / "private/gateway/journal.sqlite3"
    records = rows_for(path)
    observations = records["ObservationPublished"]
    evals = records["private_evaluation"]
    geometries = records["rollout_geometry"]
    assert observations and 0 in geometries, str(ep)
    initial = geometries[0]["geometry"]["task_objects"]
    scene = ROOT / "prepared" / ep.name / "episode_000000"
    spout = read(scene / "kettle_resize.json")["spout"]["outlet_local_m"]
    geometry = read(scene / "task.yaml")["success"]["parameters"]
    capture_file = ep / "render_timings.jsonl"
    captures = [json.loads(x) for x in capture_file.read_text().splitlines()]
    seconds = {round(sample["simulation_time_s"], 7): sample["capture_index"] for sample in captures}
    output = []
    for step, obs in observations.items():
        geo = geometries[step]["geometry"]
        ev = evals.get(step, {}).get("evaluation", {}).get("evaluation", {})
        water = ev.get("criteria", {}).get("fluid_in_cup_and_cup_upright", {})
        target = geo["task_objects"]
        kettle, cup = target["kettle"], target["cup_red"]
        right, left = geo["gripper_pose"], geo["left_gripper_pose"]
        raw = records["step_intent"].get(step, {})
        applied = records["step_commit"].get(step, {})
        tip_rel = rotate(kettle["quaternion_wxyz"], spout)
        tip = dict(position_m=[x+y for x,y in zip(tuple3(kettle), tip_rel)])
        tip_cup = local_offset(tip, cup)
        row = dict(step=step, observation=obs["observation_id"], sim_s=obs["simulation_time_s"],
                   policy_frame=step, external_frame=seconds.get(round(obs["simulation_time_s"], 7)),
                   kettle_lift_m=offset(kettle, initial["kettle"])[2],
                   cup_lift_m=offset(cup, initial["cup_red"])[2],
                   kettle_tilt_deg=tilt(kettle["quaternion_wxyz"]), cup_tilt_deg=tilt(cup["quaternion_wxyz"]),
                   right_gap_m=math.dist(*(tuple3(x) for x in geo["finger_poses"].values())),
                   left_gap_m=math.dist(*(tuple3(x) for x in geo["left_finger_poses"].values())),
                   right_to_kettle_m=offset(right, kettle), left_to_cup_m=offset(left, cup),
                   kettle_to_cup_m=offset(kettle, cup), spout_in_cup_m=tip_cup,
                   spout_radial_offset_m=math.hypot(*tip_cup[:2]),
                   spout_height_above_rim_m=tip_cup[2]-geometry["cup_inside_rim_z_m"],
                   right_in_kettle_m=local_offset(right, kettle), left_in_cup_m=local_offset(left, cup),
                   kettle_pose=kettle, cup_pose=cup,
                   right_gripper_pose=right, left_gripper_pose=left,
                   right_wrist_pose=geo["wrist_pose"], left_wrist_pose=geo["left_wrist_pose"],
                   measured_joint_state=evals.get(step, {}).get("measured_state"),
                   applied_command=applied.get("command"), requested_target=raw.get("requested_target", raw.get("target")),
                   capture=water.get("fluid_fraction"), spill=water.get("spilled_fraction"),
                   progress=ev.get("progress"), success=ev.get("success"), criteria=ev.get("criteria"))
        output.append(row)
    (dest / f"{ep.name}.trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in output))
    terminal = output[-1]
    artifact = read(ep / "result.json") if (ep / "result.json").is_file() else {}
    item = {k: terminal[k] for k in ["step", "observation", "sim_s", "capture", "spill", "progress", "success"]}
    item.update(episode=ep.name, arm=ep.parent.name, status=artifact.get("status"), outcome=artifact.get("outcome"),
                max_capture=max(r["capture"] for r in output if r["capture"] is not None),
                capture_frames=len(captures), observation_frames=len(output),
                terminal_criteria=terminal["criteria"])
    if verify:
        assert terminal["criteria"] is not None
        item["video"] = {cam: probe(ep / "rollout_video" / (cam + ".mp4")) for cam in CAMERAS}
        for camera, metadata in item["video"].items():
            expected = len(captures) if camera == "external_side_front" else len(output)
            assert metadata and int(metadata["nb_read_frames"]) == expected, (ep.name, camera, metadata, expected)
            assert metadata["avg_frame_rate"] == "20/1", (ep.name, camera, metadata)
        assert [row["step"] for row in output] == list(range(len(output)))
        assert [row["external_frame"] for row in output] == list(range(len(output))), (ep.name, "video mapping")
        assert all(len(r["measured_joint_state"]) == 14 for r in output[1:])
        assert artifact["status"] == "completed" and artifact["outcome"]["task_success"] is terminal["success"]
        with path.open("rb") as file:
            item["journal_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    return item

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("episodes", nargs="*")
    args = parser.parse_args()
    outputs = []
    for ep in sorted(ROOT.glob("rollouts/*/layout-*")):
        if args.episodes and ep.name[-3:] not in args.episodes:
            continue
        if (ep / "result.json").is_file() or not args.verify:
            outputs.append(extract(ep, args.verify))
    if args.verify and not args.episodes and len(outputs) != 20:
        raise RuntimeError(f"expected 20 verified rollout results, found {len(outputs)}")
    (ROOT / "evidence/scores.json").write_text(json.dumps(outputs, indent=2) + "\n")
    fields = ["episode", "arm", "status", "observation", "sim_s", "capture", "max_capture", "spill", "progress", "success"]
    with (ROOT / "evidence/scores.csv").open("w") as file:
        writer = csv.DictWriter(file, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(outputs)

if __name__ == "__main__":
    main()
