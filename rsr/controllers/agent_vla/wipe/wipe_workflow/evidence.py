"""Extract the same board-frame measurements from inspection and paired journals."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.spatial.transform import Rotation

from wipe_workflow.prepare import geometry


def decode_pose(datum):
    return np.asarray(datum["position_m"]), Rotation.from_quat(datum["quaternion_wxyz"][1:]+datum["quaternion_wxyz"][:1])


def unroll(episode, *, provisional=False):
    journal = episode / "private/gateway/journal.sqlite3"
    task = json.loads((episode / "private/trial.json").read_text())
    bundle = Path(task["environment"]["scene"])
    board, hull, _ = geometry(bundle)
    with np.load(bundle / "initial_ink.npz", allow_pickle=False) as ink:
        ink_pixels = np.argwhere(ink["alpha"] >= 30)
        rows, columns = ink_pixels.T
        size = ink["alpha"].shape[0] - 1
        ink_yz = np.stack(((columns / size - .5) * float(ink["width"]),
                           (rows / size) * float(ink["height"]) + float(ink["z0"])), axis=1)
    keys = ("rollout_geometry", "private_evaluation", "step_intent", "step_commit", "prestage_adjust_requested")
    with sqlite3.connect(f"file:{journal}?mode=ro", uri=True) as conn:
        conn.execute("BEGIN")
        records = {key:[json.loads(payload) for payload, in conn.execute(
            "SELECT payload FROM records WHERE kind=? ORDER BY sequence", (key,))] for key in keys}
    scores = {row["step"]: row["evaluation"]["evaluation"]["criteria"] for row in records["private_evaluation"]}
    commands = {row["step"]: row["command"] for row in records["step_commit"]}
    intents = {row["step"]: row["target"] for row in records["step_intent"]}
    if not provisional and (set(scores) != set(commands) or set(scores) != set(intents)):
        raise ValueError(f"{episode.name}: missing evaluator or command row")
    inverse = np.linalg.inv(board)
    rows = []
    for row in records["rollout_geometry"]:
        step = row["step_index"]
        if provisional and step and (step not in scores or step not in commands or step not in intents):
            break
        pos, rotation = decode_pose(row["geometry"]["task_objects"]["eraser"])
        gp, gr = decode_pose(row["geometry"]["gripper_pose"])
        points = rotation.apply(hull) + pos
        local = points @ inverse[:3, :3].T + inverse[:3, 3]
        center = inverse[:3, :3] @ pos + inverse[:3, 3]
        near = local[local[:,0] <= local[:,0].min() + .005][:,1:]
        grip = gr.inv().apply(pos - gp)
        d = np.min(np.linalg.norm(ink_yz - near.mean(axis=0), axis=1))
        rows.append({"obs": row["observation_id"], "step": step, "time_s": row["simulation_time_s"],
                     "remaining": scores[step]["ink_remaining_fraction"] if step else 1.0,
                     "gap_m": float(local[:,0].min()), "near_yz_m": near.mean(axis=0).tolist(),
                     "ink_distance_m": float(d), "center_m": center.tolist(),
                     "board_from_eraser_rotation": (inverse[:3, :3] @ rotation.as_matrix()).tolist(),
                     "gripper_from_eraser_m": grip.tolist(),
                     "panel_contact": row["geometry"].get("wipe", {}).get("panel_contact_recent"),
                     "jaw_command": commands[step][13] if step else None,
                     "jaw_requested": intents[step][13] if step else None})
    if not rows or rows[0]["step"] != 0 or (not provisional and
            [row["step"] for row in rows[1:]] != sorted(scores)):
        raise ValueError(f"{episode.name}: incomplete observation alignment")
    result_path = episode / "result.json"
    result = ({"outcome": {"task_success": None}, "status": "running"}
              if provisional and not result_path.is_file() else json.loads(result_path.read_text()))
    digest = None if result["status"] == "running" else hashlib.sha256(journal.read_bytes()).hexdigest()
    return {"episode": episode.name, "journal_sha256": digest,
            "success": result["outcome"]["task_success"], "status": result["status"],
            "trace": rows, "handoffs": records["prestage_adjust_requested"]}


def summarize(data):
    rows = data["trace"]
    erase = [row for prior, row in zip(rows, rows[1:]) if row["remaining"] < prior["remaining"] - 1e-12]
    approach = next((row for row in rows if row["gap_m"] <= .022), None)
    has_contact_signal = rows[0]["panel_contact"] is not None
    contact_like = [row for row in rows if (row["panel_contact"] if has_contact_signal else
                                           abs(row["gap_m"]) <= .003)]
    contact = contact_like[0] if contact_like else None
    reference = rows[0]["gripper_from_eraser_m"]
    slip = [float(np.linalg.norm(np.asarray(row["gripper_from_eraser_m"])-reference)) for row in rows]
    return {**{k:v for k,v in data.items() if k!="trace"}, "approach": approach,
            "pre_contact": rows[max(contact["step"]-4, 0)] if contact else None,
            "contact_signal": "physx" if has_contact_signal else "geometric proxy",
            "close_to_plane": contact, "first_erase": erase[0] if erase else None,
            "last_erase": erase[-1] if erase else None, "erase_samples": len(erase),
            "close_to_plane_samples": len(contact_like), "last": rows[-1],
            "peak_eraser_shift_in_gripper_m": max(slip)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout_base", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    data = []
    for result in sorted(args.rollout_base.glob("*/result.json")):
        episode = result.parent
        row = unroll(episode)
        (args.destination / f"{episode.name}.trace.json").write_text(json.dumps(row, indent=2) + "\n")
        data.append(summarize(row))
    (args.destination / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    print(Counter(row["status"] for row in data))


if __name__ == "__main__":
    main()
