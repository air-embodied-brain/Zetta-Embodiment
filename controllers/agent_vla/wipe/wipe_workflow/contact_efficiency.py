"""Compare real stock-motion erasing efficiency at different eraser face angles."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.spatial.transform import Rotation


def groups_for(journal):
    with sqlite3.connect(f"file:{journal}?mode=ro", uri=True) as conn:
        rows = [json.loads(x[0]) for x in conn.execute(
            "SELECT payload FROM records WHERE kind='rollout_geometry' ORDER BY sequence")]
        steps = {x["step"] for x in (json.loads(y[0]) for y in conn.execute(
            "SELECT payload FROM records WHERE kind='step_intent'")) if x["tool"] == "arx.move_eef"}
    result = defaultdict(lambda: [0, 0., 0.])
    for current, following in zip(rows, rows[1:]):
        if following["step_index"] not in steps:
            continue
        a, b = current["geometry"]["wipe"], following["geometry"]["wipe"]
        if not (a["panel_contact_recent"] and b["panel_contact_recent"]):
            continue
        start, end = a["last_panel_contact_yz_m"], b["last_panel_contact_yz_m"]
        if start is None or end is None:
            continue
        distance = float(np.linalg.norm(np.subtract(start, end)))
        if not .0004 <= distance <= .01:
            continue
        cells = a["remaining_ink_cells"]["centroids_yz_m"]
        if not cells or np.min(np.linalg.norm(np.subtract(cells, start), axis=1)) > .026:
            continue
        quat = current["geometry"]["task_objects"]["eraser"]["quaternion_wxyz"]
        normal = Rotation.from_quat(quat[1:] + quat[:1]).as_matrix()[:, 0]
        board = np.asarray(a["board_to_world"])[:3, 0]
        tilt = np.rad2deg(np.arccos(np.clip(abs(normal @ board), 0., 1.)))
        key = int(tilt // 8) * 8
        stats = result[key]
        stats[0] += 1
        stats[1] += a["ink_remaining_fraction"] - b["ink_remaining_fraction"]
        stats[2] += distance
    return dict(result)


def row(stat):
    count, erased, distance = stat
    return {"samples": count,"total_fraction_removed": erased,
            "tangent_travel_m": distance,"fraction_removed_per_meter": erased / distance}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",type=Path)
    args=p.parse_args()
    aggregate = defaultdict(lambda: [0,0.,0.])
    per_episode = {}
    for journal in sorted((args.phase/"results/wipe/rule").glob("*/private/gateway/journal.sqlite3")):
        result = groups_for(journal)
        per_episode[journal.parts[-4]] = {str(key):row(stats) for key,stats in sorted(result.items())}
        for key, values in result.items():
            for i,value in enumerate(values):
                aggregate[key][i] += value
    summary = {str(key):row(stats) for key,stats in sorted(aggregate.items())}
    report = {"angle_bins_deg":"8 degrees, key denotes lower bound", "buckets": summary,
              "episodes":per_episode,"scope":"stock motion, physical contact in adjacent samples, adjacent live ink"}
    (args.phase/"contact-efficiency.json").write_text(json.dumps(report,indent=2)+"\n")
    print(summary)


if __name__=="__main__":
    main()
