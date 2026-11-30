"""Align radial outlet measurements to the first live-rule window and detected flow."""
import csv
import json
from pathlib import Path

run=Path(__file__).resolve().parents[1]
directory=run/"evidence"
measurements=[]
for arm in ("pure","rules"):
    for path in sorted((directory/arm).glob("layout-*.trace.jsonl")):
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        def held(r):
            state=r["measured_joint_state"]
            return state is not None and state[13]>=-2 and r["kettle_lift_m"]>=.05
        def first_flow(r):
            water=(r["criteria"] or {}).get("fluid_in_cup_and_cup_upright",{})
            return bool(water.get("stream_outside_kettle"))
        early=next((r for prev,r in zip(rows,rows[1:]) if prev["kettle_tilt_deg"]<50<=r["kettle_tilt_deg"] and held(r)),None)
        first_lift=next((r["step"] for r in rows if r["kettle_lift_m"]>=.05),len(rows))
        flow=next((r for r in rows[first_lift:] if first_flow(r)),None)
        def values(row):
            return [row["observation"],row["sim_s"],row["kettle_tilt_deg"],row["spout_radial_offset_m"]*1000,
                    row["spout_height_above_rim_m"]*1000,first_flow(row)] if row else [None]*6
        names=["observation","simulation_s","kettle_tilt_deg","outlet_radius_mm","spout_height_above_rim_mm","detected_stream"]
        report={"layout":path.name.split(".")[0],"arm":arm}
        for marker,frame in (("first_held_crossing",early),("first_stream_after_lift",flow)):
            report.update({f"{marker}_{k}":v for k,v in zip(names,values(frame))})
        measurements.append(report)
assert len(measurements)==20
with (directory/"flow_alignment.csv").open("w") as output:
    writer=csv.DictWriter(output,list(measurements[0]))
    writer.writeheader()
    writer.writerows(measurements)
