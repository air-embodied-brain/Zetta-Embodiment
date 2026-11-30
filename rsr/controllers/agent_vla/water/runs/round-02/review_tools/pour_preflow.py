"""Audit earlier dry approach samples without executing a next-round rule."""
import csv
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
e=root/"evidence"
all_rows=[]
for folder in (e/"pure",e/"rules"):
    for file in sorted(folder.glob("layout-*.trace.jsonl")):
        rows=[json.loads(line) for line in file.read_text().splitlines()]
        p=next((r for r in rows if r["kettle_lift_m"]>=.05),None)
        if not p:
            continue
        rows=rows[p["step"]:]
        def water(row):
            return row["criteria"]["fluid_in_cup_and_cup_upright"]
        onset=next((r for r in rows if water(r).get("stream_outside_kettle") or
                    (r["capture"] or 0)>=.002),None)
        if onset is None:
            continue
        values={"arm":folder.name,"layout":file.name.split(".")[0],"onset":onset["observation"],
                "onset_s":onset["sim_s"],
                "onset_basis":"particle outlet" if water(onset).get("stream_outside_kettle") else "measured capture"}
        for tilt in (45,50,55,60):
            p=next((r for r in rows if r["kettle_tilt_deg"]>=tilt and r["step"]<onset["step"]),None)
            values[f"obs_{tilt}"]=p["observation"] if p else None
            values[f"outlet_{tilt}_mm"]=1000*p["spout_radial_offset_m"] if p else None
            values[f"lead_at_{tilt}_s"]=onset["sim_s"]-p["sim_s"] if p else None
        all_rows.append(values)
if all_rows:
    with (e/"preflow_timing_replay.csv").open("w") as f:
        w=csv.DictWriter(f,list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
for row in all_rows:
    print(row["arm"],row["layout"],*[tuple(round(row[k],2) if row[k] is not None else None
          for k in (f"outlet_{t}_mm",f"lead_at_{t}_s")) for t in (45,50,55,60)])
