from pathlib import Path
import json, hashlib
base=Path("/opt/zetta-rsr/code/rax/artifacts/charge-earphone-yaw-20261116")
runtime=Path("/opt/zetta-rsr/code/rax/runtime")
prefix="ce-yaw1116-"

rows=[]
for host in sorted(runtime.glob(f"{prefix}*/host.json")):
    root=host.parent
    output=root/"agent-workspace/output"
    source=output/"local-controller-source.json"
    logs=list(output.glob("controller-local-*.log"))
    if not source.is_file() or not logs:
        continue
    lines=logs[0].read_text().splitlines()
    try: result=json.loads(lines[-1])
    except (IndexError,ValueError): continue
    sha=json.loads(source.read_text())["charge_earphone/controller.py"]
    candidate=output/"offline-support-yaw.json"
    yaw=output/"offline-yaw.json"
    geometry=json.loads(candidate.read_text()) if candidate.is_file() else None
    orientation=json.loads(yaw.read_text()) if yaw.is_file() else None
    frames=[line.split()[2] for line in lines if line.startswith("case front_rgb ")]
    row={"run":root.name,"controller_sha256":sha,"status":result["status"],"why":result.get("why"),
         "gemini_calls":result.get("gemini_calls"),"placement_frames":frames,
         "agent_motion_interventions":0,"geometry":geometry,"orientation":orientation,
         "log":str(logs[0])}
    rows.append(row)
(base/"RUN_RESULTS.json").write_text(json.dumps(rows,indent=2)+"\n")
for row in rows:
    g=row["geometry"] or {}
    y=row["orientation"] or {}
    print(row["run"],row["controller_sha256"][:8],row["status"],g.get("geometry_pass"),
          round(y.get("width_yaw_deg",0),2), row["gemini_calls"])
