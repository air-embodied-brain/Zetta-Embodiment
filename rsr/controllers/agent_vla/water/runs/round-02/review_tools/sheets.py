"""Produce pair sheets from common stage events in frames of the actual videos."""
import json
import math
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw

root=Path(__file__).resolve().parents[1]
evidence=root/"evidence"
output=evidence/"pair_sheets"
output.mkdir(parents=True,exist_ok=True)
tools=("three_view","external_side_front")

def first(rows,test,start=1):
    return next((x for x in rows[start:] if test(x)),None)

def marks(rows):
    measured=lambda r,idx:r["measured_joint_state"][idx] if r["measured_joint_state"] else -3.33
    right=first(rows,lambda r:measured(r,13)>-3.1)
    lifted=first(rows,lambda r:r["kettle_lift_m"]>=.05)
    def stream(row):
        return (row["criteria"] or {}).get("fluid_in_cup_and_cup_upright",{}).get("stream_outside_kettle")
    pour=first(rows,lambda r:stream(r) or (r["capture"] or 0)>=.002 or (r["spill"] or 0)>=.002,
               lifted["step"] if lifted else right["step"] if right else len(rows))
    release=first(rows,lambda r:measured(r,13)<-3,pour["step"]+1) if lifted and pour else None
    stop=release["step"]+1 if release else len(rows)
    peak=max(rows[:stop],key=lambda r:r["kettle_tilt_deg"])
    exit_pour=next((r for r in rows[peak["step"]+1:stop] if r["kettle_tilt_deg"]<45),None) if pour else None
    left=first(rows,lambda r:measured(r,6)>-3.1 and math.dist(r["left_in_cup_m"],[0,0,0])<.16,
               release["step"] if release else (right["step"] if right else 1))
    lift_left=first(rows,lambda r:r["cup_lift_m"]>=.05,left["step"] if left else 1)
    return [
        ("Kettle approach",rows[max(0,right["step"]-1)] if right else None),
        ("Kettle lifted 5 cm",lifted),
        ("Pour onset",pour),
        ("Pour peak",peak if peak["kettle_tilt_deg"]>=45 else None),
        ("Pour exit",exit_pour if pour else None),
        ("Kettle released",release),
        ("Cup approach",rows[max(0,left["step"]-1)] if left else None),
        ("Cup lifted 5 cm",lift_left),
        ("Final",rows[-1]),
    ]

def frames(video,steps,size):
    if not steps:
        return {}
    selection="+".join(f"eq(n\\,{i})" for i in steps)
    w,h=size
    rgb=subprocess.check_output(["ffmpeg","-nostdin","-v","error","-threads","2","-i",str(video),
                                 "-vf",f"select={selection},scale={w}:{h}",
                                 "-vsync","0","-f","rawvideo","-pix_fmt","rgb24","-"])
    assert len(rgb)==len(steps)*w*h*3
    return {n:Image.frombytes("RGB",size,rgb[i*w*h*3:(i+1)*w*h*3]) for i,n in enumerate(steps)}

def arm_sheet(layout,arm):
    rows=[json.loads(l) for l in (evidence/arm/f"{layout}.trace.jsonl").read_text().splitlines()]
    m=marks(rows)
    steps=sorted({r["step"] for _,r in m if r is not None})
    paths=root/"rollouts"/arm/layout/"rollout_video"
    combined=frames(paths/"three_view.mp4",steps,(400,100))
    external=frames(paths/"external_side_front.mp4",steps,(178,100))
    return m,combined,external

def pair(layout):
    data=[arm_sheet(layout,arm) for arm in ("pure","rules")]
    w=578
    sheet=Image.new("RGB",(2*w,9*127+22),(22,22,22))
    d=ImageDraw.Draw(sheet)
    for col,(arm,(marks_,c,e)) in enumerate(zip(("pure","rules"),data)):
        d.text((col*w+4,4),f"{layout} · {arm}",fill="white")
        for i,(event,row) in enumerate(marks_):
            y=22+i*127
            if row is None:
                d.text((col*w+4,y+3),f"{event} · unavailable",fill="white")
                continue
            n=row["step"]
            water=(f" · {(row['capture'] or 0):.1%} captured · {(row['spill'] or 0):.1%} spilled")
            d.text((col*w+4,y+3),f"{event} · obs-{n} · {row['sim_s']:.2f}s{water}",fill="white")
            sheet.paste(c[n],(col*w,y+19))
            sheet.paste(e[n],(col*w+400,y+19))
    sheet.save(output/f"{layout}.jpg",quality=82,optimize=True)

manifest=json.loads((root/"manifest.json").read_text())
with ThreadPoolExecutor(max_workers=3) as pool:
    ready=[q["id"] for q in manifest["jobs"] if all(
        (evidence/arm/f'{q["id"]}.trace.jsonl').exists() and
        (root/"rollouts"/arm/q["id"]/"rollout_video/render_status.json").exists()
        for arm in ("pure","rules"))]
    list(pool.map(pair,ready))
