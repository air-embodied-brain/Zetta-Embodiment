"""Make evidence contact sheets from synchronized video frames and public policy images."""
import argparse
import io
import json
import sqlite3
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw
from extract import rows_for

parser = argparse.ArgumentParser()
parser.add_argument("episodes", nargs="*")
args = parser.parse_args()
for p in sorted(Path("evidence").glob("*.trace.jsonl")):
    e = p.stem.split(".")[0]
    if args.episodes and e[-3:] not in args.episodes:
        continue
    episode = Path(e)
    raw = [json.loads(l) for l in p.read_text().splitlines()]
    obs = rows_for(episode / "private/gateway/journal.sqlite3")["ObservationPublished"]
    def first(test, start=1):
        return next((r["step"] for r in raw[start:] if test(r)), None)
    def jaw(r, index):
        return (r["measured_joint_state"] or [-3.33]*14)[index]
    close = first(lambda r:jaw(r,13)>-3.1)
    lift = first(lambda r:r["kettle_lift_m"]>=.05)
    tilt = first(lambda r:r["kettle_tilt_deg"]>=60, lift or 1)
    flow = first(lambda r:(r["capture"] or 0)>=.002)
    peak = max(raw,key=lambda r:r["kettle_tilt_deg"])["step"]
    stop = first(lambda r:r["kettle_tilt_deg"]<45, peak+1)
    opening = first(lambda r:jaw(r,13)<-1, stop or peak)
    released = first(lambda r:jaw(r,13)<-3, opening or peak)
    cup_close = first(lambda r:jaw(r,6)>-3.1, stop or peak)
    cup_peak = max(raw[cup_close or 0 :],key=lambda r:r["cup_lift_m"])["step"]
    cup_lift = first(lambda r:r["cup_lift_m"]>=.05, stop or peak)
    marks = {
        "Kettle pre": close-1 if close else None, "Kettle closing": close+8 if close else None, "Kettle lift": lift,
        "Pour pre":tilt, "First capture":flow, "Max tilt":peak, "Pour exit":stop,
        "Release pre":opening-1 if opening else None, "Release exit":released+6 if released else None,
        "Cup pre":cup_close-1 if cup_close else None, "Cup start":cup_close+8 if cup_close else None,
        "Cup first lift / best":cup_lift if cup_lift is not None else cup_peak, "Cup best height":cup_peak,
        "Final":raw[-1]["step"]
    }
    marks = {label:k for label,k in marks.items() if k is not None and k in obs}
    picks = sorted(set(marks.values()))
    video = episode / "rollout_video/external_side_front.mp4"
    selection = "+".join(f"eq(n\\,{k})" for k in picks)
    w,h=320,180
    rgb = subprocess.check_output(["ffmpeg","-nostdin","-v","error","-threads","2","-i",str(video),
                                   "-vf",f"select={selection},scale={w}:{h}","-vsync","0",
                                   "-f","rawvideo","-pix_fmt","rgb24","-"])
    external = {k:Image.frombytes("RGB",(w,h),rgb[i*w*h*3:(i+1)*w*h*3]) for i,k in enumerate(picks)}
    public = episode / "private/gateway/public/images"
    for block in (0,1):
        selected=list(marks.items())[block*7:(block+1)*7]
        if not selected: continue
        sheet=Image.new("RGB",(800,123*len(selected)),(19,19,19))
        draw=ImageDraw.Draw(sheet)
        for i,(label,k) in enumerate(selected):
            row=raw[k]
            draw.text((5,123*i+3),f"{e[-3:]} · {label} · obs-{k}, {row['sim_s']:.2f}s",fill="white")
            cameras=("front_rgb","right_rgb","left_rgb")
            for j,name in enumerate(cameras):
                content=obs[k]["cameras"][name]["content_id"]
                img=Image.open(public/(content+".png")).convert("RGB")
                sheet.paste(img.resize((143,104)),(143*j,18+123*i))
            sheet.paste(external[k].resize((184,104)),(429,18+123*i))
            draw.text((621,123*i+22),
                      f"Capture {(row['capture'] or 0)*100:.1f}%\nSpill {(row['spill'] or 0)*100:.1f}%\n"
                      f"Kettle {row['kettle_tilt_deg']:.1f}°\nCup {row['cup_tilt_deg']:.1f}°\n"
                      f"Lift {row['cup_lift_m']*100:.1f} cm",fill="white")
        sheet.save(f"evidence/{e}.sheet{block+1}.jpg",quality=86,optimize=True)
