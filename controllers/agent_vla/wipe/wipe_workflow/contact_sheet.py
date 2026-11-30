import io
import json
from pathlib import Path
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont

ffmpeg = Path("/home/user/miniconda3/envs/zetta-mujoco/lib/python3.10/"
              "site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2")
evidence = Path(sys.argv[1])
rollouts = Path(sys.argv[2])
out = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
rows = json.loads((evidence/"summary.json").read_text())
for row in rows:
    scene = row["episode"]
    clips = [e for e in (row["pre_contact"],row["close_to_plane"],row["first_erase"],row["last_erase"],row["last"]) if e]
    views = ("front_rgb", "right_rgb", "external_side_front")
    sheet=Image.new("RGB",(len(clips)*270, len(views)*175), "#1c232b")
    draw=ImageDraw.Draw(sheet)
    for i,clip in enumerate(clips):
        for j,name in enumerate(views):
            video=rollouts/scene/"rollout_video"/f"{name}.mp4"
            if not video.is_file():
                raise ValueError(f"missing view {video}")
            sample=subprocess.check_output([ffmpeg,"-hide_banner","-loglevel","error","-ss",f"{clip['step']/20:.6f}",
                 "-i",video, "-frames:v","1","-f","image2pipe","-vcodec","mjpeg","-threads","1","pipe:"])
            if len(sample)==0:
                raise ValueError(f"empty frame {clip['step']} {video}")
            image=Image.open(io.BytesIO(sample)).convert("RGB")
            image.thumbnail((266,151))
            x,y=i*270,j*175
            sheet.paste(image,(x+(270-image.width)//2,y+19+(151-image.height)//2))
            draw.text((x+3,y+2),f"{name} · {clip['obs']} · {clip['remaining']:.0%}", fill="white")
    sheet.save(out/f"{scene}.jpg",quality=86)
