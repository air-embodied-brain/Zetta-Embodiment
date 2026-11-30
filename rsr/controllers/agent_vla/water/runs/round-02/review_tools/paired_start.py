"""Quantify paired reset-image and first-command differences independently of rules."""
import json
from pathlib import Path
import sqlite3
from PIL import Image
import numpy as np

root=Path(__file__).resolve().parents[1]
def load(folder):
    private=folder/"private/gateway"
    with sqlite3.connect(f"file:{private}/journal.sqlite3?mode=ro",uri=True) as c:
        start,=c.execute("select payload from records where kind='ObservationPublished' order by sequence limit 1").fetchone()
        first,=c.execute("select payload from records where kind='step_intent' order by sequence limit 1").fetchone()
    obs=json.loads(start)
    assert obs["observation_id"]=="obs-0"
    cams={}
    for k,m in obs["cameras"].items():
        id=m["content_id"]
        p=private/"public/images"/(id+".png")
        with Image.open(p) as img:
            cams[k]=(id,np.asarray(img.convert("RGB"),dtype=float))
    return cams,np.array(json.loads(first)["target"])

out={}
for p in sorted((root/"rollouts/pure").glob("layout-*")):
    q=root/"rollouts/rules"/p.name
    if not all((d/"result.json").exists() for d in (p,q)):
        continue
    a,target_a=load(p)
    b,target_b=load(q)
    out[p.name]={"reset_views":{k:{"matched_hash":a[k][0]==b[k][0],
                                   "mean_absolute_pixel_difference":float(np.mean(np.abs(a[k][1]-b[k][1])))}
                                  for k in a},
                 "first_requested_target_max_abs_difference":float(np.max(np.abs(target_a-target_b))),
                 "first_requested_target_left_max_difference":float(np.max(np.abs(target_a[:7]-target_b[:7]))),
                 "first_requested_target_right_max_difference":float(np.max(np.abs(target_a[7:]-target_b[7:])))}
(root/"evidence/paired_start_differences.json").write_text(json.dumps(out,indent=2)+"\n")
for name,x in out.items():
 print(name,[round(v["mean_absolute_pixel_difference"],3) for v in x["reset_views"].values()],
       round(x["first_requested_target_max_abs_difference"],4))
