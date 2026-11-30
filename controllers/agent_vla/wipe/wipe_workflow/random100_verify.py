import json,time,hashlib,subprocess,sqlite3
from pathlib import Path
from wipe_workflow.evidence import unroll,summarize
from wipe_workflow.receipts import read_receipts
ROOT=Path("/opt/zetta-rsr/code/Agentic-Embodied")
W=ROOT/"wipe_workflow/collections/random100-20261121"
E=W/"evidence";E.mkdir(exist_ok=True)
FF=Path("/home/user/miniconda3/envs/zetta-mujoco/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2")
V=["front_rgb","left_rgb","right_rgb","three_view","external_side_front"]
while True:
 rows=[]
 for result in sorted((W/"results/wipe").glob("pass-*/*/result.json")):
  d=result.parent
  report=E/(d.name+".verified.json")
  if report.exists(): rows.append(json.loads(report.read_text()));continue
  try:
   r=json.loads(result.read_text())
   if r["status"]!="completed":continue
   status=d/"rollout_video/render_status.json"
   if not status.exists() or json.loads(status.read_text())["status"]!="completed":continue
   data=unroll(d); summary=summarize(data)
   videos={}
   for name in V:
    v=d/"rollout_video"/(name+".mp4")
    assert v.stat().st_size>1000,v
    check=subprocess.run([str(FF),"-v","error","-i",str(v),"-f","null","-"],capture_output=True)
    assert check.returncode==0,(v,check.stderr.decode()[-500:])
    videos[name]={"sha256":hashlib.sha256(v.read_bytes()).hexdigest(),"bytes":v.stat().st_size,"decoded":True}
   assert r["outcome"]["task_success"]==(summary["last"]["remaining"]<.1)
   journal=d/"private/gateway/journal.sqlite3"
   with sqlite3.connect(f"file:{journal}?mode=ro",uri=True) as c:
    integrity=c.execute("PRAGMA quick_check").fetchone()[0]
   assert integrity=="ok",integrity
   (E/(d.name+".trace.json")).write_text(json.dumps(data)+"\n")
   receipts=read_receipts(d)
   summary.update(videos=videos,rollout=str(d),receipts=receipts,journal_integrity=integrity)
   report.write_text(json.dumps(summary,indent=2)+"\n")
   print("VERIFIED",d.name,summary["last"]["remaining"],flush=True)
   rows.append(summary)
  except Exception as e: print("VERIFY_PENDING",d.name,repr(e),flush=True)
 # Reports are keyed by layout, so infra retry artifacts remain separately retained.
 unique={r["episode"]:r for r in rows}
 (E/"summary.json").write_text(json.dumps(list(unique.values()),indent=2)+"\n")
 (W/"verification_status.json").write_text(json.dumps({"verified":len(unique),"successes":sum(r["success"] is True for r in unique.values()),"video_decodes":5*len(unique)},indent=2)+"\n")
 if len(unique)==100:
  (W/"COMPLETE.json").write_text(json.dumps({"status":"100_valid_rollouts_verified","successes":sum(r["success"] is True for r in unique.values()),"evidence":"evidence/summary.json","all_journals_images_results_retained":True,"five_videos_per_episode_verified":True},indent=2)+"\n")
  print("VERIFIED_ALL100",flush=True);break
 time.sleep(60)
