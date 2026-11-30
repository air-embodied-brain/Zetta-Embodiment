import json,sqlite3
from pathlib import Path
W=Path("/opt/zetta-rsr/controllers/agent_vla/wipe/wipe_workflow/collections/random100-20261121")
done=[]
active=[]
for d in sorted((W/"results/wipe").glob("pass-*/*")):
 if not d.is_dir():continue
 result=d/"result.json"
 row={"id":d.name,"pass":d.parent.name}
 if result.exists():
  r=json.loads(result.read_text());row.update(status=r["status"],success=r.get("outcome",{}).get("task_success"),steps=r.get("counts",{}).get("physical_steps"),error=r.get("error")); done.append(row)
 j=d/"private/gateway/journal.sqlite3"
 if j.exists():
  try:
   with sqlite3.connect(f"file:{j}?mode=ro",uri=True) as c:
    q=c.execute("SELECT payload FROM records WHERE kind='private_evaluation' ORDER BY sequence DESC LIMIT 1").fetchone()
   if q:
    e=json.loads(q[0]);row.update(step=e["step"],ink=e["evaluation"]["evaluation"]["criteria"]["ink_remaining_fraction"])
  except Exception as e:row["journal_error"]=str(e)
 if not result.exists():active.append(row)
print(json.dumps({"completed":len(done),"successes":sum(x["success"] is True for x in done),"recent":done[-5:],"active":active},indent=2))
