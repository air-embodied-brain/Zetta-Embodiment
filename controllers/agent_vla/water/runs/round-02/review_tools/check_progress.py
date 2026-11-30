"""Compact per-condition event counts without modifying live journals."""
import json
from pathlib import Path
import sqlite3

root=Path(__file__).resolve().parents[1]
for arm in ("pure","rules"):
    for folder in sorted((root/"rollouts"/arm).glob("layout-*")):
        p=folder/"private/gateway/journal.sqlite3"
        if p.exists():
            with sqlite3.connect(f"file:{p}?mode=ro",uri=True) as db:
                c=db.execute("select kind,count(*) from records where kind in ('step_commit','v3_intervention_requested','v3_intervention_handback','v3_intervention_failure_handback') group by kind").fetchall()
        else:
            c=[]
        f=folder/"result.json"
        result=json.loads(f.read_text()) if f.exists() else {}
        print(arm,folder.name,result.get("status"),result.get("outcome",{}).get("task_success"),dict(c))
