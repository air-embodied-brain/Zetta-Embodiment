"""Conservative reuse for identical scene inputs and the frozen policy protocol."""
from pathlib import Path
import re
from modeling_agent.service.bundle import read,sha,digest

def scene_signature(source):
    source=Path(source);cfg=read(source/"runtime_config.json")
    cfg={k:v for k,v in cfg.items() if k not in {"scene_revision","split"}}
    files={}
    for folder in ("episodes","reference"):
        for p in sorted((source/folder).glob("*.npz")):files[str(p.relative_to(source))]=sha(p)
    for p in sorted((source/"scene").rglob("*")):
        if p.is_file() and p.suffix.lower() not in {".json",".md"}:files[str(p.relative_to(source))]=sha(p)
    for p in source.glob("*.py"):files[p.name]=sha(p)
    return digest({"config":cfg,"files":files})

def complete_coverage(run):
    if run.get("status")!="completed" or run.get("completed_rollouts")!=100:return False
    rows=run.get("audits",[])
    if len(rows)!=100:return False
    expected={(e,s) for e in run["protocol"]["episodes"] for s in run["protocol"]["seeds"]}
    pairs=[]
    for row in rows:
        match=re.search(r"(?:^|/)episode_(\d+)(?:/|$)",row.get("path",""))
        episode=row.get("episode",int(match.group(1)) if match else None)
        pairs.append((episode,row.get("seed")))
    return len(set(pairs))==100 and set(pairs)==expected

def find_reusable(vla_root, source, protocol, *, exclude=None):
    signature=scene_signature(source)
    for path in sorted(Path(vla_root).glob("*/run.json")):
        if exclude is not None and path.parent.resolve()==Path(exclude).resolve():continue
        run=read(path)
        if run.get("protocol")!=protocol or not complete_coverage(run):continue
        previous=Path(run["source"])
        if previous.is_dir() and scene_signature(previous)==signature:return path,run
    return None
