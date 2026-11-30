"""Evaluate a finite list of refinement outputs as they finish, preserving benchmark identity."""
from __future__ import annotations
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
from modeling_agent.service.bundle import read,write,sha,digest

from benchmark_cache import scene_signature

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--queue",type=Path,required=True)
    args=ap.parse_args();items=read(args.queue)
    output=ROOT/"runs/vla/version_queue";output.mkdir(parents=True,exist_ok=True)
    deadline=time.monotonic()+8*3600
    pending=list(items)
    while pending:
        progress=False
        for item in list(pending):
            record=output/(item["version"]+".json")
            if record.exists():pending.remove(item);continue
            result_path=ROOT/item["result"]
            failed_gate=ROOT/item["gate"] if item.get("gate") else None
            if result_path.exists():
                result=read(result_path)
                source=Path(result["scene_zip"]).with_suffix("") if result.get("scene_zip") else Path(item["fallback_scene"])
                disposition="new_scene" if result.get("scene_zip") else "retained_previous_scene"
            elif failed_gate and failed_gate.exists() and not read(failed_gate)["passed"]:
                source=Path(item["fallback_scene"]);disposition="rejected_candidate"
            else:
                status_path=Path("/proc")/str(item["pid"])/"status"
                alive=status_path.exists() and "\nState:\tZ" not in status_path.read_text()
                if not alive:
                    write(record,{"version":item["version"],"status":"dependency_failed",
                        "reason":"refinement process ended without result or rejection record",
                        "result":str(result_path)});pending.remove(item);progress=True
                continue
            signature=scene_signature(source)
            command=[sys.executable,str(ROOT/"scripts/evaluate_vla_version.py"),
                     "--version",item["version"],"--source",str(source)]
            with (output/(item["version"]+".log")).open("a") as log:
                completed=subprocess.run(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            path=ROOT/"runs/vla"/item["version"]/"run.json"
            run=read(path) if path.exists() else {}
            data={"version":item["version"],"status":run.get("status","failed"),
                  "disposition":disposition,"scene":str(source),"scene_signature":signature,
                  "returncode":completed.returncode,"success_rate":run.get("success_rate"),
                  "reused_from":run.get("reused_from"),"completed_rollouts":run.get("completed_rollouts",0)}
            write(record,data);print(json.dumps(data),flush=True)
            pending.remove(item);progress=True
        if pending:
            if time.monotonic()>deadline:raise TimeoutError("Refinement dependency deadline exceeded")
            time.sleep(10 if not progress else 1)
    summaries=output/"summaries";summaries.mkdir(exist_ok=True)
    write(summaries/(args.queue.stem+".json"),{"versions":[read(output/(x["version"]+".json")) for x in items],
                                "benchmark":"100 fixed episode/seed pairs; repeated development-set tuning"})

if __name__=="__main__":main()
