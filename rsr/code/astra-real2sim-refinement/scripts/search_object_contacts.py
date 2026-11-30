"""Test object contact response and hollow tube geometry with immutable robot assets."""
import argparse,copy,json,math,os,sys,fcntl
from pathlib import Path
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from modeling_agent.service.bundle import read,write,snapshot,digest,inventory
from modeling_agent.service.artifacts import stage_artifact
from modeling_agent.service.store import Store
from modeling_agent.service.pickup_backend import PickupBackend
from modeling_agent.refinement.world_loss import task_loss

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--project",required=True)
    ap.add_argument("--family",choices=["target","clutter"],default="target")
    args=ap.parse_args();store=Store(ROOT/"runs/api");project=store.project(args.project)
    directory=store.root/"projects"/args.project;directory.mkdir(parents=True,exist_ok=True)
    lock=(directory/"worker.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    backend=PickupBackend(project,directory);head=backend.initialize();source=Path(head["bundle"])
    out=directory/"contact_search";out.mkdir(exist_ok=True)
    def metrics(bundle):
        cache=backend.locked.solve(bundle,workers=4)
        rows=[read(cache/f"episode_{e:06d}.json") for e in project["spec"]["episode_ids"]]
        return {"successes":sum(bool(x["success_proxy"]) for x in rows),
                "task_loss":sum(task_loss(x,lift_m=.08) for x in rows)/len(rows),
                "warnings":sum(bool(x["warnings"] or x["force_limit_violations"]) for x in rows),
                "penetration":[x["max_contact_penetration_m"] for x in rows]}
    base=metrics(source)
    cases=[{"id":f"contact_{t}_{d}","solref":[t,d]} for t in (.003,.006,.012) for d in (.7,1.,1.5)]
    cases += [{"id":"hollow_48","segments":48,"wall_radius":.00075},
              {"id":"hollow_72","segments":72,"wall_radius":.0005}]
    if args.family=="clutter":
        cases=[{"id":f"rear_mu{mu}_mass{mass}_rack{rack}","rear_friction":mu,"rear_mass_scale":mass,"rack_friction":rack}
               for mu,mass,rack in [(.4,.8,.4),(.4,1.,.4),(.6,.8,.4),(.2,1.,.2),(.4,1.2,.4),(.4,1.,.6)]]
    rows=[]
    for case in cases:
        record=out/(case["id"]+".json")
        if record.exists():
            rows.append(read(record));continue
        candidate=directory/"artifacts"/case["id"]
        if not candidate.exists():
            snapshot(source,candidate,controller_source=backend.controller_source)
            tree=ET.parse(candidate/"scene/scene.xml")
            body=tree.find(".//body[@name='pink_labelled_target_tube']")
            contacts=[g for g in body.findall("geom") if g.get("group")=="3"]
            if "rear_friction" in case:
                for rear in [tree.find(f".//body[@name='other_test_tube_{i}']") for i in range(4)]:
                    inertia=rear.find("inertial");scale=case["rear_mass_scale"]
                    inertia.set("mass",str(float(inertia.get("mass"))*scale))
                    for key in ("fullinertia","diaginertia"):
                        if inertia.get(key):inertia.set(key," ".join(str(float(x)*scale) for x in inertia.get(key).split()))
                    for geom in rear.findall("geom"):
                        if geom.get("group")=="3":
                            f=list(map(float,geom.get("friction",".8 .0001 .00001").split()))
                            f[0]=case["rear_friction"];geom.set("friction"," ".join(map(str,f)))
                rack=tree.find(".//body[@name='yellow_test_tube_rack']")
                for geom in rack.findall("geom"):
                    if geom.get("group")=="3":
                        f=list(map(float,geom.get("friction",".6 .0001 .00001").split()))
                        f[0]=case["rack_friction"];geom.set("friction"," ".join(map(str,f)))
            elif "solref" in case:
                for geom in contacts:geom.set("solref"," ".join(map(str,case["solref"])))
            else:
                shell=next(g for g in contacts if g.get("type")=="cylinder")
                bottom=next(g for g in contacts if g.get("type")=="sphere")
                radius,half=map(float,shell.get("size").split())
                center=float(shell.get("pos").split()[2]);top=center+half
                start=float(bottom.get("pos").split()[2]);wall=case["wall_radius"]
                body.remove(shell)
                for i in range(case["segments"]):
                    angle=2*math.pi*i/case["segments"]
                    attributes=dict(shell.attrib)
                    attributes.update(name=f"cp_pink_hollow_wall_{i:03d}",type="capsule",
                        size=f"{wall} {(top-wall-start)/2}",
                        pos=f"{(radius-wall)*math.cos(angle)} {(radius-wall)*math.sin(angle)} {(top-wall+start)/2}")
                    ET.SubElement(body,"geom",**attributes)
            ET.indent(tree);tree.write(candidate/"scene/scene.xml",encoding="unicode")
            write(candidate/"provenance/contact_candidate.json",{
                "case":case,"source_revision":head["revision"],"robot_unchanged":True,"object_mass_inertia_unchanged":"rear_friction" not in case,
                "rationale":"Test object contact response with fixed exterior dimensions. Rear/rack friction hypotheses address observed finger-to-rear-tube contacts; target hypotheses test compliance and hollow interiors.",
                "parameters_are":"bounded hypotheses; not measured physical constants"})
        staged,key=stage_artifact(source,candidate,directory,project["spec"]["locked_body_prefixes"])
        row={"case":case,"revision":key,"bundle":str(staged),**metrics(staged)}
        row["eligible"]=row["successes"]>=base["successes"] and not row["warnings"] and all(
            y<=max(.002,x)+.002 for x,y in zip(base["penetration"],row["penetration"]))
        write(record,row);rows.append(row);store.event(args.project,None,"contact_screen",row)
        print(json.dumps(row),flush=True)
    write(out/"screening.json",{"baseline":base,"candidates":rows})
    finalists=sorted([x for x in rows if x["eligible"]],key=lambda x:(-x["successes"],x["task_loss"]))[:3]
    before=backend.evaluate(source,out/"baseline");passing=[];gates=[]
    for i,row in enumerate(finalists):
        path=out/f"finalist_{i:02d}";after=backend.evaluate(row["bundle"],path)
        gate=backend.gate(before,after,min_improvement=.0002)
        write(path/"gate.json",gate);gates.append({"candidate":row["revision"],"gate":gate})
        store.event(args.project,None,"candidate_gate",{"candidate":row["revision"],"gate":gate,"evaluation":str(path/"evaluation.json")})
        if gate["passed"]:passing.append((after["mean_loss"],row,gate))
    if not passing:
        write(out/"result.json",{"status":"no_promotion","gates":gates});return
    _,row,gate=min(passing,key=lambda item:item[0])
    new={"revision":row["revision"],"bundle":row["bundle"],"parameters":head["parameters"],"kind":"artifact"}
    write(directory/"promotion_pending.json",{"before":head["revision"],"head":new})
    store.promote(args.project,None,head["revision"],new["revision"],gate)
    write(directory/"head.json",new);(directory/"promotion_pending.json").unlink()
    write(directory/"scene_parameters.json",inventory(new["bundle"]))
    final=backend.evaluate(new["bundle"],out/"final",video=True)
    archive=backend.export(new,out/"scene_bundle",videos=out/"final")
    write(out/"result.json",{"status":"promoted","head":new,"gate":gate,"metrics":final,"scene_zip":str(archive)})

if __name__=="__main__":main()
