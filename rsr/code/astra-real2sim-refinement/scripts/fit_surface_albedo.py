"""Fit shared nonrobot RGB albedos from qualified real/sim mask intersections."""
from __future__ import annotations
import argparse, fcntl, sys
from pathlib import Path
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import mujoco
from modeling_agent.service.bundle import read,write,snapshot,inventory
from modeling_agent.service.artifacts import stage_artifact
from modeling_agent.service.store import Store
from modeling_agent.service.pickup_backend import PickupBackend
from modeling_agent.refinement.evaluation import render_view

def robust_channel_ratio(real,sim,mask):
    ratios=[]
    for channel in range(3):
        valid=mask&(sim[:,:,channel]>=8)&(sim[:,:,channel]<245)&(real[:,:,channel]>1)&(real[:,:,channel]<250)
        if valid.sum()<8:
            ratios.append(np.nan)
        else:
            ratio=real[:,:,channel][valid].astype(float)/sim[:,:,channel][valid]
            ratios.append(float(np.exp(np.median(np.log(ratio)))))
    return np.array(ratios)

def run(project_id,store_root=None,output_directory=None,*,lock_held=False,job_id=None):
    store=Store(store_root or ROOT/"runs/api");project=store.project(project_id)
    directory=store.root/"projects"/project_id;directory.mkdir(parents=True,exist_ok=True)
    lock=None
    if not lock_held:
        lock=(directory/"worker.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    backend=PickupBackend(project,directory);head=backend.initialize();source=Path(head["bundle"])
    out=Path(output_directory or directory/"albedo_search");out.mkdir(parents=True,exist_ok=True)
    tree=ET.parse(source/"scene/scene.xml")
    materials={x.get("name"):x for x in tree.findall("asset/material")}
    groups=[[c+"_external_band_material"] for c in ("pink","green","blue")]
    groups.append([name for name in materials if name.startswith("rack_")])
    env=backend.locked.env_class()(root=source,image_observations=False)
    renderer,option=backend.locked.renderer_for(env)
    mids=[[env.model.mat(name).id for name in group] for group in groups]
    gids=[np.flatnonzero(np.isin(env.model.geom_matid,ids)&(env.model.geom_group==2)).tolist() for ids in mids]
    cache=backend.locked.solve(source,workers=8);ratios=[[] for _ in groups];evidence=[]
    try:
        for eid in project["spec"]["episode_ids"]:
            env.reset(options={"episode_id":eid})
            with np.load(cache/f"episode_{eid:06d}.npz") as z:qpos,qvel=z["qpos"],z["qvel"]
            masks={};rgb={}
            for view in ("front","left","right"):
                folder=Path(project["spec"]["observations"])/f"episode_{eid:06d}"
                with np.load(folder/(view+".npz")) as z:
                    masks[view]=(np.unpackbits(z["packed_masks"],axis=-1)[...,:320].astype(bool),z["valid"])
                rgb[view]=np.load(folder/(view+"_rgb.npy"),mmap_mode="r")
            for frame in np.unique(np.rint(np.array([0.,.05,.1])*(len(qpos)-1)).astype(int)):
                env.data.qpos[:]=qpos[frame];env.data.qvel[:]=qvel[frame];mujoco.mj_forward(env.model,env.data)
                for view,(truth,valid) in masks.items():
                    image,sim=render_view(renderer,option,env,view,gids)
                    for index in range(4):
                        if not valid[frame,index]:continue
                        overlap=truth[frame,index]&sim[index]
                        ratio=robust_channel_ratio(rgb[view][frame],image,overlap)
                        ratios[index].append(ratio)
                        evidence.append({"episode":eid,"frame":int(frame),"view":view,"group":index,
                                         "overlap_pixels":int(overlap.sum()),
                                         "ratio":[float(x) if np.isfinite(x) else None for x in ratio]})
            print("ALBEDO_EVIDENCE",eid,flush=True)
    finally:renderer.close();env.close()
    scales=[]
    for values in ratios:
        array=np.asarray(values).reshape(-1,3)
        scale=[]
        for c in range(3):
            valid=array[:,c][np.isfinite(array[:,c])]
            scale.append(float(np.clip(np.exp(np.median(np.log(valid))),.5,1.8)) if len(valid)>=12 else 1.)
        scales.append(scale)
    write(out/"fit.json",{"groups":groups,"channel_scales":scales,"evidence":evidence,
        "method":"Median log real/sim channel ratios on early-frame mask intersections; bounded shared albedo hypotheses",
        "fixed":["geometry","opacity","lights","robot materials","physics","cameras"]})
    before_screen=backend.evaluate(source,out/"sampled_baseline",stride=30);rows=[]
    for fraction in (.5,1.):
        path=directory/"artifacts"/head["revision"]/f"albedo_{fraction}"
        snapshot(source,path,controller_source=backend.controller_source)
        tree=ET.parse(path/"scene/scene.xml");nodes={x.get("name"):x for x in tree.findall("asset/material")}
        changed={}
        for names,ratio in zip(groups,scales):
            for name in names:
                rgba=np.fromstring(materials[name].get("rgba","1 1 1 1"),sep=" ")
                new=rgba.copy();new[:3]=np.clip(new[:3]*(1+fraction*(np.array(ratio)-1)),.01,1)
                nodes[name].set("rgba"," ".join(map(str,new)));changed[name]={"before":rgba.tolist(),"after":new.tolist()}
        ET.indent(tree);tree.write(path/"scene/scene.xml",encoding="unicode")
        write(path/"provenance/albedo_fit.json",{"fraction":fraction,"materials":changed,"fit":str(out/"fit.json")})
        candidate,key=stage_artifact(source,path,directory,project["spec"]["locked_body_prefixes"])
        score=backend.evaluate(candidate,out/f"sampled_{fraction}",stride=30)
        assert score["physics_cache"]==before_screen["physics_cache"]
        rows.append({"fraction":fraction,"candidate":str(candidate),"revision":key,
                     "mean_loss":score["mean_loss"],"improvement":before_screen["mean_loss"]-score["mean_loss"]})
        write(out/"screening.json",{"candidates":rows})
        print("ALBEDO_SCREEN",rows[-1],flush=True)
    finalists=sorted([x for x in rows if x["improvement"]>.000005],key=lambda x:x["mean_loss"])
    if not finalists:
        write(out/"result.json",{"status":"no_promotion","reason":"No sampled exact-rendering improvement"});return
    before=backend.evaluate(source,out/"baseline");passing=[];gates=[]
    for row in finalists:
        path=out/f"full_{row['fraction']}";after=backend.evaluate(row["candidate"],path,video=True)
        assert before["physics_cache"]==after["physics_cache"]
        gate=backend.gate(before,after,min_improvement=.00002);write(path/"gate.json",gate)
        gates.append({"candidate":row["revision"],"gate":gate});store.event(project_id,job_id,"albedo_gate",gates[-1])
        if gate["passed"]:passing.append((after["mean_loss"],row,gate,path,after))
    if not passing:
        write(out/"result.json",{"status":"no_promotion","gates":gates});return
    _,row,gate,path,after=min(passing,key=lambda x:x[0])
    new={"revision":row["revision"],"bundle":row["candidate"],"parameters":head["parameters"],"kind":"artifact"}
    write(directory/"promotion_pending.json",{"before":head["revision"],"head":new})
    store.promote(project_id,job_id,head["revision"],new["revision"],gate)
    write(directory/"head.json",new);(directory/"promotion_pending.json").unlink()
    write(directory/"scene_parameters.json",inventory(new["bundle"]))
    archive=backend.export(new,out/"scene_bundle",videos=path)
    write(out/"result.json",{"status":"promoted","head":new,"gate":gate,"scene_zip":str(archive),"metrics":after})

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",required=True);parser.add_argument("--store",type=Path,default=ROOT/"runs/api")
    args=parser.parse_args();run(args.project,args.store)

if __name__=="__main__":main()
