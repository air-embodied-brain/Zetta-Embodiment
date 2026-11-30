"""Fit shared scene illumination from all episodes, then validate a full replay gate."""
from __future__ import annotations
import argparse,fcntl,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault("MUJOCO_GL","egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID",os.environ.get("ASTRA_RENDER_DEVICE","3"))
import mujoco,numpy as np
from scipy.optimize import minimize
from modeling_agent.service.bundle import read,write,inventory
from modeling_agent.service.store import Store
from modeling_agent.service.pickup_backend import PickupBackend,BOUNDS
from modeling_agent.refinement.evaluation import image_metrics

def bounded_light_step(hessian,gradient,bounds):
    hessian=np.asarray(hessian,float);gradient=np.asarray(gradient,float)
    if hessian.shape!=(len(gradient),len(gradient)) or not np.isfinite(hessian).all() or not np.isfinite(gradient).all():
        raise ValueError("Finite matching normal equations required")
    ridge=max(float(np.trace(hessian)),1.)*1e-8
    hessian=hessian+np.eye(len(gradient))*ridge
    result=minimize(lambda x:.5*x@hessian@x-x@gradient,np.zeros(len(gradient)),
                    jac=lambda x:hessian@x-gradient,bounds=bounds,method="L-BFGS-B",
                    options={"ftol":1e-12,"gtol":1e-8,"maxiter":500})
    if not result.success:raise RuntimeError(result.message)
    return result.x

def run(project_id, store_root=None, output_directory=None, *, lock_held=False, job_id=None):
    args = argparse.Namespace(project=project_id)
    store = Store(store_root or ROOT / "runs/api")
    project = store.project(project_id)
    directory = store.root / "projects" / project_id
    directory.mkdir(parents=True, exist_ok=True)
    lock = None
    if not lock_held:
        lock = (directory / "worker.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    backend=PickupBackend(project,directory);head=backend.initialize();source=Path(head["bundle"])
    out=Path(output_directory or directory/"lighting_search");out.mkdir(exist_ok=True)
    cache=backend.locked.solve(source,workers=12)
    keys=["ambient_delta","diffuse_scale","wall_scale","table_scale","rack_emission_delta","rack_green_scale"]
    steps=np.array([.03,.1,.1,.1,.1,.1])
    paths=[source]
    for key,step in zip(keys,steps):
        parameters={**head["parameters"],key:head["parameters"][key]+float(step)}
        paths.append(backend.candidate(parameters))
    objects=[]
    def setup(path):
        env=backend.locked.env_class()(root=path,image_observations=False)
        renderer,option=backend.locked.renderer_for(env)
        return env,renderer,option
    def render(item,qpos,qvel,view,eid):
        env,renderer,option=item
        if getattr(env,"_lighting_episode",None)!=eid:
            env.reset(options={"episode_id":eid});env._lighting_episode=eid
        env.data.qpos[:]=qpos;env.data.qvel[:]=qvel
        mujoco.mj_forward(env.model,env.data)
        renderer.update_scene(env.data,camera=view+"_cam",scene_option=option)
        return renderer.render().copy()
    h=np.zeros((len(keys),len(keys)));g=np.zeros(len(keys));samples=[];count=0
    try:
        objects=[setup(path) for path in paths]
        for eid in project["spec"]["episode_ids"]:
            with np.load(cache/f"episode_{eid:06d}.npz") as z:
                qpos=z["qpos"];qvel=z["qvel"]
                frames=np.unique(np.linspace(0,len(qpos)-1,6).astype(int))
                real={v:np.load(Path(project["spec"]["observations"])/f"episode_{eid:06d}/{v}_rgb.npy",mmap_mode="r")
                      for v in ("front","left","right")}
                for frame in frames:
                    for view in real:
                        images=[render(item,qpos[frame],qvel[frame],view,eid).astype(float)/255 for item in objects]
                        target=real[view][frame].astype(float)/255;residual=target-images[0]
                        # Robust weights limit unresolved pose/occlusion errors in the light fit.
                        weight=np.minimum(1.,.10/np.maximum(np.abs(residual),1e-5)).reshape(-1)
                        jac=np.stack([(im-images[0]).reshape(-1)/step for im,step in zip(images[1:],steps)],axis=1)
                        h+=jac.T@(weight[:,None]*jac);g+=jac.T@(weight*residual.reshape(-1));count+=len(weight)
                        samples.append((eid,int(frame),view))
            print("LIGHT_EVIDENCE_EPISODE",eid,flush=True)
    finally:
        for env,renderer,option in objects:renderer.close();env.close()
    limits=[(BOUNDS[k][0]-head["parameters"][k],BOUNDS[k][1]-head["parameters"][k]) for k in keys]
    delta=bounded_light_step(h/max(count,1),g/max(count,1),limits)
    screen=[]
    for fraction in (0.,.25,.5,1.):
        parameters=dict(head["parameters"])
        for key,value in zip(keys,delta*fraction):parameters[key]+=float(value)
        path=source if fraction==0 else backend.candidate(parameters)
        item=setup(path);losses=[]
        try:
            last=None
            for eid,frame,view in samples:
                if last!=eid:
                    with np.load(cache/f"episode_{eid:06d}.npz") as z:qpos=z["qpos"].copy();qvel=z["qvel"].copy()
                    real={v:np.load(Path(project["spec"]["observations"])/f"episode_{eid:06d}/{v}_rgb.npy",mmap_mode="r")
                          for v in ("front","left","right")}
                    last=eid
                image=render(item,qpos[frame],qvel[frame],view,eid)
                met=image_metrics(real[view][frame],image)
                losses.append(.65*met["mse"]+.35*(1-met["ssim"])/2)
        finally:item[1].close();item[0].close()
        row={"fraction":fraction,"parameters":parameters,"bundle":str(path),"photo_loss":float(np.mean(losses))}
        screen.append(row);print("LIGHT_SCREEN",json.dumps(row),flush=True)
    write(out/"fit.json",{"parameters":keys,"delta":delta.tolist(),"normal_matrix":h.tolist(),
          "gradient":g.tolist(),"sampled_views":len(samples),"source":"all21 episodes,6 frames per episode,3 views",
          "robot_materials_and_cameras_unchanged":True,"screening":screen})
    best=min(screen,key=lambda row:row["photo_loss"])
    if best["fraction"]==0:
        write(out/"result.json",{"status":"no_promotion","reason":"sampled full photometric objective did not improve"});return
    before=backend.evaluate(source,out/"baseline");after=backend.evaluate(best["bundle"],out/"full",video=True)
    assert before["physics_cache"]==after["physics_cache"],"Appearance proposal unexpectedly changed dynamics"
    gate=backend.gate(before,after,min_improvement=.00002);write(out/"gate.json",gate)
    store.event(args.project,job_id,"lighting_gate",{"parameters":best["parameters"],"gate":gate})
    if not gate["passed"]:
        write(out/"result.json",{"status":"no_promotion","gate":gate});return
    revision=backend.candidate_key(best["parameters"])
    new={"revision":revision,"bundle":best["bundle"],"parameters":best["parameters"]}
    new.update({k:v for k,v in head.items() if k.startswith("parameter_anchor")})
    write(directory/"promotion_pending.json",{"before":head["revision"],"head":new})
    store.promote(args.project,job_id,head["revision"],revision,gate)
    write(directory/"head.json",new);(directory/"promotion_pending.json").unlink()
    write(directory/"scene_parameters.json",inventory(best["bundle"]))
    archive=backend.export(new,out/"scene_bundle",videos=out/"full")
    write(out/"result.json",{"status":"promoted","head":new,"gate":gate,"scene_zip":str(archive),"metrics":after})

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", required=True)
    ap.add_argument("--store", type=Path, default=ROOT / "runs/api")
    args = ap.parse_args()
    run(args.project, args.store)

if __name__ == "__main__":
    main()
