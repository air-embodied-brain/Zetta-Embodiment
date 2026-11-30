"""Isolated renderer and recorded-observation probes; never changes official runs."""
import argparse, hashlib, json, os, re, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/".runtime/agentic_embodied"
sys.path.insert(0,str(RUNTIME))
VIEWS=("front_rgb","left_rgb","right_rgb")
VERSIONS=("v01_task_weighted","v01_repeat_20260921_1423")

def recorded(version,episode,seed=547339):
    run=ROOT/"runs/vla"/version
    manifest=json.loads((run/"run.json").read_text())
    candidates=[run/x["path"] for x in manifest["audits"] if f"episode_{episode:06d}/" in x["path"] and f"seed_{seed}/" in x["path"]]
    assert len(candidates)==1
    return candidates[0].parent

def render(args):
    import numpy as np
    from PIL import Image
    from robots.arx.environment import ArxMujocoEnv
    from OpenGL import GL
    rows=[]
    for ep in (0,3,6):
        scene=args.output/"working_inputs"/f"episode_{ep:06d}"
        env=ArxMujocoEnv(prepared_scene_bundle=str(scene),mapping_path=str(scene/"mapping.json"),
                        task_manifest=str(scene/"task.yaml"),camera_names={x:x for x in VIEWS})
        try:
            if args.samples is not None:
                env.model.vis.quality.offsamples=args.samples
            obs,_=env.reset(seed=547339)
            info={k:GL.glGetString(value).decode() for k,value in [
                ("vendor",GL.GL_VENDOR),("renderer",GL.GL_RENDERER),("version",GL.GL_VERSION)]}
            row={"gpu":args.gpu,"episode":ep,"gl":info,"off_samples":int(env.model.vis.quality.offsamples),"views":{}}
            for view in VIEWS:
                actual=obs[view]
                entry={"sha256":hashlib.sha256(actual.tobytes()).hexdigest()}
                for version in VERSIONS:
                    reference=np.asarray(Image.open(recorded(version,ep)/(view+"_frame0.png")))
                    delta=np.abs(actual.astype(np.int16)-reference.astype(np.int16))
                    entry[version]={"equal":bool(np.array_equal(actual,reference)),
                        "changed_pixels":int(np.any(delta!=0,axis=2).sum()),"max_abs":int(delta.max())}
                row["views"][view]=entry
            obs2,_=env.reset(seed=547339)
            row["repeat_reset_equal"]=all(np.array_equal(obs[k],obs2[k]) for k in obs)
            rows.append(row)
        finally:env.close()
    (args.output/f"render_gpu{args.gpu}{'_samples'+str(args.samples) if args.samples is not None else ''}.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(json.dumps(rows),flush=True)

def policy(args):
    import numpy as np
    from PIL import Image
    from robots.arx.contracts import load_model_contract,load_task_manifest
    from robots.arx.control import prepare_model_state
    from robots.arx.cosmos_edge_client import CosmosEdgeClient
    contract=load_model_contract(RUNTIME/"robots/arx/manifests/task7_model_a.yaml")
    rows=[]
    for ep in (3,6):
        task=load_task_manifest(args.output/"working_inputs"/f"episode_{ep:06d}"/"task.yaml")
        for version in VERSIONS:
            folder=recorded(version,ep,args.seed)
            with np.load(folder/"trajectory.npz") as trajectory:state=trajectory["robot_states"][0]
            images={v:np.array(Image.open(folder/(v+"_frame0.png"))) for v in VIEWS}
            expected=np.load(folder/"raw_actions.npy")[:32]
            for port in (15581,15582,15583,15584):
                with CosmosEdgeClient("127.0.0.1",port,contract,timeout_sec=300) as client:
                    prediction=client.predict(images,prepare_model_state(state,task),task.instruction,seed=args.seed)
                row={"episode":ep,"source":version,"seed":args.seed,"port":port,
                     "historical_first_chunk_equal":bool(np.array_equal(prediction.actions,expected)),
                     "max_abs_difference":float(np.max(np.abs(prediction.actions-expected)))}
                rows.append(row)
                print(json.dumps(row),flush=True)
    (args.output/f"recorded_observation_policy_seed{args.seed}.json").write_text(json.dumps(rows,indent=2)+"\n")


def physics(args):
    import numpy as np
    from robots.arx.environment import ArxMujocoEnv
    rows=[]
    for ep in args.episodes:
        for version in args.versions:
            manifest=json.loads((ROOT/"runs/vla"/version/"run.json").read_text())
            for seed in (args.seeds or manifest["protocol"]["seeds"]):
                folder=recorded(version,ep,seed)
                expected_audit=json.loads((folder/"audit.json").read_text())
                with np.load(folder/"trajectory.npz") as z:
                    states={k:z[k].copy() for k in ("qpos","qvel","ctrl","time")}
                    actions=z["vla_action_targets"].copy()
                scene=args.output/"working_inputs"/f"episode_{ep:06d}"
                env=ArxMujocoEnv(prepared_scene_bundle=str(scene),mapping_path=str(scene/"mapping.json"),
                                task_manifest=str(scene/"task.yaml"),camera_names={})
                mismatches=[]; max_diff={k:0.0 for k in states}
                def check(index):
                    for k in states:
                        value=np.asarray(getattr(env.data,k))
                        expected=states[k][index]
                        delta=float(np.max(np.abs(value-expected)))
                        max_diff[k]=max(max_diff[k],delta)
                        if not np.array_equal(value,expected):
                            if not any(x["field"]==k for x in mismatches):
                                mismatches.append({"field":k,"first_changed_step":index})
                try:
                    _,info=env.reset(seed=seed);check(0)
                    executed=0
                    for index,action in enumerate(actions,1):
                        _,_,terminated,truncated,info=env.step(action);check(index);executed=index
                        if terminated or truncated:break
                    row={"episode":ep,"version":version,"seed":seed,
                         "state_trajectory_exact":not mismatches,"max_abs_difference":max_diff,
                         "first_differences":mismatches,"steps_match":executed==len(actions),
                         "success":info["evaluation"]["success"],"expected_success":expected_audit["success"],
                         "final_evaluation":json.loads(json.dumps(info["evaluation"],default=str)),
                         "final_evaluation_exact":json.loads(json.dumps(info["evaluation"],default=str))==expected_audit["final_evaluation"]}
                    rows.append(row)
                    print(json.dumps(row),flush=True)
                    (args.output/("recorded_actions_physics_"+args.tag+".json")).write_text(json.dumps(rows,indent=2)+"\n")
                finally:env.close()


def prepare(args):
    import shutil
    original=ROOT/"runs/vla"/VERSIONS[0]
    records=json.loads((original/"model_archives.json").read_text())["models"]
    expected={int(re.search(r"episode_(\d+)",row["model"])[1]):row for row in records}
    selected=[0,3,6]
    destination=args.output/"working_inputs"
    destination.mkdir(exist_ok=True)
    required=sum(expected[ep]["original_bytes"] for ep in selected)
    if required>shutil.disk_usage(destination).free*0.3:
        raise RuntimeError("Probe model copies exceed 30% of available space")
    subprocess.run(["tar","-xJf",str(original/"models.tar.xz"),"-C",str(destination),
                    "--strip-components=1",*[f"scenes/episode_{ep:06d}/model.mjb" for ep in selected]],check=True)
    for ep in selected:
        scene=destination/f"episode_{ep:06d}"
        digest=hashlib.sha256()
        with (scene/"model.mjb").open("rb") as stream:
            for block in iter(lambda:stream.read(8*1024**2),b""):digest.update(block)
        if digest.hexdigest()!=expected[ep]["sha256"]:
            raise RuntimeError(f"Archived model failed verification: episode {ep}")
        for name in ("metadata.json","task.yaml","mapping.json","reset_state.npz"):
            shutil.copy2(original/"scenes"/scene.name/name,scene/name)
    print("Verified probe inputs prepared",flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=["prepare","render","policy","physics"],required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--gpu",type=int,default=1)
    ap.add_argument("--seed",type=int,default=547339)
    ap.add_argument("--samples",type=int)
    ap.add_argument("--episodes",type=int,nargs="+",default=[3,6])
    ap.add_argument("--versions",nargs="+",choices=VERSIONS,default=list(VERSIONS))
    ap.add_argument("--seeds",type=int,nargs="+")
    ap.add_argument("--tag",default="all")
    args=ap.parse_args()
    args.output=args.output.resolve()
    assert args.output.is_relative_to(ROOT)
    if args.mode=="prepare":prepare(args)
    elif args.mode=="render":render(args)
    elif args.mode=="policy":policy(args)
    else:physics(args)
if __name__=="__main__":main()
