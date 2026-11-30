"""Verify an exported scene bundle's manifest, episode resets and video payloads."""
from __future__ import annotations
import argparse,gc,hashlib,json,zipfile
from pathlib import Path
import av,mujoco,numpy as np

def digest_file(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def validate(bundle):
    bundle=Path(bundle).resolve()
    manifest=json.loads((bundle/"manifest.json").read_text())
    for name,wanted in manifest["files"].items():
        path=(bundle/name).resolve()
        if not path.is_relative_to(bundle) or not path.is_file() or digest_file(path)!=wanted:
            raise ValueError(f"Invalid manifest payload: {name}")
    cfg=json.loads((bundle/"runtime_config.json").read_text())
    if mujoco.__version__!=cfg["mujoco_version"]:
        raise ValueError("Runtime MuJoCo version differs from exported contract")
    result={"bundle":str(bundle),"manifest_files":len(manifest["files"]),"episodes":[],"videos":[]}
    reference_actuators=None
    for eid in cfg["episode_ids"]:
        model=mujoco.MjModel.from_xml_path(str(bundle/f"episodes/episode_{eid:06d}.xml"))
        data=mujoco.MjData(model)
        key=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_KEY,"episode_initial_state")
        if key<0:raise ValueError("Initial keyframe absent")
        mujoco.mj_resetDataKeyframe(model,data,key)
        with np.load(bundle/f"episodes/episode_{eid:06d}.npz") as z:
            for name,actual in [("initial_qpos",data.qpos),("initial_qvel",data.qvel),("initial_ctrl",data.ctrl)]:
                np.testing.assert_allclose(actual,z[name],atol=1e-10,rtol=0)
        current={name:getattr(model,name).copy() for name in [
            "actuator_gainprm","actuator_biasprm","actuator_forcerange","actuator_ctrlrange"]}
        if reference_actuators is None:reference_actuators=current
        else:
            for name,value in current.items():np.testing.assert_array_equal(value,reference_actuators[name])
        mujoco.mj_forward(model,data)
        if not np.isfinite(data.qpos).all():raise ValueError("Nonfinite episode state")
        result["episodes"].append({"id":eid,"nq":model.nq,"nv":model.nv,"nu":model.nu,
            "reset_sha256":hashlib.sha256(data.qpos.tobytes()).hexdigest()})
        del data,model
        gc.collect()
    for path in sorted((bundle/"videos").glob("*.mp4")):
        with av.open(str(path)) as movie:
            stream=movie.streams.video[0]
            first=next(movie.decode(stream))
            frames=stream.frames
            result["videos"].append({"name":path.name,"width":first.width,"height":first.height,
                "fps":float(stream.average_rate),"frames":frames,"format":first.format.name})
    if result["videos"] and len(result["videos"])!=len(cfg["episode_ids"]):
        raise ValueError("Incomplete paired-video coverage")
    archive=bundle.with_suffix(".zip")
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            invalid=z.testzip()
            if invalid:raise ValueError(f"ZIP CRC failed: {invalid}")
            result["zip_entries"]=len(z.namelist())
        result["zip_sha256"]=digest_file(archive)
    result["status"]="passed"
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("bundle",type=Path)
    ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
    result=validate(args.bundle);args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__=="__main__":main()
