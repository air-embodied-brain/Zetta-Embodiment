"""Audit a completed refinement run independently of the agent's declarations."""
import argparse,copy,json
from pathlib import Path
import av,mujoco,numpy as np
from modeling_agent.storage import atomic_json
from modeling_agent.refinement.cli import verify_protocol
from modeling_agent.refinement.data import read_episodes
from modeling_agent.refinement.runtime import Simulator,controls
from scripts.export_link_catalog import export

def audit(root,output,state_file=None):
    root=Path(root).resolve();output=Path(output)
    state=json.loads((Path(state_file) if state_file else root/"state.json").read_text())
    if state["status"] not in {"waiting_for_agent","evaluated_test_candidate"}:raise RuntimeError("Run is still evaluating")
    config=json.loads((root/"config.json").read_text());ph=verify_protocol(root)
    episodes=read_episodes(config["dataset"],config["episodes"])
    revision=root/"revisions"/state["accepted_revision"];scene=json.loads((revision/"scene.json").read_text())
    evaluation=Path(state["accepted_evaluation"]);report=json.loads((evaluation/"evaluation.json").read_text())
    if report["protocol_hash"]!=ph:raise AssertionError("Evaluation protocol mismatch")
    export(revision/"scene.json",revision/"scene.xml",revision/"link_catalog.json")
    result={"accepted_revision":state["accepted_revision"],"protocol_hash":ph,"episodes":[]}
    max_position=0.;max_rotation=0.;max_camera_position=0.;max_camera_rotation=0.;fovy_verified=True;total_frames=0
    for e in episodes:
        folder=evaluation/f"episode_{e['index']:06d}";z=np.load(folder/"rollout.npz");metrics=np.load(folder/"metrics.npz")
        assert np.array_equal(z["action"] if "action" in z else z["actions"],e["action"])
        assert np.array_equal(z["state"],e["state"]);assert np.allclose(z["time"],e["time"],atol=1e-8)
        assert z["position"].shape==(e["length"],len(scene["links"]),3)
        assert metrics["rgb"].shape==(e["length"],3,3)
        assert np.isfinite(z["qpos"]).all() and np.isfinite(z["qvel"]).all()
        assert np.allclose(np.linalg.norm(z["quaternion"],axis=-1),1,atol=1e-7)
        sim=Simulator(scene,revision/"scene.xml")
        initial=json.loads((root/"observations"/f"episode_{e['index']:06d}"/"initial_state.json").read_text())["poses"]
        sim.reset(e["state"][0],initial,episode_index=e["index"])
        assert list(z['camera_names'])==[sim.model.camera(i).name for i in range(sim.model.ncam)]
        if 'camera_fovy' in z:assert np.allclose(z['camera_fovy'],sim.model.cam_fovy,atol=1e-10,rtol=0)
        else:fovy_verified=False
        for i,qpos in enumerate(z["qpos"]):
            sim.data.qpos[:]=qpos;mujoco.mj_forward(sim.model,sim.data)
            max_position=max(max_position,float(np.max(np.abs(sim.data.xpos[sim.bids]-z["position"][i]))))
            max_camera_position=max(max_camera_position,float(np.max(np.abs(sim.data.cam_xpos-z['camera_position'][i]))))
            max_camera_rotation=max(max_camera_rotation,float(np.max(np.abs(sim.data.cam_xmat.reshape(-1,3,3)-z['camera_rotation'][i]))))
            # Quaternion sign is irrelevant.
            dots=np.abs(np.sum(sim.data.xquat[sim.bids]*z["quaternion"][i],axis=1))
            max_rotation=max(max_rotation,float(np.max(np.abs(1-dots))))
        video_frames=None
        if (folder/"real_sim.mp4").exists():
            with av.open(str(folder/"real_sim.mp4")) as container:
                video_frames=sum(1 for _ in container.decode(video=0))
            assert video_frames==e["length"]
        else:
            assert not config.get("evaluation_write_videos",True), "Missing required encoded video"
        tube=list(z["link_ids"]).index("pink_labelled_target_tube")
        result["episodes"].append({"episode":e["index"],"frames":e["length"],"video_frames":video_frames,
            "target_max_lift_m":float(np.max(z["position"][:,tube,2])-z["position"][0,tube,2]),
            "target_final_lift_m":float(z["position"][-1,tube,2]-z["position"][0,tube,2]),
            "target_last_second_height_std_m":float(np.std(z["position"][-30:,tube,2]))})
        total_frames+=e["length"]
    assert max_position<1e-8 and max_rotation<1e-8 and max_camera_position<1e-8 and max_camera_rotation<1e-8
    # A reset must restore static body positions, even after a previous episode changed them.
    e=episodes[0];sim=Simulator(scene,revision/"scene.xml");sim.reset(e["state"][0]);b=sim.model.body("yellow_test_tube_rack").id
    default=sim.model.body_pos[b].copy();q=sim.model.body_quat[b].copy()
    sim.reset(e["state"][0],{"yellow_test_tube_rack":{"position":(default+[.01,0,0]).tolist(),"quaternion_wxyz":q.tolist()}})
    sim.reset(e["state"][0]);assert np.array_equal(sim.model.body_pos[b],default)
    # Inputs must cause actual dynamics and must be rejected before state mutation when malformed.
    hold=controls(scene,e["state"][:1])[0];move=hold.copy();move[0]+=.02
    sim.reset(e["state"][0]);sim.step(hold,1/30);qh=sim.data.qpos.copy()
    sim.reset(e["state"][0]);sim.step(move,1/30);qm=sim.data.qpos.copy()
    assert np.max(np.abs(qm-qh))>1e-6
    before=sim.data.qpos.copy();t=sim.data.time
    try:sim.step(np.full(16,np.nan),1/30);raise AssertionError("NaN control accepted")
    except ValueError:pass
    assert np.array_equal(before,sim.data.qpos) and sim.data.time==t
    result.update(total_frames=total_frames,total_view_frames=total_frames*3,links=len(scene["links"]),
                  max_cached_position_error_m=max_position,max_cached_quaternion_dot_error=max_rotation,
                  max_cached_camera_position_error_m=max_camera_position,max_cached_camera_rotation_error=max_camera_rotation,
                  camera_fovy_verified=fovy_verified,
                  static_reset_restores_seed=True,control_has_causal_effect=True,invalid_control_does_not_advance=True,
                  observations_and_inputs_unchanged=True,passed=True,real_task_success_certified=False)
    atomic_json(output,result);print(json.dumps(result,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",required=True);p.add_argument("--output",required=True);p.add_argument("--state-file");a=p.parse_args()
    audit(a.run,a.output,a.state_file)
