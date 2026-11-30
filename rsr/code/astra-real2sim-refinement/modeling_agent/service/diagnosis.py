"""Representative episode and solver-grounded worst-window evidence."""
from pathlib import Path
import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", os.environ.get("ASTRA_RENDER_DEVICE", "4"))
import cv2
import numpy as np
import mujoco
from .bundle import write

def diagnose(backend, head, evaluation, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    episodes=evaluation["episodes"]
    features=np.array([[e["mean_loss"],e["objective"]["task"],
        *[np.nan if x is None else x for x in e["mask_iou"]]] for e in episodes],float)
    for column in range(features.shape[1]):
        finite=np.isfinite(features[:,column])
        replacement=float(np.median(features[finite,column])) if finite.any() else 0.0
        features[~finite,column]=replacement
    scaled=features/np.maximum(features.std(0),.01)
    distance=np.linalg.norm(scaled[:,None]-scaled[None,:],axis=-1)
    medoid=episodes[int(np.argmin(distance.sum(0)))]
    worst=max(episodes,key=lambda e:e["worst_window"]["loss"])
    record={"medoid_episode":medoid["episode"],"worst_visual_episode":worst["episode"],
        "worst_window":worst["worst_window"],
        "failed_task_episodes":[e["episode"] for e in episodes if not e["physics"]["success_proxy"]],
        "object_mask_iou":dict(zip(("pink_label","green_label","blue_label","rack"),evaluation["mask_iou"])),
        "world_evidence":evaluation.get("world_loss_kind"),
        "locked":["robot_geometry","robot_materials","robot_physics","controller","cameras"],
        "hypotheses":[
            {"link":"pink_labelled_target_tube","evidence":"failed_task_episodes",
             "parameters":["pink_friction","pink_mass_scale","pink_radius_scale"],
             "qualification":"Contact, pose and occlusion confounds remain; gate required."},
            {"link":"yellow_test_tube_rack","evidence":"rack mask and photometric residual",
             "parameters":["rack_emission_delta","rack_green_scale"]},
            {"link":"glass_objects","evidence":"transparent surfaces and rim appearance",
             "parameters":["glass_alpha_scale","glass_specular_delta","rim_emission_delta"]}],
        "not_a_measurement":"Hypotheses are candidate directions, not identified ground-truth parameters."}
    eid=worst["episode"];start=worst["worst_window"]["start_frame"];stop=worst["worst_window"]["stop_frame"]
    indices=sorted(set([start,(start+stop-1)//2,stop-1]))
    env=backend.locked.env_class()(root=head["bundle"],image_observations=False)
    env.reset(options={"episode_id":eid})
    renderer,option=backend.locked.renderer_for(env)
    real={v:np.load(backend.run/f"observations/episode_{eid:06d}/{v}_rgb.npy",mmap_mode="r") for v in ("front","left","right")}
    rows=[]
    try:
        with np.load(Path(evaluation["physics_cache"])/f"episode_{eid:06d}.npz") as trajectory:
            for i in indices:
                env.data.qpos[:]=trajectory["qpos"][i];env.data.qvel[:]=trajectory["qvel"][i]
                mujoco.mj_forward(env.model,env.data)
                simulated=[]
                for v in ("front","left","right"):
                    renderer.update_scene(env.data,camera=v+"_cam",scene_option=option)
                    simulated.append(renderer.render().copy())
                for label,images in (("REAL",[real[v][i] for v in ("front","left","right")]),("MUJOCO",simulated)):
                    row=np.concatenate(images,1)
                    cv2.putText(row,f"{label} ep{eid} frame{i}",(5,17),0,.45,(255,255,255),1)
                    rows.append(row)
    finally:
        renderer.close();env.close()
    poster=output/"worst_window.jpg"
    cv2.imwrite(str(poster),cv2.cvtColor(np.concatenate(rows),cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,85])
    record["images"]=[str(poster)]
    write(output/"diagnosis.json",record)
    return record
