import json, math, shutil
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics
from scripts.deployment.parameterize_native_scene import reseal, digest, write

ROOT=Path('runs/pi05_fresh_test_20261023_real_initial_aligned').resolve(); B=ROOT/'episode_000000'
CAL=Path('/opt/zetta-rsr/code/astra-real2sim-refinement/robot/lift_camera_baseline_v1.json')
REPORT=Path('runs/zip_camera_calibration_test/render_report.json')

def main():
    cal=json.loads(CAL.read_text()); adopted=json.loads(REPORT.read_text())
    # Adopt the tested ZIP-derived native-parent optical matrices.
    for src,dst in [('head','front'),('left_wrist','left'),('right_wrist','right')]:
        cal['cameras'][dst]['T_parent_from_optical_camera']=adopted['views'][src]['T_parent_from_optical_camera']
    cal.setdefault('adopted_update',{})['bundle_applied']='2026-10-23 aligned CloseComputer environment'
    cal['adopted_update']['render_visibility']='Occluding camera housing visuals omitted from camera rendering only; links/transforms/collision preserved.'
    write(B/'calibration/lift_camera_baseline_v1.json',cal)
    # Preserve the edited source documentation alongside the bundle.
    shutil.copy2('/opt/zetta-rsr/code/astra-real2sim-refinement/robot/lift_camera_baseline_v1.md',B/'calibration/lift_camera_baseline_v1.md')
    cams=json.loads((B/'cameras.json').read_text())
    for src,dst in [('head','front'),('left_wrist','left'),('right_wrist','right')]:
        cams['cameras'][dst]['T_parent_from_optical_camera']=adopted['views'][src]['T_parent_from_optical_camera']
    cams['camera_extrinsics']='adopted ZIP robot mounts; wrist Rz(-5) Rx(180) applied; head native-frame conversion applied'
    cams['rgb_processing']='device-specific factory RGB K/D plus inverse(A) and inverse-Brown deprojection; per-camera mapping retained'
    cams['render_visibility']='occluding camera housing visuals omitted from camera rendering only'
    write(B/'cameras.json',cams)
    cfg=json.loads((B/'isaacsim.json').read_text())
    # Episode009 first head-camera frame nearest body sample: 0.6219959259033203 rad.
    cfg['initial_joint_positions']['joint_h_2']=0.6219959259033203
    write(B/'isaacsim.json',cfg)
    task=json.loads((B/'task.yaml').read_text())
    # Native reset exposes the prepared left jaw channel as its signed slide
    # coordinate; right remains the original closed command-space value.
    task['start_state']=[cfg['initial_joint_positions'][f'left_joint{i}'] for i in range(1,7)] + [-0.0798963165283203] + [cfg['initial_joint_positions'][f'right_joint{i}'] for i in range(11,17)] + [-3.4]
    write(B/'task.yaml',task)
    stage=Usd.Stage.Open(str(B/'scene.usd'))
    # Update head drive target only; preserve all original right-arm reset values.
    hj=UsdPhysics.RevoluteJoint(stage.GetPrimAtPath('/World/Joints/joint_h_2'))
    UsdPhysics.DriveAPI(hj.GetPrim(),'angular').GetTargetPositionAttr().Set(math.degrees(cfg['initial_joint_positions']['joint_h_2']))
    # Increase laptop hinge stiffness to resist gravity-driven lid fall-off.
    lid=UsdPhysics.RevoluteJoint(stage.GetPrimAtPath('/World/Joints/lid_hinge'))
    drive=UsdPhysics.DriveAPI.Apply(lid.GetPrim(),'angular')
    drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(20.0);drive.CreateDampingAttr(8.0);drive.CreateTargetPositionAttr(math.degrees(-1.6467809214896807));drive.CreateMaxForceAttr(1000.0)
    # Hide camera housing visuals only (the camera prims and collision remain).
    for p in ['/World/Bodies/h_link2_1/visual','/World/Bodies/left_link6/visual']:
        prim=stage.GetPrimAtPath(p)
        if prim.IsValid(): UsdGeom.Imageable(prim).CreateVisibilityAttr().Set('invisible')
    stage.GetRootLayer().Save()
    # Explicit audit marker and sealed hashes.
    write(ROOT/'final_env_changes.json',{'head_pitch_reset_rad':cfg['initial_joint_positions']['joint_h_2'],'right_arm_reset_preserved':True,'right_arm_reset_rad':[cfg['initial_joint_positions'][f'right_joint{i}'] for i in range(11,17)],'camera_extrinsics_source':str(CAL),'wrist_frame_conversion':'Rz(-5) Rx(180)','rgb_processing':cams['rgb_processing'],'camera_visuals_hidden':['h_link2_1/visual','left_link6/visual'],'right_camera_visual_geometry':'right_link16 visual restored; no separate camera-housing mesh exists in this USD','lid_hinge_drive':{'stiffness':20.0,'damping':8.0,'max_force':1000.0},'physics_advanced':False})
    reseal(ROOT);write(ROOT/'READY.json',{'status':'ready','bundle':str(B),'execution_lock_sha256':digest(ROOT/'execution.lock.json')})
if __name__=='__main__': main()
