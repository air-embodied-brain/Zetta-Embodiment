import json, shutil, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'runs/pickup20_new/physics'
OUT=ROOT/'runs/pickup20_new/seed'
OBS=ROOT/'runs/pickup20_new/observations'

def main():
    if OUT.exists(): raise RuntimeError(f'existing output: {OUT}')
    (OUT/'scene/assets').mkdir(parents=True)
    shutil.copytree(SRC/'assets', OUT/'scene/assets', dirs_exist_ok=True)
    # XML references assets relative to scene/, so copy model and all referenced OBJ files.
    shutil.copy2(SRC/'model.xml', OUT/'scene/scene.xml')
    root=ET.parse(OUT/'scene/scene.xml').getroot()
    root.set('model','PickUpTestTube_refinement_seed')
    asset_names={'mesh_0007_0':'green_external_band','mesh_0020_0':'pink_external_band',
                 'mesh_0021_0':'blue_external_band','mesh_0006_0':'white_laboratory_wall',
                 'mesh_0024_0':'black_laboratory_table'}
    material_names={k+'_material':v+'_material' for k,v in asset_names.items()}
    for mesh in root.findall('asset/mesh'):
        if mesh.get('name') in asset_names:mesh.set('name',asset_names[mesh.get('name')])
    for mat in root.findall('asset/material'):
        if mat.get('name') in material_names:mat.set('name',material_names[mat.get('name')])
    for b in root.findall('.//body'):
        n=b.get('name','')
        ren={'prop_pink_labelled_target_tube':'pink_labelled_target_tube','prop_green_labelled_tube':'green_labelled_tube',
             'prop_other_test_tube_0':'other_test_tube_0','prop_other_test_tube_1':'other_test_tube_1',
             'prop_other_test_tube_2':'other_test_tube_2','prop_other_test_tube_3':'other_test_tube_3'}
        if n in ren:b.set('name',ren[n])
    for c in root.findall('.//camera'):
        c.set('name',c.get('name')+'_cam')
    for g in root.findall('.//geom'):
        if g.get('mesh') in asset_names:g.set('mesh',asset_names[g.get('mesh')])
        if g.get('material') in material_names:g.set('material',material_names[g.get('material')])
        names={'mesh_0007_0':'v_green_external_band','mesh_0020_0':'v_pink_external_band','mesh_0021_0':'v_blue_external_band'}
        if g.get('name') in names:g.set('name',names[g.get('name')]);g.set('group','2')
        if g.get('name','').startswith('mesh_00') and 25 <= int(g.get('name','mesh_0000_0').split('_')[1]) <= 51:
            g.set('name','v_rack_'+g.get('name'));g.set('group','2')
        if g.get('name','').startswith('mesh_') and int(g.get('group','0'))==3:g.set('group','2')
    ET.indent(root);ET.ElementTree(root).write(OUT/'scene/scene.xml',encoding='unicode')
    # assets are all files emitted by the stock physics stage
    for d in ('episodes','reference','provenance'): (OUT/d).mkdir()
    cfg={'episode_ids':list(range(20)),'reference_frame_counts':{},'source_reference_frame_counts':{},
         'scene_revision':'pickup20-generated-seed','controller':'recorded_joint_targets','control_hz':30,
         'command_hz':30,'physics_hz':960,'action':'14-channel state/action; channels7:13 right joints, channel13 gripper',
         'success_proxy':{'lift_m':.08,'hold_control_steps':8},'link_names':[],
         'world_frame':'meters, z-up','physics_source':'runs/pickup20_new/physics/model.xml'}
    # Reference actions are raw 14-channel actions, preserving the repository routing.
    for eid in range(20):
        z=np.load(OBS/f'episode_{eid:06d}/input.npz')
        state=z['state'].astype(float); action=z['action'].astype(float); n=len(action)
        cfg['reference_frame_counts'][str(eid)]=n
        cfg['source_reference_frame_counts'][str(eid)]=n
        model_state=state[0].copy(); np.savez_compressed(OUT/f'episodes/episode_{eid:06d}.npz',initial_qpos=np.zeros(1),initial_qvel=np.zeros(1),initial_ctrl=np.zeros(1),state=model_state,reference_frames=n)
        np.savez_compressed(OUT/f'reference/episode_{eid:06d}.npz',source_actions_30hz=action,source_action_indices=np.arange(n),policy_actions=action,policy_action_time_s=np.arange(n)/30)
    (OUT/'runtime_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    shutil.copy2(ROOT/'scripts/pickup20_bench_env.py',OUT/'bench_env.py')
    for name in ('policies.py','evaluate.py','load_scene.py','requirements.txt','verify.py','verify_scene_bundle.py'):
        p=OUT/name
        p.write_text('# Generated PickUpTestTube refinement seed.\n',encoding='utf-8')
    print(OUT)
if __name__=='__main__': main()
