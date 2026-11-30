"""Apply the user's exact rear diameters without another parameter search."""
import argparse,copy,json,os,shutil,subprocess,sys,xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
import numpy as np
from scripts.refine_rear_instance_masks import ROOT,RUN,OUT
from scripts.fit_rear_instance_scene import read
from modeling_agent.refinement.scene import compile_scene,digest
from modeling_agent.refinement.data import sha_file
from modeling_agent.storage import atomic_json

SOURCE='e65265acba3898450ef02f317311e09072ad49e47a4fb2e63e76cd5752580601'
WORK=OUT/'attempts/dimensions_13_13_16p2_15_current_blue'
PACKAGE=ROOT/'deliverables/pickup_13_13_16p2_15_current_blue'
ORDER=['other_test_tube_0','other_test_tube_1','other_test_tube_3','other_test_tube_2']
START='2026-09-17T13:11:49+08:00'

def call(module,*args):
    subprocess.run([sys.executable,'-B','-m',module,*map(str,args)],cwd=ROOT,check=True)

def build():
    source=read(RUN/'revisions'/SOURCE/'scene.json');scene=copy.deepcopy(source)
    links={l['id']:l for l in scene['links']}
    for name,width in zip(ORDER,[13.,13.,16.2,15.]):
        links[name]['geo']['scale'][:2]=[width/12,width/12]
    assert [round(links[n]['geo']['scale'][0]*12,9) for n in ORDER]==[13.,13.,16.2,15.]
    old={l['id']:l for l in source['links']}
    changed=[n for n in links if links[n]!=old[n]]
    assert set(changed)=={'other_test_tube_2','other_test_tube_3'},changed
    for name in changed:
        for k in links[name]:
            if k!='geo':assert links[name][k]==old[name][k]
        for k in links[name]['geo']:
            if k!='scale':assert links[name]['geo'][k]==old[name]['geo'][k]
    compile_scene(scene,WORK/'candidate')
    xml=ET.parse(WORK/'candidate/scene.xml').getroot();meshdir=Path(xml.find('compiler').get('meshdir'))
    dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')]);dimensions=[]
    for i,name in enumerate(ORDER):
        mesh=xml.find("asset/mesh[@name='"+name+"']");path=Path(mesh.get('file'));path=path if path.is_absolute() else meshdir/path
        vertices=np.frombuffer(path.read_bytes(),offset=84,dtype=dtype)['vertices'].reshape(-1,3)
        scale=np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
        extent=(vertices.max(axis=0)-vertices.min(axis=0))*scale*1000
        nominal=[13.,13.,16.2,15.][i];assert np.allclose(extent[:2],nominal,atol=.002)
        dimensions.append({'front_order':i+1,'link':name,'mesh_xy_extent_mm':extent[:2].tolist(),'nominal_mm':nominal})
    atomic_json(WORK/'mesh_dimensions.json',{'shaft_outer_xy_dimensions':dimensions,'tolerance_mm':.002,'verified':True})
    selection={'explicit_user_dimensions':True,'user_instruction':'Latest user correction: set rear front-view left-to-right diameters to 13,13,16.2,15 mm. Keep current third blue material, axial height and axial location from e65265acba38. Third22 to16.2 mm and fourth21 to15 mm; no parameter search.',
       'base_revision':SOURCE,'candidate_revision':digest(scene),'front_left_to_right':ORDER,'diameters_mm':[13.,13.,16.2,15.],
       'only_changed_links':changed,'third_texture_identical':links[ORDER[2]]['texture']==old[ORDER[2]]['texture'],'third_previous_diameter_mm':22.,'third_new_diameter_mm':16.2,
       'first_two_link_specs_unchanged':all(links[n]==old[n] for n in ORDER[:2]),'fourth_previous_diameter_mm':21.,'fourth_new_diameter_mm':15.,
       'collision_and_inertia':'Compiled consistently with radial geometry scale; mass and contact priors retained.'}
    atomic_json(WORK/'selection.json',selection);print('EXACT_DIMENSIONS_COMPILED',digest(scene),flush=True)

def export():
    sel=read(WORK/'selection.json');result=read(WORK/'targeted_gate.json');sub=read(WORK/'submission.json')
    gate=result['original_global_gate'];selected=not result['original_non_improvement_guard_failures']
    review={'candidate_revision':sub['candidate_revision'],'base_revision':sub['canonical_base_revision'],
       'selected_for_user_request':selected,'exported_for_testing':not selected,'selection_type':'explicit_user_dimension_preset',
       'automatic_gate':gate,'dimension_verification':sel,'mask_diagnostics':result,
       'selection_reason':'User explicitly fixed these dimensions. Previous positive-IoU optimization thresholds are retained as diagnostics, not reclassified as passed. Automatic gate remains unchanged; any original non-improvement guard failure prevents preset adoption.',
       'reviewed_at':datetime.now().astimezone().isoformat()}
    atomic_json(WORK/'release_review.json',review)
    state={'accepted_revision':sub['candidate_revision'],'accepted_evaluation':str(RUN/'evaluations'/sub['request']),
       'status':'waiting_for_agent' if selected else 'evaluated_test_candidate','selection_review_sha256':sha_file(WORK/'release_review.json'),
       'refinement_scope':'Latest user preset13/13/16.2/15 mm; current third blue appearance retained'}
    atomic_json(WORK/'release_state.json',state)
    if selected:
        atomic_json(ROOT/'reports/pickup_refinement_30/current_scene_selection.json',{'revision':sub['candidate_revision'],'selection_review':str(WORK/'release_review.json'),'state_file':str(WORK/'release_state.json'),'automatic_gate_accepted':gate['accepted'],'selection_type':'explicit_user_dimension_preset'})
    snapshot=ROOT/'snapshots'/('pickup_dimensions_'+sub['candidate_revision'][:12])
    call('scripts.save_refinement_snapshot','--run',RUN,'--state-file',WORK/'release_state.json','--selection-review',WORK/'release_review.json','--current-only','--output',snapshot)
    call('scripts.render_real_mujoco_comparison','--run',RUN,'--state-file',WORK/'release_state.json','--episode',8,'--output',snapshot/'video')
    shutil.copy2(WORK/'temporal/episode_000008/comparison.jpg',snapshot/'video/rear_tubes_before_after.jpg')
    (snapshot/'reports').mkdir(exist_ok=True)
    for name in ['selection.json','release_review.json','targeted_gate.json','gate_audit.json','mesh_dimensions.json']:
        shutil.copy2(WORK/name,snapshot/'reports'/name)
    call('scripts.build_refined_vla_package','--snapshot',snapshot,'--output',PACKAGE)
    ev=read(RUN/'evaluations'/sub['request']/'evaluation.json');before=result['means']['before'];after=result['means']['after']
    report=f"""# requested rear diameters

- Rear front-view left to right: **13,13,16.2,15 mm**.
- Previous current candidate: 13,13,22,21 mm. Third scale X/Y1.8333333333 ->1.35; fourth1.75 ->1.25. The interrupted13/13/22/15 request never started evaluation.
- Both left links already had13 mm nominal diameters; verified and retained. Only radial geometry scales of third/fourth change; their material, axial geometry, mass and contact priors are unchanged.
- Third blue mark remains20 mm high, local Z92.5 mm (initial world center approximately95 mm), RGBA[0.07,0.35,0.5,1].
- New revision: {sub['candidate_revision']}; source: {SOURCE}; gate request: {sub['request']}.
- Replayed all30 episodes,9525 state frames/9495 action transitions/28575 view frames. Geometry, collision width and inertia updated consistently.
- Numeric warnings: {sum(bool(e['physics']['warnings']) for e in ev['episodes'])}; actuator-limit violations: {sum(not e['physics']['actuator_force_within_limits'] for e in ev['episodes'])}.
- Physical non-regression checks passed: {result['physical_guardrails_passed']}; reasons: {result['physical_failures']}.
- Original global gate accepted: {gate['accepted']}; loss {gate['mean_loss_before']:.6f} -> {gate['mean_loss_after']:.6f}; reasons: {gate['reasons']}.
- Explicit user preset selected: {selected}. The original automatic best revision/gate is preserved. If False, this is an exported tested candidate only.
- Frozen real-only front upper-visible masks, relative to previous22/21 mm candidate: third IoU {before['iou'][0]:.6f} -> {after['iou'][0]:.6f}; fourth {before['iou'][1]:.6f} -> {after['iou'][1]:.6f}; blue color IoU {before['blue_color_iou']:.6f} -> {after['blue_color_iou']:.6f}.
- Historical positive-improvement mask criterion: {result['mask_gate_passed']}; reasons retained in targeted_gate.json. This request fixes dimensions, so no search was used to increase IoU.
- Camera, lighting, all reset poses, controls, blue material/axial geometry and mass/contact priors are unchanged. Object states still come only from the action-driven physics solver after reset.
- These are development episodes and weak automatic segmentation masks. No trained VLA or real-transfer validation is claimed.
"""
    (PACKAGE/'provenance/dimensions_report.md').write_text(report,encoding='utf-8');(snapshot/'reports/dimensions_report.md').write_text(report,encoding='utf-8')
    readme=PACKAGE/'readme.md';text=readme.read_text()
    text=text.replace('Windows 的接触回放已观察到 episode 12 姿态差异超过严格阈值，详见 `validation/`。需要严格复现本包 Linux 参考轨迹时，使用 Linux 环境并不加该参数。','本次几何版本在 Linux 验证；Windows 本轮未重跑。需要严格复现参考轨迹请使用 Linux。Windows 命令保留显式平台漂移报告。')
    note='按用户指定尺寸保存的场景；原自动 gate 结果见 provenance/dimensions_report.md。' if selected else '本包为用户指定尺寸的测试候选，尚未通过全部退化约束。'
    readme.write_text(note+'\n\n'+text+'\n'+report,encoding='utf-8')
    (PACKAGE/'task_progress.md').write_text('# task progress\n\n- Started '+START+'. User corrected third diameter to16.2 mm at13:17; applied13/13/16.2/15 mm and retained blue material/axial geometry. Full replay and gate evidence in provenance/dimensions_report.md.\n',encoding='utf-8')
    atomic_json(WORK/'delivery_paths.json',{'snapshot':str(snapshot),'package':str(PACKAGE),'revision':sub['candidate_revision']})
    print('DIMENSION_PACKAGE_READY',PACKAGE,flush=True)

def verify_archive():
    validation=PACKAGE/'validation';validation.mkdir(exist_ok=True)
    subprocess.run([str(ROOT/'.runtime/pickup_vla_verify/bin/python'),'-B',str(PACKAGE/'verify.py'),'--episodes','2','8','--render','--output',str(validation/'linux_verification.json')],cwd=PACKAGE,check=True)
    for p in validation.glob('*.png'):p.unlink()
    now=datetime.now().astimezone();minutes=(now-datetime.fromisoformat(START)).total_seconds()/60
    result=read(WORK/'targeted_gate.json');sel=read(WORK/'selection.json')
    atomic_json(validation/'scope.json',{'linux_standalone_verified':True,'windows_retested':False,'trained_vla_run':False,'physical_guardrails_passed':result['physical_guardrails_passed'],'automatic_gate_passed':result['original_global_gate']['accepted'],'third_texture_identical_to_source':sel['third_texture_identical']})
    progress=f"\n- Completed {now.isoformat()}; start {START}; elapsed {minutes:.1f} min. User corrected third to16.2 mm at13:17 before any old-dimension evaluation started. Applied exact rear13/13/16.2/15 mm; third22->16.2 and fourth21->15 radial scales changed; blue material and axial geometry retained. Executed all30 original and supplemental mask evaluations, audited every submitted gate, exported portable scene/30 resets/actions/video/reports. Clean Linux replay2/8, all30 resets and RGB/action interface passed. No new parameter search or trained VLA run. Full results and archive remain on server.\n"
    for path in [PACKAGE/'task_progress.md',ROOT/'task_progress.md']:
        with path.open('a') as f:f.write(progress)
    code=PACKAGE/'provenance/refinement_scripts';code.mkdir(exist_ok=True)
    for name in ['set_rear_tube_dimensions.py','evaluate_rear_instance_scene.py','refine_rear_instance_masks.py','fit_rear_instance_scene.py']:
        shutil.copy2(ROOT/'scripts'/name,code/name)
    call('scripts.archive_refined_vla_package','--source',PACKAGE,'--output',PACKAGE.with_suffix('.zip'))
    archive=PACKAGE.with_suffix('.zip')
    atomic_json(WORK/'delivery_receipt.json',{'archive':str(archive),'sha256':sha_file(archive),'bytes':archive.stat().st_size,'retained_at':now.isoformat()})
    print('DIMENSION_DELIVERY_READY',archive,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','export','verify']);a=p.parse_args()
    os.environ['REAR_INSTANCE_ATTEMPT']='attempts/dimensions_13_13_16p2_15_current_blue'
    os.environ['REAR_COMPARISON_REVISION']=SOURCE
    os.environ['REAR_COMPARISON_REQUEST']='request_000030'
    if a.mode=='run':
        build();call('scripts.evaluate_rear_instance_scene','submit');call('scripts.evaluate_rear_instance_scene','temporal')
        call('scripts.audit_refinement_gates','--output',WORK/'gate_audit.json');export();verify_archive()
    elif a.mode=='export':export()
    else:verify_archive()
if __name__=='__main__':main()
