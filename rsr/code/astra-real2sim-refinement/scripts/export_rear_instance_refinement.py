"""Export a reviewed rear-instance candidate with honest gate status."""
import argparse,copy,json,hashlib,shutil,subprocess,sys,zipfile
from datetime import datetime
from pathlib import Path
import numpy as np
from scripts.refine_rear_instance_masks import ROOT,RUN,OUT,BASE,TARGETS
from scripts.fit_rear_instance_scene import read
from modeling_agent.refinement.scene import digest
from modeling_agent.refinement.data import sha_file
from modeling_agent.storage import atomic_json

WORK=OUT/'attempts/temporal_fit'
PACKAGE=ROOT/'deliverables/pickup_rear_mask_candidate'
def call(module,*args):
    subprocess.run([sys.executable,'-B','-m',module,*map(str,args)],cwd=ROOT,check=True)
def prepare():
    sel=read(WORK/'selection.json');gate=read(WORK/'targeted_gate.json');sub=read(WORK/'submission.json')
    revision=sub['candidate_revision'];scene=read(RUN/'revisions'/revision/'scene.json');base=read(RUN/'revisions'/BASE/'scene.json')
    assert digest(scene)==revision
    for key in scene:
        if key!='links':assert scene[key]==base[key],key
    old={l['id']:l for l in base['links']}
    for l in scene['links']:
        if l['id'] not in TARGETS:assert l==old[l['id']],l['id']
        else:
            for k in l:
                if k not in ['geo','texture']:assert l[k]==old[l['id']][k],(l['id'],k)
    adopted=gate['adoptable_for_user_objective']
    review={'candidate_revision':revision,'base_revision':sub['canonical_base_revision'],'selected_for_user_request':adopted,
       'exported_for_testing':not adopted,'selection_type':'rear_instance_mask_refinement','automatic_gate':gate['original_global_gate'],
       'targeted_gate':gate,'geometry_appearance':sel,'evaluated_at':datetime.now().astimezone().isoformat(),
       'note':'Failed gates are preserved. Exporting a runnable scene does not certify physical fidelity or policy transfer.'}
    atomic_json(WORK/'release_review.json',review)
    state={'accepted_revision':revision,'accepted_evaluation':str(RUN/'evaluations'/sub['request']),
       'status':'waiting_for_agent' if adopted else 'evaluated_test_candidate','selection_review_sha256':sha_file(WORK/'release_review.json'),
       'refinement_scope':'third/fourth rear geometry and third blue appearance; original and instance gates reported'}
    atomic_json(WORK/'release_state.json',state)
    if adopted:
        atomic_json(ROOT/'reports/pickup_refinement_30/current_scene_selection.json',{'revision':revision,'selection_review':str(WORK/'release_review.json'),'state_file':str(WORK/'release_state.json'),'automatic_gate_accepted':gate['original_global_gate']['accepted']})
    snapshot=ROOT/'snapshots'/('pickup_rear_instance_'+revision[:12])
    call('scripts.save_refinement_snapshot','--run',RUN,'--state-file',WORK/'release_state.json','--selection-review',WORK/'release_review.json','--current-only','--output',snapshot)
    (snapshot/'reports').mkdir(exist_ok=True)
    for src in [WORK/'release_review.json',WORK/'selection.json',WORK/'targeted_gate.json',OUT/'mask_protocol.json',OUT/'gate_audit.json']:
        shutil.copy2(src,snapshot/'reports'/src.name)
    call('scripts.render_real_mujoco_comparison','--run',RUN,'--state-file',WORK/'release_state.json','--episode',8,'--output',snapshot/'video')
    shutil.copy2(WORK/'temporal/episode_000008/comparison.jpg',snapshot/'video/rear_tubes_before_after.jpg')
    source=ROOT/'snapshots/pickup_refinement_rear_9e46f90449c3/packaging_source'
    shutil.copytree(source/'packaging/pickup_refined_vla',ROOT/'packaging/pickup_refined_vla',dirs_exist_ok=True)
    for name in ['build_refined_vla_package.py','archive_refined_vla_package.py']:
        shutil.copy2(source/'scripts'/name,ROOT/'scripts'/name)
    call('scripts.build_refined_vla_package','--snapshot',snapshot,'--output',PACKAGE)
    before=gate['means']['before'];after=gate['means']['after'];g=gate['original_global_gate']
    text=f"""# rear tube instance refinement

- Revision: {revision}; request: {sub['request']}.
- Front left-to-right nominal diameters: 13, 13, {sel['widths_mm'][0]}, {sel['widths_mm'][1]} mm.
- Third blue band local center: {sel['band_center_local_m']*1000:.1f} mm; height: {sel['band_height_m']*1000:.1f} mm; RGBA: {sel['band_rgba']}.
- Only third/fourth link geometry and third appearance changed from the requested 13/13/16.2/15 mm test. Camera, initialization, lighting, controller, mass and contact priors remain unchanged. Collision width and inertia follow the shared geometry compiler.
- 30 episodes, 9525 state frames, 9495 action transitions; original gate renders all 28575 view frames.
- Weak SAM front upper-visible tube masks: 6460/6459 valid frames; blue HSV surface: 6102. Masks are frozen real-only observations; robot-occluded frames are excluded by a fixed real-image change heuristic. All 30 episodes are development data.
- Third mask IoU: {before['iou'][0]:.6f} -> {after['iou'][0]:.6f}.
- Fourth mask IoU: {before['iou'][1]:.6f} -> {after['iou'][1]:.6f}.
- Blue color-region IoU: {before['blue_color_iou']:.6f} -> {after['blue_color_iou']:.6f}.
- Local front ROI PSNR: {before['psnr']:.4f} -> {after['psnr']:.4f} dB.
- Original global loss relative automatic head: {g['mean_loss_before']:.6f} -> {g['mean_loss_after']:.6f}; accepted: {g['accepted']}; reasons: {g['reasons']}.
- Targeted mask gate passed: {gate['mask_gate_passed']}; reasons: {gate['mask_gate_failures']}.
- Physical guardrails passed: {gate['physical_guardrails_passed']}; reasons: {gate['physical_failures']}.
- Selected for current user scene: {adopted}. Otherwise this package is a tested candidate only, and the previous selection is preserved.
- Large 28/27 mm first-frame candidate was rejected after temporal mask/blue regression. Four modest width combinations were then tested on seven difficult episodes; 22/21 mm had the highest combined sampled tube overlap. Blue appearance was fitted using solved trajectories instead of reset images.
- Remaining limitations: tube cap height/projection mismatch; approximate glass/inner collision geometry; estimated physical parameters; automatic masks are not hand-labeled ground truth; no trained VLA or real policy transfer result.
"""
    (snapshot/'reports/refinement_report.md').write_text(text,encoding='utf-8')
    (PACKAGE/'provenance/refinement_report.md').write_text(text,encoding='utf-8')
    readme=PACKAGE/'readme.md'
    oldtext=readme.read_text()
    oldtext=oldtext.replace('Windows 的接触回放已观察到 episode 12 姿态差异超过严格阈值，详见 `validation/`。需要严格复现本包 Linux 参考轨迹时，使用 Linux 环境并不加该参数。','本轮独立包在 Linux 验证；Windows 本轮未重跑。此前同一运行接口观察到跨平台接触漂移，因此 Windows 命令保留显式漂移报告。严格复现参考轨迹请使用 Linux。')
    status_note=('本包通过本轮定向 mask 与退化约束检查。' if adopted else '**本包是实际测试过的候选，尚未通过全部 gate，未替换当前采纳场景。**')
    readme.write_text(status_note+'\n\n'+oldtext+'\n'+text,encoding='utf-8')
    (PACKAGE/'task_progress.md').write_text('# task progress\n\n- Source interface retained from prior verified package. Current rear-instance scene built '+datetime.now().astimezone().isoformat()+'.\n- See provenance/refinement_report.md for changes, timeseries gate status and limitations. Current standalone runtime verification follows.\n',encoding='utf-8')
    atomic_json(WORK/'delivery_paths.json',{'snapshot':str(snapshot),'package':str(PACKAGE),'revision':revision})
    print('PACKAGE_PREPARED',PACKAGE,flush=True)
def verify_archive():
    paths=read(WORK/'delivery_paths.json');validation=PACKAGE/'validation';validation.mkdir(exist_ok=True)
    subprocess.run([str(ROOT/'.runtime/pickup_vla_verify/bin/python'),'-B',str(PACKAGE/'verify.py'),'--episodes','2','8','--render','--output',str(validation/'linux_verification.json')],cwd=PACKAGE,check=True)
    for p in validation.glob('*.png'):p.unlink()
    gate=read(WORK/'targeted_gate.json')
    atomic_json(validation/'scope.json',{'linux_standalone_verified':True,'windows_retested':False,'trained_vla_run':False,'physical_guardrails_passed':gate['physical_guardrails_passed'],'targeted_mask_gate_passed':gate['mask_gate_passed'],'automatic_gate_passed':gate['original_global_gate']['accepted']})
    now=datetime.now().astimezone();start=datetime.fromisoformat('2026-09-17T12:26:19+08:00')
    progress=f"\n- Completed at {now.isoformat()}; implementation/annotation start 2026-09-17T12:26:19+08:00; elapsed {(now-start).total_seconds()/60:.1f} min. Added real-only frozen rear masks, bounded first-frame fits, full temporal rejection, seven-episode geometry probes and solved-state appearance fitting. Full 30-episode original/targeted gates retained. Exported self-contained scene, 30 resets/actions, video, mask overlays and reports; Linux standalone 2/8 replay, 30 resets and RGB/action checks passed. No trained VLA run.\n"
    with (PACKAGE/'task_progress.md').open('a') as f:f.write(progress)
    with (ROOT/'task_progress.md').open('a') as f:f.write(progress)
    code=PACKAGE/'provenance/refinement_scripts';code.mkdir(exist_ok=True)
    for name in ['refine_rear_instance_masks.py','fit_rear_instance_scene.py','evaluate_rear_instance_scene.py','probe_rear_instance_dynamics.py','fit_rear_temporal_appearance.py','export_rear_instance_refinement.py']:
        shutil.copy2(ROOT/'scripts'/name,code/name)
    call('scripts.archive_refined_vla_package','--source',PACKAGE,'--output',PACKAGE.with_suffix('.zip'))
    archive=PACKAGE.with_suffix('.zip')
    atomic_json(WORK/'delivery_receipt.json',{'archive':str(archive),'sha256':sha_file(archive),'bytes':archive.stat().st_size,'retained_at':now.isoformat(),'snapshot':paths['snapshot']})
    print('DELIVERY_READY',archive,flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','verify']);a=p.parse_args()
    prepare() if a.mode=='prepare' else verify_archive()
if __name__=='__main__':main()
