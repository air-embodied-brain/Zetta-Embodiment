"""Preserve all refinement scene versions and a portable current MJCF."""
import argparse,collections,gzip,hashlib,json,shutil,zipfile,xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
import mujoco,numpy as np
from modeling_agent.storage import atomic_json

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--state-file',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--selection-review',type=Path,help='Explicit user-directed selection audit when it differs from the automatic head')
    p.add_argument('--current-only',action='store_true',help='Export current portable model and 30 rollouts without duplicating historical archives')
    a=p.parse_args();root=Path.cwd().resolve();a.run=a.run.resolve();a.output=a.output.resolve()
    assert a.output.is_relative_to(root);a.output.mkdir(parents=True,exist_ok=True)
    st=read(a.state_file);source_state=read(a.run/'state.json')
    if source_state!=st:
        assert a.selection_review and a.current_only, 'Different state requires explicit reviewed selection and current-only export'
        review=read(a.selection_review)
        assert (review.get('selected_for_user_request') or review.get('exported_for_testing')) and review['candidate_revision']==st['accepted_revision']
        assert source_state['accepted_revision'] in {review['base_revision'],review['candidate_revision']}
        assert st['selection_review_sha256']==sha(a.selection_review)
    rev=a.run/'revisions'/st['accepted_revision'];current=a.output/'current_scene';current.mkdir(exist_ok=True)
    shutil.copy2(rev/'scene.json',current/'scene.json');shutil.copy2(rev/'scene.xml',current/'scene.original.xml')
    shutil.copy2(a.state_file,current/'state.json')
    tree=ET.parse(rev/'scene.xml');compiler=tree.getroot().find('compiler');assert compiler is not None
    meshdir=Path(compiler.get('meshdir','.'));texdir=Path(compiler.get('texturedir','.'))
    if not meshdir.is_absolute():meshdir=rev/meshdir
    if not texdir.is_absolute():texdir=rev/texdir
    assets=current/'assets';assets.mkdir(exist_ok=True);bindings=[]
    for elem in tree.getroot().iter():
        if not elem.get('file'):continue
        source=Path(elem.get('file'))
        if not source.is_absolute():source=(meshdir if elem.tag=='mesh' else texdir if elem.tag=='texture' else rev)/source
        source=source.resolve();assert source.is_file(),str(source)
        checksum=sha(source);name=checksum[:16]+'_'+source.name;dest=assets/name
        if not dest.exists():shutil.copy2(source,dest)
        elem.set('file',name if elem.tag in ['mesh','texture'] else 'assets/'+name)
        bindings.append({'tag':elem.tag,'name':elem.get('name'),'source':str(source),'snapshot':'assets/'+name,'sha256':checksum})
    compiler.set('meshdir','assets');compiler.set('texturedir','assets');tree.write(current/'scene.xml',encoding='utf-8',xml_declaration=True)
    original=mujoco.MjModel.from_xml_path(str(rev/'scene.xml'));portable=mujoco.MjModel.from_xml_path(str(current/'scene.xml'))
    checks=[]
    names=['qpos0','body_pos','body_quat','body_mass','body_inertia','body_ipos','body_iquat','jnt_type','jnt_axis','jnt_pos','jnt_range','dof_damping','dof_frictionloss','dof_armature','geom_type','geom_size','geom_pos','geom_quat','geom_friction','geom_solref','geom_solimp','geom_contype','geom_conaffinity','geom_rgba','mesh_vert','mesh_face','mesh_normal','mesh_texcoord','cam_pos','cam_quat','cam_fovy','light_pos','light_dir','light_diffuse','light_specular','mat_rgba','mat_shininess','actuator_gainprm','actuator_biasprm','actuator_forcerange','actuator_ctrlrange']
    for name in names:
        x=getattr(original,name);y=getattr(portable,name);assert np.array_equal(x,y),name;checks.append(name)
    atomic_json(current/'asset_bindings.json',{'source_revision':st['accepted_revision'],'assets':bindings,'portable_compilation_passed':True,'identical_model_arrays':checks,'world_frame':read(rev/'scene.json')['world_frame']})
    rollout=current/'rollouts';rollout.mkdir(exist_ok=True)
    evaluation=Path(st['accepted_evaluation']);shutil.copy2(evaluation/'evaluation.json',current/'evaluation.json')
    for ep in range(30):
        dest=rollout/f'episode_{ep:06d}';dest.mkdir(exist_ok=True)
        for name in ['rollout.npz','metrics.npz','physics.json','summary.json']:shutil.copy2(evaluation/dest.name/name,dest/name)
    if a.current_only:
        report={'status':'saved','accepted_revision':st['accepted_revision'],
                'accepted_state_unchanged':read(a.run/'state.json')==source_state,
                'portable_scene':str(current/'scene.xml'),'portable_assets':len(bindings),
                'portable_compilation_passed':True,'identical_model_arrays':checks,
                'latest_rollouts_preserved':30,'full_history_remains_in_original_repository':True}
        atomic_json(a.output/'manifest.json',report)
        print('CURRENT_SCENE_SAVED',json.dumps(report),flush=True)
        return
    selected=set();counts=collections.Counter()
    for run in (root/'runs').glob('pickup_refinement*'):
        for path in run.rglob('*'):
            if not path.is_file():continue
            if path.name in {'scene.json','scene.xml','scene.xml.gz','probe.json','ranking.json','plan.json','state.json','config.json','protocol.json','protocol_manifest.json','proposal_control.json','journal.json','gate.json','request.json','response.json','initial_state.json','annotation_provenance.json','manifest.json','checksums.json','interruption_resolution.json'} or (path.suffix=='.json' and path.name.endswith('_plan.json')):
                selected.add(path.resolve());counts[path.name]+=1
    for folder in ['assets','modeling_agent/refinement','scripts','configs','docs']:
        for path in (root/folder).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and '.pyc'!=path.suffix and 'sam_review' not in path.parts:selected.add(path.resolve())
    for name in ['task_progress.md','pyproject.toml','.gitignore']:
        if (root/name).is_file():selected.add(root/name)
    for path in (root/'reports/pickup_refinement_30').iterdir():
        if path.is_file() and path.suffix in ['.json','.jsonl','.md']:selected.add(path.resolve())
    history=[];total=sum(p.stat().st_size for p in selected);assert shutil.disk_usage(a.output).free>total+256*2**20
    archive=a.output/'all_scene_history.zip';tmp=a.output/'.all_scene_history.zip'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for path in sorted(selected):
            rel=path.relative_to(root).as_posix();checksum=sha(path);history.append({'path':rel,'size':path.stat().st_size,'sha256':checksum});z.write(path,'repository/'+rel)
        z.writestr('snapshot_manifest.json',json.dumps({'created_at':datetime.now().astimezone().isoformat(),'source_repository':str(root),'accepted_state':st,'scene_counts':{k:counts[k] for k in ['scene.json','scene.xml','scene.xml.gz']},'files':history,'note':'Interrupted candidates are preserved as historical proposals, not adopted results. Compressed XML files are lossless originals; no raw dataset videos are copied.'},indent=2))
    tmp.replace(archive)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    report={'status':'saved','created_at':datetime.now().astimezone().isoformat(),'accepted_revision':st['accepted_revision'],
        'accepted_state_unchanged':read(a.run/'state.json')==source_state,'history_archive':str(archive),'history_archive_sha256':sha(archive),
        'archive_bytes':archive.stat().st_size,'source_file_bytes':total,'history_file_count':len(history),
        'scene_counts':{k:counts[k] for k in ['scene.json','scene.xml','scene.xml.gz']},'portable_scene':str(current/'scene.xml'),
        'portable_assets':len(bindings),'portable_compilation_passed':True,'identical_model_arrays':checks,
        'latest_rollouts_preserved':30,'full_history_remains_in_original_repository':True}
    atomic_json(a.output/'manifest.json',report);atomic_json(root/'reports/pickup_refinement_30/paused_snapshot_manifest.json',report)
    print('SNAPSHOT_SAVED',json.dumps({k:report[k] for k in ['scene_counts','history_file_count','archive_bytes','portable_assets']}),flush=True)
if __name__=='__main__':main()
