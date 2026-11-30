"""Audit and render a fixed accepted checkpoint after neighborhood coverage.

Produces evidence for human/session review, not an automatic convergence claim.
"""
import argparse, hashlib, json, os, subprocess, sys, time
from datetime import datetime
from pathlib import Path
from modeling_agent.storage import atomic_json

def read(p):return json.loads(Path(p).read_text())

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--blender',type=Path,required=True)
    p.add_argument('--wait-for-schedule-pid',type=int)
    a=p.parse_args();a.run=a.run.resolve();a.output=a.output.resolve();a.blender=a.blender.resolve()
    coverage=a.output/'final_search_coverage.json'
    while not coverage.exists() or read(coverage)['status']=='searching':
        if not a.wait_for_schedule_pid:raise RuntimeError('Coverage is not complete')
        proc=Path('/proc')/str(a.wait_for_schedule_pid)
        if not proc.exists() or b'continue_refinement_schedule.py' not in (proc/'cmdline').read_bytes():
            if coverage.exists() and read(coverage)['status']!='searching':break
            raise RuntimeError('Coverage scheduler exited without completion')
        time.sleep(10)
    cov=read(coverage);assert cov['status']=='all_declared_levels_exhausted_on_final_revision'
    st=read(a.run/'state.json');assert st['status']=='waiting_for_agent'
    revision=st['accepted_revision'];assert revision==cov['final_revision']
    atomic_json(a.run/'proposal_control.json',{'pause_at_next_generation':True,
        'reason':'All declared numerical levels completed; final supervisor review and artifact verification in progress.'})
    snapshot=a.output/f'render_state_{revision[:12]}.json';atomic_json(snapshot,st)
    status={'status':'verifying','revision':revision,'started_at':datetime.now().astimezone().isoformat(),'steps':[]}
    def command(name, args):
        assert read(a.run/'state.json')['accepted_revision']==revision
        started=time.time()
        with (a.output/(name+'.log')).open('w') as log:
            subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
        status['steps'].append({'name':name,'seconds':round(time.time()-started,2)})
        atomic_json(a.output/'artifact_finalization.json',status)
        print('FINAL_ARTIFACT_STEP',name,flush=True)
    py=sys.executable;rev=a.run/'revisions'/revision
    commands=[
        ('full_gate_audit',[py,'scripts/audit_refinement_gates.py','--output',str(a.output/'full_gate_audit.json')]),
        ('final_state_audit',[py,'scripts/verify_refinement_run.py','--run',str(a.run),'--output',str(a.output/'final_state_audit.json')]),
        ('grasp_retention_diagnostics',[py,'scripts/audit_grasp_retention.py','--run',str(a.run),'--output',str(a.output/'grasp_retention_diagnostics.json')]),
        ('link_catalog',[py,'scripts/export_link_catalog.py','--scene-spec',str(rev/'scene.json'),'--model',str(rev/'scene.xml'),'--output',str(a.output/'link_catalog.json')]),
        ('final_worst_windows',[py,'scripts/render_refinement_worst_windows.py','--run',str(a.run),'--output',str(a.output/'final_worst_window_review')])]
    for name,args in commands:command(name,args)
    for ep in [0,12]:
        dest=a.output/f'final_comparison_episode{ep}'
        command(f'final_comparison_episode{ep}',[py,'scripts/render_refinement_comparison.py','--run',str(a.run),
            '--episode',str(ep),'--output',str(dest),'--blender',str(a.blender),'--state-file',str(snapshot),
            '--samples','16','--device','CUDA'])
        manifest=read(dest/'manifest.json');assert manifest['revision']==revision
    dest=a.output/'final_comparison_episode0'
    command('final_blender_audit',[str(a.blender),'--background','--disable-autoexec',str(dest/'scene.blend'),
        '--python-exit-code','1','--python',str(Path('scripts/verify_blender_bridge.py').resolve()),'--',
        '--run',str(a.run),'--manifest',str(dest/'manifest.json'),'--output',str(a.output/'final_blender_audit.json')])
    assert read(a.run/'state.json')['accepted_revision']==revision
    assert read(a.output/'full_gate_audit.json')['all_decisions_verified']
    status.update(status='artifacts_verified_supervisor_review_required',finished_at=datetime.now().astimezone().isoformat())
    atomic_json(a.output/'artifact_finalization.json',status)
    print('FINAL_ARTIFACTS_READY',revision,flush=True)

if __name__=='__main__':main()
