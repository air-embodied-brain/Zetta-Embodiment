"""Finish fine/coarse searches and certify coverage on one unchanged scene.

This orchestrates the session-authored candidate policy; it does not invoke a
model or replace the supervising session's final evidence review.
"""
import argparse, json, subprocess, sys, time
from datetime import datetime
from pathlib import Path
from modeling_agent.storage import atomic_json

DONE = 'numerical_pool_exhausted_supervisor_review_required'
FAMILIES = ['camera', 'lighting', 'materials', 'label', 'coupled_camera']

def read(p):
    return json.loads(Path(p).read_text())

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--initial-fine-search', type=Path, required=True)
    p.add_argument('--initial-pid', type=int, required=True)
    p.add_argument('--anchor-scene', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    journal_path = a.initial_fine_search / 'journal.json'
    while read(journal_path)['status'] == 'searching':
        proc = Path('/proc') / str(a.initial_pid)
        if not proc.exists() or b'run_refinement_search.py' not in (proc/'cmdline').read_bytes():
            raise RuntimeError('Initial search exited without a terminal journal')
        time.sleep(10)
    phases = []
    def record(path, steps):
        d = read(path/'journal.json')
        assert d['status'] == DONE, d['status']
        assert d['families'] == FAMILIES and d['step_scales'] == steps
        phases.append({'journal':str((path/'journal.json').resolve()), 'steps':steps,
                       'final_revision':d['final_revision']})
        return d
    fine = record(a.initial_fine_search, [.125])
    cycle = 1
    def execute(kind, steps):
        out = a.run/'search'/f'adaptive_{kind}_{cycle:02d}'
        assert not out.exists(), str(out)
        with (a.output.parent/f'{out.name}.log').open('w') as log:
            subprocess.run([sys.executable,'scripts/run_refinement_search.py',
                '--run',str(a.run),'--output',str(out),'--families',*FAMILIES,
                '--steps',*[str(s) for s in steps],'--workers',str(a.workers),
                '--anchor-scene',str(a.anchor_scene)],stdout=log,stderr=subprocess.STDOUT,check=True)
        return record(out, steps)
    while True:
        atomic_json(a.output, {'status':'searching', 'phases':phases})
        coarse = execute('coarse', [.5,.25])
        if fine['final_revision'] == coarse['final_revision']:
            final = read(a.run/'state.json')['accepted_revision']
            assert final == fine['final_revision']
            coverage = []
            for journal, step in [(fine,.125),(coarse,.5),(coarse,.25)]:
                rounds = [r for r in journal['rounds'] if r['base_revision']==final and r['step_scale']==step and r.get('accepted') is False]
                assert rounds, (final, step)
                r = rounds[-1]
                plan = read(Path(r['ranking']).parents[1]/'plan.json')
                names = {c['id'] for c in plan['cases']} | {c['id'] for c in plan['excluded']}
                expected = {f'coupled_camera_left_y_{y}_fov_{f}' for y in ['increase','decrease'] for f in ['increase','decrease']}
                assert expected <= names, (step, expected-names)
                assert all((a.run/'requests'/g['request']/'gate.json').exists() for g in r['gates'])
                coverage.append({'step_scale':step,'round':r['round'],'ranking':r['ranking'],
                    'proposed':r['proposed'],'excluded':r['excluded'],'full_gates':r['gates'],
                    'coupled_camera_sign_combinations':4})
            result = {'status':'all_declared_levels_exhausted_on_final_revision',
                'review_required':True,'final_revision':final,'families':FAMILIES,
                'protocol_hash':fine['protocol_hash'],'anchor_revision':fine['anchor_revision'],
                'screen_threshold':.0001,'full_gate_minimum_improvement':.0002,
                'steps':[.5,.25,.125],'coverage':coverage,'phases':phases,
                'finished_at':datetime.now().astimezone().isoformat(),
                'scope':'Local neighborhoods only; historical physical/structural followups require separate supervisor review.'}
            atomic_json(a.output,result)
            print('FINAL_LEVEL_COVERAGE_COMPLETE',final,flush=True)
            break
        fine = execute('fine', [.125])
        cycle += 1

if __name__ == '__main__':
    main()
