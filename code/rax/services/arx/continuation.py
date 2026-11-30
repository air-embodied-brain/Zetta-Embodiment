"""Explicit immutable trial lineage and task-work checkpoint transfer."""
import hashlib,json,shutil,uuid
from pathlib import Path

def inherit(root, previous, state):
    source=Path(previous);info=state(source)
    if info['alive']:raise ValueError('Continuation requires a stopped previous host')
    workspace=root/'agent-workspace';old=source/'agent-workspace'
    current=json.loads((root/'configuration.json').read_text())
    prior=json.loads((source/'configuration.json').read_text())
    fallback={'mode':'manual','demo_path':None}
    if current['backend_options'].get('exploration',fallback)!=prior['backend_options'].get('exploration',fallback):
        raise ValueError('Continuation learning mode/demo differs; start a fresh exploration')
    def task(config):
        episode=Path(config['backend_options']['episode'])
        spec=json.loads((episode/'task.yaml').read_text())
        supplied=config['backend_options'].get('task_file')
        prompt=Path(supplied).read_text() if supplied else None
        return spec.get('name'),spec.get('instruction'),spec.get('success'),prompt
    cw=current['backend_options'].get('robo_work',{});pw=prior['backend_options'].get('robo_work',{})
    managed=bool(cw.get('session_id')) and cw.get('session_id')==pw.get('session_id') and cw.get('kind')==pw.get('kind')
    if task(current)!=task(prior) and not managed:raise ValueError('Continuation task differs; start a fresh exploration')
    lineage=json.loads((source/'exploration.json').read_text()) if (source/'exploration.json').exists() else {'exploration_id':source.name,'trials':[]}
    trials=list(lineage['trials'])
    if not any(t['root']==str(source) for t in trials):trials.append({'trial_id':source.name,'root':str(source),'instance_id':info.get('instance_id')})
    for name in ('memory','code','.pylib'):
        directory=old/name
        if directory.exists():
            if any(p.is_symlink() for p in directory.rglob('*')):raise ValueError('Checkpoint must not contain symlinks')
            shutil.copytree(directory,workspace/name,dirs_exist_ok=True)
    hashes={str(p.relative_to(workspace)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (workspace/'code').rglob('*') if p.is_file()}
    result={'exploration_id':lineage['exploration_id'],'trial_index':len(trials)+1,'trials':trials,'parent_trial':source.name,'code_sha256':hashes,'phase':'continue_from_memory'}
    (root/'exploration.json').write_text(json.dumps(result,indent=2))
    (workspace/'EXPLORATION.json').write_text(json.dumps(result,indent=2))
    with (workspace/'START_PROMPT.md').open('a') as f:f.write('\nContinuation: read carried memory/PROGRESS.md and INDEX.md. Follow EXPLORATION_MODE.md. In demo mode continue demonstration analysis or controller development from carried evidence; no manual-success prerequisite. In manual mode, confirmed manual success means continue controller development; do not repeat it automatically. Historical evidence belongs to the trial identified in EXPLORATION.json. Reobserve this new physical episode before acting.\n')
    return result


def initialize(root):
    value={'exploration_id':root.name,'trial_index':1,'trials':[],'parent_trial':None,'phase':('demo_analysis' if json.loads((root/'configuration.json').read_text()).get('backend_options',{}).get('exploration',{}).get('mode')=='demo' else 'manual_exploration')}
    for path in (root/'exploration.json',root/'agent-workspace/EXPLORATION.json'):
        path.write_text(json.dumps(value,indent=2))
    return value
