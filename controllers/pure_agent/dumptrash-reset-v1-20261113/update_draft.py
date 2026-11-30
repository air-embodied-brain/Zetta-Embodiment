import json,sys
from pathlib import Path
from PIL import Image
root=Path('/opt/zetta-rsr/code/rax/runtime')
w=root/'dumptrash-reset-v1-controller-05/agent-workspace'
s=w/'skill-library/skills/dump-paper-in-floor-bin'
entries=[('03',38,179,True), ('04',24,444,False)]
if len(sys.argv)==3:
    entries.append(('05',int(sys.argv[1]),int(sys.argv[2]),True))
for num,start,end,unattended in entries:
    run=root/f'dumptrash-reset-v1-controller-{num}/agent-workspace'
    checks=json.loads((run/f'output/offline-dumptrash-controller-{num}-v2.json').read_text())
    assert checks['physical_pass']
    source=json.loads((run/'output/local-controller-source.json').read_text())
    images=[]
    for tag,seq,camera in [('start',start,'front_rgb'),('end',end,'left_rgb')]:
        target=f'evidence/images/controller-{num}-{tag}.jpg'; images.append(target)
        Image.open(run/f'runtime/frames/{seq:08d}/{camera}.png').convert('RGB').save(s/target,quality=90)
    with (s/'evidence/runs.jsonl').open('a') as f:
        f.write(json.dumps({'session':f'dumptrash-reset-v1-controller-{num}','date':'2026-11-13','commit':'sha256:'+source['dumptrash/controller.py'],'outcome':'success','unattended':unattended,'conditions':'exact DumpTrash batch episode 000 reset','checks':checks,'images':images})+'\n')
p=s/'code/run.py'
source=(w/'code/dumptrash/controller.py').read_text()
source=source.replace('import argparse\n','').replace('from api.runtime import Context\n','')
a=source.index('def main():')
p.write_text(source[:a]+'''def main(ctx):
    trial = Trial(ctx)
    try:
        trial.run()
    except (Checkpoint, RuntimeError) as error:
        return {'ok': False, 'measured': {'checkpoints': trial.report}, 'why': str(error)}
    return {'ok': True, 'measured': {'checkpoints': trial.report}, 'why': ''}
''')
compile(p.read_text(),str(p),'exec')
p=s/'SKILL.md';text=p.read_text().replace('version: 1','version: 2')
text+='\nController 03 completed unattended after adding a calibrated depth patch gated by Gemini identity. The exact reset still showed intermittent slips in controller 04. A bounded Gemini/RGB-D regrasp recovered controller 04 from a displaced-paper checkpoint and the independently checked deposit passed. The skill remains draft.\n'
if len(entries)==3:
    text+='\nController 05 completed unattended with the recovery-capable version. Only one unattended success covers version 2.\n'
p.write_text(text)
