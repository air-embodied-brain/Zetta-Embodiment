import json,sys
from pathlib import Path
from PIL import Image
root=Path('/opt/zetta-rsr/code/rax/runtime')
w=root/'dumptrash-reset-v1-controller-04/agent-workspace'
s=w/'skill-library/skills/dump-paper-in-floor-bin'
entries=[('03',38,179), ('04',int(sys.argv[1]),int(sys.argv[2]))]
for num,start,end in entries:
    run=root/f'dumptrash-reset-v1-controller-{num}/agent-workspace'
    checks=json.loads((run/f'output/offline-dumptrash-controller-{num}-v2.json').read_text())
    assert checks['physical_pass']
    source=json.loads((run/'output/local-controller-source.json').read_text())
    assert source['dumptrash/controller.py']=='d0042db9bc25708c90ac62a30c942bb33c42c4843f008b55f234affd9e1d618f'
    images=[]
    for tag,seq,camera in [('start',start,'front_rgb'),('end',end,'left_rgb')]:
        target=f'evidence/images/controller-{num}-{tag}.jpg'; images.append(target)
        Image.open(run/f'runtime/frames/{seq:08d}/{camera}.png').convert('RGB').save(s/target,quality=90)
    with (s/'evidence/runs.jsonl').open('a') as f:
        f.write(json.dumps({'session':f'dumptrash-reset-v1-controller-{num}','date':'2026-11-13','commit':'sha256:'+source['dumptrash/controller.py'],'outcome':'success','unattended':True,'conditions':'exact DumpTrash batch episode 000 reset','checks':checks,'images':images,'notes':'Three Gemini calls, zero agent reviews or motions'})+'\n')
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
p=s/'SKILL.md';text=p.read_text().replace('status: draft','status: verified').replace('version: 1','version: 2')
text+='\nController trials 03 and 04 both completed unattended with the same controller hash and three Gemini calls per run. A calibrated interior depth patch, gated by semantic target identity, removes point selection jitter. The two repeats cover the exact batch reset only.\n'
p.write_text(text)
p=w/'skill-library/INDEX.md';p.write_text(p.read_text().replace(' | draft | Grasp and dispose', ' | verified | Grasp and dispose'))
