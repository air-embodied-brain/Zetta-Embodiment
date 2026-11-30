
from pathlib import Path
import json,shutil,hashlib,sys,py_compile
r=Path.cwd();n=int(sys.argv[1]);b=r/'study'/f'round{n:02d}';f=b/'frozen';f.mkdir(exist_ok=False);know=r/'knowledge'/f'after-round-{n-1:02d}'
paths=[know/'hypotheses.yaml',know/'rules.yaml',know/'profile.json',r/'study'/f'rules_v{n:02d}.py',r/'sitecustomize.py',r/'study/launch.py',r/'study/prepare_round_v2.py',r/'study/resample_v3.py']
if (know/'prefix_audit.json').exists():paths.append(know/'prefix_audit.json')
for p in paths:shutil.copy2(p,f/p.name)
m=json.loads((b/'manifest.json').read_text());m['frozen_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in f.iterdir()};m['max_tool_attempts_both_arms']=361;m['merged_replay']=False;(b/'manifest.json').write_text(json.dumps(m,indent=2))
py_compile.compile(str(r/'study'/f'rules_v{n:02d}.py'),doraise=True)
print('frozen round',n)
