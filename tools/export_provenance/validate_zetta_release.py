from pathlib import Path
import json,subprocess,os,ast,re,hashlib
from collections import Counter
O=Path('/opt/zetta-rsr');P='/opt/external/Agentic-Embodied/.pi05-venv/bin/python'
results=[];reg=json.loads((O/'controllers/registry.json').read_text())
for task,c in reg.items():
 cmd=['python3',str(O/'tools/rollout.py'),'--task',task,'--mode','rule-vla','--output',str(O/'output'/('dry-'+task)),'--dry-run'];p=subprocess.run(cmd,capture_output=True,text=True)
 plan=json.loads(p.stdout) if p.returncode==0 else None
 results.append({'check':'launch-dry-run','task':task,'returncode':p.returncode,'stderr':p.stderr[-600:]})
 if plan:
  root=O/c['runtime'];env=os.environ.copy();env['PYTHONPATH']=str(root)+':'+str(O/'code/Agentic-Embodied')
  verify='import json; from robots.arx.deployment.contracts import Trial; Trial.model_validate(json.loads('+repr(json.dumps(plan['trial']))+')); print("TRIAL_SCHEMA_OK")'
  p=subprocess.run([P,'-c',verify],cwd=root,env=env,capture_output=True,text=True)
  results.append({'check':'trial-schema','task':task,'returncode':p.returncode,'stderr':p.stderr[-1000:]})
  env['ARX_WIPE_RULE_SCENE']=plan['trial']['environment']['scene'];env['ARX_WIPE_RULE_TRACE']='/tmp/zetta-wipe-factory-check.jsonl'
  critic=c.get('critic')
  if critic:
   code='from importlib import import_module; m,f='+repr(critic)+'.split(":"); getattr(import_module(m),f)(); print("FACTORY_OK")'
   p=subprocess.run([P,'-c',code],cwd=root,env=env,capture_output=True,text=True)
   results.append({'check':'critic-factory','task':task,'returncode':p.returncode,'stderr':p.stderr[-1200:]})
# syntax-check exported entry points and native runtime, without executing or creating caches
syntax=[]
for base in [O/'tools',O/'code/Agentic-Embodied/robots/arx',O/'controllers/agent_vla']:
 for p in base.rglob('*.py'):
  try:ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
  except (SyntaxError,UnicodeError) as e:syntax.append({'path':str(p.relative_to(O)),'error':str(e)})
# Flag/strip literal secrets only. Never print their content.
secret_patterns=[re.compile(r'sk-(?:proj-|ant-)?[A-Za-z0-9_\-]{32,}'),re.compile(r'AKIA[A-Z0-9]{16}'),re.compile(r'-----BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY-----')]
secret_files=[];links=[]
for p in O.rglob('*'):
 if p.is_symlink():links.append(str(p.relative_to(O)))
 if not p.is_file() or p.stat().st_size>2000000 or p.suffix not in ['.py','.json','.yaml','.yml','.sh','.toml','.md']:continue
 try:s=p.read_text()
 except UnicodeError:continue
 changed=False
 for pat in secret_patterns:
  if pat.search(s):s=pat.sub('REDACTED_RELEASE_SECRET',s);changed=True
 if changed:p.write_text(s);secret_files.append(str(p.relative_to(O)))
report={'checks':results,'syntax_errors':syntax,'secret_files_redacted':secret_files,'symlinks':links}
(O/'manifest/code-validation.json').write_text(json.dumps(report,indent=2)+'\n')
rows=json.loads((O/'manifest/scenes.json').read_text());print('SCENES',dict(Counter(x['task'] for x in rows)))
for x in results:print(x)
print('SYNTAX_ERRORS',syntax[:4],len(syntax),'SECRET_REDACTIONS',len(secret_files),'SYMLINKS',len(links))
