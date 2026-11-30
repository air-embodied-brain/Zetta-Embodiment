"""Fetch a rendered H20 instruction bundle into the local SSH project."""
import argparse,base64,hashlib,json,pathlib,sys,uuid
ROOT=pathlib.Path(__file__).resolve().parents[1]
EXPORT=r'''
import pathlib,sys,json,base64,hashlib,tempfile,shutil
root=pathlib.Path(sys.argv[1]).resolve()
assert root.is_relative_to('/opt/zetta-rsr/code/rax/runtime')
workspace=root/'agent-workspace';source=workspace
if sys.argv[2]=='refresh':
 from services.controller.config import Configuration
 from services.workspace import Setup,build,recipe_for
 from services.arx.host import gemini_router
 source=pathlib.Path(tempfile.mkdtemp(prefix='instructions-',dir=root/'tmp'))
 build(recipe_for(),Setup.from_config(Configuration.load(root/'configuration.json'),gemini=gemini_router() is not None),source)
files={}
for name in ('AGENTS.md','START_PROMPT.md','MCP_SESSION.md','MCP_CONTRACT.json','EXPLORATION_MODE.md'):
 files[name]=(source/name).read_bytes()
files['TASK.md']=(workspace/'TASK.md').read_bytes()
if (workspace/'ROBO_WORK.json').exists():
 files['ROBO_WORK.json']=(workspace/'ROBO_WORK.json').read_bytes()
 if source!=workspace:
  original=(workspace/'AGENTS.md').read_text()
  if '## Env-managed assignment' in original:files['AGENTS.md']+=('\n## Env-managed assignment'+original.split('## Env-managed assignment',1)[1]).encode()
for p in (source/'.agents/skills').rglob('*'):
 if p.is_symlink():raise ValueError('Instruction bundle must not contain symlinks')
 if p.is_file() and '__pycache__' not in p.parts:files[p.relative_to(source).as_posix()]=p.read_bytes()
print(json.dumps({'remote_root':str(root),'files':{k:{'data':base64.b64encode(v).decode(),'sha256':hashlib.sha256(v).hexdigest()} for k,v in files.items()}}))
if source!=workspace:shutil.rmtree(source)
'''

def install(bundle,root=ROOT):
    root=pathlib.Path(root).resolve();prepared={}
    aliases={'AGENTS.md':'REMOTE_AGENTS.md','START_PROMPT.md':'REMOTE_START_PROMPT.md','TASK.md':'ISSUED_TASK.md','MCP_SESSION.md':'MCP_SESSION.md','MCP_CONTRACT.json':'MCP_CONTRACT.json','EXPLORATION_MODE.md':'EXPLORATION_MODE.md','ROBO_WORK.json':'ROBO_WORK.json'}
    for key,record in bundle['files'].items():
        part=pathlib.PurePosixPath(key)
        if part.is_absolute() or '..' in part.parts or '\\' in key:raise ValueError('Invalid instruction path')
        if key not in aliases and not key.startswith('.agents/skills/'):raise ValueError('Unexpected instruction resource')
        data=base64.b64decode(record['data'],validate=True)
        if hashlib.sha256(data).hexdigest()!=record['sha256']:raise ValueError('Instruction checksum mismatch')
        dest=root/aliases.get(key,key)
        if not dest.resolve().is_relative_to(root):raise ValueError('Instruction path escapes project')
        prepared[dest]=data
    for required in ('AGENTS.md','TASK.md','.agents/skills/manual-robot-control/SKILL.md','.agents/skills/autonomous-control/SKILL.md','.agents/skills/robot-interface/SKILL.md','.agents/skills/experience-memory/references/trial-outcomes.md'):
        if required not in bundle['files']:raise ValueError('Missing required instruction: '+required)
    manifest=root/'harness/instructions.json'
    old=json.loads(manifest.read_text()) if manifest.exists() else {'files':{}}
    for dest,data in prepared.items():
        dest.parent.mkdir(parents=True,exist_ok=True)
        temp=dest.with_name(dest.name+'.sync-'+uuid.uuid4().hex)
        temp.write_bytes(data);temp.replace(dest)
    for relative in old['files']:
        p=(root/relative).resolve()
        if p.is_relative_to(root/'.agents/skills') and p not in prepared and p.is_file():p.unlink()
    record={'remote_root':bundle['remote_root'],'files':{str(p.relative_to(root)).replace('\\','/'):hashlib.sha256(v).hexdigest() for p,v in prepared.items()}}
    manifest.parent.mkdir(parents=True,exist_ok=True)
    tmp=manifest.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2),encoding='utf-8');tmp.replace(manifest)
    return record

def sync(config=None,refresh=True):
    import subprocess,shlex
    config=config or json.loads((ROOT/'harness/session.json').read_text(encoding='utf-8-sig'))
    command='cd /opt/zetta-rsr/code/rax && /home/user/miniconda3/envs/zetta-isaacsim/bin/python -B -c '+shlex.quote(EXPORT)+' '+shlex.quote(config['remote_root'])+' '+('refresh' if refresh else 'existing')
    result=subprocess.run(['ssh','-T','-o','BatchMode=yes',config['host'],command],capture_output=True,text=True,encoding='utf-8',check=True)
    return install(json.loads(result.stdout))

def main():
    p=argparse.ArgumentParser();p.add_argument('--refresh',action='store_true');a=p.parse_args()
    result=sync(refresh=True)
    print('Synchronized',len(result['files']),'rendered instruction/resources from',result['remote_root'])
if __name__=='__main__':main()
