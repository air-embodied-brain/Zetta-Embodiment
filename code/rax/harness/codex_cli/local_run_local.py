"""Run a controller locally; stream its console log to the bound H20 workspace."""
import argparse,base64,hashlib,json,os,pathlib,shlex,subprocess,sys,time
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('script');p.add_argument('args',nargs=argparse.REMAINDER);a=p.parse_args()
 script=(ROOT/a.script).resolve()
 if not script.is_relative_to(ROOT/'code') or not script.is_file():raise ValueError('Controller must be under project/code')
 cfg=json.loads((ROOT/'harness/session.json').read_text(encoding='utf-8-sig'))
 filename='output/controller-local-'+time.strftime('%Y%m%d-%H%M%S')+'.log'
 # Preserve the executed source in the trial's H20 checkpoint before running.
 files={}
 for path in script.parent.rglob('*'):
  if path.is_symlink():raise ValueError('Controller source must not contain symlinks')
  if path.is_file() and '__pycache__' not in path.parts:
   data=path.read_bytes();files[path.relative_to(ROOT/'code').as_posix()]={'data':base64.b64encode(data).decode(),'sha256':hashlib.sha256(data).hexdigest()}
 checkpoint="import pathlib,sys,json,base64; root=pathlib.Path(sys.argv[1]).resolve()/'code'; root.mkdir(exist_ok=True); records=json.load(sys.stdin); "
 checkpoint+="\nfor name,value in records.items():\n p=(root/name).resolve(); assert p.is_relative_to(root); p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(base64.b64decode(value['data']))\n"
 checkpoint+="(root.parent/'output'/'local-controller-source.json').write_text(json.dumps({k:v['sha256'] for k,v in records.items()},indent=2))"
 command='/usr/bin/python3 -B -c '+shlex.quote(checkpoint)+' '+shlex.quote(cfg['remote_workspace'])
 subprocess.run(['ssh','-T','-o','BatchMode=yes',cfg['host'],command],input=json.dumps(files),text=True,check=True)
 writer="import pathlib,sys; w=pathlib.Path(sys.argv[1]).resolve(); p=(w/sys.argv[2]).resolve(); assert p.is_relative_to(w/'output'); p.parent.mkdir(parents=True,exist_ok=True)\nwith p.open('xb') as f:\n while True:\n  chunk=sys.stdin.buffer.read(65536)\n  if not chunk:break\n  f.write(chunk); f.flush()"

 command='/usr/bin/python3 -B -c '+shlex.quote(writer)+' '+shlex.quote(cfg['remote_workspace'])+' '+shlex.quote(filename)
 sink=subprocess.Popen(['ssh','-T','-o','BatchMode=yes',cfg['host'],command],stdin=subprocess.PIPE)
 env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/'.pylib'))
 try:
  result=subprocess.run([sys.executable,'-B',str(script),*a.args],cwd=ROOT,env=env,stdout=sink.stdin,stderr=subprocess.STDOUT)
 finally:
  sink.stdin.close();sink.wait(timeout=30)
 if sink.returncode:raise RuntimeError('Remote controller log stream failed')
 print('Local controller exit:',result.returncode,'; H20 log:',filename)
 raise SystemExit(result.returncode)
if __name__=='__main__':main()
