from pathlib import Path
import json,os,time,subprocess,shutil,hashlib
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'collection-150-seed2026112301';SIM='/home/user/miniconda3/envs/zetta-isaacsim/bin/python'
while not(BASE/'layouts.json').exists():
 pid=int((BASE/'preparation.pid').read_text());stat=Path('/proc')/str(pid)/'stat'
 if not stat.exists()or stat.read_text().split()[2]=='Z':raise RuntimeError('Reset preparation stopped before150 valid layouts')
 time.sleep(20)
prefix=Path('/home/user/miniconda3/envs/zetta-isaacsim');usd=next((prefix/'lib/python3.11/site-packages/isaacsim/extscache').glob('omni.usd.libs-*'));env=os.environ.copy();env['PYTHONPATH']=str(ROOT)+':'+str(usd);env['LD_LIBRARY_PATH']=str(prefix/'lib')+':'+str(usd/'bin')
if not(BASE/'texture-resolution-audit.json').exists():subprocess.run([SIM,'-m','runtime.texture_audit150'],env=env,check=True)
if not(BASE/'manifest.json').exists():subprocess.run(['/usr/bin/python3','-u','-m','runtime.freeze150'],check=True)
p=json.loads((BASE/'capacity-projection.json').read_text());free=shutil.disk_usage(ROOT).free
if free<p['required_free_bytes']:
 status={'phase':'collection150_ready_capacity_blocked','output':str(BASE),'master_seed':2026112301,'manifest_sha256':hashlib.sha256((BASE/'manifest.json').read_bytes()).hexdigest(),'required_free_bytes':p['required_free_bytes'],'available_free_bytes':free,'shortfall_bytes':p['required_free_bytes']-free,'rollout_launched':False,'time':time.time()}
 (BASE/'CAPACITY_BLOCKED.json').write_text(json.dumps(status,indent=2));(ROOT/'STATUS.json').write_text(json.dumps(status,indent=2));print(json.dumps(status),flush=True);raise SystemExit(0)
assert not(BASE/'launcher.pid').exists(),'Never start duplicate150'
with(BASE/'launcher.log').open('w')as out:q=subprocess.Popen(['/usr/bin/python3','-u','-m','runtime.launch150',str(BASE/'manifest.json')],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
(BASE/'launcher.pid').write_text(str(q.pid))
with(BASE/'review_builder.log').open('w')as out:v=subprocess.Popen([SIM,'-u','-m','runtime.review150'],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
(BASE/'review_builder.pid').write_text(str(v.pid))
status={'phase':'collection150_running','master_seed':2026112301,'output':str(BASE),'launcher_pid':q.pid,'review_pid':v.pid,'manifest_sha256':hashlib.sha256((BASE/'manifest.json').read_bytes()).hexdigest(),'selected_module':'runtime.rule_v10','time':time.time()}
(ROOT/'STATUS.json').write_text(json.dumps(status,indent=2));print(json.dumps(status),flush=True)
