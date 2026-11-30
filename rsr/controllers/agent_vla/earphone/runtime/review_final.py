import json,sys,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from runtime.analyze import analyze
from runtime.verify_videos import one
from runtime.tables import make_table,gallery,events
ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'final-original10'
assert(folder/'COHORT_DONE.json').exists(),'Final cohort must close before review'
manifest=json.loads((folder/'manifest.json').read_text());folders=[folder/x['id']for x in manifest['jobs']];rows=[]
for f in folders:
 result=json.loads((f/'result.json').read_text());assert result['status']=='completed',(f,result);d=analyze(f);_,s,pre,onset,release=events(f)
 rows.append({'episode':f.name,'contact_pre_step':pre,'contact_onset_step':onset,'lift_step':d['grasp_lift_step'],'release_onset_step':release,'final_step':s[-1]['step'],'geometry_success_candidate':d['geometry_success_candidate'],'loaded_phone_stable':d['loaded_phone_stable'],'native_raw':result['outcome'],'native_score':None,'termination':result['termination_reason']})
with ThreadPoolExecutor(3)as ex:list(ex.map(one,folders))
make_table(folders,folder/'stage_table.md',rule=True)
subprocess.run([sys.executable,'runtime/stage_attempts.py','final-original10'],check=True)
summary={'native_evaluator':'unscored','case_lifts':sum(x['lift_step']is not None for x in rows),'geometry_success_candidates':sum(x['geometry_success_candidate']for x in rows),'n':10,'episodes':rows,'agent_review_required':True,'selected_module':manifest['selected_module'],'verified_video_streams_per_episode':5}
(folder/'review_evidence.json').write_text(json.dumps(summary,indent=2))
sets=[('Inspection',ROOT/'inspection/stage_table.json')]
for n in range(1,6):
 for arm in ['pure','rule']:sets.append((f'Round {n} {arm}',ROOT/'rounds'/f'round-{n:02d}'/f'stage_table_{arm}.json'))
sets.append(('Final selected rule',folder/'stage_table.json'));gallery(sets,ROOT/'index.html')
print(json.dumps({k:v for k,v in summary.items()if k!='episodes'},indent=2),flush=True)
