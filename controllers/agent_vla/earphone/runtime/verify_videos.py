import json,subprocess,os,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1];SIM='/home/user/miniconda3/envs/zetta-isaacsim/bin/python'
def one(folder):
 e=os.environ.copy();e['IMAGEIO_FFMPEG_EXE']='/usr/bin/ffmpeg'
 if not all((folder/'rollout_video'/(n+'.mp4')).exists() for n in ['front_rgb','left_rgb','right_rgb','three_view']):
  with (folder/'rollout_video/policy_rerender.log').open('w') as log:r=subprocess.run([SIM,'scripts/deployment/render_pi05_policy_views.py','--rollout',str(folder)],env=e,stdout=log,stderr=subprocess.STDOUT)
  if r.returncode:raise RuntimeError(str(folder))
 results={}
 for name in ['front_rgb','left_rgb','right_rgb','three_view','external_side_front']:
  video=folder/'rollout_video'/(name+'.mp4');x=json.loads(subprocess.check_output(['/usr/bin/ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height,duration','-of','json',str(video)]));results[name]=x['streams'][0]
 expected=json.loads((folder/'geometry_score.json').read_text())['sample_count'];assert all(int(x['nb_read_frames'])==expected for x in results.values()),(str(folder),expected,results)
 (folder/'rollout_video/video_verification.json').write_text(json.dumps({'passed':True,'expected_observations':expected,'streams':results,'policy_source':'recorded original camera images; no physics rerun'},indent=2));print(folder.name,'verified',expected,flush=True)
if __name__=='__main__':
 folders=[p.parent for p in (ROOT/'inspection/cohort').glob('*/result.json')]+[ROOT/'inspection/retry003/charge_earphone--episode003']
 with ThreadPoolExecutor(2) as ex:list(ex.map(one,folders))
