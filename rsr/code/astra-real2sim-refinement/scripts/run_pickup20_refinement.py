"""Run the repository's locked evaluator/search on the new 20-episode seed."""
import argparse, json, os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/pickup20_new/refinement'
BASE=ROOT/'runs/pickup20_new/seed'
OBS=ROOT/'runs/pickup20_new/observations'
os.environ.update(ASTRA_PICKUP_RUN=str(RUN),ASTRA_PICKUP_ROBOT_BUNDLE=str(BASE),
                  ASTRA_DATASET=str(ROOT/'input_data/pickup20'),MUJOCO_GL='egl')

def setup(x):
    x.RUN=RUN;x.BASE=BASE;RUN.mkdir(parents=True,exist_ok=True)
    protocol={'version':2,'episodes':list(range(20)),'views':['front','left','right'],
      'classes':['pink_label','green_label','blue_label','rack'],'class_weights':[.30,.25,.20,.25],
      'mask_weight':.8,'photometric_weight':.2,'full_tube_masks_enabled':False,
      'photometric_objective':'whole_frame','camera_proposals':0,
      'gate':{'min_improvement':.0002,'max_episode_regression':.015,'max_worst_window_regression':.03,
              'max_class_iou_regression':.01,'penetration_absolute_slack_m':.002}}
    (RUN/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    cfg=json.loads((BASE/'runtime_config.json').read_text())
    (RUN/'locks.json').write_text(json.dumps({'robot':x.robot_lock(BASE/'scene/scene.xml',cfg),'cameras':x.camera_lock(BASE/'scene/scene.xml')},indent=2)+'\n')
    link=RUN/'observations'
    if not link.exists():link.symlink_to(OBS,target_is_directory=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['smoke','baseline','videos','probe','candidate']);p.add_argument('--workers',type=int,default=1);p.add_argument('--stride',type=int,default=15);p.add_argument('--friction',type=float,default=1.1);a=p.parse_args()
    import pickup_locked_refinement as x;setup(x)
    if a.mode=='smoke':
        cfg=json.loads((BASE/'runtime_config.json').read_text());cfg['episode_ids']=[0]
        temp=RUN/'smoke_seed'
        if not temp.exists():
            import shutil;shutil.copytree(BASE,temp,symlinks=False)
        (temp/'runtime_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
        print(x.evaluate(temp,RUN/'smoke_ep0',stride=30,workers=a.workers))
    elif a.mode=='baseline': print(x.evaluate(BASE,RUN/'baseline',stride=1,workers=a.workers))
    elif a.mode=='videos': print(x.evaluate(BASE,RUN/'comparison_videos',stride=1,video=True,workers=a.workers))
    elif a.mode=='probe': print(x.evaluate(BASE,RUN/'baseline_probe',stride=a.stride,workers=a.workers))
    else:
        import pickup_locked_search as s;s.RUN=RUN;s.BASE=BASE
        params=s.DEFAULT.copy();params['pink_friction']=a.friction
        candidate=s.make_candidate(params)
        print(x.evaluate(candidate,candidate/'probe',stride=a.stride,workers=a.workers))
if __name__=='__main__':main()
