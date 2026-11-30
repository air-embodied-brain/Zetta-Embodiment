from pathlib import Path
import sys,json,trimesh,numpy as np
P=Path(__file__).parent;sys.path.insert(0,str(P/'vendor'));import coacd
coacd.set_log_level('warn')
out=P/'finger_meshes';out.mkdir(exist_ok=True)
report={}
for old in out.glob('right_link*.ply'):old.unlink()
for name in ['right_link17','right_link18']:
 m=trimesh.load(P/(name+'-visual.ply'),process=True);parts=[]
 for component in m.split(only_watertight=False):
  result=coacd.run_coacd(coacd.Mesh(np.array(component.vertices),np.array(component.faces)),threshold=.025,preprocess_mode='off',resolution=3000,mcts_nodes=20,mcts_iterations=150,max_convex_hull=64,merge=True,seed=1)
  for v,f in result:parts.append(trimesh.Trimesh(v,f,process=True))
 for i,part in enumerate(parts):part.export(out/(name+'_%03d.ply'%i))
 c=trimesh.util.concatenate(parts);np.random.seed(1);pts,_=trimesh.sample.sample_surface(m,10000);_,dist,_=trimesh.proximity.closest_point(c,pts)
 report[name]={'parts':len(parts),'coverage_2mm':float(np.mean(dist<=.002)),'p95_m':float(np.percentile(dist,95)),'max_m':float(max(dist))};print(name,report[name],flush=True)
(P/'finger_candidate.json').write_text(json.dumps(report,indent=2))
