import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import trimesh,numpy as np
from pathlib import Path
p=Path(__file__).parent
fig,axs=plt.subplots(2,3,figsize=(15,9))
for row,n in enumerate(['kettle','right_link17']):
 v=trimesh.load(p/(n+'-visual.ply'));c=trimesh.load(p/(n+'-colliders.ply'))
 pts,_=trimesh.sample.sample_surface(v,25000);cp,_=trimesh.sample.sample_surface(c,8000)
 for ax,(a,b) in zip(axs[row],[(0,1),(0,2),(1,2)]):
  ax.scatter(pts[:,a],pts[:,b],s=.2,c='black',label='visual');ax.scatter(cp[:,a],cp[:,b],s=.2,c='red',alpha=.2,label='collider');ax.set_aspect('equal');ax.set_title(n+' '+str((a,b)));ax.legend(markerscale=10)
fig.tight_layout();fig.savefig(p/'geometry-baseline.png',dpi=160)
