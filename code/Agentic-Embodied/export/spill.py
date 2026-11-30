"""Cumulative unique particle deposition on the fixed table; no episode termination."""
import numpy as np
class TableSpillTracker:
 def __init__(self,count,polygon,surface_z,*,height_tolerance=.012,below_tolerance=.004,dwell_seconds=.1):
  if count<=0:raise ValueError('Initial water particle count must be positive')
  self.count=count;self.polygon=np.asarray(polygon);self.surface_z=float(surface_z)
  self.height_tolerance=height_tolerance;self.below_tolerance=below_tolerance;self.dwell_seconds=dwell_seconds
  self.age=np.zeros(count);self.spilled=np.zeros(count,dtype=bool)
 def update(self,world,inside_cup,dt):
  points=np.asarray(world)
  if points.shape!=(self.count,3) or not np.isfinite(points).all():raise ValueError('Water particle count/identity or finite state changed')
  inside=np.ones(self.count,dtype=bool)
  for a,b in zip(self.polygon,np.roll(self.polygon,-1,axis=0)):
   edge=b-a;d=points[:,:2]-a;inside &= edge[0]*d[:,1]-edge[1]*d[:,0]>=-1e-9
  eligible=inside & ~np.asarray(inside_cup,dtype=bool) & (points[:,2]>=self.surface_z-self.below_tolerance) & (points[:,2]<=self.surface_z+self.height_tolerance)
  self.age=np.where(eligible,self.age+dt,0)
  self.spilled |= self.age>=self.dwell_seconds-1e-9
  return self.fraction
 @property
 def fraction(self):return float(self.spilled.sum()/self.count)
