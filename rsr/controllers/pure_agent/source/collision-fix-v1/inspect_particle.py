from pxr import Usd
s=Usd.Stage.Open('/opt/zetta-rsr/code/Agentic-Embodied/runs/pi05_aligned_water_room_test1/episode_000000/scene.usd')
for p in s.Traverse():
 if 'ParticleSystem' in p.GetTypeName():
  print(p.GetPath())
  for a in p.GetAttributes():
   if a.HasAuthoredValueOpinion():print(a.GetName(),a.Get())
