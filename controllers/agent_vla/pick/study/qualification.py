def factory():
 done=False
 def critic(commit,observation,target):
  nonlocal done
  if not done and observation['step_index']>=60:
   done=True
   return {'role':'contact','motion':{'delta_xyz_m':[.001,0,0],'frame':'world','speed_m_s':.02}}
 return critic
