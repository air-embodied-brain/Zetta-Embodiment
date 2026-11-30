import sys,types,unittest
from unittest.mock import patch
import numpy as np
from services.arx.reset_evaluator import evaluate
class TestMeasurement(unittest.TestCase):
 def test_nonmutating_cached_object_view_and_existing_base(self):
  made=[]
  class View:
   def __init__(self,**kw):
    self.prim_paths=kw['prim_paths_expr'];made.append(kw)
    assert '/base' not in self.prim_paths
    assert kw['reset_xform_properties'] is False
    assert kw['prepare_contact_sensors'] is False
   def initialize(self):pass
   def get_world_poses(self):return np.array([[0.,0.,0.]]),np.array([[1.,0.,0.,0.]])
  robot=types.SimpleNamespace(get_world_pose=lambda:([0,0,0],[1,0,0,0]),get_joint_positions=lambda:[])
  s=types.SimpleNamespace(config={'articulation_prim':'/base'},robot=robot,dof_names=[])
  pose=dict(position_m=[0,0,0],quaternion_wxyz=[1,0,0,0],position_tolerance_m=.01,angle_tolerance_rad=.1)
  target={'objects':{'/base':pose,'/pen':pose}}
  with patch.dict(sys.modules,{'isaacsim.core.prims':types.SimpleNamespace(RigidPrim=View)}):
   self.assertTrue(evaluate(s,target)['success']);self.assertTrue(evaluate(s,target)['success'])
   self.assertEqual(len(made),1)
   self.assertTrue(evaluate(s,{'objects':{'/base':pose}})['success']);self.assertEqual(len(made),1)
if __name__=='__main__':unittest.main()
