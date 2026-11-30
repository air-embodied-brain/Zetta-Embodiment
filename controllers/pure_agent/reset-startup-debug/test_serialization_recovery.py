import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from services.arx.reset_evaluator import compare
from services.arx import work
class Regression(unittest.TestCase):
 def test_numpy_measurements_are_json_native(self):
  pose=dict(position_m=[0,0,0],quaternion_wxyz=[1,0,0,0],position_tolerance_m=.01,angle_tolerance_rad=.1)
  target=dict(objects={'/pen':pose},robot=dict(joint_positions={'j':0},joint_tolerance=.005))
  for value in [np.float32(0),np.float64(.1),np.float32(float('nan'))]:
   result=compare(target,{'/pen':(np.zeros(3),np.array([1,0,0,0]))},{'j':value})
   json.dumps(result,allow_nan=False)
   self.assertIs(type(result['checks']['joint:j']['matched']),bool)
   self.assertIs(type(result['progress']),float)
 def test_recovery_requires_dead_reset_and_failed_manifest(self):
  with tempfile.TemporaryDirectory(dir='artifacts') as t:
   root=Path(t);(root/'host.json').write_text('{}')
   old=dict(root=str(root),kind='reset',request_id='r1')
   new=dict(kind='reset',last_end_scene='verified-source',last_end_scene_sha256='verified-hash')
   with patch.object(work,'state',return_value={'alive':False}):
    with self.assertRaises(ValueError):work.reset_recovery(old,new)
    (root/'end-scene-manifest.json').write_text(json.dumps(dict(status='failed',error='serialization')))
    result=work.reset_recovery(old,new);self.assertFalse(result['previous_end_scene_available'])
    self.assertEqual(result['restored_from'],'verified-source')
    with self.assertRaises(ValueError):work.reset_recovery(old,dict(new,kind='normal'))
    (root/'end-scene-manifest.json').write_text(json.dumps(dict(sha256='valid')))
    with self.assertRaises(ValueError):work.reset_recovery(old,new)
   with patch.object(work,'state',return_value={'alive':True}):
    with self.assertRaises(ValueError):work.reset_recovery(old,new)
if __name__=='__main__':unittest.main()
