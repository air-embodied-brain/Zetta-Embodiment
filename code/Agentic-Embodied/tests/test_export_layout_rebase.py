import numpy as np
from export.layout_rebase import placement_delta,transform_points,transform_quaternions
from export.robot_scene import matrix

def test_rebase_preserves_relative_pose_and_orientation():
 old={'position_m':[3.,1.,.1],'quaternion_wxyz':[1.,0.,0.,0.]}
 new={'position_m':[2.,-.5,.1],'quaternion_wxyz':[2**-.5,0.,0.,2**-.5]}
 p=np.array([3.4,1.2,.8]);q=np.array([1.,0.,0.,0.])
 d=placement_delta(old,new)
 before=np.linalg.inv(matrix(old['position_m'],old['quaternion_wxyz']))@matrix(p,q)
 after=np.linalg.inv(matrix(new['position_m'],new['quaternion_wxyz']))@matrix(transform_points(p,d),transform_quaternions(q,d))
 np.testing.assert_allclose(before,after,atol=1e-12)

def test_particle_velocity_has_no_translation():
 old={'position_m':[0.,0.,0.],'quaternion_wxyz':[1.,0.,0.,0.]}
 new={'position_m':[5.,3.,2.],'quaternion_wxyz':[1.,0.,0.,0.]}
 d=placement_delta(old,new);v=np.array([[.1,.2,.3]],dtype=np.float32)
 np.testing.assert_array_equal(transform_points(v,d,True),v)
 assert transform_points(v,d).dtype==np.float32
