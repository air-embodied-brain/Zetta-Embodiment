import xml.etree.ElementTree as ET

import pytest

from scripts.deployment.add_arx_finger_colliders import add_colliders


def test_finger_collider_preserves_mesh_pose_and_overrides_visual_defaults():
    tree=ET.ElementTree(ET.fromstring('''<mujoco>
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody><body name="right_link17">
        <geom name="right_link17_visual" type="mesh" mesh="finger"
          pos=".1 .2 .3" quat="1 0 0 0" group="1"/>
      </body></worldbody></mujoco>'''))
    visual=dict(tree.find('.//geom[@name="right_link17_visual"]').attrib)
    add_colliders(tree,['right_link17'])
    collider=tree.find('.//geom[@name="right_link17_collision"]')
    for key in ('type','mesh','pos','quat'):
        assert collider.get(key)==visual[key]
    assert collider.get('contype')=='1'
    assert collider.get('conaffinity')=='2'
    assert collider.get('group')=='3'
    assert tree.find('.//geom[@name="right_link17_visual"]').attrib==visual
    with pytest.raises(ValueError,match='already exists'):
        add_colliders(tree,['right_link17'])
