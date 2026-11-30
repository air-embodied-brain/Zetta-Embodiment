from pxr import Usd
import numpy as np,collections
s=Usd.Stage.Open('/opt/zetta-rsr/code/Agentic-Embodied/runs/pi05_aligned_water_room_test1/episode_000000/scene.usd');p=s.GetPrimAtPath('/PlacedRobot/Bodies/kettle/visual/kettle_visual/kettle_functional_surface');print(collections.Counter(p.GetAttribute('faceVertexCounts').Get()))
