import sys,json,time
sys.path.insert(0,"/opt/zetta-rsr/code/Agentic-Embodied")
sys.path.insert(0,"/opt/zetta-rsr/code/rax")
from export import ManipulationSession
from services.arx.end_state import restore
from services.arx.reset_evaluator import evaluate
w=json.load(open("/opt/zetta-rsr/code/rax/runtime/robo-sessions/pen-reset-20261106/round-01/work.json"))
d=json.load(open(w["last_end_scene"]))
s=ManipulationSession(d["episode"],headless=True,robot_self_collision=True)
s.start()
print("PROBE start velocities",s.robot.get_joint_velocities(),flush=True)
restore(s,w["last_end_scene"])
print("PROBE restored velocities",s.robot.get_joint_velocities(),flush=True)
before=s.stage.GetRootLayer().ExportToString()
print("PROBE eval",evaluate(s,w["target"]),flush=True)
after=s.stage.GetRootLayer().ExportToString()
import difflib
open("/opt/zetta-rsr/code/rax/artifacts/reset-startup-debug/evaluation-layer.diff","w").write("".join(difflib.unified_diff(before.splitlines(True),after.splitlines(True))))
print("PROBE after eval velocities",s.robot.get_joint_velocities(),flush=True)
s.world.render()
print("PROBE after render velocities",s.robot.get_joint_velocities(),flush=True)
for i in range(5):
 s.step(s._last_command.copy(),observe=False)
 evaluate(s,w["target"])
 print("PROBE tick",i,"joints_ok",len(s.robot.get_joint_positions()),flush=True)
s.observe()
print("PROBE observation OK",flush=True)
from services.arx.end_state import save
s.evaluate=lambda:evaluate(s,w["target"])
print("PROBE reset snapshot",save(s,"/opt/zetta-rsr/code/rax/artifacts/reset-startup-debug/validated-reset-end.json"),flush=True)
s.close()
