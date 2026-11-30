"""Reuse a dedicated policy service while retaining the exact native rollout path."""
from pathlib import Path
import os,sys,inspect,contextlib,json
root=Path(__file__).resolve().parents[2]
bootstrap=root/'study/launch.py'
ns={'__file__':str(bootstrap),'__name__':'collection_stock_bootstrap'}
exec(compile(bootstrap.read_text().replace('sys.exit(m.main())',''),str(bootstrap),'exec'),ns)
m=ns['m']
class BorrowedPolicy:
 def __init__(self,pid):self.pid=pid;self.returncode=None
 def poll(self):
  try:
   st=(Path('/proc')/str(self.pid)/'stat').read_text()
   if st.split()[2]=='Z':self.returncode=1;return 1
   return None
  except FileNotFoundError:self.returncode=1;return 1
def borrowed_context():return contextlib.nullcontext(BorrowedPolicy(int(os.environ['R4_COLLECTION_POLICY_PID'])))
source=inspect.getsource(m.run_episode)
old="trial['vla'].update(host=HOST,port=server_port.getsockname()[1])"
assert source.count(old)==1
source=source.replace(old,"trial['vla'].update(host=HOST,port=int(os.environ['R4_COLLECTION_POLICY_PORT']))")
old='with processes.launch(server_cmd,server_env,server_log,15) as server:'
assert source.count(old)==1
source=source.replace(old,'with borrowed_context() as server:')
source=source.replace("server_log=out/f'{name}.server.log'","server_log=Path(os.environ['R4_COLLECTION_POLICY_LOG'])")
scope=dict(vars(m),borrowed_context=borrowed_context)
exec(compile(source,'<collection_policy_service_reuse>','exec'),scope)
m.run_episode=scope['run_episode']
sys.exit(m.main())
