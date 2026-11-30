# Transport-only wrapper; basename preserves the frozen sitecustomize behavior.
import runpy
from pathlib import Path
from robots.arx.deployment.runner import HarnessClient
from robots.arx.gateway.client import ArxGatewayClient
a=HarnessClient.__init__
def ai(self,url,capability,timeout):return a(self,url,capability,max(20.,timeout))
HarnessClient.__init__=ai
b=ArxGatewayClient.__init__
def bi(self,base_url,episode_id,capability,*,timeout_s=30.,transport=None):return b(self,base_url,episode_id,capability,timeout_s=max(20.,timeout_s),transport=transport)
ArxGatewayClient.__init__=bi
runpy.run_path(str(Path(__file__).resolve().parents[2]/'scripts/deployment/run_arx_heartbeat_rollout.py'),run_name='__main__')
