import sys,json,os,hashlib
from pathlib import Path
import zmq
from robots.arx.cosmos_edge_client import packb,unpackb
root=Path(__file__).resolve().parents[1]
with zmq.Context() as ctx,ctx.socket(zmq.REQ) as s:
 s.setsockopt(zmq.RCVTIMEO,10000); s.setsockopt(zmq.LINGER,0); s.connect('tcp://127.0.0.1:'+sys.argv[1]); s.send(packb({'endpoint':'get_modality_config'})); d=unpackb(s.recv())
expected=json.loads((root/'provenance/bootstrap.json').read_text())
assert d['model']==expected['model_info']['model'],d
for k,v in expected['model_hashes'].items(): assert d[k]==v,(k,d[k],v)
assert d['checkpoint']==str((root/'model').resolve()),d
assert 'task_inactive_state_v1' in d.get('runtime_features',[]),d
Path(sys.argv[2]).write_text(json.dumps(d,indent=2))
print(json.dumps(d))
