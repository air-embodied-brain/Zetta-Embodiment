import importlib.util
p='/opt/zetta-rsr/code/Agentic-Embodied/export/charge_phone.py'
import sys
spec=importlib.util.spec_from_file_location('charge',p);m=importlib.util.module_from_spec(spec);sys.modules['charge']=m;spec.loader.exec_module(m)
def run(**kw):
 e=m.ChargePhoneEvaluator({},.01);e.reset(.8);e.evaluate(z=.86,local=[0,0,.1],up=0,contacts=0,fingers=0,linear=0,angular=0,update_hold=True)
 a=dict(z=.9,local=[-.04,.007,.096],up=.985,contacts=4,fingers=0,linear=0,angular=0,update_hold=True);a.update(kw)
 for _ in range(110):r=e.evaluate(**a)
 return r
assert run().success
for k in [dict(local=[.04,.007,.096]),dict(contacts=0),dict(fingers=1),dict(linear=.1),dict(angular=.3),dict(up=0),dict(local=[-.04,.007,.075]),dict(local=[-.04,.04,.096])]:assert not run(**k).success,k
print('9 evaluator scenarios passed')
