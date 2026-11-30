import importlib.util
p='/opt/zetta-rsr/code/Agentic-Embodied/export/charge_earphone.py'
import sys
spec=importlib.util.spec_from_file_location('charge',p);m=importlib.util.module_from_spec(spec);sys.modules['charge']=m;spec.loader.exec_module(m)
def run(**kw):
 e=m.ChargeEarphoneEvaluator({},.01);e.reset(.8);e.evaluate(z=.86,local=[0,0,.1],up=0,contacts=0,fingers=0,linear=0,angular=0,update_hold=True)
 a=dict(z=.9,local=[.04,-.007,.047],up=.985,contacts=4,fingers=0,linear=0,angular=0,update_hold=True);a.update(kw)
 for _ in range(110):r=e.evaluate(**a)
 return r
assert run().success
for k in [dict(local=[-.04,-.007,.047]),dict(contacts=0),dict(fingers=1),dict(linear=.1),dict(angular=.3),dict(up=0),dict(local=[.04,-.007,.09]),dict(local=[.04,.04,.047])]:assert not run(**k).success,k
print('9 evaluator scenarios passed')

e=m.ChargeEarphoneEvaluator({},.01);e.reset(.9)
a=dict(z=.9,local=[.04,-.007,.047],up=.985,contacts=4,fingers=0,linear=0,angular=0,update_hold=True)
for _ in range(110):r=e.evaluate(**a)
assert not r.success and not r.earphone_lifted
before=e.hold;a['update_hold']=False
for _ in range(100):e.evaluate(**a)
assert e.hold==before
print('No-lift and read-only hold tests passed')
