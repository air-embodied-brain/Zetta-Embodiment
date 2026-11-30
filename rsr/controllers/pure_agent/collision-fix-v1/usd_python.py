import os,sys
from pathlib import Path
b=Path('/home/user/miniconda3/envs/zetta-isaacsim/lib/python3.11/site-packages/isaacsim');p=next(b.glob('**/pxr/Usd/__init__.py'));e=dict(os.environ);e['PYTHONPATH']=str(p.parents[2]);e['LD_LIBRARY_PATH']='/home/user/miniconda3/envs/zetta-isaacsim/lib:'+':'.join({str(x.parent) for n in ['libusd_tf.so','libtbb.so*','libcarb.so'] for x in b.glob('**/'+n)})
os.execve(sys.executable,[sys.executable,'-B',*sys.argv[1:]],e)
