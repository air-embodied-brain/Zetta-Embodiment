from pathlib import Path
import subprocess
root=Path.cwd()
for n in range(7,11):
 with(root/'exploration-release-06-10'/f'round{n:02d}-layouts.log').open('w')as out:
  subprocess.run(['/usr/bin/python3','-u','-m','runtime.layouts',str(n),'2,3,4,5,6,7'],stdout=out,stderr=subprocess.STDOUT,check=True)
 print('validated round',n,flush=True)
