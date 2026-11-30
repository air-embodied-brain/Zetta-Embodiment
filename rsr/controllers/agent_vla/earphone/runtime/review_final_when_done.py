import time,sys,os
from pathlib import Path
while not Path('final-original10/COHORT_DONE.json').exists():time.sleep(10)
os.execv(sys.executable,[sys.executable,'runtime/review_final.py'])
