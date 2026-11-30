import sys,json,hashlib,sqlite3
from pathlib import Path
import numpy as np
from chargeearphone_score import score
from scripts.characterization.characterize_heartbeat import load_steps
ROOT=Path(__file__).resolve().parents[1]
def analyze(folder):
 journal=folder/'private/gateway/journal.sqlite3'
 d=score(journal); rows=list(load_steps(journal))
 for s,(row,intent,command,private) in zip(d['samples'],rows):
  s['geometry']=row['geometry']; s['measured_state']=None if not private else private.get('measured_state');s['command']=None if not command else command.get('command')
 (folder/'geometry_score.json').write_text(json.dumps(d,indent=2))
 summary={k:v for k,v in d.items() if k not in ['samples','nearest_contact_candidate']}; summary['journal_sha256']=hashlib.sha256(journal.read_bytes()).hexdigest()
 db=sqlite3.connect('file:'+str(journal)+'?mode=ro',uri=True); summary['journal_kinds']=dict(db.execute('select kind,count(*) from records group by kind'));db.close()
 (folder/'analysis_summary.json').write_text(json.dumps(summary,indent=2))
 return d
def main():
 folders=[Path(x) for x in sys.argv[1:]]
 for folder in folders:
  d=analyze(folder); print(folder, json.dumps({k:v for k,v in d.items() if k not in ['samples','nearest_contact_candidate']}))
  print('stride: step, gripper_case, case_tray, lift, measured jaw, requested jaw, contacts')
  for s in d['samples'][::10]: print(s['step'],*[np.round(np.asarray(s[k],dtype=float),4).tolist() if s.get(k) is not None else None for k in ['gripper_case_m','case_tray_m','lift_m','jaw','requested_jaw','finger_contacts']])
if __name__=='__main__':main()
