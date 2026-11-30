#!/usr/bin/env python3
"""Relocate text/config references after extracting this bundle. Does not touch USDZ or arrays."""
from pathlib import Path
import json
R=Path(__file__).resolve().parents[1]
p=R/'manifest/install-root.json';old=json.loads(p.read_text())['root'];new=str(R)
count=0
for f in R.rglob('*'):
 if not f.is_file() or f.suffix not in {'.py','.sh','.json','.yaml','.yml','.toml','.md','.txt','.xml','.urdf','.usda','.usd'}:continue
 try:s=f.read_text()
 except (UnicodeError,OSError):continue
 if old!=new and old in s:f.write_text(s.replace(old,new));count+=1
p.write_text(json.dumps({'root':new},indent=2)+'\n')
print('Relocated',count,'files to',new)
