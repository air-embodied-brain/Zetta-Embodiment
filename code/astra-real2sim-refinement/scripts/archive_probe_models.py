"""Losslessly archive reconstructible candidate MJCFs while retaining accepted models unmodified."""
import argparse,gzip,hashlib,json,os,shutil,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def archive(path):
 path=Path(path).resolve();relative=path.relative_to(ROOT)
 if relative.parts[0]!='runs' or 'probes' not in relative.parts or path.name!='scene.xml' or path.is_symlink():raise ValueError('Only repository probe scene.xml files may be archived')
 raw=path.read_bytes();ET.fromstring(raw);sha=hashlib.sha256(raw).hexdigest();dest=path.with_suffix('.xml.gz');tmp=dest.with_suffix('.gz.tmp')
 if dest.exists():
  if gzip.decompress(dest.read_bytes())!=raw:raise ValueError('Archive conflicts with existing MJCF')
 else:
  with tmp.open('wb') as out:
   with gzip.GzipFile(filename='',mode='wb',fileobj=out,compresslevel=6,mtime=0) as z:z.write(raw)
  if hashlib.sha256(gzip.decompress(tmp.read_bytes())).hexdigest()!=sha:raise ValueError('Archive integrity failure')
  os.replace(tmp,dest)
 record={'model':str(relative),'archive':str(dest.relative_to(ROOT)),'uncompressed_bytes':len(raw),'compressed_bytes':dest.stat().st_size,'sha256':sha,'lossless_verified':True}
 log=ROOT/'reports/pickup_refinement_30/probe_model_archives.jsonl';log.parent.mkdir(parents=True,exist_ok=True)
 with log.open('a') as f:f.write(json.dumps(record)+'\n')
 path.unlink();return record

def main():
 p=argparse.ArgumentParser();p.add_argument('--restore',type=Path);a=p.parse_args()
 if a.restore:
  source=a.restore.resolve();relative=source.relative_to(ROOT)
  if relative.parts[0]!='runs' or 'probes' not in relative.parts or source.name!='scene.xml.gz':raise ValueError('Not a repository probe archive')
  data=gzip.decompress(source.read_bytes());ET.fromstring(data);dest=source.with_suffix('')
  if dest.exists():assert dest.read_bytes()==data
  else:dest.write_bytes(data)
  print('RESTORED',dest);return
 saved=0;count=0;invalid=[]
 for path in (ROOT/'runs').rglob('scene.xml'):
  if 'probes' not in path.relative_to(ROOT).parts:continue
  try:r=archive(path)
  except ET.ParseError:invalid.append(str(path));continue
  count+=1;saved+=r['uncompressed_bytes']-r['compressed_bytes']
  if count%100==0:print('ARCHIVED',count,'saved_bytes',saved,flush=True)
 print('ARCHIVE_COMPLETE',count,'saved_bytes',saved,'invalid_interrupted_models',invalid,'free_bytes',shutil.disk_usage(ROOT).free,flush=True)
if __name__=='__main__':main()
