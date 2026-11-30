from pathlib import Path
import json,gzip,hashlib,sys
root=Path.cwd().resolve();p=Path(sys.argv[1]).resolve()
assert p.is_relative_to(root)
m=json.loads(p.with_name('scene.usd.archive.json').read_text())
with gzip.open(Path(m['archive_path']),'rb') as f:data=f.read()
assert hashlib.sha256(data).hexdigest()==m['original_sha256']
tmp=p.with_name('scene.usd.restore.tmp');tmp.write_bytes(data);tmp.replace(p)
print(p)
