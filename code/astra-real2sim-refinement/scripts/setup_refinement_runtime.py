"""Install a repository-local Blender runtime, with an explicit disk budget."""
from pathlib import Path
import argparse, hashlib, json, shutil, tarfile, urllib.request

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="https://mirrors.tuna.tsinghua.edu.cn/blender/release/Blender4.5/blender-4.5.3-linux-x64.tar.xz")
    a=p.parse_args()
    root=Path(__file__).resolve().parents[1]/".runtime";root.mkdir(exist_ok=True)
    target=root/"blender-4.5.3-linux-x64"
    if (root/"blender_runtime.json").exists() and (target/"blender").exists():
        print(target/"blender");return
    free=shutil.disk_usage(root).free
    with urllib.request.urlopen(urllib.request.Request(a.url,method="HEAD"),timeout=30) as r:
        expected=int(r.headers["Content-Length"])
    if expected>min(free*.3,600*1024**2):raise RuntimeError("Download exceeds disk budget")
    print(json.dumps({"free_bytes":free,"download_bytes":expected}),flush=True)
    archive=root/"blender.tar.xz"
    total=archive.stat().st_size if archive.exists() else 0
    if total!=expected:
        with urllib.request.urlopen(a.url,timeout=60) as src,archive.open("wb") as dst:
            total=0
            while chunk:=src.read(1024**2):
                total+=len(chunk)
                if total>expected:raise RuntimeError("Unexpected download size")
                dst.write(chunk)
    if total!=expected:raise RuntimeError("Truncated download")
    sha=hashlib.sha256(archive.read_bytes()).hexdigest()
    with tarfile.open(archive) as tar:
        members=tar.getmembers()
        if sum(m.size for m in members)>shutil.disk_usage(root).free*.5:
            raise RuntimeError("Insufficient extraction space")
        for m in members:
            if not (root/m.name).resolve().is_relative_to(root.resolve()):
                raise RuntimeError("Unsafe archive path")
        tar.extractall(root,filter="data")
    (root/"blender_runtime.json").write_text(json.dumps({"url":a.url,"bytes":total,"sha256":sha},indent=2)+"\n")
    archive.unlink()
    print("READY",target/"blender",flush=True)
if __name__=="__main__":main()
