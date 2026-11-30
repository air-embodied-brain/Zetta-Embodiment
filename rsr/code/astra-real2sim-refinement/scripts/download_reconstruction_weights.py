"""Resumable range downloader for pinned public Hub weights with SHA-256 validation.

Use when the Hub API is reachable via proxy but its signed CDN is faster directly.
No credentials are persisted; signed URLs are never logged.
"""
import argparse, concurrent.futures, hashlib, json, os, shutil, time
from pathlib import Path
import requests

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--metadata",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    meta=json.loads(a.metadata.read_text())
    f=next(x for x in meta["siblings"] if x["rfilename"]=="model.safetensors")
    size=f["size"]; expected=f["lfs"]["sha256"]
    a.output.mkdir(parents=True,exist_ok=True)
    if size*2 > shutil.disk_usage(a.output).free*.30:
        raise RuntimeError("Insufficient free space under the 30% download budget")
    target=a.output/"model.safetensors"
    if target.exists():
        if hashlib.file_digest(target.open("rb"),"sha256").hexdigest()==expected:
            print("ALREADY_VERIFIED",flush=True); return
        raise RuntimeError("Existing checkpoint failed official SHA-256 validation")
    partials=list((a.output/".cache/huggingface/download").glob("*."+expected+".incomplete"))
    prefix=partials[0] if partials else None
    offset=prefix.stat().st_size if prefix else 0
    url=f"https://huggingface.co/{meta['id']}/resolve/{meta['sha']}/model.safetensors"
    r=requests.get(url,stream=True,headers={"Range":"bytes=0-0"},timeout=60)
    r.raise_for_status(); signed=r.url; r.close()
    parts=a.output/".range_parts"; parts.mkdir(exist_ok=True)
    step=32*1024*1024
    ranges=[(lo,min(lo+step,size)-1) for lo in range(offset,size,step)]
    print(json.dumps({"revision":meta["sha"],"size":size,"resume_offset":offset,"ranges":len(ranges),"workers":a.workers}),flush=True)
    def fetch(pair):
        lo,hi=pair; path=parts/f"{lo:012d}_{hi:012d}.part"; length=hi-lo+1
        if path.exists() and path.stat().st_size==length:return path
        tmp=path.with_suffix(".tmp")
        for attempt in range(4):
            try:
                s=requests.Session(); s.trust_env=False
                with s.get(signed,headers={"Range":f"bytes={lo}-{hi}"},stream=True,timeout=(20,60)) as rr:
                    rr.raise_for_status()
                    if rr.status_code!=206 or not rr.headers.get("Content-Range","").startswith(f"bytes {lo}-{hi}/"):
                        raise RuntimeError("CDN did not honor exact requested range")
                    with tmp.open("wb") as out:
                        for block in rr.iter_content(1024*1024):out.write(block)
                if tmp.stat().st_size!=length:raise RuntimeError("Truncated range")
                tmp.replace(path)
                print("RANGE_COMPLETE",lo,hi,flush=True)
                return path
            except Exception as e:
                if attempt==3:raise
                print("RANGE_RETRY",lo,type(e).__name__,flush=True)
                time.sleep(2**attempt)
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        paths=list(ex.map(fetch,ranges))
    joined=a.output/"model.safetensors.joining"
    with joined.open("wb") as out:
        for path in ([prefix] if prefix else [])+paths:
            with path.open("rb") as src:shutil.copyfileobj(src,out,8*1024*1024)
    with joined.open("rb") as inp:actual=hashlib.file_digest(inp,"sha256").hexdigest()
    if joined.stat().st_size!=size or actual!=expected:raise RuntimeError("Official checkpoint hash mismatch")
    joined.replace(target)
    (a.output/"verification.json").write_text(json.dumps({"revision":meta["sha"],"sha256":actual,"bytes":size},indent=2))
    # Delete only this downloader's verified temporary parts and consumed prefix.
    for path in paths:path.unlink()
    parts.rmdir()
    if prefix:prefix.unlink()
    print("VERIFIED",actual,flush=True)
if __name__=="__main__":main()
