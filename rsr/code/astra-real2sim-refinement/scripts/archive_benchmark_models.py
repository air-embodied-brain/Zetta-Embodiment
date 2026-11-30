"""Losslessly compress completed benchmark model caches, retaining audited bytes."""
from __future__ import annotations
import argparse, gzip, hashlib, json, os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def file_sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def archive_model(path):
    original=Path(path)
    compressed=original.with_suffix(".mjb.gz")
    before=file_sha(original)
    if not compressed.exists():
        temporary=compressed.with_suffix(".gz.tmp")
        with original.open("rb") as src, temporary.open("wb") as dst:
            with gzip.GzipFile(filename="",fileobj=dst,mode="wb",compresslevel=3,mtime=0) as output:
                for chunk in iter(lambda:src.read(1024*1024),b""):
                    output.write(chunk)
        os.replace(temporary,compressed)
    digest=hashlib.sha256()
    with gzip.open(compressed,"rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    if digest.hexdigest()!=before:
        raise ValueError("Compressed benchmark model failed byte-integrity verification")
    record={"model":str(original),"archive":str(compressed),"sha256":before,
            "original_bytes":original.stat().st_size,"compressed_bytes":compressed.stat().st_size}
    original.unlink()
    return record

def archive_run(directory):
    directory=Path(directory).resolve()
    if directory.parent != (ROOT/"runs/vla").resolve():
        raise ValueError("Only benchmark runs directly under this repository may be archived")
    run=json.loads((directory/"run.json").read_text())
    if run.get("status")!="completed" or run.get("completed_rollouts")!=100:
        raise ValueError("Only complete 100-rollout model caches may be archived")
    manifest=directory/"model_archives.json"
    rows=json.loads(manifest.read_text()).get("models",[]) if manifest.exists() else []
    for model in sorted((directory/"scenes").glob("episode_*/model.mjb")):
        rows.append(archive_model(model))
        manifest.write_text(json.dumps({"models":rows,"retention":"Lossless gzip, SHA256 verified before removing the raw cache",
            "restore":"gunzip -k path/to/model.mjb.gz; or regenerate from retained source MJCF/assets"},indent=2))
        print("ARCHIVED_MODEL",model,flush=True)
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",nargs="+",type=Path)
    args=parser.parse_args()
    for directory in args.runs:
        rows=archive_run(directory)
        print("ARCHIVE_SAVED_BYTES",directory,sum(x["original_bytes"]-x["compressed_bytes"] for x in rows),flush=True)

if __name__=="__main__":
    main()
