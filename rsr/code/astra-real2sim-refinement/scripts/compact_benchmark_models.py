"""Solid-compress completed model caches, verifying every original model hash."""
from __future__ import annotations
import argparse, gzip, hashlib, json, lzma, os, tarfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def compact_run(directory):
    directory = Path(directory).resolve()
    if directory.parent != (ROOT / "runs/vla").resolve():
        raise ValueError("Only owned benchmark runs may be compacted")
    run = json.loads((directory / "run.json").read_text())
    if run.get("status") != "completed" or run.get("completed_rollouts") != 100 or not run.get("coverage_verified"):
        raise ValueError("Only complete runs may be compacted")
    original = json.loads((directory / "model_archives.json").read_text())["models"]
    if not original:
        return None
    archive = directory / "models.tar.xz"
    manifest = directory / "model_compaction.json"
    if manifest.exists():
        return json.loads(manifest.read_text())
    rows = []
    for row in original:
        src = Path(row["archive"]).resolve()
        model = Path(row["model"]).resolve()
        if not src.is_relative_to(directory) or not model.is_relative_to(directory):
            raise ValueError("Model cache leaves the run directory")
        rows.append({**row, "member":str(model.relative_to(directory))})
    temporary = archive.with_suffix(".xz.tmp")
    with lzma.open(temporary, "wb", filters=[{"id":lzma.FILTER_LZMA2,"preset":3,"dict_size":256*1024*1024}]) as output:
        with tarfile.open(fileobj=output, mode="w|") as tar:
            for row in rows:
                member = tarfile.TarInfo(row["member"])
                member.size = row["original_bytes"]
                member.mtime = 0
                with gzip.open(row["archive"], "rb") as source:
                    tar.addfile(member, source)
    expected = {row["member"]:row["sha256"] for row in rows}
    seen = set()
    with tarfile.open(temporary, mode="r|xz") as tar:
        for member in tar:
            if member.name not in expected or member.name in seen or not member.isfile():
                raise ValueError("Unexpected compact archive member")
            stream = tar.extractfile(member)
            h = hashlib.sha256()
            for chunk in iter(lambda:stream.read(1024*1024), b""):
                h.update(chunk)
            if h.hexdigest() != expected[member.name]:
                raise ValueError("Compacted model does not match the original SHA256")
            seen.add(member.name)
    if seen != set(expected):
        raise ValueError("Incomplete compact archive")
    os.replace(temporary, archive)
    saved = sum(Path(row["archive"]).stat().st_size for row in rows)-archive.stat().st_size
    result = {"archive":str(archive),"models":rows,"saved_bytes":saved,
              "verification":"Each decompressed tar member matches original model SHA256",
              "restore":"tar -xJf models.tar.xz from this run directory"}
    pending = manifest.with_suffix(".json.tmp")
    pending.write_text(json.dumps(result, indent=2)+"\n")
    os.replace(pending, manifest)
    for row in rows:
        Path(row["archive"]).unlink()
    print("COMPACTED", directory.name, "SAVED_BYTES", saved, flush=True)
    return result

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", type=Path)
    for directory in ap.parse_args().runs:
        compact_run(directory)

if __name__ == "__main__":
    main()
