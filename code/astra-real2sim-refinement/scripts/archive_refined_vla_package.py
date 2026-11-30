"""Create a relocatable scene ZIP and its content/outer SHA256 manifests."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    src = a.source.resolve()
    files = sorted(p for p in src.rglob("*") if p.is_file() and p.name != "manifest.json"
                   and "__pycache__" not in p.parts and p.suffix != ".pyc")
    # Preserve nested provenance manifests too; only root manifest is self-excluded.
    files += sorted(p for p in src.rglob("manifest.json") if p.parent != src)
    data = {"scene_revision": json.loads((src / "runtime_config.json").read_text())["scene_revision"],
            "files": [{"path": p.relative_to(src).as_posix(), "bytes": p.stat().st_size,
                       "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(files)]}
    (src / "manifest.json").write_text(json.dumps(data, indent=2) + "\n")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted([*files, src / "manifest.json"]):
            z.write(p, src.name + "/" + p.relative_to(src).as_posix())
    with zipfile.ZipFile(a.output) as z:
        assert z.testzip() is None
    digest = hashlib.sha256(a.output.read_bytes()).hexdigest()
    a.output.with_suffix(a.output.suffix + ".sha256").write_text(digest + "  " + a.output.name + "\n")
    print(json.dumps({"archive": str(a.output.resolve()), "bytes": a.output.stat().st_size,
                      "sha256": digest, "files": len(files) + 1}))


if __name__ == "__main__":
    main()
