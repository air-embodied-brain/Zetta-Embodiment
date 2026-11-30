"""Validate indexed source and the reviewed sample, then build a handoff ZIP."""

import argparse
import hashlib
import re
import subprocess
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = {".gitignore", ".gitattributes", "pyproject.toml", "MANIFEST.in", "run_agent.py",
              "readme.md", "readme.zh-cn.md", "changelog.md", "contributing.md", "third_party_notices.md", "task_progress.md"}
SOURCE_DIRS = {"modeling_agent", "scripts", "tests", "docs", "examples", "configs", ".github"}
SUFFIXES = {".py", ".md", ".txt", ".json", ".yml", ".yaml", ".ps1", ".sh"}
SAMPLE_TEXT_FILES = {
    "data/readme.md", "data/PickUpTestTube/readme.md",
    "data/PickUpTestTube/meta/info.json", "data/PickUpTestTube/provenance.json",
}
# Pin reviewed binary inputs so adding a sample does not allow arbitrary datasets.
SAMPLE_BINARY_SHA256 = {
    "data/PickUpTestTube/data/chunk-000/file-000.parquet": "f8257a7aa99723d7f98ec69fcfda39292b76b1764d5d65e58adef4e9453719d6",
    "data/PickUpTestTube/meta/episodes/chunk-000/file-000.parquet": "6ec7db2248cea4b3c149d83eef90d85b33edc0d1d1cc363f32edbe8f7407fc15",
    "data/PickUpTestTube/meta/tasks.parquet": "8cef31fef2b14685c7aba16dd3a660ab26a508f8679712fc47b35e7c8041f6fe",
    "data/PickUpTestTube/videos/observation.images.front_rgb/chunk-000/file-000.mp4": "9ca40acdcaf7b83839d43a3e1bca5a24d197cfaf3eccd01444e381086cc34659",
    "data/PickUpTestTube/videos/observation.images.left_rgb/chunk-000/file-000.mp4": "c42c55085b07871eb43ee72ad5c305632f3167c2136a246e84e38e4e225fad33",
    "data/PickUpTestTube/videos/observation.images.right_rgb/chunk-000/file-000.mp4": "55a731dcebb4ae80454767493e92f2af23af0a5ba82991c6ef9b123fb2613c00",
}


# Reviewed diagnostic image; runtime renders remain excluded.
REVIEWED_DOC_SHA256 = {'docs/images/v01_initial_render_difference.jpg': '946e32de4269ef0e4876e4cd738a440ddd13441b41608e54f30e3ab3477ed59a'}
REVIEWED_BINARY_SHA256 = {**SAMPLE_BINARY_SHA256, **REVIEWED_DOC_SHA256}


def validate_file(name, content):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError("Unsafe release path: " + name)
    if name in REVIEWED_BINARY_SHA256:
        if hashlib.sha256(content).hexdigest() != REVIEWED_BINARY_SHA256[name]:
            raise ValueError("Binary differs from reviewed content: " + name)
        return
    sample_text = name in SAMPLE_TEXT_FILES
    if not sample_text and name not in ROOT_FILES and (len(path.parts) < 2 or path.parts[0] not in SOURCE_DIRS):
        raise ValueError("Not an approved source location: " + name)
    if name not in ROOT_FILES and path.suffix not in SUFFIXES:
        raise ValueError("Not an approved source file type: " + name)
    if not sample_text and any(part in {"__pycache__", "runs", "data", ".codex", "runtime", ".venv"} for part in path.parts):
        raise ValueError("Runtime/data file is not distributable: " + name)
    if ".local." in name or path.name in {"auth.json", "config.toml", ".env"}:
        raise ValueError("Private configuration is not distributable: " + name)
    public_configs = {"demo.json", "reconstruction_review.json", "reconstruction_joint.json"}
    if path.parts[0] == "configs" and path.name not in public_configs and not path.name.endswith(".example.json"):
        raise ValueError("Only public example configs are allowed: " + name)
    if len(content) > 2 * 1024 * 1024 or b"\0" in content:
        raise ValueError("Oversized or binary source file: " + name)
    text = content.decode("utf-8-sig")
    patterns = [r"\bsk-[A-Za-z0-9_-]{24,}", r"\bgh[pousr]_[A-Za-z0-9]{30,}",
                r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
                r"[A-Za-z]:[/\\]Users[/\\][^/\\\s]+[/\\]",
                r"https?://[^\s/@]+:[^\s/@]+@"]
    if any(re.search(pattern, text) for pattern in patterns):
        raise ValueError("Possible credential or private user path in: " + name)


def build(root=ROOT, output=None, check=False):
    result = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True)
    names = sorted(name for name in result.stdout.decode("utf-8").split("\0") if name)
    if not (ROOT_FILES | SAMPLE_TEXT_FILES | set(REVIEWED_BINARY_SHA256)).issubset(names):
        raise ValueError("Index the complete source first with git add .")
    files = []
    for name in names:
        path = root / name
        if path.is_symlink():
            raise ValueError("Release symlinks are not supported: " + name)
        path.resolve().relative_to(root.resolve())
        content = path.read_bytes()
        validate_file(name, content)
        files.append((name, content))
    print(f"Checked {len(files)} source/sample files ({sum(len(data) for _, data in files)} bytes)")
    if check:
        return None
    version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    output = output or root / "dist" / f"modeling-agent-{version}-source.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in files:
            info = zipfile.ZipInfo(f"modeling-agent/{name}", date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content)
    checksum = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + ".sha256").write_text(f"{checksum}  {output.name}\n", encoding="ascii")
    print(f"Created {output.name}: {output.stat().st_size} bytes; SHA256 {checksum}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    build(output=args.output, check=args.check)
