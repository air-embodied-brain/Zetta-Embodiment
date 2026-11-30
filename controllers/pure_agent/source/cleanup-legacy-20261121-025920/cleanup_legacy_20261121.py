"""Explicitly authorized H20 cleanup; run on H20 through SSH stdin."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
from datetime import datetime, timezone

BASE = Path('/opt/zetta-rsr/code/rax').resolve()
PROTECTED = {'rw-c92ed203aac66e13ff9be03d', 'pen-campaign-r2-20261105'}
RUNS = ['task-20261113-151715-e6f8dd', 'task-20261111-152031-13ed8a',
        'pen-zeva-hybrid04-20261119', 'pourwater-lowered-20261111-round8',
        'pourwater-lowered-20261111-round9', 'ce-yaw1116-y02m-135']
ARTIFACTS = ['chargeearphone-collection-earphone-y03-h20',
             'dumptrash-collection-r06-dumptrash-v1',
             'dumptrash-collection-r06-dumptrash-v4',
             'dumptrash-collection-r06-dumptrash-v5']
STAMP = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
AUDIT = BASE / 'artifacts' / ('cleanup-legacy-' + STAMP)
AUDIT.mkdir()
LOG = open(AUDIT / 'actions.jsonl', 'a', buffering=1)

def record(kind, **kwargs):
    LOG.write(json.dumps({'time': datetime.now(timezone.utc).isoformat(),
                          'kind': kind, **kwargs}) + '\n')

def bounded(p):
    p = Path(p)
    assert p.is_relative_to(BASE) and p.resolve().is_relative_to(BASE)
    assert not p.is_symlink()
    assert not PROTECTED.intersection(p.parts)
    return p

def process_uses(p):
    target = str(p)
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            cmd = (entry / 'cmdline').read_bytes().decode(errors='replace')
            cwd = os.readlink(entry / 'cwd')
        except (OSError, PermissionError):
            continue
        if target in cmd or cwd == target or cwd.startswith(target + '/'):
            return entry.name
    return None

before = shutil.disk_usage(BASE).free
record('begin', free_bytes=before, runs=RUNS, artifact_groups=ARTIFACTS)
for name in RUNS:
    root = bounded(BASE / 'runtime' / name)
    host = json.loads((root / 'host.json').read_text())
    assert host.get('status') == 'closed', (name, host.get('status'))
    assert not process_uses(root), name
    frames = bounded(root / 'agent-workspace/runtime/frames')
    children = sorted(p for p in frames.iterdir() if p.is_dir())
    keep = {p.name for p in children[:1] + children[-1:]}
    for folder in ['memory', 'code', 'output']:
        parent = root / 'agent-workspace' / folder
        if not parent.exists():
            continue
        for p in parent.rglob('*'):
            if p.is_symlink() or not p.is_file() or p.stat().st_size > 1048576:
                continue
            if p.suffix not in {'.md', '.json', '.jsonl', '.py', '.txt'}:
                continue
            keep.update(re.findall(r'frames[/\\](\d+)', p.read_text(errors='replace')))
    total_blocks = 0
    removed = 0
    for frame in children:
        if frame.name in keep:
            continue
        bounded(frame)
        for d, ds, fs in os.walk(frame, followlinks=False):
            for fn in fs:
                s = os.lstat(Path(d) / fn)
                if stat.S_ISREG(s.st_mode) and s.st_nlink == 1:
                    total_blocks += s.st_blocks * 512
        shutil.rmtree(frame)
        removed += 1
    marker = {'recordings_pruned': True, 'removed_frame_directories': removed,
              'retained_frame_directories': sorted(p.name for p in frames.iterdir() if p.is_dir()),
              'retention': 'first/last frame and explicit frame paths referenced by memory/code/output',
              'original_recording_indexes_are_historical': True, 'audit': str(AUDIT)}
    (root / 'RECORDING_RETENTION.json').write_text(json.dumps(marker, indent=2) + '\n')
    record('recordings_removed', root=str(root), estimated_freed_bytes=total_blocks, **marker)
    print('PRUNED', name, 'frames', removed, 'GiB', round(total_blocks/2**30, 2), flush=True)

pool = {}
saved = 0
linked = 0
for name in ARTIFACTS:
    root = bounded(BASE / 'artifacts' / name)
    assert not process_uses(root), name
    for p in sorted(root.rglob('*')):
        if p.suffix not in {'.usd', '.usdc', '.usda'} or p.is_symlink() or not p.is_file():
            continue
        bounded(p)
        s = p.stat()
        h = hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda: f.read(4194304), b''):
                h.update(chunk)
        key = (h.hexdigest(), s.st_size, s.st_uid, s.st_gid, stat.S_IMODE(s.st_mode),
               s.st_dev)
        source = pool.get(key)
        if source is None:
            pool[key] = p
            continue
        if source.stat().st_ino == s.st_ino:
            continue
        # Hardlinks preserve path/bytes but couple future in-place writes.
        # These are stopped historical episode inputs; record every shared path.
        now = p.stat()
        assert (now.st_ino, now.st_size, now.st_mtime_ns) == (s.st_ino, s.st_size, s.st_mtime_ns)
        tmp = p.with_name(p.name + '.dedup-' + STAMP)
        assert not tmp.exists()
        os.link(source, tmp)
        os.replace(tmp, p)
        if s.st_nlink == 1:
            saved += s.st_blocks * 512
        linked += 1
        record('scene_hardlinked', path=str(p), source=str(source), sha256=key[0], bytes=s.st_size)
    print('DEDUP', name, 'cumulative GiB', round(saved/2**30, 2), flush=True)

summary = {'audit': str(AUDIT), 'scene_files_hardlinked': linked,
           'scene_duplicate_bytes_reclaimed': saved,
           'free_bytes_before': before, 'free_bytes_after': shutil.disk_usage(BASE).free,
           'protected_runs': sorted(PROTECTED),
           'note': 'Historical shared USD files must be copied before any future in-place editing.'}
(AUDIT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
record('complete', **summary)
print(json.dumps(summary), flush=True)
