"""Remove only stopped H20 recordings proven present in verified H100 exports."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import stat
from datetime import datetime, timezone

BASE = Path('/opt/zetta-rsr/code/rax').resolve()
AUDIT = BASE / 'artifacts/cleanup-legacy-20261121-025920'
PROTECTED = {'rw-c92ed203aac66e13ff9be03d', 'pen-campaign-r2-20261105'}
receipt = json.loads((AUDIT / 'h100_lerobot_cleanup_receipt.json').read_text(encoding='utf-8-sig'))
log = open(AUDIT / 'exported-recording-actions.jsonl', 'a', buffering=1)
before = shutil.disk_usage(BASE).free
summary = {'free_bytes_before': before, 'removed_frame_directories': 0,
           'estimated_freed_bytes': 0, 'processed_roots': 0, 'skipped': []}

def emit(d):
    log.write(json.dumps({'time': datetime.now(timezone.utc).isoformat(), **d}) + '\n')

def active(root):
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            cmd = (p / 'cmdline').read_bytes().decode(errors='replace')
            cwd = os.readlink(p / 'cwd')
        except OSError:
            continue
        if str(root) in cmd or cwd == str(root) or cwd.startswith(str(root) + '/'):
            return True
    return False

for ds in receipt['datasets']:
    assert ds['verified'] and not ds['errors']
    local = BASE / 'artifacts/lerobot' / ds['name'] / 'episode_ranges.json'
    local_episodes = {e['id']: e for e in json.loads(local.read_text())['episodes']}
    # H100-specific entries can have destination path rewrites. Require every
    # selected H20 source field to agree, rather than unrelated JSON bytes.
    for source in ds['h20_sources']:
        match = local_episodes[source['id']]
        assert all(match.get(k) == v for k, v in source.items()), source['id']
    emit({'kind': 'source_metadata_verified', 'dataset': ds['name'],
          'h20_source_entries_checked': len(ds['h20_sources']),
          'local_ranges_sha256': hashlib.sha256(local.read_bytes()).hexdigest(),
          'destination_ranges_sha256': ds['episode_ranges_sha256']})
    for e in ds['h20_sources']:
        root = Path(e['root'])
        assert root.is_absolute() and root.parent == BASE / 'runtime'
        assert root.resolve().is_relative_to(BASE / 'runtime') and not root.is_symlink()
        if root.name in PROTECTED:
            summary['skipped'].append({'root': str(root), 'reason': 'explicitly protected'})
            continue
        hostfile = root / 'host.json'
        if not hostfile.is_file():
            summary['skipped'].append({'root': str(root), 'reason': 'already absent'})
            continue
        host = json.loads(hostfile.read_text())
        if host.get('status') != 'closed' or host.get('instance_id') != e['instance_id'] or active(root):
            summary['skipped'].append({'root': str(root), 'reason': 'active/state/instance check rejected'})
            continue
        frames = root / 'agent-workspace/runtime/frames'
        if not frames.exists():
            summary['skipped'].append({'root': str(root), 'reason': 'no raw frames'})
            continue
        assert not frames.is_symlink() and frames.resolve().is_relative_to(root)
        children = sorted(p for p in frames.iterdir() if p.is_dir())
        keep = {p.name for p in children[:1] + children[-1:]}
        reclaimed = 0
        removed = 0
        for p in children:
            if p.name in keep:
                continue
            assert not p.is_symlink() and p.resolve().is_relative_to(frames)
            for d, dirs, files in os.walk(p, followlinks=False):
                for fn in files:
                    s = os.lstat(Path(d) / fn)
                    if stat.S_ISREG(s.st_mode) and s.st_nlink == 1:
                        reclaimed += s.st_blocks * 512
            shutil.rmtree(p)
            removed += 1
        marker = {'recordings_pruned': True, 'reason': 'export verified on H100',
                  'h100_dataset': ds['dataset'], 'export_episode_id': e['id'],
                  'export_instance_id': e['instance_id'],
                  'destination_manifest_sha256': ds['manifest_sha256'],
                  'destination_files_all_hash_checked': True,
                  'removed_frame_directories': removed, 'retained_frame_directories': sorted(keep),
                  'original_recording_indexes_are_historical': True,
                  'preserved': ['code', 'memory', 'results', 'logs', 'snapshots', 'first/last frame'],
                  'audit': str(AUDIT)}
        (root / 'RECORDING_RETENTION.json').write_text(json.dumps(marker, indent=2) + '\n')
        emit({'root': str(root), 'estimated_freed_bytes': reclaimed, **marker})
        summary['processed_roots'] += 1
        summary['estimated_freed_bytes'] += reclaimed
        summary['removed_frame_directories'] += removed
    print('DONE', ds['name'], 'processed roots', summary['processed_roots'],
          'freed GiB', round(summary['estimated_freed_bytes']/2**30, 2), flush=True)
summary['free_bytes_after'] = shutil.disk_usage(BASE).free
(AUDIT / 'exported-recording-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
emit({'kind': 'complete', **summary})
print(json.dumps({k: v if k != 'skipped' else len(v) for k, v in summary.items()}), flush=True)
