"""Linux GPU leases, offline USD environment, and owned-host lifecycle."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

CANCEL = threading.Event()


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def usd_environment(export):
    prefix = Path(sys.executable).resolve().parent.parent
    extensions = prefix / 'lib/python3.11/site-packages/isaacsim/extscache'
    (usd,) = sorted(extensions.glob('omni.usd.libs-*'))
    (physx,) = sorted(extensions.glob('omni.usd.schema.physx-*'))
    return dict(os.environ, PYTHONPATH=f'{usd}:{physx}:{export}',
                LD_LIBRARY_PATH=f'{usd}/bin:{physx}/bin:{prefix}/lib',
                ARX_PHYSX_SCHEMA=str(physx))


def gpu_inventory():
    query = 'index,uuid,memory.used,utilization.gpu'
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=' + query,
                                    '--format=csv,noheader,nounits'], text=True)
    return [(int(i), uuid, int(memory), int(util)) for i, uuid, memory, util in
            (tuple(value.strip() for value in row.split(',')) for row in rows.splitlines())]


def reserve(runtime, stack, requested, max_used):
    locks = runtime / '.rollout-gpu-leases'
    locks.mkdir(exist_ok=True)
    workers = []
    for idx, uuid, used, util in gpu_inventory():
        if requested and idx not in requested:
            continue
        if used > max_used or util != 0:
            continue
        lock = (locks / uuid).open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            continue
        stack.enter_context(lock)
        workers.append((idx, uuid))
    if not workers:
        raise RuntimeError('No idle GPU passed the memory, utilization and lease checks')
    return workers


def wait_ready(root, seconds, state):
    end = time.monotonic() + seconds
    while time.monotonic() < end and not CANCEL.is_set():
        if (root / 'host.json').exists():
            info = state(root)
            if info['status'] == 'ready' and info['alive']:
                return info
            if not info['alive'] or info['status'] == 'failed':
                raise RuntimeError(f'Host {info["status"]}: {info.get("error")}')
        CANCEL.wait(.5)
    raise TimeoutError('Cancelled or host startup budget exceeded')


def stop_host(root, grace, state, stop):
    if not (root / 'host.json').exists():
        return False
    stop(root)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if not state(root)['alive']:
            return True
        time.sleep(.25)
    info = state(root)
    if info['alive']:
        # Every host has its own process session and state() verifies PID identity.
        try:
            os.kill(info['pid'], signal.SIGKILL)
        except ProcessLookupError:
            pass
    for _ in range(20):
        if not state(root)['alive']:
            return False
        time.sleep(.25)
    raise RuntimeError(f'Unable to stop owned host {root}')
