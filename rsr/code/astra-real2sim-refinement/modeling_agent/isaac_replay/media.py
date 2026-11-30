"""Encode replay images; the frame map remains the authoritative sensor clock."""
from pathlib import Path
import shutil
import subprocess
import os

import numpy as np

from .trajectory import sha256


def encode_videos(out, frames):
    executable = os.environ.get('IMAGEIO_FFMPEG_EXE') or shutil.which('ffmpeg')
    if not executable:
        try:
            import imageio_ffmpeg
            executable = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            pass
    if not executable:
        raise RuntimeError('ffmpeg with libx264 is required for replay delivery')
    out = Path(out)
    (out/'sim_rgb').mkdir()
    hashes, rates = {}, {}
    for view in ('front', 'left', 'right'):
        selected = [f for f in frames if f['view'] == view]
        times = np.array([f['time_s'] for f in selected])
        if not len(times):
            raise ValueError('Missing rendered camera '+view)
        fps = (len(times)-1)/(times[-1]-times[0]) if len(times) > 1 else 30.
        video = out/'sim_rgb'/f'{view}.mp4'
        subprocess.run([executable, '-nostdin', '-v', 'error', '-framerate', str(fps),
                        '-start_number', '0', '-i', str(out/'frames'/view/'%06d.png'),
                        '-frames:v', str(len(times)), '-c:v', 'libx264', '-threads', '2',
                        '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                        str(video)], check=True)
        hashes[view], rates[view] = sha256(video), fps
    return hashes, rates
