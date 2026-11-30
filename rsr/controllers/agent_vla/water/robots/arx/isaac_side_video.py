"""Optional live spectator recording; never adds images to policy observations."""
import shutil
import subprocess
from pathlib import Path

from zetta.evolution.jsonio import atomic_write_json


class SideVideo:
    def __init__(self, env, config):
        from scripts.deployment.render_isaac_side_front import frame_camera

        self.output = Path(config['output'])
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.encoder = None
        self.frames = 0
        self.failed = False
        self.fps = config['fps']
        self.resolution = tuple(config['resolution'])
        self.ffmpeg = config.get('ffmpeg')
        side = config.get('side', 'right')
        azimuth = 55 if side == 'right' else -55
        self.capture, self.camera = frame_camera(
            env, self.resolution, azimuth, 20, 1.2, config.get('eye'), config.get('target'),
            shared_render=True)
        self.camera['side'] = side

    def write(self):
        if self.failed:
            return
        try:
            frame = self.capture()
            if self.encoder is None:
                ffmpeg = self.ffmpeg or shutil.which('ffmpeg')
                if ffmpeg is None:
                    raise FileNotFoundError('ffmpeg executable was not configured and is not on PATH')
                width, height = self.resolution
                self.encoder = subprocess.Popen([
                    ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo',
                    '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(self.fps),
                    '-i', '-', '-an', '-c:v', 'libx264', '-crf', '18',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(self.output)],
                    stdin=subprocess.PIPE)
                from PIL import Image
                Image.fromarray(frame).save(self.output.parent / 'side_front_preview.png')
            self.encoder.stdin.write(frame.tobytes())
            self.frames += 1
        except Exception as exc:
            self.failed = True
            self.report('failed', str(exc))

    def report(self, status, error=None):
        atomic_write_json(self.output.with_suffix('.json'), {
            'schema_version': 'arx.isaac.live_side_render.v1', 'status': status,
            'source': 'live_rollout', 'frames': self.frames, 'fps': self.fps,
            'camera': self.camera, 'error': error})

    def close(self):
        encoder, self.encoder = self.encoder, None
        if encoder is not None:
            try:
                encoder.stdin.close()
                if encoder.wait(timeout=30) != 0:
                    raise RuntimeError('side-front ffmpeg failed')
            except Exception as exc:
                encoder.kill()
                encoder.wait()
                self.failed = True
                self.report('failed', str(exc))
        if not self.failed:
            self.report('rendered' if self.frames else 'empty')
