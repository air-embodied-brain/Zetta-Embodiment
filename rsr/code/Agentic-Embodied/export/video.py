"""Three-view MP4 recorder for session RGB observations."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import numpy as np


class ThreeViewRecorder:
    def __init__(self, output: str | Path, *, fps: int = 20,
                 views=("front_rgb", "left_rgb", "right_rgb")) -> None:
        if fps < 1:
            raise ValueError("fps must be positive")
        self.output = Path(output)
        self.fps = int(fps)
        self.views = tuple(views)
        self.encoder = None
        self.temporary = self.output.with_name(self.output.stem + ".partial.mp4")
        self.width = None
        self.height = None
        self.frame_count = 0

    @staticmethod
    def _ffmpeg():
        executable = shutil.which("ffmpeg")
        if executable is not None:
            return executable
        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError as exc:
            raise FileNotFoundError("ffmpeg or imageio-ffmpeg is required to record H.264") from exc

    def append(self, observation: dict) -> None:
        frames = [np.asarray(observation["rgb"][name]) for name in self.views]
        if not frames or any(frame.ndim != 3 or frame.shape[2] != 3 for frame in frames):
            raise ValueError("each video view must be an RGB image")
        if any(frame.shape != frames[0].shape for frame in frames):
            raise ValueError("three-view frames must have matching shapes")
        if self.encoder is None:
            self.height, view_width = frames[0].shape[:2]
            self.width = view_width * len(frames)
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self.encoder = subprocess.Popen([
                self._ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo",
                "-pix_fmt", "rgb24", "-s", f"{self.width}x{self.height}",
                "-r", str(self.fps), "-i", "-", "-an", "-c:v", "libx264",
                "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(self.temporary)], stdin=subprocess.PIPE)
        canvas = np.ascontiguousarray(np.concatenate(frames, axis=1), dtype=np.uint8)
        if canvas.shape != (self.height, self.width, 3):
            raise ValueError("video frame dimensions changed during recording")
        self.encoder.stdin.write(canvas.tobytes())
        self.frame_count += 1

    def close(self) -> None:
        if self.encoder is None:
            return
        self.encoder.stdin.close()
        code = self.encoder.wait()
        self.encoder = None
        if code != 0:
            raise RuntimeError(f"ffmpeg exited with status {code}")
        self.temporary.replace(self.output)
