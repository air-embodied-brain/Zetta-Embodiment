from unittest.mock import Mock

import numpy as np

from robots.arx.isaac_side_video import SideVideo


def recorder(tmp_path):
    video = SideVideo.__new__(SideVideo)
    video.output = tmp_path / 'external_side_front.mp4'
    video.encoder = Mock()
    video.encoder.wait.return_value = 0
    video.frames = 0
    video.failed = False
    video.fps = 20
    video.ffmpeg = '/usr/bin/ffmpeg'
    video.camera = {}
    video.capture = Mock(return_value=np.zeros((2, 2, 3), dtype=np.uint8))
    return video


def test_streams_frame_and_finalizes_encoder(tmp_path):
    video = recorder(tmp_path)
    encoder = video.encoder
    video.write()
    encoder.stdin.write.assert_called_once_with(bytes(12))
    video.close()
    encoder.stdin.close.assert_called_once()
    assert video.frames == 1
    assert '"rendered"' in video.output.with_suffix('.json').read_text()
    video.close()  # Cleanup is idempotent.


def test_capture_failure_is_reported_without_interrupting_rollout(tmp_path):
    video = recorder(tmp_path)
    video.capture.side_effect = RuntimeError('blank frame')
    video.write()
    video.write()
    video.close()
    video.capture.assert_called_once()
    assert video.failed
    assert 'blank frame' in video.output.with_suffix('.json').read_text()


def test_encoder_failure_is_reported(tmp_path):
    video = recorder(tmp_path)
    encoder = video.encoder
    encoder.wait.return_value = 1
    video.close()
    encoder.kill.assert_called_once()
    assert video.failed
