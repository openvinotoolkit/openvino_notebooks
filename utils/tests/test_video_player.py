from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from utils.notebook_utils import VideoPlayer


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf"), float("-inf")])
def test_invalid_target_fps_is_rejected_before_opening_capture(fps):
    with patch("cv2.VideoCapture") as capture:
        capture.return_value.get.return_value = 30
        capture.return_value.read.return_value = (True, np.zeros((2, 2, 3), dtype=np.uint8))
        with pytest.raises(ValueError, match="fps must be finite and greater than zero"):
            VideoPlayer("video.avi", fps=fps)
        capture.assert_not_called()


@pytest.mark.parametrize("input_fps", [0, -1, float("nan"), float("inf"), float("-inf")])
def test_invalid_capture_fps_uses_fallback(input_fps):
    capture = MagicMock()
    capture.get.return_value = input_fps
    capture.read.side_effect = [(True, np.zeros((2, 2, 3), dtype=np.uint8)), (True, np.ones((2, 2, 3), dtype=np.uint8)), (False, None)]
    with patch("cv2.VideoCapture", return_value=capture), patch("utils.notebook_utils.time.sleep") as sleep:
        player = VideoPlayer("video.avi")
        try:
            assert player._VideoPlayer__input_fps == 60
            assert player._VideoPlayer__output_fps == 60
            player.start()
            player._VideoPlayer__thread.join(timeout=5)
            assert not player._VideoPlayer__thread.is_alive()
            assert player.next() is None
            sleep.assert_called_once()
            assert 0 <= sleep.call_args.args[0] <= 1 / 60
        finally:
            player.stop()
    capture.release.assert_called_once()


@pytest.mark.parametrize("fps", [None, 15, 29.97])
def test_valid_target_fps_preserves_frame_processing(fps):
    frame = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    capture = MagicMock()
    capture.get.return_value = 30
    capture.read.return_value = (True, frame)
    with patch("cv2.VideoCapture", return_value=capture):
        player = VideoPlayer("video.avi", fps=fps, flip=True)
        try:
            np.testing.assert_array_equal(player.next(), frame[:, ::-1])
        finally:
            player.stop()
    capture.release.assert_called_once()
