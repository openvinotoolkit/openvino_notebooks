from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from utils.notebook_utils import VideoPlayer

FRAMES = 240
READ_TIMES = (0.003, 0.001, 0.002)  # uneven read times simulate timing jitter


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def count_shown_frames(input_fps, target_fps):
    """Play a mocked video on a fake clock and return the number of distinct frames shown."""
    clock = FakeClock()
    reads = 0

    def read():
        nonlocal reads
        if reads > FRAMES:
            return False, None
        clock.now += READ_TIMES[reads % len(READ_TIMES)]
        frame = np.full((2, 2, 3), reads, dtype=np.uint8)
        reads += 1
        return True, frame

    capture = MagicMock()
    capture.get.return_value = input_fps
    capture.read.side_effect = read
    shown = set()

    def sleep(seconds):
        # the player sleeps once per source frame, after deciding whether to show it
        shown.add(int(player.next()[0, 0, 0]))
        clock.sleep(seconds)

    with patch("cv2.VideoCapture", return_value=capture), patch("utils.notebook_utils.time") as fake_time:
        fake_time.time.side_effect = clock.time
        fake_time.sleep.side_effect = sleep
        player = VideoPlayer("video.avi", fps=target_fps)
        player._VideoPlayer__run()  # run in this thread to keep the test deterministic
    return len(shown)


@pytest.mark.parametrize("input_fps, target_fps", [(30, None), (30, 30), (60, None), (30, 60)])
def test_all_frames_are_shown_when_target_fps_is_not_lower(input_fps, target_fps):
    assert count_shown_frames(input_fps=input_fps, target_fps=target_fps) == FRAMES


@pytest.mark.parametrize("input_fps, target_fps", [(30, 25), (30, 20), (30, 15), (60, 50), (60, 30)])
def test_frames_are_limited_to_lower_target_fps(input_fps, target_fps):
    expected = FRAMES * target_fps / input_fps
    assert count_shown_frames(input_fps=input_fps, target_fps=target_fps) == pytest.approx(expected, abs=3)
