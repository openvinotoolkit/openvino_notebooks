from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def deepsort_path(monkeypatch):
    pytest.importorskip("scipy")
    notebook = Path(__file__).resolve().parents[1] / "notebooks" / "person-tracking-webcam"
    monkeypatch.syspath_prepend(str(notebook))


def test_iou_matching_keeps_both_ids_when_people_move_left():
    from deepsort_utils.detection import Detection
    from deepsort_utils.nn_matching import NearestNeighborDistanceMetric
    from deepsort_utils.tracker import Tracker

    tracker = Tracker(NearestNeighborDistanceMetric("cosine", 0.2), n_init=2)
    # Both people move 30 pixels. One new box also exactly overlaps the other
    # person's old box, but taking that match would put the other pair outside the gate.
    for positions in ([50, 80], [20, 50]):
        tracker.predict()
        tracker.update([Detection([x, 0, 100, 200], np.array([1.0, 0.0])) for x in positions])

    assert [track.track_id for track in tracker.tracks] == [1, 2]
    assert all(track.is_confirmed() for track in tracker.tracks)


def test_assignment_keeps_threshold_match_and_reports_unmatched_indices():
    from deepsort_utils.linear_assignment import min_cost_matching

    costs = np.array([[0.7, 0.9, 0.8], [0.9, 0.8, 0.9]])
    matches, unmatched_tracks, unmatched_detections = min_cost_matching(lambda *_: costs, 0.7, [], [], [4, 7], [2, 5, 8])

    assert matches == [(4, 2)]
    assert unmatched_tracks == [7]
    assert sorted(unmatched_detections) == [5, 8]
