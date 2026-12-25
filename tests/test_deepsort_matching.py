import unittest
from importlib import import_module
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np

DEEPSORT = "notebooks.person-tracking-webcam.deepsort_utils"
nn_matching = import_module(f"{DEEPSORT}.nn_matching")


class TestDeepSortMatching(unittest.TestCase):
    def test_zero_embeddings_do_not_hide_valid_neighbors(self):
        metric = nn_matching.NearestNeighborDistanceMetric("cosine", matching_threshold=0.6)
        samples = np.array([[0, 0], [3, 4], [0, 0]], dtype=np.float32)
        metric.partial_fit(samples, [1, 1, 2], [1, 2])
        queries = np.array([[1, 0], [0, 0], [-3, -4]], dtype=np.float32)

        with np.errstate(invalid="raise", divide="raise"):
            costs = metric.distance(queries, [1, 2])

        np.testing.assert_allclose(costs, [[0.4, np.inf, 2.0], [np.inf, np.inf, np.inf]], atol=1e-6)

    @unittest.skipUnless(find_spec("scipy"), "The DeepSORT tracker requires SciPy")
    def test_tracker_falls_back_to_iou_for_zero_embedding(self):
        Tracker = import_module(f"{DEEPSORT}.tracker").Tracker

        metric = nn_matching.NearestNeighborDistanceMetric("cosine", matching_threshold=0.6)
        tracker = Tracker(metric)
        # A stationary box lets IoU recover the track when appearance is unavailable.
        detection = SimpleNamespace(
            tlwh=np.array([10, 20, 20, 40], dtype=np.float32),
            to_xyah=lambda: np.array([20, 40, 0.5, 40], dtype=np.float32),
        )
        for feature in ([1, 0], [1, 0], [1, 0], [0, 0], [1, 0]):
            detection.feature = np.asarray(feature, dtype=np.float32)
            tracker.predict()
            tracker.update([detection])

        self.assertEqual(len(tracker.tracks), 1)
        self.assertEqual(tracker.tracks[0].track_id, 1)
        self.assertEqual(tracker.tracks[0].hits, 5)
