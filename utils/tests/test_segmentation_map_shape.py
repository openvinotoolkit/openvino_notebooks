import numpy as np
import pytest

from utils.notebook_utils import segmentation_map_to_image


@pytest.mark.parametrize("batched", [False, True])
def test_segmentation_map_preserves_single_row(batched):
    labels = np.array([[0, 1, 0]], dtype=np.uint8)
    colors = np.array([[12, 34, 56], [78, 90, 123]], dtype=np.uint8)

    image = segmentation_map_to_image(labels[None] if batched else labels, colors)

    np.testing.assert_array_equal(image, colors[labels])


@pytest.mark.parametrize("shape", [(), (1,), (2, 2, 3), (1, 1, 2, 3)])
def test_segmentation_map_rejects_non_image_shapes(shape):
    with pytest.raises(ValueError, match="Expected result with shape"):
        segmentation_map_to_image(np.zeros(shape, dtype=np.uint8), np.zeros((1, 3), dtype=np.uint8))
