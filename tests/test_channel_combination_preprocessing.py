from types import SimpleNamespace

import numpy as np
import pytest

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)
from qlivecell.celltrack.core.segmentation.segmentation import cell_segmentation3D


def test_weighted_channel_combination_streams_in_selected_order():
    stack = np.arange(60, dtype=np.int16).reshape(2, 3, 2, 5) - 5
    native = stack.copy()
    ops = check_preprocessing_args([dict(method="channel_combination", scope="plane", weights=[2, -.5])])
    expected = 2 * stack[:, 2:3] - .5 * stack[:, 0:1]
    np.testing.assert_array_equal(preprocess_image(stack[:, [2, 0]], ops), expected)
    np.testing.assert_array_equal(np.stack(list(preprocess_planes(stack, [2, 0], ops))), expected)
    np.testing.assert_array_equal(stack, native)


@pytest.mark.parametrize("method", ["stardist2D", "cellpose2D", "stardist3D", "cellpose3D"])
def test_segmentation_validates_the_combined_channel_count_and_preserves_reference(method):
    stack = np.arange(2*4*7*8, dtype=np.float64).reshape(2, 4, 7, 8)
    native = stack.copy()
    is_3d = method.endswith("3D")
    stardist = method.startswith("stardist")
    order = [3, 0, 2, 1]
    expected = stack[:, 3:4] + 2 * stack[:, 2:3] - stack[:, 1:2]
    received = []

    def infer(image, **kwargs):
        if is_3d:
            np.testing.assert_array_equal(image, expected)
        else:
            plane = expected[len(received)]
            np.testing.assert_array_equal(image, plane[0] if stardist else plane)
        received.append(True)
        image.fill(0)
        return (np.ones((2, 7, 8) if is_3d else (7, 8), dtype=np.uint16), None)

    model = SimpleNamespace(config=SimpleNamespace(n_channel_in=1), predict_instances=infer, eval=infer)
    settings = dict(method="channel_combination", scope="plane", weights=[1, 0, 2, -1])
    ops = check_preprocessing_args([settings])
    selected = stack[:, order] if is_3d else stack
    _, masks, _ = cell_segmentation3D(
        selected, dict(method=method, model=model), {}, reference=stack, analysis_channel=1,
        channel_selection=None if is_3d else order, preprocessing_args=ops,
    )
    assert len(received) == (1 if is_3d else 2)
    assert len(masks) == 2 and len(masks[0][0]) == 56
    np.testing.assert_array_equal(stack, native)


def test_channel_combination_rejects_bad_weights_and_mismatched_channels():
    settings = dict(method="channel_combination", scope="plane")
    for weights in ([0], [1, np.inf], [[1]], ["1"]):
        with pytest.raises(ValueError, match="weights"):
            check_preprocessing_args([dict(settings, weights=weights)])
    ops = check_preprocessing_args([dict(settings, weights=[1, 2])])
    with pytest.raises(ValueError, match="per prepared input channel"):
        preprocess_image(np.ones((1, 3, 4)), ops)
