from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from qlivecell.celltrack.core.segmentation.segmentation import (
    cell_segmentation3D,
    cell_segmentation3D_from2D,
    cell_segmentation3D_from3D,
)


@pytest.mark.parametrize("dispatch,dimension,method", [
    (cell_segmentation3D_from2D, "2D", "unknown2D"),
    (cell_segmentation3D_from2D, "2D", "mycellpose2D"),
    (cell_segmentation3D_from2D, "2D", "cellpose3D"),
    (cell_segmentation3D_from3D, "3D", "unknown3D"),
    (cell_segmentation3D_from3D, "3D", "mycellpose3D"),
    (cell_segmentation3D_from3D, "3D", "stardist2D"),
])
def test_unhandled_method_cannot_call_a_backend(dispatch, dimension, method):
    stack = np.ones((1, 1, 4, 5), dtype=np.uint16)
    model = Mock()
    options = {"reference": stack}
    if dimension == "2D":
        options.update(analysis_channel=0, channel_selection=None, preprocessing_args=())
    with pytest.raises(ValueError, match=f"Unhandled {dimension} segmentation method: '{method}'"):
        dispatch(stack, {"method": method, "model": model}, {}, **options)
    assert model.mock_calls == []


@pytest.mark.parametrize("method,expected_x", [
    ("cellpose2D", [1, 2]),
    ("stardist2D", [1, 2]),
    ("custom2D", [0, 1, 2]),
])
def test_plane_signal_gate_excludes_only_below_threshold_masks(method, expected_x):
    stack = np.full((1, 2, 4, 5), 50, dtype=np.uint16)
    stack[0, 1, 0, :3] = [4, 5, 6]
    stack[0, 1, 3, 4] = 100
    raster = np.zeros((4, 5), dtype=np.uint16)
    raster[0, :3] = [1, 2, 3]
    if method == "custom2D":
        def model(image, **kwargs):
            return raster
    else:
        def infer(image, **kwargs):
            return raster, {}
        model = SimpleNamespace(eval=infer, predict_instances=infer)
    _, masks, labels = cell_segmentation3D(
        stack, {"method": method, "model": model}, {}, analysis_channel=1, channel_selection=[0],
    )
    assert [mask.tolist() for mask in masks[0]] == [[[x, 0]] for x in expected_x]
    assert labels is None
