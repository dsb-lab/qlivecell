from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.segmentation import cell_segmentation3D


@pytest.fixture
def segmentation_data():
    labels = np.zeros((2, 12, 16), dtype=np.uint16)
    labels[:, 3:9, 4:11] = 1
    stack = (labels * 1000)[:, None]
    return stack, labels


@pytest.mark.parametrize("method", ["stardist2D", "stardist3D"])
@pytest.mark.parametrize("overlap_label", [7, -7, 0])
def test_stardist_overlap_label_rejected_before_inference_or_save(
    tmp_path, segmentation_data, method, overlap_label
):
    stack, labels = segmentation_data
    movie = tmp_path / "stack.tif"
    tifffile.imwrite(
        movie, stack[:, 0], imagej=True, metadata={"axes": "ZYX", "spacing": 1}
    )
    results = tmp_path / "results"
    results.mkdir()
    saved = results / "0.npy"
    np.save(saved, labels * 11)
    original = saved.read_bytes()

    def predict_instances(image, overlap_label=None):
        return (labels[0] if method == "stardist2D" else labels), {}

    model = SimpleNamespace(
        predict_instances=create_autospec(predict_instances, side_effect=predict_instances)
    )
    tracker = cellSegTrack(
        str(movie), str(results),
        segmentation_args={"method": method, "model": model, "overlap_label": overlap_label},
        concatenation3D_args={"do_3Dconcatenation": False},
    )

    with pytest.raises(ValueError, match=r"^StarDist overlap labels are not supported by qlivecell\.$"):
        tracker.cell_segmentation()

    model.predict_instances.assert_not_called()
    assert saved.read_bytes() == original
    assert list(results.glob("*.npy")) == [saved]


@pytest.mark.skipif(find_spec("csbdeep") is None, reason="requires the StarDist adapter dependencies")
@pytest.mark.parametrize("method", ["stardist2D", "stardist3D"])
@pytest.mark.parametrize("method_args", [{}, {"overlap_label": None}], ids=["omitted", "none"])
def test_stardist_without_overlap_markers(segmentation_data, method, method_args):
    stack, raster = segmentation_data
    is_2d = method == "stardist2D"
    model = Mock()
    model.predict_instances.return_value = (raster[0] if is_2d else raster), {}
    args = {"method": method, "model": model, "blur": None}

    outlines, masks, labels = cell_segmentation3D(stack, args, method_args)

    assert model.predict_instances.call_count == (len(stack) if is_2d else 1)
    expected_args = dict(method_args, axes="YX" if is_2d else "ZCYX")
    assert all(call.kwargs == expected_args for call in model.predict_instances.call_args_list)
    assert [len(plane) for plane in outlines] == [1, 1]
    assert [len(plane) for plane in masks] == [1, 1]
    assert labels == (None if is_2d else [[0], [0]])
