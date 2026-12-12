import json
from threading import Lock
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import tifffile
from skimage import measure

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.channel_transforms import channel_combination
from qlivecell.celltrack.core.segmentation.preprocessing import check_preprocessing_args
from qlivecell.celltrack.core.segmentation.segmentation import (
    cell_segmentation3D, check_segmentation_args, fill_segmentation_args,
)
from test_cell_discontinuities import check_caches


@pytest.mark.parametrize("options, keep", [({}, True), ({"threshold": 100}, False)])
def test_custom_function_threshold_and_empty_results(tmp_path, options, keep):
    image = np.zeros((8, 10), dtype=np.uint16)
    image[2:5, 3:6] = 100
    source = tmp_path / "image.ome.tif"
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "YX"})
    results = tmp_path / "results"

    def segment(plane, threshold=50):
        assert plane.shape == (1, 8, 10)
        np.testing.assert_array_equal(plane[0], image)
        return measure.label(plane[0] > threshold)

    tracker = cellSegTrack(source, str(results),
                           segmentation_args=dict(method="custom2D", model=segment, **options))
    tracker.cell_segmentation()
    expected = (image > 0) if keep else np.zeros_like(image)
    np.testing.assert_array_equal(np.load(results / "0.npy"), expected[None])


def test_custom_callable_saves_and_reopens_without_model(tmp_path):
    source = tmp_path / "images"
    source.mkdir()
    indices = [10, 11, 12]
    images = np.zeros((3, 2, 4, 10, 12), dtype=np.uint16)
    for t, index in enumerate(indices):
        for z in range(2):
            for channel in range(4):
                images[t, z, channel] = 10 + t + z + 10 * channel
        tifffile.imwrite(source / f"t{index:03d}.ome.tif", images[t], ome=True,
                         photometric="minisblack", metadata={"axes": "ZCYX"})
    source_bytes = {path: path.read_bytes() for path in source.iterdir()}

    raster = np.zeros((10, 12), dtype=np.int32)
    raster[1:4, 1:5] = 7
    raster[2, 2] = 0
    raster[5, 2] = 7
    raster[6:8, 8:10] = 80_000

    class Predictor:
        def __init__(self):
            self.lock = Lock()
            self.calls = 0

        def __call__(self, plane, *, required, optional=9, **kwargs):
            t, z = divmod(self.calls, 2)
            self.calls += 1
            np.testing.assert_array_equal(plane, images[t, z, [2, 0, 2]])
            assert (required, optional, kwargs) == (self.lock, 3, {"flag": True})
            plane.fill(0)
            return raster

    predictor = Predictor()
    results = tmp_path / "results"
    batch = {"name_format": "t{:03d}", "batch_size": 3, "batch_overlap": 0}
    tracker = cellSegTrack(
        source, str(results), analysis_channel=1, batch_args=batch,
        segmentation_args={"method": "custom2D", "model": predictor, "input_channels": [2, 0, 2],
                           "required": predictor.lock, "optional": 3, "flag": True},
        concatenation3D_args={"distance_th_units": "px", "distance_th": 2},
        tracking_args={"method": "hungarian", "distance_units": "px",
                       "z_th_units": "planes", "z_th": 0},
    )
    tracker.run()
    assert predictor.calls == 6 and tracker._seg_args["model"] is predictor
    np.testing.assert_array_equal(tracker.hyperstack, images)
    assert sorted(path.name for path in results.glob("*.npy")) == ["10.npy", "11.npy", "12.npy"]
    expected = np.where(raster == 7, 1, np.where(raster == 80_000, 2, 0))
    for index in indices:
        np.testing.assert_array_equal(np.load(results / f"{index}.npy"), [expected, expected])
    saved = json.loads((results / "info.json").read_text())["args"]["seg_args"]
    assert saved == {"method": "custom2D", "model": None, "input_channels": [2, 0, 2],
                     "compute_center_method": "weighted_centroid"}

    reopened = cellSegTrack(source, str(results), batch_args=batch)
    reopened.load()
    assert predictor.calls == 6 and reopened._seg_args["model"] is None
    assert list(reopened.source_indices) == indices
    assert reopened.analysis_channel == 1
    assert sorted((cell.label, list(cell.times)) for cell in reopened.jitcells) == [
        (0, [0, 1, 2]), (1, [0, 1, 2]),
    ]
    for cell in reopened.jitcells:
        pixels = np.argwhere(expected == cell.label + 1)[:, ::-1]
        for planes in cell.masks:
            for mask in planes:
                np.testing.assert_array_equal(mask, pixels)
    check_caches(reopened.jitcells, images[:, :, 1], "weighted_centroid")
    assert all(path.read_bytes() == contents for path, contents in source_bytes.items())


def test_custom_callable_uses_python_keyword_errors():
    stack = np.ones((1, 1, 3, 4), dtype=np.uint16)

    def segment(plane, *, threshold, optional=4):
        assert optional == 4
        return (plane[0] > threshold).astype(np.int32)

    args, method_args = fill_segmentation_args(
        {"method": "custom2D", "model": segment, "threshold": 0}
    )
    _, masks, _ = cell_segmentation3D(stack, args, method_args)
    assert len(masks[0][0]) == 12
    with pytest.raises(TypeError, match="required keyword-only argument.*threshold"):
        cell_segmentation3D(stack, args, {})
    with pytest.raises(TypeError, match="unexpected keyword argument.*extra"):
        cell_segmentation3D(stack, args, dict(method_args, extra=1))


@pytest.mark.parametrize("options, error, message", [
    ({"method": "custom2D"}, Exception, "no model provided"),
    ({"method": "custom2D", "model": None}, TypeError, "requires a callable model"),
    ({"method": "custom3D", "model": lambda image: image}, Exception, "invalid segmentation method"),
])
def test_invalid_custom_configuration(options, error, message):
    with pytest.raises(error, match=message):
        check_segmentation_args(options)


@pytest.mark.parametrize("shared_reference", [False, True])
def test_custom_protects_input_views(shared_reference):
    stack = np.arange(60, dtype=np.uint16).reshape(2, 1, 5, 6)
    reference = stack if shared_reference else stack + 100
    original = stack.copy()
    native = reference.copy()
    seen = []

    def segment(plane):
        np.testing.assert_array_equal(plane, original[len(seen)])
        assert not np.shares_memory(plane, stack)
        assert not np.shares_memory(plane, reference)
        seen.append(1)
        plane.fill(0)
        return np.zeros(plane.shape[-2:], dtype=np.uint16)

    _, masks, _ = cell_segmentation3D(stack, {"method": "custom2D", "model": segment}, {},
                                       reference=reference)
    assert masks == [[], []] and len(seen) == 2
    np.testing.assert_array_equal(stack, original)
    np.testing.assert_array_equal(reference, native)


def test_custom_reuses_independent_combined_plane():
    stack = np.broadcast_to(np.array([2, 5], dtype=np.float32)[None, :, None, None], (1, 2, 5, 6)).copy()
    operations = check_preprocessing_args([
        {"method": "channel_combination", "scope": "plane", "weights": [3, 2]}
    ], input_channels=[1, 0], channel_count=2)
    prepared = []

    def combine(plane, weights):
        prepared.append(channel_combination(plane, weights))
        return prepared[-1]

    def segment(plane):
        assert plane is prepared[0]
        assert plane.shape == (1, 5, 6)
        np.testing.assert_array_equal(plane, 19)
        return np.zeros(plane.shape[-2:], dtype=np.int32)

    with patch("qlivecell.celltrack.core.segmentation.preprocessing.channel_combination", side_effect=combine):
        cell_segmentation3D(stack, {"method": "custom2D", "model": segment}, {},
                            channel_selection=[1, 0], preprocessing_args=operations)


def test_custom_native_grid_restoration_and_callable_min_size():
    stack = np.ones((1, 1, 3, 4), dtype=np.uint16)
    operations = check_preprocessing_args([
        {"method": "spatial_resampling", "scope": "plane", "scale": 2}
    ], spatial_shape=(1, 3, 4), segment3D=False)

    def segment(plane, *, min_size):
        assert plane.shape == (1, 6, 8) and min_size == 99
        labels = np.zeros((6, 8), dtype=np.int32)
        labels[1, 3] = labels[3, 5] = 7
        labels[0, 0] = 15
        return labels

    args, method_args = fill_segmentation_args(
        {"method": "custom2D", "model": segment, "min_size": 99}
    )
    with pytest.warns(UserWarning, match=r"dropped 1 2D instance"):
        _, masks, labels = cell_segmentation3D(stack, args, method_args, preprocessing_args=operations)
    assert labels is None and len(masks[0]) == 1
    np.testing.assert_array_equal(masks[0][0], [[1, 0], [2, 1]])


@pytest.mark.parametrize("raster, message", [
    (np.zeros((1, 3, 4), dtype=np.int32), "matching YX"),
    (np.zeros((4, 3), dtype=np.int32), "matching YX"),
    (np.full((3, 4), 1.5), "integer YX"),
    (np.zeros((3, 4), dtype=np.float32), "integer YX"),
    (np.ones((3, 4), dtype=bool), "integer YX"),
    (np.full((3, 4), -1, dtype=np.int32), "non-negative integers"),
])
def test_custom_rejects_invalid_rasters(raster, message):
    stack = np.ones((1, 1, 3, 4), dtype=np.uint16)
    args = {"method": "custom2D", "model": lambda plane: raster}
    with pytest.raises(ValueError, match=message):
        cell_segmentation3D(stack, args, {})


def test_custom_rejects_negative_working_label_that_would_not_be_sampled():
    stack = np.ones((1, 1, 3, 4), dtype=np.uint16)
    operations = check_preprocessing_args([
        {"method": "spatial_resampling", "scope": "plane", "scale": 2}
    ], spatial_shape=(1, 3, 4), segment3D=False)

    def segment(plane):
        raster = np.zeros(plane.shape[-2:], dtype=np.int32)
        raster[0, 0] = -1
        return raster

    with pytest.raises(ValueError, match="non-negative integers"):
        cell_segmentation3D(stack, {"method": "custom2D", "model": segment}, {},
                            preprocessing_args=operations)


@pytest.mark.parametrize("method, expected", [("custom2D", 1), ("stardist2D", 0), ("cellpose2D", 0)])
def test_only_custom_bypasses_the_legacy_intensity_gate(method, expected):
    stack = np.full((1, 1, 6, 8), 100, dtype=np.uint16)
    stack[0, 0, 2, 2] = 1
    raster = np.zeros((6, 8), dtype=np.uint16)
    raster[2, 2] = 7
    if method == "custom2D":
        model = lambda plane: raster
    elif method == "stardist2D":
        model = SimpleNamespace(predict_instances=lambda plane, **kwargs: (raster, {}))
    else:
        model = SimpleNamespace(eval=lambda plane, **kwargs: (raster,))

    _, masks, _ = cell_segmentation3D(stack, {"method": method, "model": model}, {})
    assert len(masks[0]) == expected
    if expected:
        np.testing.assert_array_equal(masks[0][0], [[2, 2]])
