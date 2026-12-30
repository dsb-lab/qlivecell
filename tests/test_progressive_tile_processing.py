"""Directed lifecycle and failure checks for progressive external tiling."""

from weakref import ref

import numpy as np
import pytest

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation import external_tiling, segmentation, tile_stitching
from qlivecell.celltrack.core.segmentation.tiling import _iter_fixed_tiles
from test_segmentation_workflow import acquisition


def settings(core, halo):
    return dict(core_shape=core, halo=halo, overlap_threshold=.2,
                min_intersection=1, ambiguity_margin=0.)


@pytest.mark.parametrize("shape, core, halo", [
    ((2, 15), (2, 3), (0, 0)),
    ((2, 15), (2, 3), (0, 1)),
    ((2, 15), (2, 3), (0, 4)),
    ((4, 6, 9), (2, 3, 3), (1, 1, 2)),
    ((4, 6, 9), (4, 3, 3), (0, 9, 12)),
    ((1, 2, 4), (2, 3, 9), (0, 0, 0)),
])
def test_prediction_release_matches_remaining_overlaps(shape, core, halo, monkeypatch):
    geometry = list(_iter_fixed_tiles(shape, core, halo))
    image = np.zeros((1, *shape) if len(shape) == 2 else (shape[0], 1, *shape[1:]), dtype=np.uint16)
    captured = []
    calls = []
    copy_prediction = external_tiling._predict_tile
    merge = tile_stitching._merge_tile_links

    # Use direct acquired-coordinate occupancy for checking future intersections.
    coordinates = []
    for read, _, _ in geometry:
        mask = np.zeros(shape, bool)
        mask[read] = True
        coordinates.append(mask)

    def evaluate(patch):
        j = len(calls)
        alive = [i for i, weak in enumerate(captured) if weak() is not None]
        expected = [i for i in range(j) if any(np.any(coordinates[i] & coordinates[k])
                                              for k in range(j, len(geometry)))]
        assert alive == expected
        calls.append(patch.shape)
        patch.fill(j + 1)
        return patch[0] if len(shape) == 2 else patch[:, 0]

    def observe(*args):
        prediction = copy_prediction(*args)
        captured.append(ref(prediction))
        return prediction

    def finish(*args):
        assert all(weak() is None for weak in captured)
        merge(*args)

    monkeypatch.setattr(external_tiling, "_predict_tile", observe)
    monkeypatch.setattr(tile_stitching, "_merge_tile_links", finish)
    raster = segmentation._predict_stitched(image, evaluate, shape, settings(core, halo))
    assert len(calls) == len(geometry) and raster.dtype == np.uint32
    assert np.all(raster > 0) and not image.any()
    if any(halo):
        np.testing.assert_array_equal(raster, np.ones(shape, np.uint32))
    else:
        expected = np.empty(shape, np.uint32)
        for i, (_, owner, _) in enumerate(geometry, 1):
            expected[owner] = i
        np.testing.assert_array_equal(raster, expected)


def test_progressive_stitching_preserves_stable_copies_of_reused_outputs():
    image = np.ones((1, 3, 12), dtype=np.uint16)
    buffer = np.empty(image.shape[-2:], dtype=np.uint64)
    calls = []

    def evaluate(patch):
        i = len(calls)
        calls.append(patch.shape)
        buffer.fill(2**64 - 1 - i)
        buffer[0, 3 * i] = 0
        return buffer

    result = segmentation._predict_stitched(image, evaluate, (3, 12), settings((3, 3), (0, 15)))
    expected = np.ones((3, 12), np.uint32)
    expected[0, ::3] = 0
    np.testing.assert_array_equal(result, expected, strict=True)


@pytest.mark.parametrize("method, core, halo", [
    ("custom2D", (10, 12), (3, 4)), ("custom3D", (2, 10, 12), (1, 3, 4)),
])
@pytest.mark.parametrize("malformed", [False, True])
def test_failed_tile_does_not_publish_provisional_results(tmp_path, method, core, halo, malformed):
    source, files, _, batch, _ = acquisition(tmp_path, directory=True, times=1, slices=3)
    original = {file: file.read_bytes() for file in files}
    calls = []

    def evaluate(patch):
        calls.append(patch.shape)
        labels = (patch[0] > 850) if method == "custom2D" else (patch[:, 0] > 850)
        if len(calls) == 2:
            if malformed:
                return np.ma.array(labels, mask=False)
            raise RuntimeError("predictor stopped")
        return labels.astype(np.uint32)

    destination = tmp_path / "results"
    tracker = cellSegTrack(source, str(destination), batch_args=batch, analysis_channel=2,
                           calibration={"voxel_size_um": (1.8, .6, .9)},
                           segmentation_args=dict(method=method, model=evaluate, input_channels=[2]),
                           tiling_args=settings(core, halo))
    with pytest.raises(TypeError if malformed else RuntimeError, match="without masks|predictor stopped"):
        tracker.segment()
    assert len(calls) == 2
    assert not list(destination.glob("*.npy")) and not (destination / "metadata.json").exists()
    assert original == {file: file.read_bytes() for file in files}


@pytest.mark.parametrize("count", [0, 2])
def test_planned_path_rejects_mismatched_prediction_counts(count):
    shape = (2, 3)
    regions = list(_iter_fixed_tiles(shape, shape, (0, 0)))
    raster = np.zeros(shape, dtype=np.uint16)
    with pytest.raises(ValueError, match="one prediction"):
        tile_stitching._stitch_tile_instances(shape, iter([raster] * count), regions=regions,
                                              overlap_threshold=.25, min_intersection=1,
                                              ambiguity_margin=0.)
