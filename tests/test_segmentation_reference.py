from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch
from weakref import ref

import numpy as np
import pytest
import tifffile
from skimage.filters import gaussian

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.segmentation import _cellpose_masks
from qlivecell.celltrack.core.tools.save_tools import load_CT_info, save_CT_info
from qlivecell.celltrack.core.tools.stack_tools import isotropize_stackRGB
from test_cell_discontinuities import check_caches
from test_mask_first_segmentation import make_tracker


@pytest.mark.parametrize("method,blur", [
    ("stardist2D", None), ("stardist2D", [1., 2.]),
    ("cellpose2D", None), ("cellpose2D", [1., 2.]),
    ("stardist3D", None), ("cellpose3D", None),
])
def test_segmentation_preserves_reference_and_native_results(tmp_path, method, blur):
    stardist = method.startswith("stardist")
    volume = method.endswith("3D")
    if stardist and not volume:
        if find_spec("csbdeep") is None:
            pytest.skip("requires the StarDist adapter dependencies")
        from csbdeep.utils import normalize

    images = np.arange(2 * 2 * 2 * 8 * 11, dtype=np.float32).reshape(2, 2, 2, 8, 11) + 10
    source = tmp_path / "movie.ome.tif"
    tifffile.imwrite(source, images, ome=True, photometric="minisblack", metadata={"axes": "TZCYX"})
    source_bytes = source.read_bytes()

    plane = np.zeros((8, 11), dtype=np.uint16)
    plane[2:5, 2:5] = 5
    plane[3, 3] = 0
    plane[6, 8] = 5
    model_raster = np.stack((plane, plane)) if volume else plane
    expected_raster = model_raster if volume else np.stack((plane > 0, (plane > 0) * 2))

    for mutate in (False, True):
        inputs = []
        filtered = []

        def filter_image(image, **kwargs):
            result = gaussian(image, **kwargs)
            filtered.append(ref(result))
            return result

        def infer(image, axes=None, **kwargs):
            index = len(inputs)
            if volume:
                expected = images[index, :, 1:2] if stardist else images[index]
            else:
                t, z = divmod(index, images.shape[1])
                expected = images[t, z, 1] if stardist else images[t, z]
                if blur is not None:
                    expected = gaussian(expected, sigma=blur[0], truncate=blur[1])
                if stardist:
                    expected = normalize(expected)
            np.testing.assert_array_equal(image, expected)
            assert image.dtype == expected.dtype
            assert not np.shares_memory(image, tracker.hyperstack)
            if method == "cellpose2D" and blur is not None:
                assert filtered[-1]() is image
            inputs.append(ref(image))
            if mutate:
                image -= 5
            return model_raster, {}

        model = SimpleNamespace(predict_instances=infer) if stardist else SimpleNamespace(eval=infer)
        segmentation_args = {"method": method, "model": model, "blur": blur}
        if method == "stardist3D":
            segmentation_args["axes"] = "ZCYX"
        results = tmp_path / str(mutate)
        tracker = cellSegTrack(source, str(results), segmentation_args=segmentation_args,
                               channels=[1], batch_args={"batch_size": 1, "batch_overlap": 0},
                               concatenation3D_args={"do_3Dconcatenation": False})

        with patch("qlivecell.celltrack.core.segmentation.segmentation.skimage.filters.gaussian",
                   side_effect=filter_image):
            tracker.cell_segmentation()
            assert len(inputs) == (2 if volume else 4)
            assert all(image() is None for image in inputs + filtered)
            np.testing.assert_array_equal(tracker.hyperstack, images[1:])
            assert tracker.hyperstack.dtype == images.dtype
            check_caches(tracker.jitcells, images[1:, :, 1], "weighted_centroid")
            for t in range(2):
                np.testing.assert_array_equal(np.load(results / f"{t}.npy"), expected_raster)
            calls = len(inputs), len(filtered)
            tracker.load()
            tracker.set_batch(batch_number=1, force=True, plotting=False)
            assert (len(inputs), len(filtered)) == calls
        np.testing.assert_array_equal(tracker.hyperstack, images[1:])
        assert source.read_bytes() == source_bytes


@pytest.mark.parametrize("method", ["stardist3D", "cellpose3D"])
def test_segmentation_reuses_and_releases_isotropized_volume(tmp_path, method):
    images = np.full((2, 2, 7, 1), 100, dtype=np.float32)
    images[:, 1] = 300
    model_raster = np.zeros((3, 7, 1), dtype=np.uint16)
    model_raster[0, 1] = model_raster[1, 3] = model_raster[2, 5] = 4
    volumes = []

    def resample(*args, **kwargs):
        assert all(volume() is None for volume in volumes)
        working, original_planes = isotropize_stackRGB(*args, **kwargs)
        volumes.append(ref(working))
        assert original_planes == [0, 2]
        return working, original_planes

    def infer(image, **kwargs):
        assert np.shares_memory(image, volumes[-1]())
        assert not np.shares_memory(image, tracker.hyperstack)
        np.testing.assert_array_equal(image[:, 0, 0, 0], [100, 200, 300])
        image.fill(0)
        return model_raster, {}

    model = SimpleNamespace(predict_instances=infer) if method == "stardist3D" else SimpleNamespace(eval=infer)
    source = tmp_path / "movie.tif"
    tifffile.imwrite(source, images, photometric="minisblack", metadata={"axes": "TZYX"})
    tracker = cellSegTrack(source, str(tmp_path / "results"),
                           segmentation_args={"method": method, "model": model,
                                              "make_isotropic": [True, 1.]},
                           calibration={"voxel_size_um": (1.5, 0.5, 0.5)})
    with patch("qlivecell.celltrack.celltrack.isotropize_stackRGB", side_effect=resample):
        tracker.cell_segmentation()

    assert len(volumes) == 2 and all(volume() is None for volume in volumes)
    np.testing.assert_array_equal(tracker.hyperstack[:, :, 0], images[1:])
    for t in range(2):
        np.testing.assert_array_equal(np.load(tmp_path / "results" / f"{t}.npy"), model_raster[[0, 2]])


def test_cellpose_channel_selection_copies_only_when_needed():
    image = np.arange(3 * 8 * 9, dtype=np.float32).reshape(3, 8, 9)
    original = image.copy()
    selected = image[[1, 0]]
    raster = np.zeros((8, 9), dtype=np.uint16)

    def infer(model_image, **kwargs):
        assert model_image is selected
        np.testing.assert_array_equal(model_image, original[[1, 0]])
        model_image.fill(0)
        return raster, {}

    model = SimpleNamespace(eval=infer)
    target = "qlivecell.celltrack.core.segmentation.segmentation."
    with patch(target + "version", return_value="4.2.1.1"), patch(target + "np.take", return_value=selected):
        assert _cellpose_masks(model, image, {"channels": [2, 1]}) is raster
    np.testing.assert_array_equal(image, original)

    def infer_single(model_image, **kwargs):
        assert model_image.shape == (8, 9)
        np.testing.assert_array_equal(model_image, original[1])
        assert not np.shares_memory(model_image, image)
        model_image.fill(0)
        return raster, {}

    model.eval = infer_single
    with patch(target + "version", return_value="3.0.4"):
        assert _cellpose_masks(model, image, {"channels": [2, 0]}) is raster
    np.testing.assert_array_equal(image, original)


def test_mutating_model_preserves_tracks_and_saved_annotations(tmp_path):
    raster = np.zeros((1, 8, 12), dtype=np.uint16)
    raster[0, 2, 2:4] = 1
    raster[0, 4, 5:7] = 2
    raster[0, 6, 8:10] = 3
    images = np.full((3, *raster.shape), 50, dtype=np.float32)
    calls = []

    def infer(image, **kwargs):
        image.fill(0)
        calls.append(True)
        return raster, {}

    tracker = make_tracker(tmp_path, images, "cellpose3D", SimpleNamespace(eval=infer),
                           batch_args={"batch_size": 2, "batch_overlap": 1},
                           tracking_args={"distance_th": 4., "distance_th_units": "px"})
    tracker.run()
    info = load_CT_info(tracker.path_to_save)
    info.apo_cells = [[0, 2]]
    info.mito_cells = [[[0, 0], [1, 1], [2, 1]]]
    info.blocked_cells = [1]
    save_CT_info(info, tracker.path_to_save)
    paths = sorted((tmp_path / "results").glob("*.npy"))
    saved = [path.read_bytes() for path in paths]
    assert len(paths) == 3
    for path in paths:
        np.testing.assert_array_equal(np.load(path), raster)

    tracker.load()
    tracker.set_batch(batch_number=1, force=True, plotting=False)
    assert len(calls) == 3
    assert [path.read_bytes() for path in paths] == saved
    restored = load_CT_info(tracker.path_to_save)
    assert restored.apo_cells == info.apo_cells
    assert restored.mito_cells == info.mito_cells
    assert restored.blocked_cells == info.blocked_cells
