import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.preprocessing import check_preprocessing_args
from qlivecell.celltrack.core.segmentation.segmentation import (
    cell_segmentation3D, check_segmentation_args, fill_segmentation_args,
)
from qlivecell.celltrack.core.segmentation.spatial_resampling import resample_image


torch = pytest.importorskip("torch")


def settings(**kwargs):
    return dict({"method": "cellseg3D", "model": torch.nn.Conv3d(1, 1, 1), "input_channels": [0]}, **kwargs)


def upstream(infer, watershed, normalize=None, remap=None):
    return patch.dict(sys.modules, {
        "monai.inferers": SimpleNamespace(sliding_window_inference=infer),
        "napari_cellseg3d.code_models.workers_utils": SimpleNamespace(
            QuantileNormalization=lambda: normalize or (lambda tile: tile),
            RemapTensor=lambda **kwargs: remap or (lambda scores: scores)),
        "napari_cellseg3d.code_models.instance_segmentation": SimpleNamespace(binary_watershed=watershed),
    })


def test_cellseg3d_resolves_defaults():
    options = settings()
    check_segmentation_args(options)
    args, kwargs = fill_segmentation_args(options)
    assert args["model"] is options["model"]
    assert kwargs == dict(roi_size=(64, 64, 64), overlap=.25, sigma_scale=.01, normalise=True,
                          thres_objects=.3, thres_seeding=.9, thres_small=10, rem_seed_thres=3)


@pytest.mark.parametrize("options, match", [({}, "no model"), ({"model": lambda x: x}, "preloaded"),
    ({"normalise": 1}, "normalise"), ({"pixel_size": 1}, "not a correct argument")])
def test_cellseg3d_rejects_bad_configuration(options, match):
    configuration = settings(**options) if options else {"method": "cellseg3D"}
    with pytest.raises(Exception, match=match):
        check_segmentation_args(configuration)
        fill_segmentation_args(configuration)


@pytest.mark.parametrize("normalise", [True, False])
def test_cellseg3d_remaps_each_tile_and_reconstructs_once(normalise):
    stack = np.arange(60, dtype=np.uint16).reshape(2, 1, 5, 6)
    original = stack.copy()
    model = settings()["model"]
    model.train()
    model.weight.data.fill_(2)
    model.bias.data.zero_()
    options = settings(model=model, normalise=normalise, roi_size=(4, 5, 6), overlap=.4, sigma_scale=.02,
                       thres_objects=.2, thres_seeding=.8, thres_small=5, rem_seed_thres=2)
    args, kwargs = fill_segmentation_args(options)
    before = kwargs.copy()
    normalize = Mock(side_effect=lambda tile: tile + 2)
    remap = Mock(side_effect=lambda scores: (scores - 2) / 5)

    def infer(volume, *, predictor, **arguments):
        assert arguments == dict(roi_size=(4, 5, 6), sw_batch_size=1, sw_device=torch.device("cpu"),
                                 device="cpu", overlap=.4, mode="gaussian", sigma_scale=.02)
        assert volume.shape == (1, 1, 2, 5, 6) and volume.dtype == torch.float32
        np.testing.assert_array_equal(volume.numpy()[0, 0], original[:, 0])
        assert torch.is_inference_mode_enabled() and not model.training
        first, second = predictor(volume), predictor(volume + 5)
        volume.zero_()
        return (first + second) / 2

    def watershed(scores, **arguments):
        assert arguments == dict(thres_objects=.2, thres_seeding=.8, thres_small=5, rem_seed_thres=2)
        expected = (2 * original[:, 0] + (4 if normalise else 0) + 3) / 5
        np.testing.assert_allclose(scores, expected, rtol=1e-6)
        return np.zeros(scores.shape, dtype=np.int64)

    reconstruct = Mock(side_effect=watershed)
    with upstream(infer, reconstruct, normalize, remap):
        assert cell_segmentation3D(stack, args, kwargs) == ([[], []], [[], []], [[], []])
    assert normalize.call_count == (2 if normalise else 0) and remap.call_count == 2
    reconstruct.assert_called_once()
    assert kwargs == before and options["model"] is model
    np.testing.assert_array_equal(stack, original)


@pytest.mark.parametrize("shape", [(1, 1, 5, 6), (2, 2, 5, 6), (2, 1, 1, 6), (2, 1, 5, 1)])
def test_cellseg3d_rejects_unsupported_prepared_axes(shape):
    args, kwargs = fill_segmentation_args(settings())
    with pytest.raises(ValueError, match="one prepared channel"):
        cell_segmentation3D(np.ones(shape), args, kwargs)


@pytest.mark.parametrize("prediction, message", [
    (lambda x: (x, x), "one foreground score"), (lambda x: x[:, :, :-1], "one foreground score"),
    (lambda x: x.repeat(1, 2, 1, 1, 1), "one foreground score"),
    (lambda x: x * torch.nan, "nonfinite"), (lambda x: x * torch.inf, "nonfinite"),
    (lambda x: x * 0, "nonfinite"),
])
def test_cellseg3d_rejects_invalid_scores(prediction, message):
    model = settings()["model"]
    args, kwargs = fill_segmentation_args(settings(model=model))
    segment = Mock()
    def remap(scores):
        return (scores - scores.min()) / (scores.max() - scores.min())
    with patch.object(model, "forward", side_effect=prediction), upstream(
        lambda volume, predictor, **kwargs: predictor(volume), segment, remap=remap,
    ), pytest.raises(ValueError, match=message):
        cell_segmentation3D(np.ones((2, 1, 5, 6)), args, kwargs)
    segment.assert_not_called()


@pytest.mark.parametrize("scope, working_shape", [("plane", (3, 10, 12)), ("volume", (6, 10, 12))])
def test_cellseg3d_transforms_selected_channels_and_restores_native_grid(scope, working_shape):
    stack = np.arange(270, dtype=np.uint16).reshape(3, 3, 5, 6)
    original = stack.copy()
    operations = check_preprocessing_args([
        dict(method="channel_combination", scope="plane", weights=[2, .5]),
        dict(method="spatial_resampling", scope=scope, scale=2),
    ], spatial_shape=(3, 5, 6), input_channels=[2, 0], channel_count=3, segment3D=True)
    prepared = resample_image((2. * stack[:, 2] + .5 * stack[:, 0])[:, None], working_shape)
    args, kwargs = fill_segmentation_args(settings(input_channels=[2, 0]))
    native = np.zeros((3, 5, 6), dtype=np.int32)
    native[[0, 2], 1:4, 1:5] = 7
    native[2, 2, 2] = 0
    native[2, 4, 5] = 7
    native[1, 3, 4] = 65_535
    working = np.repeat(np.repeat(native, 2, axis=1), 2, axis=2)
    if scope == "volume":
        working = np.repeat(working, 2, axis=0)

    def infer(volume, **kwargs):
        np.testing.assert_array_equal(volume.numpy()[0, 0], prepared[:, 0])
        return volume

    with upstream(infer, Mock(return_value=working)), patch(
        "qlivecell.celltrack.core.segmentation.segmentation.resample_image", wraps=resample_image,
    ) as resample:
        _, masks, labels = cell_segmentation3D(stack, args, kwargs, channel_selection=[2, 0],
                                               analysis_channel=1, preprocessing_args=operations)
    resample.assert_called_once()
    assert labels == [[6], [65_534], [6]]
    for z, (mask,) in enumerate(masks):
        np.testing.assert_array_equal(mask, np.argwhere(native[z] > 0)[:, ::-1])
    np.testing.assert_array_equal(stack, original)


@pytest.mark.parametrize("raster, message", [(np.zeros((2, 6, 5), dtype=np.int64), "matching ZYX"),
    (np.zeros((2, 5, 6), dtype=bool), "integer ZYX"), (np.zeros((2, 5, 6)), "integer ZYX"),
    (np.full((2, 5, 6), -1), "non-negative integers"), (np.full((2, 5, 6), 65_536), "capacity")])
def test_cellseg3d_rejects_invalid_instance_raster(raster, message):
    args, kwargs = fill_segmentation_args(settings())
    with upstream(lambda volume, **kwargs: volume, Mock(return_value=raster)), pytest.raises(
        (ValueError, OverflowError), match=message,
    ):
        cell_segmentation3D(np.ones((2, 1, 5, 6)), args, kwargs)


def test_cellseg3d_rejects_unsampled_negative_instance_label():
    args, kwargs = fill_segmentation_args(settings())
    operations = check_preprocessing_args([dict(method="spatial_resampling", scope="volume", scale=2)],
                                          spatial_shape=(2, 5, 6), segment3D=True)
    working = np.zeros((4, 10, 12), dtype=np.int32)
    working[0, 0, 0] = -1
    with upstream(lambda volume, **kwargs: volume, Mock(return_value=working)), pytest.raises(ValueError, match="non-negative"):
        cell_segmentation3D(np.ones((2, 1, 5, 6)), args, kwargs, preprocessing_args=operations)


def test_cellseg3d_tracks_and_reopens_without_optional_packages(tmp_path):
    source = tmp_path / "source.ome.tif"
    image = np.full((3, 3, 10, 11), 100, dtype=np.uint16)
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "TZYX"})
    source_bytes = source.read_bytes()
    first = np.zeros((3, 10, 11), dtype=np.int64)
    first[[0, 2], 2:5, 2:5] = 7
    first[2, 3, 3] = 0
    first[2, 5, 6] = 7
    expected = [np.roll(first, t, axis=2) for t in range(3)]
    results = tmp_path / "results"
    with upstream(lambda volume, **kwargs: volume, Mock(side_effect=expected)):
        tracker = cellSegTrack(source, str(results), segmentation_args=settings(),
                               tracking_args=dict(method="hungarian", distance_units="px", z_th_units="planes"))
        tracker.run()
    label = np.load(results / "0.npy").max()
    assert label > 0
    for t, raster in enumerate(expected):
        np.testing.assert_array_equal(np.load(results / f"{t}.npy"), np.where(raster > 0, label, 0))
    assert source.read_bytes() == source_bytes

    subprocess.run([sys.executable, "-B", "-c", """
import sys
from pathlib import Path
import numpy as np
sys.modules['napari_cellseg3d'] = sys.modules['monai'] = None
from qlivecell import cellSegTrack
source, results = sys.argv[1:]
reopened = cellSegTrack(Path(source), results)
reopened.load()
assert reopened._seg_args['model'] is None
cell, = reopened.jitcells
assert list(cell.times) == [0, 1, 2]
for t in range(3):
    assert list(cell.zs[t]) == [0, 2]
    expected = np.load(Path(results) / f'{t}.npy')
    for z, mask in zip(cell.zs[t], cell.masks[t]):
        np.testing.assert_array_equal(mask, np.argwhere(expected[z] > 0)[:, ::-1])
""", str(source), str(results)], check=True)


def test_cellseg3d_passes_independent_preprocessed_float32_signal_without_copying():
    stack = np.arange(60, dtype=np.float32).reshape(2, 1, 5, 6)
    original = stack.copy()
    prepared = np.ascontiguousarray(stack + 1)
    args, kwargs = fill_segmentation_args(settings())

    def infer(volume, **kwargs):
        assert np.shares_memory(volume.numpy(), prepared)
        return volume

    segment = Mock(return_value=np.zeros((2, 5, 6), dtype=np.int64))
    with upstream(infer, segment), patch(
        "qlivecell.celltrack.core.segmentation.segmentation.preprocess_image", return_value=prepared,
    ):
        cell_segmentation3D(stack, args, kwargs)
    np.testing.assert_array_equal(stack, original)


def test_cellseg3d_uses_achieved_isotropic_grid_without_passing_spacing():
    stack = np.arange(3 * 5 * 7, dtype=np.float32).reshape(3, 1, 5, 7)
    spacing = (2., .7, .7)
    preprocessing = check_preprocessing_args([
        dict(method="isotropization", scope="volume", target_spacing_um=1.),
    ], spatial_shape=(3, 5, 7), voxel_size=spacing, segment3D=True)
    args, kwargs = fill_segmentation_args(settings())

    def infer(volume, **kwargs):
        assert volume.shape == (1, 1, 6, 4, 5) and "spacing" not in kwargs
        return volume

    segment = Mock(return_value=np.zeros((6, 4, 5), dtype=np.int64))
    with upstream(infer, segment):
        output = cell_segmentation3D(stack, args, kwargs, voxel_size=spacing, preprocessing_args=preprocessing)
    assert output == ([[], [], []], [[], [], []], [[], [], []])
    assert "spacing" not in segment.call_args.kwargs
