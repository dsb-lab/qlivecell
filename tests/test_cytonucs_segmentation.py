import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack, compute_labels_stack, load_cytonucs_model
from qlivecell.celltrack.core.segmentation.channel_transforms import channel_combination
from qlivecell.celltrack.core.segmentation.segmentation import (
    _cytonucs_masks, cell_segmentation3D, check_segmentation_args, fill_segmentation_args,
)


def model_tuple(ndim=2, channels=3, levels=("nucleus", "cytoplasm")):
    cfg = SimpleNamespace(ndim=ndim, n_image_channels=channels, levels=levels)
    predictor = SimpleNamespace(keras_model=object(), config=cfg)
    return predictor, cfg, {"pair": {}}, {"nms_thresh": .3}


def arguments(ndim=2, **options):
    return dict(method=f"cytonucs{ndim}D", model=model_tuple(ndim), target="nucleus", **options)


def install_prediction(monkeypatch, predict):
    monkeypatch.setitem(sys.modules, "cytonucs_hierarchy", SimpleNamespace(predict_hierarchy=predict))


def assert_mask_mapping(original, saved):
    np.testing.assert_array_equal(original > 0, saved > 0)
    mapping = [np.unique(saved[original == label]) for label in np.unique(original) if label]
    assert all(len(entry) == 1 and entry[0] > 0 for entry in mapping)
    assert len({int(entry[0]) for entry in mapping}) == len(mapping) == len(np.unique(saved[saved > 0]))


@pytest.mark.parametrize("ndim", [2, 3])
def test_recognition_and_default_packing(ndim):
    options = arguments(ndim)
    check_segmentation_args(options)
    common, method = fill_segmentation_args(options)
    assert common["model"] is options["model"]
    assert method == {"target": "nucleus", "channel_packing": None}


@pytest.mark.parametrize("model", [None, object(), (None,), (None, None, {}, {}),
                                    (object(), object(), {}, {})])
def test_invalid_model_tuple(model):
    with pytest.raises(TypeError, match="model tuple"):
        fill_segmentation_args(dict(method="cytonucs2D", model=model, target="nucleus"))


@pytest.mark.parametrize("field,value,error", [
    ("ndim", 3, "dimensionality"), ("ndim", 2.0, "dimensionality"),
    ("n_image_channels", 0, "channel count"), ("n_image_channels", True, "channel count"),
    ("n_image_channels", 3.0, "channel count"), ("levels", None, "available biological layer"),
])
def test_invalid_config(field, value, error):
    options = arguments()
    setattr(options["model"][1], field, value)
    with pytest.raises(ValueError, match=error):
        fill_segmentation_args(options)


@pytest.mark.parametrize("target", [None, "nucleolus", "cells", 1, ["nucleus"]])
def test_unavailable_target(target):
    options = arguments()
    options["target"] = target
    with pytest.raises(ValueError, match="available biological layer"):
        fill_segmentation_args(options)


def test_nucleolus_available_for_three_level_model():
    options = arguments(3)
    options.update(model=model_tuple(3, levels=("nucleolus", "nucleus", "cytoplasm")), target="nucleolus")
    assert fill_segmentation_args(options)[1]["target"] == "nucleolus"


@pytest.mark.parametrize("packing", [[], [0, 1], [0, 1, 2, 3], "012", [[0], 1, 2],
                                      [0, -1, 1], [True, None, 1], [0, 1.0, 2],
                                      np.array([[0, 1, 2]]), np.array(0)])
def test_invalid_packing_structure(packing):
    with pytest.raises(ValueError, match="channel_packing"):
        fill_segmentation_args(arguments(channel_packing=packing))


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("packing,indices", [(None, [2, 0, 1]), ([1, None, 0], [2, 0])])
def test_dispatch_reordered_channels_and_reference_copy(monkeypatch, ndim, packing, indices):
    native = np.arange(2*4*7*9, dtype=np.uint16).reshape(2, 4, 7, 9)
    original = native.copy()
    seen = []
    model = model_tuple(ndim)

    def predict(predictor, cfg, image, *, calibration, thresholds):
        assert predictor is model[0] and cfg is model[1]
        assert calibration is model[2] and thresholds is model[3]
        assert not np.shares_memory(image, native)
        seen.append(image.copy())
        image.fill(0)
        return {"levels": {"nucleus": np.ones(image.shape[:-1], np.uint16)}}

    install_prediction(monkeypatch, predict)
    cell_segmentation3D(native, dict(method=f"cytonucs{ndim}D", model=model),
                        dict(target="nucleus", channel_packing=packing),
                        reference=native, channel_selection=indices)
    expected = np.moveaxis(original[:, indices], 1, -1)
    if packing is not None:
        expected = np.stack((expected[..., 1], np.zeros_like(expected[..., 0]), expected[..., 0]), -1)
    np.testing.assert_array_equal(np.asarray(seen) if ndim == 2 else seen[0], expected)
    np.testing.assert_array_equal(native, original)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("packing", [None, [0, None, 2]])
def test_effective_channel_count_rejected_before_inference(monkeypatch, ndim, packing):
    infer = Mock()
    install_prediction(monkeypatch, infer)
    image = np.zeros((2, 8, 9) if ndim == 2 else (3, 2, 8, 9), np.float32)
    with pytest.raises(ValueError, match="input channels|prepared channel indices"):
        _cytonucs_masks(image, model_tuple(ndim), target="nucleus", channel_packing=packing)
    infer.assert_not_called()


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("packing", [None, [0, None, 0]])
def test_channel_combination_prepared_count(monkeypatch, tmp_path, ndim, packing):
    images = np.arange(2*3*8*10, dtype=np.uint16).reshape(2, 3, 8, 10)
    path = tmp_path / "source.ome.tif"
    tifffile.imwrite(path, images, ome=True, photometric="minisblack", metadata={"axes": "ZCYX"})
    expected = np.stack([channel_combination(plane[[2, 0]], [3, 2]) for plane in images])
    seen = []

    def predict(predictor, cfg, image, **kwargs):
        seen.append(image.copy())
        return {"levels": {"nucleus": np.ones(image.shape[:-1], dtype=np.uint16)}}

    install_prediction(monkeypatch, predict)
    model = model_tuple(ndim, channels=1 if packing is None else 3)
    ct = cellSegTrack(path, str(tmp_path / "results"), analysis_channel=1,
                      segmentation_args=dict(method=f"cytonucs{ndim}D", model=model, target="nucleus",
                                             input_channels=[2, 0], channel_packing=packing),
                      preprocessing_args=[dict(method="channel_combination", scope="plane", weights=[3, 2])],
                      concatenation3D_args=dict(do_3Dconcatenation=False))
    ct.segment()
    expected = np.moveaxis(expected, 1, -1)
    if packing is not None:
        expected = np.concatenate((expected, np.zeros_like(expected), expected), -1)
    np.testing.assert_array_equal(np.asarray(seen) if ndim == 2 else seen[0], expected)
    np.testing.assert_array_equal(ct.hyperstack[0], images)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("kind", ["shape", "float", "bool", "negative"])
def test_invalid_native_raster(monkeypatch, ndim, kind):
    stack = np.ones((2, 3, 7, 9), np.uint16)
    shape = stack.shape[-2:] if ndim == 2 else (2, *stack.shape[-2:])
    bad = {"shape": np.ones((1,), np.uint16), "float": np.ones(shape, np.float32),
           "bool": np.ones(shape, bool), "negative": -np.ones(shape, np.int32)}[kind]
    install_prediction(monkeypatch, lambda *a, **k: {"levels": {"nucleus": bad}})
    with pytest.raises(ValueError, match="matching|integer|non-negative"):
        cell_segmentation3D(stack, dict(method=f"cytonucs{ndim}D", model=model_tuple(ndim)),
                           dict(target="nucleus"))


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("spatial", [False, True])
def test_native_masks_saved_reopened_and_volume_identities(monkeypatch, tmp_path, ndim, spatial):
    images = np.full((3, 4, 8, 10), 50, np.uint16)
    path = tmp_path / "source.ome.tif"
    tifffile.imwrite(path, images, ome=True, photometric="minisblack", metadata={"axes": "ZCYX"})
    raster = np.zeros((3, 8, 10), np.uint16)
    raster[[0, 2], 1:5, 1:5] = 7
    raster[[0, 2], 2, 2] = 0  # hole
    raster[[0, 2], 6, 8] = 7  # disconnected piece of the same instance
    raster[1, 4:6, 6:8] = 18
    calls = []

    def predict(predictor, cfg, image, **kwargs):
        data = raster[len(calls)] if ndim == 2 else raster
        calls.append(image.shape)
        if spatial:
            data = np.repeat(np.repeat(data, 2, axis=-2), 2, axis=-1)
        assert data.shape == image.shape[:-1]
        return {"levels": {"nucleus": data}}

    install_prediction(monkeypatch, predict)
    result = tmp_path / "results"
    ct = cellSegTrack(path, str(result), analysis_channel=1,
                      segmentation_args=dict(method=f"cytonucs{ndim}D", model=model_tuple(ndim),
                                             target="nucleus", input_channels=[2, 0], channel_packing=[0, None, 1]),
                      preprocessing_args=([dict(method="spatial_resampling", scope="plane", scale=2)] if spatial else []),
                      concatenation3D_args=dict(do_3Dconcatenation=False))
    ct.segment()
    assert len(calls) == (3 if ndim == 2 else 1)
    saved = np.load(result / "0.npy")
    if ndim == 2:
        for original, stored in zip(raster, saved):
            assert_mask_mapping(original, stored)
        assert len(np.unique(saved[saved > 0])) == 3
    else:
        assert_mask_mapping(raster, saved)
        assert saved[0, 1, 1] == saved[2, 1, 1] != saved[1, 4, 6]
    monkeypatch.setitem(sys.modules, "cytonucs_hierarchy", None)
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    reopened = cellSegTrack(path, str(result))
    reopened.load()
    restored = compute_labels_stack(np.zeros((1, *saved.shape), np.uint16), reopened.jitcells)[0]
    assert_mask_mapping(saved, restored)
    np.testing.assert_array_equal(reopened.hyperstack[0], images)
    assert reopened._seg_args["model"] is None
    assert reopened.analysis_channel == 1


@pytest.mark.parametrize("concatenate,expected", [(False, 3), (True, 1)])
def test_optional_cross_z_concatenation(monkeypatch, tmp_path, concatenate, expected):
    image = np.ones((3, 3, 8, 10), np.uint16)
    source = tmp_path / "source.ome.tif"
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "ZCYX"})
    raster = np.zeros((8, 10), np.uint16)
    raster[2:6, 3:7] = 7
    install_prediction(monkeypatch, lambda *a, **k: {"levels": {"nucleus": raster}})
    ct = cellSegTrack(source, str(tmp_path / "results"), analysis_channel=0,
                      segmentation_args=dict(method="cytonucs2D", model=model_tuple(), target="nucleus",
                                             input_channels=[0, 1, 2]),
                      concatenation3D_args=dict(do_3Dconcatenation=concatenate, distance_th=4,
                                                distance_th_units="px"))
    ct.segment()
    saved = np.load(tmp_path / "results" / "0.npy")
    np.testing.assert_array_equal(saved > 0, np.broadcast_to(raster > 0, saved.shape))
    assert len(np.unique(saved[saved > 0])) == expected


def test_lazy_optional_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "cytonucs_config", None)
    monkeypatch.setitem(sys.modules, "cytonucs_hierarchy", None)
    with pytest.raises(ImportError, match="upstream source on PYTHONPATH"):
        load_cytonucs_model("unused", "unused")
    with pytest.raises(ImportError, match="upstream source on PYTHONPATH"):
        _cytonucs_masks(np.zeros((3, 8, 10)), model_tuple(), target="nucleus")


def test_initializer_reuses_upstream_and_releases_workdir(monkeypatch, tmp_path):
    config_path, weights_path = tmp_path / "config.json", tmp_path / "weights.h5"
    config_path.touch()
    weights_path.touch()
    model = model_tuple()
    predictor, cfg, calibration, _ = model
    raw = {"mode": "train", "inference": {"prob_thresh_nucleus": .4,
           "prob_thresh_cytoplasm": .65, "nms_thresh": .3}, "output": {}}
    read_config = Mock(return_value=raw)
    from_dict = Mock(return_value=cfg)
    build = Mock(return_value=predictor)
    predictor.load_weights = Mock()
    read_calibration = Mock(return_value=calibration)
    predict = Mock(return_value={"levels": {"nucleus": np.zeros((8, 10), np.uint16)}})
    monkeypatch.setitem(sys.modules, "cytonucs_config", SimpleNamespace(
        read_config=read_config, CytoNucsConfig=SimpleNamespace(from_dict=from_dict)))
    monkeypatch.setitem(sys.modules, "cytonucs_model", SimpleNamespace(build_cytonucs_model=build))
    monkeypatch.setitem(sys.modules, "cytonucs_hierarchy", SimpleNamespace(
        read_calibration=read_calibration, predict_hierarchy=predict))
    loaded = load_cytonucs_model(config_path, weights_path)
    read_config.assert_called_once_with(str(config_path), str(weights_path))
    predictor.load_weights.assert_called_once_with(str(weights_path))
    read_calibration.assert_called_once_with(str(weights_path))
    assert raw["mode"] == "inference" and raw["inference"]["checkpoint_path"] == str(weights_path)
    assert not Path(build.call_args.kwargs["basedir"]).exists()
    assert loaded[:3] == model[:3]
    assert loaded[3] == {"prob_thresh_nucleus": .4, "prob_thresh_cytoplasm": .65, "nms_thresh": .3}
    for _ in range(2):
        _cytonucs_masks(np.zeros((3, 8, 10), np.uint16), loaded, target="nucleus")
    assert predict.call_count == 2


@pytest.mark.parametrize("ndim", [2, 3])
def test_contiguous_reference_view_protected(monkeypatch, ndim):
    reference = np.arange(2*4*7*9, dtype=np.uint16).reshape(2, 4, 7, 9)
    original = reference.copy()
    selected = reference[:, :3]
    seen = []

    def predict(predictor, cfg, image, **kwargs):
        assert not np.shares_memory(image, reference)
        seen.append(image.copy())
        image.fill(0)
        return {"levels": {"nucleus": np.ones(image.shape[:-1], np.uint16)}}

    install_prediction(monkeypatch, predict)
    cell_segmentation3D(selected, dict(method=f"cytonucs{ndim}D", model=model_tuple(ndim)),
                        dict(target="nucleus"), reference=reference)
    expected = np.moveaxis(original[:, :3], 1, -1)
    np.testing.assert_array_equal(np.asarray(seen) if ndim == 2 else seen[0], expected)
    np.testing.assert_array_equal(reference, original)


@pytest.mark.parametrize("ndim", [2, 3])
def test_packing_cannot_index_channel_removed_by_preprocessing(monkeypatch, tmp_path, ndim):
    source = tmp_path / "source.ome.tif"
    tifffile.imwrite(source, np.ones((2, 3, 8, 10), np.uint16), ome=True,
                     photometric="minisblack", metadata={"axes": "ZCYX"})
    infer = Mock()
    install_prediction(monkeypatch, infer)
    ct = cellSegTrack(source, str(tmp_path / "results"), analysis_channel=1,
                      segmentation_args=dict(method=f"cytonucs{ndim}D", model=model_tuple(ndim),
                                             target="nucleus", input_channels=[2, 0], channel_packing=[0, None, 1]),
                      preprocessing_args=[dict(method="channel_combination", scope="plane", weights=[1, 1])],
                      concatenation3D_args=dict(do_3Dconcatenation=False))
    with pytest.raises(ValueError, match="prepared channel indices"):
        ct.segment()
    infer.assert_not_called()


def test_direct_volume_spatial_restoration_including_z(monkeypatch, tmp_path):
    source = tmp_path / "source.ome.tif"
    tifffile.imwrite(source, np.ones((3, 3, 8, 10), np.uint16), ome=True,
                     photometric="minisblack", metadata={"axes": "ZCYX"})
    native = np.zeros((3, 8, 10), np.uint16)
    native[[0, 2], 2:6, 3:7] = 9
    native[1, 1:3, 1:3] = 13
    working = np.repeat(np.repeat(np.repeat(native, 2, axis=0), 2, axis=1), 2, axis=2)

    def predict(predictor, cfg, image, **kwargs):
        assert image.shape == (*working.shape, 3)
        return {"levels": {"nucleus": working}}

    install_prediction(monkeypatch, predict)
    ct = cellSegTrack(source, str(tmp_path / "results"), analysis_channel=0,
                      segmentation_args=dict(method="cytonucs3D", model=model_tuple(3), target="nucleus",
                                             input_channels=[0, 1, 2]),
                      preprocessing_args=[dict(method="spatial_resampling", scope="volume", scale=2)])
    ct.segment()
    assert_mask_mapping(native, np.load(tmp_path / "results" / "0.npy"))
