"""Public and persistence parity for a named singleton segmentation source."""
from pathlib import Path

import inspect
import pickle
from io import BytesIO
from threading import Lock

import numpy as np
import pytest
import tifffile
from scipy import ndimage as ndi

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.dataclasses import construct_Cell_from_jitCell


class Predictor:
    def __init__(self, volumetric, reverse_labels):
        self.volumetric = volumetric
        self.reverse_labels = reverse_labels
        self.lock = Lock()
        self.inputs = []

    def __deepcopy__(self, memo):
        raise AssertionError("qlivecell must preserve the callable by reference.")

    def __call__(self, image, *, threshold, sent):
        assert sent is self.lock
        self.inputs.append(image.copy())
        signal = image[:, 0] if self.volumetric else image[0]
        labels, _ = ndi.label(signal > threshold)
        labels = labels.astype(np.int32)
        ids = np.array([0, 7, 81], dtype=np.int32)
        if self.reverse_labels and len(self.inputs) % 2 == 0:
            ids = ids[[0, 2, 1]]
        output = ids[labels]
        image.fill(0)
        return output


def acquisition(folder, directory=False, times=3, slices=3):
    images = np.zeros((times, slices, 4, 25, 39), dtype=np.uint16)
    for t in range(times):
        images[t, :, 0] = 15
        images[t, :, 0, 4:13, 3+t:12+t] = 2400
        images[t, :, 0, 6:8, 6+t:8+t] = 15
        images[t, :, 0, 15:22, 24-t:31-t] = 1800
        images[t, :, 1] = 10 + np.arange(39, dtype=np.uint16)
        images[t, :, 2] = 115
        images[t, :, 2, 4:13, 3+t:12+t] = 2800
        images[t, :, 2, 6:8, 6+t:8+t] = 115
        images[t, :, 2, 15:22, 24-t:31-t] = 1900
        images[t, :, 3] = 40 + 20*t
    batch = {"batch_size": 2, "batch_overlap": 1}
    if not directory:
        path = folder / "movie.ome.tif"
        tifffile.imwrite(path, images, ome=True, photometric="minisblack", metadata={"axes": "TZCYX"})
        return path, [path], list(range(times)), batch, images
    path = folder / "acquisition"
    path.mkdir()
    batch["name_format"] = "t{:02d}"
    indices = list(range(7, 7 + times))
    files = []
    for frame, index in zip(images, indices):
        name = path / f"t{index:02}.ome.tif"
        tifffile.imwrite(name, frame, ome=True, photometric="minisblack", metadata={"axes": "ZCYX"})
        files.append(name)
    return path, files, indices, batch, images


def cell_bytes(tracker):
    return pickle.dumps([construct_Cell_from_jitCell(cell) for cell in tracker.jitcells], protocol=5)


def result_bytes(destination):
    return {str(path.relative_to(destination)): path.read_bytes()
            for path in sorted(destination.rglob("*")) if path.is_file()}


@pytest.mark.parametrize("layout", ["movie", "directory"])
@pytest.mark.parametrize("workflow", ["plane", "temporal", "volume"])
@pytest.mark.parametrize("tracking", ["greedy", "hungarian"])
def test_singleton_matches_dictionary_end_to_end(tmp_path, capsys, layout, workflow, tracking):
    path, files, indices, batch, images = acquisition(tmp_path, directory=layout == "directory")
    source_bytes = {file: file.read_bytes() for file in files}
    ordinary, named = tmp_path / "ordinary", tmp_path / "named"
    observed = {}
    for mode, destination in (("dictionary", ordinary), ("singleton", named)):
        volume = workflow == "volume"
        predictor = Predictor(volumetric=volume, reverse_labels=volume)
        options = dict(method="custom3D" if volume else "custom2D", model=predictor,
                       input_channels=[2, 0, 2] if workflow != "plane" else [0],
                       threshold=850, sent=predictor.lock, compute_center_method="centroid")
        if volume:
            preprocess = [dict(method="gaussian", scope="volume", sigma=.55, sigma_units="px"),
                          dict(method="spatial_resampling", scope="volume", scale=2)]
            # Legacy direct 3D ignores concatenation settings. Singleton delegates identically.
            cross_z = {"unused_for_native_3D": "left for legacy validation"}
        elif workflow == "temporal":
            preprocess = [dict(method="background_subtraction", scope="plane", target_channels=[2],
                               source_channels=[3], percentile=25, times=[0, 2])]
            cross_z = {"distance_th_units": "um", "distance_th": 2.}
        else:
            preprocess = [dict(method="spatial_resampling", scope="plane", scale=2)]
            cross_z = {"distance_th_units": "um", "distance_th": 3.}

        if mode == "dictionary":
            configuration = dict(segmentation_args=options, preprocessing_args=preprocess,
                                 concatenation3D_args=cross_z)
        else:
            entry = dict(options, name="named predictor", preprocessing_args=preprocess,
                         concatenation3D_args=cross_z)
            configuration = dict(segmentation_args=[entry], combined_segmentation_args=[])
        kwargs = dict(batch_args=batch, analysis_channel=1, calibration={"voxel_size_um": [1.8, .6, .9]})
        tracker = cellSegTrack(path, str(destination), **kwargs, **configuration,
                               tracking_args={"method": tracking,
                                              ("distance_th_units" if tracking == "greedy" else "distance_units"): "px",
                                              "z_th_units": "planes", "z_th": 2})
        assert tracker._seg_args["model"] is predictor
        assert tracker._seg_method_args["sent"] is predictor.lock
        tracker.segment()
        stdout = capsys.readouterr().out.replace(str(destination), "RESULTS")
        segmented = result_bytes(destination)
        state = cell_bytes(tracker)
        np.testing.assert_array_equal(tracker.hyperstack, images[-1:])
        assert len(predictor.inputs) == (3 if volume else 9)
        if volume:
            assert predictor.inputs[0].shape == (6, 3, 50, 78)
        elif workflow == "plane":
            assert predictor.inputs[0].shape == (1, 50, 78)
        else:
            np.testing.assert_array_equal(predictor.inputs[0][0], images[0, 0, 2] - 50)
            np.testing.assert_array_equal(predictor.inputs[0][1], images[0, 0, 0])
        if workflow != "plane":
            np.testing.assert_array_equal(predictor.inputs[0][:, 0] if volume else predictor.inputs[0][0],
                                          predictor.inputs[0][:, 2] if volume else predictor.inputs[0][2])
        assert all(np.count_nonzero(np.load(destination / f"{index}.npy")) > 0 for index in indices)
        assert tracker.metadata.args["seg_args"]["compute_center_method"] == "centroid"
        assert tracker.metadata.args["seg_args"]["model"] is None
        tracker.track()
        destination = Path(tracker.path_to_save)
        tracker.load()
        tracked = result_bytes(destination)
        assert tracker._seg_args["model"] is predictor
        for t, index in enumerate(indices):
            current = np.load(destination / f"{index}.npy")
            original_labels = np.load(BytesIO(segmented[f"{index}.npy"]))
            np.testing.assert_array_equal(current > 0, original_labels > 0)
            assert len(np.unique(current)) == 3
            if volume:
                assert set(np.unique(original_labels)) == {0, 7, 81}
                native_pair = (7, 81) if t % 2 == 0 else (81, 7)
                assert (original_labels[0, 5, 5 + t], original_labels[0, 17, 26 - t]) == native_pair
        reopened = cellSegTrack(path, str(destination), batch_args=batch)
        reopened.load()
        assert reopened._seg_args["model"] is None
        assert reopened.analysis_channel == 1
        assert reopened._seg_args["compute_center_method"] == "centroid"
        assert list(reopened.source_indices) == indices
        assert cell_bytes(reopened) == cell_bytes(tracker)
        if layout == "directory":
            reopened.set_batch(batch_number=reopened.batch_max, plotting=False)
            tracker.set_batch(batch_number=tracker.batch_max, plotting=False)
            assert cell_bytes(reopened) == cell_bytes(tracker)
        if mode == "singleton":
            assert entry["model"] is predictor and entry["sent"] is predictor.lock
            assert entry["preprocessing_args"] is preprocess and entry["concatenation3D_args"] is cross_z
            assert entry["name"] == "named predictor"
        observed[mode] = (stdout, segmented, state, tracked, cell_bytes(reopened), predictor.inputs)
        capsys.readouterr()
    assert observed["dictionary"][:-1] == observed["singleton"][:-1]
    for first, second in zip(observed["dictionary"][-1], observed["singleton"][-1]):
        np.testing.assert_array_equal(first, second, strict=True)
    assert source_bytes == {file: file.read_bytes() for file in files}


class CellposeProbe:
    def __init__(self):
        self.diameters = []

    def __deepcopy__(self, memo):
        raise AssertionError("The initialized model must stay with its owner.")

    def eval(self, image, diameter=30, channel_axis=None, do_3D=False, z_axis=None, normalize=True, channels=None):
        self.diameters.append(diameter)
        assert channel_axis == 0 and not do_3D
        labels, _ = ndi.label(image[0] > 100)
        return labels, None, None


@pytest.mark.parametrize("diameters, expected", [([12, 14, 17], [12, 14, 17]), ([14, 20], [14, 17, 20])])
def test_cellpose_diameter_sequence_uses_same_workflow(tmp_path, diameters, expected):
    source, _, _, batch, _ = acquisition(tmp_path, slices=1)
    results = []
    for list_mode in (False, True):
        predictor = CellposeProbe()
        config = dict(method="cellpose2D", model=predictor, input_channels=[0], diameter=diameters)
        destination = tmp_path / f"cellpose-{list_mode}"
        tracker = cellSegTrack(source, str(destination), analysis_channel=1, batch_args=batch,
                               segmentation_args=[dict(config, name="cpsam")] if list_mode else config)
        tracker.segment()
        assert predictor.diameters == expected and tracker._seg_args["model"] is predictor
        results.append(result_bytes(destination))
    assert results[0] == results[1]


def test_dictionary_preserves_reserved_names_as_backend_kwargs(tmp_path):
    source, _, _, batch, _ = acquisition(tmp_path, times=1, slices=1)
    sent = {"name": "ordinary backend name", "preprocessing_args": [1],
            "concatenation3D_args": {"backend_only": 7}}
    seen = []

    def predict(image, **kwargs):
        seen.append(kwargs)
        return ndi.label(image[0] > 100)[0]

    tracker = cellSegTrack(source, str(tmp_path / "results"), analysis_channel=0,
                           segmentation_args=dict(method="custom2D", model=predict, input_channels=[0], **sent),
                           batch_args=batch, combined_segmentation_args=[])
    tracker.segment()
    assert len(seen) == 1
    for name in sent:
        assert seen[0][name] is sent[name]


@pytest.mark.parametrize("combined", [None, []])
def test_empty_top_level_settings_do_not_conflict(tmp_path, combined):
    source, _, _, batch, _ = acquisition(tmp_path, times=1, slices=1)
    config = {"name": "only", "input_channels": [0]}
    tracker = cellSegTrack(source, str(tmp_path / "results"), analysis_channel=0, batch_args=batch,
                           segmentation_args=[config], concatenation3D_args={}, preprocessing_args=[],
                           combined_segmentation_args=combined)
    assert "method" not in config
    assert tracker._seg_args["method"] is None
    with pytest.raises(Exception, match="no segmentation method provided"):
        tracker.segment()


def test_combination_keyword_is_keyword_only():
    parameter = inspect.signature(cellSegTrack).parameters["combined_segmentation_args"]
    assert parameter.kind == inspect.Parameter.KEYWORD_ONLY and parameter.default is None


def predict(image, *, threshold=200):
    return ndi.label(image[0] > threshold)[0]


@pytest.mark.parametrize("options, target, phase", [
    ({"method": "custom2D"}, {}, "init"),
    ({"method": "custom2D", "model": object()}, {}, "init"),
    ({"method": "unknown", "model": None}, {}, "init"),
    ({"method": "watershed2D"}, {}, "init"),
    ({"method": "custom2D", "model": predict, "input_channels": [9]}, {}, "init"),
    ({"method": "custom2D", "model": predict, "compute_center_method": "bad"}, {}, "init"),
    ({"method": "custom2D", "model": predict}, {"preprocessing_args": {"method": "gaussian"}}, "init"),
    ({"method": "custom2D", "model": predict}, {"concatenation3D_args": {"unknown": 1}}, "init"),
    ({"method": "custom2D", "model": predict}, {}, "segment"),
    ({"method": "custom2D", "model": predict, "input_channels": [0], "extra": 7}, {}, "segment"),
    ({"method": "custom2D", "model": predict, "input_channels": [0]},
     {"concatenation3D_args": {"distance_th_units": "seconds"}}, "init"),
])
def test_backend_and_legacy_errors_are_identical(tmp_path, options, target, phase):
    source, _, _, _, _ = acquisition(tmp_path, times=1, slices=2)
    errors = []
    for mode in ("dictionary", "singleton"):
        args = {"segmentation_args": options.copy(), **target}
        if mode == "singleton":
            args = {"segmentation_args": [dict(options, name="only", **target)]}
        destination = tmp_path / mode
        if phase == "init":
            with pytest.raises(Exception) as caught:
                cellSegTrack(source, str(destination), analysis_channel=0, **args)
            assert not destination.exists()
        else:
            tracker = cellSegTrack(source, str(destination), analysis_channel=0, **args)
            with pytest.raises(Exception) as caught:
                tracker.segment()
            assert result_bytes(destination) == {}
        errors.append((type(caught.value), str(caught.value), caught.value.args))
    assert errors[0] == errors[1]


BASE = {"name": "a", "method": "custom2D", "model": predict}
B = dict(BASE, name="b", threshold=99)
C = dict(BASE, name="c", threshold=505)
MIX = {"method": "complementary", "inputs": ["a", "b"], "output": "mix"}
CONSENSUS = {"method": "consensus", "inputs": ["mix", "a", "c"], "output": "final"}


@pytest.mark.parametrize("sources, kwargs, error, message", [
    ([], {}, ValueError, "at least one"),
    ([None], {}, TypeError, "source must be a dictionary"),
    ([{"method": "custom2D"}], {}, ValueError, "distinct nonempty"),
    ([{"name": ""}], {}, ValueError, "distinct nonempty"),
    ([{"name": " \t"}], {}, ValueError, "distinct nonempty"),
    ([{"name": 1}], {}, ValueError, "distinct nonempty"),
    ([BASE, dict(B, name="a")], {}, ValueError, "distinct nonempty"),
    ([BASE], {"preprocessing_args": [{"method": "gaussian"}]}, ValueError, "inside each named source"),
    ([BASE], {"concatenation3D_args": {"distance_th_units": "px"}}, ValueError, "inside each named source"),
    ([BASE], {"combined_segmentation_args": {}}, ValueError, "Unknown combination"),
    ([BASE], {"combined_segmentation_args": ()}, TypeError, "operation dictionary"),
    ({"method": None}, {"combined_segmentation_args": [MIX]}, ValueError, "list of named"),
    ([BASE, B], {}, ValueError, "Multiple named"),
    ([BASE, B], {"combined_segmentation_args": []}, ValueError, "Multiple named"),
    ([BASE, B], {"combined_segmentation_args": [{"method": "refinement", "target": "a", "reference": "b", "output": "final"}]}, ValueError, "Automatic matching requires overlap_threshold"),
    ([BASE, B, C], {"combined_segmentation_args": [MIX, CONSENSUS]}, TypeError, "overlap_threshold"),
    ([BASE, B], {"combined_segmentation_args": [None]}, TypeError, "operation must be a dictionary"),
    ([BASE, B], {"combined_segmentation_args": [dict(MIX, method="unknown")]}, ValueError, "Unknown combination"),
    ([BASE, B], {"combined_segmentation_args": [dict(MIX, output="a")]}, ValueError, "new nonempty"),
    ([BASE, B], {"combined_segmentation_args": [MIX, dict(MIX, inputs=["mix", "b"])]}, ValueError, "new nonempty"),
    ([BASE, B], {"combined_segmentation_args": [dict(MIX, output=" ")]}, ValueError, "new nonempty"),
    ([BASE, B], {"combined_segmentation_args": [dict(MIX, inputs=["a", "missing"])]}, ValueError, "earlier operations"),
    ([BASE, B], {"combined_segmentation_args": [dict(MIX, inputs=["mix", "b"])]}, ValueError, "earlier operations"),
    ([BASE, B], {"combined_segmentation_args": [dict(MIX, inputs="ab")]}, ValueError, "at least two"),
    ([BASE, B], {"combined_segmentation_args": [dict(MIX, inputs=["a"])]}, ValueError, "at least two"),
    ([BASE, B], {"combined_segmentation_args": [dict(MIX, inputs=["a", 9])]}, ValueError, "earlier operations"),
    ([BASE, B], {"combined_segmentation_args": [dict(CONSENSUS, inputs=["a", "a", "b"])]}, ValueError, "distinct input"),
    ([BASE, B], {"combined_segmentation_args": [MIX, dict(CONSENSUS, inputs=["mix", "mix"])]}, ValueError, "distinct input"),
    ([BASE], {"combined_segmentation_args": [{"method": "refinement", "output": "refined"}]}, ValueError, "earlier operations"),
])
def test_invalid_configurations_do_not_open_acquisition(tmp_path, sources, kwargs, error, message):
    destination = tmp_path / "results"
    with pytest.raises(error, match=message):
        cellSegTrack(tmp_path / "unavailable.tif", str(destination), segmentation_args=sources, **kwargs)
    assert not destination.exists()
