"""Public observation-first integration tests for one standalone combination."""

import json
from pathlib import Path
import weakref
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
import tifffile
from scipy import ndimage as ndi

from qlivecell import cellSegTrack, combine_segmentations
from qlivecell.celltrack import celltrack as workflow
from qlivecell.celltrack.core.segmentation import temporal_background
from test_segmentation_workflow import Predictor, acquisition, result_bytes


def plane(image, threshold=850):
    return ndi.label(image[0] > threshold)[0]


def direct(image, threshold=850):
    return ndi.label(image[:, 0] > threshold)[0]


def empty(image):
    return np.zeros(image.shape[-2:], dtype=np.uint16)


def fixture_settings(path, directory=True):
    source, files, indices, batch, images = acquisition(path, directory=directory)
    options = dict(analysis_channel=1, batch_args=batch, calibration={"voxel_size_um": [1.8, .6, .9]},
                   tracking_args={"method": "hungarian", "distance_units": "px", "z_th_units": "planes"})
    return source, files, indices, images, options


def configurations():
    section = Predictor(False, False)
    volume = Predictor(True, False)
    temporal = dict(method="background_subtraction", scope="plane", target_channels=[2], source_channels=[3],
                    percentile=25, times=[0, 2])
    return [
        dict(name="plane", method="custom2D", model=section, input_channels=[2, 0, 2], sent=section.lock,
             threshold=850, concatenation3D_args=dict(distance_th_units="um", distance_th=2.),
             preprocessing_args=[temporal, dict(method="spatial_resampling", scope="plane", scale=2)]),
        dict(name="volume", method="custom3D", model=volume, input_channels=[2, 0], sent=volume.lock,
             threshold=850, preprocessing_args=[temporal, dict(method="spatial_resampling", scope="volume", scale=2)]),
        dict(name="unlinked", method="custom2D", model=plane, input_channels=[0],
             concatenation3D_args=dict(do_3Dconcatenation=False)),
    ]


def legacy_kwargs(source):
    args = dict(source)
    args.pop("name")
    return dict(preprocessing_args=args.pop("preprocessing_args", None),
                concatenation3D_args=args.pop("concatenation3D_args", None), segmentation_args=args)


def independent(folder, source, indices, options, sources, operation):
    by_name = {}
    for config in sources:
        name = config["name"]
        destination = folder/name
        tracker = cellSegTrack(source, str(destination), **options, **legacy_kwargs(config))
        tracker.segment()
        by_name[name] = [np.load(destination/f"{ix}.npy") for ix in indices]
    args = {k: v for k, v in operation.items() if k not in ("inputs", "output")}
    expected = []
    for t in range(len(indices)):
        prediction = [by_name[name][t] for name in operation["inputs"]]
        result, _ = combine_segmentations(prediction, **args)
        expected.append(result.astype(np.uint16))
    return expected, by_name


@pytest.mark.parametrize("method, mode", [("complementary", None), ("consensus", "reference"), ("consensus", "symmetric")])
@pytest.mark.parametrize("operation_list", [False, True])
def test_exact_native_composition_and_observation_lifetime(tmp_path, method, mode, operation_list):
    source, files, indices, images, options = fixture_settings(tmp_path)
    original_bytes = {file: file.read_bytes() for file in files}
    operation = dict(method=method, inputs=["volume", "plane", "unlinked"], output="final", overlap_threshold=.65)
    if mode is not None:
        operation.update(mode=mode, min_agreement=2)
    reference, by_name = independent(tmp_path/"independent", source, indices, options, configurations(), operation)
    assert all(r.any() for r in reference)
    assert len(np.unique(by_name["unlinked"][0])) > len(np.unique(by_name["plane"][0]))

    args = configurations()
    destination = tmp_path/"combined"
    tracker = cellSegTrack(source, str(destination), **options, segmentation_args=args,
                           combined_segmentation_args=[operation] if operation_list else operation)
    assert tracker._combined_sources["plane"]["seg_args"]["model"] is args[0]["model"]
    assert tracker._combined_sources["volume"]["seg_args"]["model"] is args[1]["model"]
    original_native = tracker.hyperstack
    original_metadata = tracker.metadata
    calls = []
    previous = []

    def observation(path, times, **kwargs):
        assert all(ref() is None for ref in previous)
        calls.append(("read", list(times)))
        return read(path, times, **kwargs)

    def estimate(*params, **kwargs):
        calls.append(("estimate",))
        return estimator(*params, **kwargs)

    def combine(rasters, **kwargs):
        t = sum(event[0] == "combine" for event in calls)
        calls.append(("combine", t))
        for name, mask in zip(operation["inputs"], rasters):
            np.testing.assert_array_equal(mask, by_name[name][t])
        output, report = standalone(rasters, **kwargs)
        previous[:] = [weakref.ref(mask) for mask in rasters] + [weakref.ref(output)]
        return output, report

    read = workflow.read_split_times
    standalone = workflow.combine_segmentations
    estimator = temporal_background._estimate_tiff_background
    with (patch.object(workflow, "read_split_times", new=observation),
          patch.object(workflow, "combine_segmentations", new=combine),
          patch.object(temporal_background, "_estimate_tiff_background", new=estimate)):
        tracker.segment()

    assert calls == [("estimate",), ("read", [0]), ("combine", 0), ("read", [1]), ("combine", 1),
                     ("read", [2]), ("combine", 2)]
    assert all(ref() is None for ref in previous)
    assert tracker.hyperstack is original_native and tracker.metadata is not original_metadata
    assert not hasattr(tracker, "jitcells")
    assert set(result_bytes(destination)) == {"metadata.json", *(f"{t}.npy" for t in indices)}
    assert list((destination/"backup").iterdir()) == []
    for t, ix in enumerate(indices):
        np.testing.assert_array_equal(np.load(destination/f"{ix}.npy"), reference[t], strict=True)
        other = tmp_path/"native.npy"
        np.save(other, reference[t], allow_pickle=False)
        assert other.read_bytes() == (destination/f"{ix}.npy").read_bytes()
    np.testing.assert_array_equal(tracker.hyperstack, images[:1])
    metadata = json.loads((destination/"metadata.json").read_text())
    assert metadata["source"]["source_indices"] == indices
    assert metadata["args"]["seg_args"] == {"method": None, "model": None, "input_channels": None,
                                             "compute_center_method": "weighted_centroid"}
    assert original_bytes == {file: file.read_bytes() for file in files}
    assert args[0]["preprocessing_args"][0]["percentile"] == 25
    assert "background" not in args[0]["preprocessing_args"][0]


@pytest.mark.parametrize("tracking", ["greedy", "hungarian"])
def test_run_tracking_reopen_navigation_and_display(tmp_path, tracking):
    source, files, indices, images, options = fixture_settings(tmp_path)
    options["tracking_args"] = {"method": tracking,
                                ("distance_th_units" if tracking == "greedy" else "distance_units"): "px"}
    sources = configurations()[:2]
    operation = dict(method="complementary", inputs=["plane", "volume"], output="final", overlap_threshold=.65)
    reference, _ = independent(tmp_path/"independent", source, indices, options, configurations()[:2], operation)
    destination = tmp_path/"combined"
    tracker = cellSegTrack(source, str(destination), **options, segmentation_args=sources,
                           combined_segmentation_args=operation)
    tracker.run()
    for t, ix in enumerate(indices):
        np.testing.assert_array_equal(np.load(destination/f"{ix}.npy") > 0, reference[t] > 0)
    other = cellSegTrack(source, str(destination), batch_args=options["batch_args"])
    other.load()
    assert other._seg_args["model"] is None and not hasattr(other, "_combined_sources")
    assert list(other.source_indices) == indices
    assert other.analysis_channel == 1
    other.set_batch(batch_number=other.batch_max, plotting=False)
    assert len(other.jitcells) == 2
    other.plot(block_plot=False, update_labels=False)
    assert other._image_artist.get_array().shape[:2] == images.shape[-2:]
    plt.close("all")
    saved = result_bytes(destination)
    with pytest.raises(ValueError, match="Use a fresh cellSegTrack object for standalone segmentation"):
        tracker.segment()
    assert Path(tracker.path_to_save) == destination and result_bytes(destination) == saved

    standalone = cellSegTrack(source, str(destination), **options, segmentation_args=sources,
                              combined_segmentation_args=operation)
    standalone.segment()
    child = Path(standalone.path_to_save)
    assert child != destination and child.parent == destination.parent
    for t, ix in enumerate(indices):
        np.testing.assert_array_equal(np.load(child / f"{ix}.npy") > 0, reference[t] > 0)
    assert result_bytes(destination) == saved


@pytest.mark.parametrize("mode", ["reference", "symmetric"])
@pytest.mark.parametrize("agreement, expected", [(2, True), (3, False)])
def test_shared_model_and_empty_vote(tmp_path, mode, agreement, expected):
    source, _, indices, _, options = fixture_settings(tmp_path, directory=False)
    calls = []

    def model(image, threshold):
        calls.append(threshold)
        return plane(image, threshold)

    a = dict(name="a", method="custom2D", model=model, input_channels=[0], threshold=500)
    b = dict(a, name="b", threshold=1000)
    c = dict(a, name="empty", model=empty)
    c.pop("threshold")
    for list_mode in (False, True):
        destination = tmp_path/f"combined-{list_mode}"
        operation = dict(method="consensus", mode=mode, inputs=["b", "a", "empty"], output="final",
                         min_agreement=agreement, overlap_threshold=.5)
        tracker = cellSegTrack(source, str(destination), **options, segmentation_args=[a, b, c],
                               combined_segmentation_args=[operation] if list_mode else operation)
        assert tracker._combined_sources["a"]["seg_args"]["model"] is model
        assert tracker._combined_sources["b"]["seg_args"]["model"] is model
        tracker.run()
        assert expected == bool(len(tracker.jitcells))
        for ix in indices:
            assert np.load(destination/f"{ix}.npy").any() == expected
        if not list_mode:
            bare = result_bytes(destination)
        else:
            assert result_bytes(destination) == bare
    assert calls == [500]*3 + [1000]*3 + [500]*3 + [1000]*3 + [500]*3 + [1000]*3 +                     [500]*3 + [1000]*3 + [500]*3 + [1000]*3 + [500]*3 + [1000]*3


def test_backend_failure_after_first_observation_never_publishes(tmp_path):
    source, files, indices, _, options = fixture_settings(tmp_path)
    native = {file: file.read_bytes() for file in files}
    attempts = []

    def breaks(volume):
        attempts.append(volume.shape)
        if len(attempts) == 2:
            raise ValueError("backend stopped")
        return direct(volume)

    sources = [dict(name="first", method="custom2D", model=plane, input_channels=[0]),
               dict(name="second", method="custom3D", model=breaks, input_channels=[2])]
    operation = dict(method="complementary", inputs=["first", "second"], output="final", overlap_threshold=.5)
    destination = tmp_path/"combined"
    tracker = cellSegTrack(source, str(destination), **options, segmentation_args=sources,
                           combined_segmentation_args=operation)
    initial = tracker.hyperstack
    metadata = tracker.metadata
    with pytest.raises(RuntimeError, match="'second' failed at observation 8") as caught:
        tracker.segment()
    assert str(caught.value.__cause__) == "backend stopped"
    assert len(attempts) == 2
    assert tracker.hyperstack is initial and tracker.metadata is metadata and not hasattr(tracker, "jitcells")
    assert sorted(p.name for p in destination.iterdir()) == ["backup"]
    assert native == {file: file.read_bytes() for file in files}


@pytest.mark.parametrize("invalid", ["capacity", "negative", "shape", "dtype", "publication"])
def test_failed_raster_or_publication_is_clean(tmp_path, invalid):
    source, _, indices, _, options = fixture_settings(tmp_path)
    a = dict(name="a", method="custom3D", model=direct, input_channels=[0])
    b = dict(a, name="b", input_channels=[2])
    operation = dict(method="complementary", inputs=["a", "b"], output="final", overlap_threshold=.5)
    destination = tmp_path/"combined"
    tracker = cellSegTrack(source, str(destination), **options, segmentation_args=[a, b],
                           combined_segmentation_args=operation)
    original_combo = workflow.combine_segmentations
    original_replace = workflow.os.replace
    count = []

    def combine(rasters, **kwargs):
        combined, report = original_combo(rasters, **kwargs)
        count.append(combined.shape)
        if len(count) == 2:
            if invalid == "capacity":
                combined.flat[0] = 65536
            elif invalid == "negative":
                combined = combined.astype(int)
                combined.flat[0] = -1
            elif invalid == "shape":
                combined = combined[0]
            elif invalid == "dtype":
                combined = combined.astype(np.float32)
        return combined, report

    def replace(src, dst):
        if invalid == "publication" and Path(dst) == Path(tracker.path_to_save) / "metadata.json":
            raise OSError("publication interrupted")
        return original_replace(src, dst)

    errors = {"capacity": OverflowError, "negative": ValueError, "shape": ValueError,
              "dtype": ValueError, "publication": OSError}
    with (patch.object(workflow, "combine_segmentations", new=combine),
          patch.object(workflow.os, "replace", side_effect=replace),
          pytest.raises(errors[invalid])):
        tracker.segment()
    assert len(count) == (3 if invalid == "publication" else 2)
    assert sorted(p.name for p in destination.iterdir()) == ["backup"]


@pytest.mark.parametrize("issue, error, message", [
    ("missing-source", ValueError, "Every named"),
    ("unknown-op-key", TypeError, "extra"),
    ("threshold", ValueError, "overlap_threshold"),
    ("min-agreement", ValueError, "min_agreement"),
    ("center", ValueError, "same compute_center_method"),
    ("source-model", ValueError, "requires a model"),
    ("source-key", TypeError, "unexpected keyword"),
    ("channels", ValueError, "b input_channels"),
    ("pipeline", ValueError, "Volume spatial preprocessing"),
    ("direct-cross-z", ValueError, "already have Z identities"),
    ("cross-z-flag", ValueError, "must be Boolean"),
    ("cross-z-distance", ValueError, "distance_th_units"),
])
def test_invalid_plan_does_not_run_an_earlier_source(tmp_path, issue, error, message):
    source, _, _, _, options = fixture_settings(tmp_path)
    called = []

    def first(image):
        called.append(True)
        return plane(image)

    a = dict(name="a", method="custom2D", model=first, input_channels=[0])
    b = dict(name="b", method="custom2D", model=plane, input_channels=[2])
    sources = [a, b]
    operation = dict(method="complementary", inputs=["a", "b"], output="final", overlap_threshold=.5)
    if issue == "missing-source":
        sources.append(dict(b, name="c"))
    if issue == "unknown-op-key":
        operation["extra"] = 1
    if issue == "threshold":
        operation["overlap_threshold"] = np.inf
    if issue == "min-agreement":
        operation.update(method="consensus", min_agreement=3)
    if issue == "center":
        b["compute_center_method"] = "centroid"
    if issue == "source-model":
        b.update(method="cellpose2D", model=None)
    if issue == "source-key":
        b["unknown"] = 42
    if issue == "channels":
        b["input_channels"] = [55]
    if issue == "pipeline":
        b["preprocessing_args"] = [{"method": "spatial_resampling", "scope": "volume", "scale": 2}]
    if issue == "direct-cross-z":
        b.update(method="custom3D", model=direct, concatenation3D_args={"distance_th_units": "px"})
    if issue == "cross-z-flag":
        b["concatenation3D_args"] = {"do_3Dconcatenation": "n"}
    if issue == "cross-z-distance":
        b["concatenation3D_args"] = {"distance_th_units": "frame"}
    destination = tmp_path/"invalid"
    with pytest.raises(error, match=message):
        cellSegTrack(source, str(destination), **options, segmentation_args=sources,
                     combined_segmentation_args=operation)
    assert not called and not destination.exists()


def test_standalone_combination_preserves_nonempty_destination(tmp_path):
    source, _, _, _, options = fixture_settings(tmp_path)
    destination = tmp_path/"result"
    destination.mkdir()
    original = destination/"unrelated.txt"
    original.write_bytes(b"existing results")
    a = dict(name="a", method="custom2D", model=plane)
    b = dict(a, name="b")
    a["input_channels"] = b["input_channels"] = [0]
    experiment = cellSegTrack(source, str(destination), **options, segmentation_args=[a, b],
                              combined_segmentation_args=dict(method="complementary", inputs=["a", "b"],
                                                              output="final", overlap_threshold=.5))
    experiment.segment()
    child = Path(experiment.path_to_save)
    assert child != destination and child.parent == destination.parent
    assert (child / "metadata.json").is_file()
    assert result_bytes(destination) == {"unrelated.txt": b"existing results"}
