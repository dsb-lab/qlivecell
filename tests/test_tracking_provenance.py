import json
from fractions import Fraction
from pathlib import Path
from shutil import copytree
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.tools import save_tools
from qlivecell.celltrack.core.tracking.tracking import fill_tracking_args


NATIVE_METHODS = ("greedy", "hungarian", "lap")


def tracking_args(method):
    if method == "greedy":
        return {"method": "greedy", "max_lateral_displacement": np.float32(4.1),
                "max_axial_displacement": np.int64(0),
                "lateral_distance_units": "px", "axial_distance_units": "planes"}
    if method == "hungarian":
        return {"method": "hungarian", "cost_weights": {"distance": np.float32(.3)},
                "axial_penalty_threshold": np.int64(0),
                "lateral_distance_units": "px", "axial_distance_units": "planes"}
    return {"method": "lap", "max_lateral_displacement": np.float32(4.1),
            "max_axial_displacement": np.int64(0), "unmatched_cost": np.float32(.35),
            "lateral_distance_units": "px", "axial_distance_units": "planes"}


@pytest.mark.parametrize("method", NATIVE_METHODS)
def test_current_tracking_options_round_trip_without_rounding(method):
    settings = tracking_args(method)
    resolved = fill_tracking_args(settings)
    assert json.loads(json.dumps(resolved, allow_nan=False)) == resolved
    assert fill_tracking_args(resolved) == resolved
    if method == "hungarian":
        weight = resolved["cost_weights"]["distance"]
        assert type(weight) is float
        assert weight == float(settings["cost_weights"]["distance"])
        assert type(resolved["axial_penalty_threshold"]) is float
    else:
        assert type(resolved["max_lateral_displacement"]) is float
        assert resolved["max_lateral_displacement"] == float(settings["max_lateral_displacement"])
        assert type(resolved["max_axial_displacement"]) is float
        if method == "lap":
            assert resolved["unmatched_cost"] == float(settings["unmatched_cost"])


@pytest.fixture
def saved_segmentation(tmp_path):
    masks = np.zeros((3, 1, 12, 16), dtype=np.uint16)
    for t, x in enumerate((2, 3, 5)):
        masks[t, 0, 2:6, x:x+4] = t+1
        masks[t, 0, 3, x+1] = 0
    source = tmp_path / "source.tif"
    tifffile.imwrite(source, masks, photometric="minisblack", metadata={"axes": "TZYX"})
    results = tmp_path / "segmentation"
    calibration = {"voxel_size_um": [1.6, .4, .3], "elapsed_times_s": [0., 2., 8.]}
    experiment = cellSegTrack(source, str(results), calibration=calibration,
                              segmentation_args={"compute_center_method": "centroid"})
    experiment.import_segmentation(masks, label_scope="stack", axes="TZYX")
    return source, results, masks


def assert_linked_masks(results, masks):
    for t, mask in enumerate(masks):
        np.testing.assert_array_equal(np.load(results / f"{t}.npy"), mask > 0)


@pytest.mark.parametrize("method", NATIVE_METHODS)
@pytest.mark.parametrize("filename", ["metadata.json", "info.json"])
def test_track_records_child_settings_without_rewriting_parent_metadata(saved_segmentation, method, filename):
    source, results, masks = saved_segmentation
    metadata = save_tools.load_metadata(results)
    metadata.mito_cells = [[[0, 0], [1, 1], [2, 1]]]
    metadata.apo_cells = [[0, 0]]
    metadata.blocked_cells = [0]
    metadata.nactions = 7
    save_tools.save_metadata(metadata, results)
    metadata_file = results / filename
    if filename == "info.json":
        (results / "metadata.json").rename(metadata_file)
    expected = json.loads(metadata_file.read_text())
    parent_bytes = metadata_file.read_bytes()
    assert expected["args"]["track_args"]["method"] == "greedy"
    experiment = cellSegTrack(source, str(results), tracking_args=tracking_args(method))

    experiment.track()

    child = Path(experiment.path_to_save)
    assert_linked_masks(child, masks)
    assert experiment._track_args["method"] == method
    assert experiment.metadata.args["track_args"] == experiment._track_args
    expected["args"]["track_args"] = experiment._track_args
    expected.update(mito_cells=[], apo_cells=[], blocked_cells=[], nactions=0)
    assert json.loads((child / "metadata.json").read_text()) == expected
    assert metadata_file.read_bytes() == parent_bytes
    assert not (child / "info.json").exists()


@pytest.mark.parametrize("method", NATIVE_METHODS)
def test_reopen_copied_greedy_result_with_resolved_settings(tmp_path, saved_segmentation, method):
    source, base, masks = saved_segmentation
    original = {p.name: p.read_bytes() for p in base.iterdir() if p.is_file()}
    results = tmp_path / method
    copytree(base, results)
    experiment = cellSegTrack(source, str(results), tracking_args=tracking_args(method))

    experiment.track()
    child = Path(experiment.path_to_save)
    reopened = cellSegTrack(source, str(child))
    reopened.load()

    assert reopened.metadata.args["track_args"] == experiment._track_args
    assert reopened.metadata.args["track_args"]["method"] == method
    (cell,) = reopened.jitcells
    assert list(cell.times) == [0, 1, 2]
    for t, frame in enumerate(masks):
        np.testing.assert_array_equal(cell.masks[t][0][:, ::-1], np.argwhere(frame[0] > 0))
    assert_linked_masks(child, masks)
    assert {p.name: p.read_bytes() for p in base.iterdir() if p.is_file()} == original


@pytest.mark.parametrize("method", NATIVE_METHODS)
def test_track_with_no_metadata_keeps_working(saved_segmentation, method):
    source, results, masks = saved_segmentation
    (results / "metadata.json").unlink()

    experiment = cellSegTrack(source, str(results), tracking_args=tracking_args(method))
    experiment.track()

    child = Path(experiment.path_to_save)
    assert_linked_masks(child, masks)
    assert save_tools.load_metadata(child).args["track_args"] == experiment._track_args
    assert not (results / "metadata.json").exists()
    assert not (results / "info.json").exists()


@pytest.mark.parametrize("method", NATIVE_METHODS)
def test_partial_raster_write_failure_keeps_previous_metadata(saved_segmentation, method):
    source, results, _ = saved_segmentation
    metadata_file = results / "metadata.json"
    previous = metadata_file.read_bytes()
    write_raster = save_tools.save_labels_stack
    experiment = cellSegTrack(source, str(results), tracking_args=tracking_args(method))

    def fail_on_last_frame(labels, path, source_indices, **kwargs):
        if source_indices == [2]:
            raise OSError("injected raster write failure")
        write_raster(labels, path, source_indices, **kwargs)

    with patch.object(save_tools, "save_labels_stack", side_effect=fail_on_last_frame):
        with pytest.raises(OSError, match="injected raster write failure"):
            experiment.track()

    assert [int(np.load(results / f"{t}.npy").max()) for t in range(3)] == [1, 2, 3]
    assert metadata_file.read_bytes() == previous


@pytest.mark.parametrize("filename", ["metadata.json", "info.json"])
def test_metadata_replace_failure_keeps_previous_metadata(saved_segmentation, filename):
    source, results, masks = saved_segmentation
    metadata_file = results / filename
    if filename == "info.json":
        (results / "metadata.json").rename(metadata_file)
    previous = metadata_file.read_bytes()
    experiment = cellSegTrack(source, str(results), tracking_args=tracking_args("lap"))
    initial_metadata = experiment.metadata

    with patch.object(save_tools.os, "replace", side_effect=OSError("injected metadata replace failure")):
        with pytest.raises(OSError, match="injected metadata replace failure"):
            experiment.track()

    for t, mask in enumerate(masks):
        np.testing.assert_array_equal(np.load(results / f"{t}.npy"), (mask > 0) * (t + 1))
    assert metadata_file.read_bytes() == previous
    assert experiment.metadata is initial_metadata
    assert not list(results.glob(".metadata-*"))


@pytest.mark.parametrize("method", NATIVE_METHODS)
def test_run_records_effective_native_tracking_settings(tmp_path, saved_segmentation, method):
    source, _, masks = saved_segmentation
    results = tmp_path / "run"
    experiment = cellSegTrack(
        source, str(results), tracking_args=tracking_args(method),
        segmentation_args={"method": "custom3D", "model": lambda volume: volume[:, 0]},
    )

    experiment.run()

    assert_linked_masks(results, masks)
    assert experiment._track_args["method"] == method
    assert save_tools.load_metadata(results).args["track_args"] == experiment._track_args
    assert experiment.metadata.args["track_args"] == experiment._track_args


@pytest.mark.parametrize("method,overrides,message", [
    ("greedy", {"max_lateral_displacement": np.nan}, "max_lateral_displacement.*JSON"),
    ("greedy", {"lateral_distance_units": np.array("px")}, "lateral_distance_units.*JSON"),
    ("hungarian", {"cost_weights": {"distance": Fraction(1, 3)}}, "cost_weights.*JSON"),
    ("lap", {"max_lateral_displacement": -1.}, "max_lateral_displacement must be finite and positive"),
    ("lap", {"solver": np.array(["dense"])}, "solver.*JSON"),
])
def test_unrepresentable_current_options_fail_before_inputs_or_result_writes(saved_segmentation,
                                                                           method, overrides, message):
    source, results, _ = saved_segmentation
    previous = {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
                for p in results.iterdir() if p.is_file()}
    settings = dict(tracking_args(method), **overrides)

    with patch("qlivecell.celltrack.celltrack.read_split_times", side_effect=AssertionError("input read")):
        with pytest.raises(ValueError, match=message):
            cellSegTrack(source, str(results), tracking_args=settings)

    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
            for p in results.iterdir() if p.is_file()} == previous


@pytest.mark.parametrize("method", ["greedy", "lap"])
def test_fractional_limit_records_the_value_used_by_tracking(tmp_path, saved_segmentation, method):
    source, base, masks = saved_segmentation
    results = tmp_path / method
    copytree(base, results)
    limit = Fraction(1, 3)
    settings = dict(tracking_args(method), max_lateral_displacement=limit,
                    lateral_distance_units="um")
    if method == "lap":
        settings.update(unmatched_cost=Fraction(3, 5), max_displacement=Fraction(2, 3),
                        cost_weights={"distance": Fraction(1, 3)}, max_missing_observations=1,
                        max_gap_seconds=Fraction(10, 3), gap_cost_penalty=Fraction(1, 9))
        # A joint displacement limit uses the same units on all axes of a stack.
        settings["axial_distance_units"] = "um"
    experiment = cellSegTrack(source, str(results), tracking_args=settings)

    with patch.object(experiment, "_track_sequence", wraps=experiment._track_sequence) as associate:
        experiment.track()
    results = Path(experiment.path_to_save)

    effective_limit = associate.call_args.args[1]
    assert type(effective_limit) is float
    assert effective_limit == float(limit)

    reopened = cellSegTrack(source, str(results))
    reopened.load()
    stored = reopened.metadata.args["track_args"]
    assert stored["max_lateral_displacement"] == effective_limit
    assert stored == experiment._track_args
    if method == "lap":
        for key in ("unmatched_cost", "max_displacement", "max_gap_seconds", "gap_cost_penalty"):
            assert stored[key] == float(settings[key])
        assert stored["cost_weights"]["distance"] == float(settings["cost_weights"]["distance"])

    for t, stored_id in enumerate((1, 1, 2)):
        np.testing.assert_array_equal(np.load(results / f"{t}.npy"), (masks[t] > 0) * stored_id)
    assert {cell.label: list(cell.times) for cell in reopened.jitcells} == {0: [0, 1], 1: [2]}
