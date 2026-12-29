"""Cross-Z valley correction can be disabled independently of association and filtering."""

import json
from unittest.mock import Mock

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack import celltrack as workflow
from qlivecell.celltrack.core.segmentation import segmentation_tools as tools
from qlivecell.celltrack.core.segmentation.segmentation import check_and_fill_concatenation3D_args
from qlivecell.celltrack.core.tools.ct_tools import compute_labels_stack


def observation(case):
    if case == "dim-neck":
        sections = [[(6, 6, 3, 10)], [(6, 6, 3, 1)], [(6, 6, 3, 10)]]
    elif case == "axial-merger":
        sections = [[(7, 7, 4, 20)], [(8, 8, 2, 1)], [(7, 7, 4, 20)]]
    elif case == "empty-plane":
        sections = [[(6, 6, 3, 10)], [], [(6, 6, 3, 10)]]
    elif case == "competing":
        sections = [[(6, 6, 3, 10)], [(6, 4, 3, 10), (6, 8, 3, 10)], [(6, 4, 3, 10)]]
    elif case == "empty":
        sections = [[], [], []]
    else:
        sections = [[(6, 6, 3, 10), (12, 12, 3, 10)], [(6, 6, 3, 1)], [(6, 6, 3, 10)]]

    stack = np.zeros((3, 20, 20), dtype=np.uint16)
    masks, outlines = [], []
    for z, plane in enumerate(sections):
        masks.append([])
        outlines.append([])
        for y, x, width, intensity in plane:
            stack[z, y:y + width, x:x + width] = intensity
            masks[z].append(np.array([
                (px, py) for py in range(y, y + width) for px in range(x, x + width)
            ], dtype=np.uint16))
            outlines[z].append(np.array([
                (x, y), (x + width - 1, y), (x + width - 1, y + width - 1), (x, y + width - 1),
            ], dtype=np.uint16))
    return stack, outlines, masks


@pytest.mark.parametrize("case", ["dim-neck", "axial-merger", "empty-plane", "competing", "empty", "minimum"])
def test_correction_off_matches_centroids_then_minimum_filter(monkeypatch, case):
    stack, outlines, masks = observation(case)
    before = stack.copy()
    expected_outlines = [plane.copy() for plane in outlines]
    expected_masks = [plane.copy() for plane in masks]
    minimum = 2 if case == "minimum" else 0
    distance, scale = 3.0, (0.8, 0.6)
    expected = tools.assign_labels(stack, expected_outlines, expected_masks, distance, scale)
    tools.remove_short_cells(stack, expected, expected_outlines, expected_masks, minimum)
    oracle = {
        "dim-neck": [[0], [0], [0]],
        "axial-merger": [[0], [0], [0]],
        "empty-plane": [[0], [], [1]],
        "competing": [[0], [0, 1], [0]],
        "empty": [[], [], []],
        "minimum": [[0], [0], [0]],
    }
    assert expected == oracle[case]

    associate = Mock(wraps=tools.assign_labels)
    filter_short = Mock(wraps=tools.remove_short_cells)
    monkeypatch.setattr(tools, "assign_labels", associate)
    monkeypatch.setattr(tools, "remove_short_cells", filter_short)
    for name in ("separate_concatenated_cells", "detect_cell_barriers", "_remove_barrier_sections",
                 "compute_overlap_measure", "nuclear_intensity_cell_z"):
        monkeypatch.setattr(tools, name, Mock(side_effect=AssertionError(name)))

    args = check_and_fill_concatenation3D_args(dict(correction_method=None, min_cell_planes=minimum))
    actual = tools.concatenate_to_3D(stack, outlines, masks, args, distance, scale)
    assert actual == expected
    assert associate.call_count == filter_short.call_count == 1
    for actual_planes, expected_planes in ((masks, expected_masks), (outlines, expected_outlines)):
        for actual_plane, expected_plane in zip(actual_planes, expected_planes):
            assert len(actual_plane) == len(expected_plane)
            assert all(actual is expected for actual, expected in zip(actual_plane, expected_plane))
    np.testing.assert_array_equal(stack, before, strict=True)


@pytest.mark.parametrize("case", ["dim-neck", "axial-merger", "minimum"])
@pytest.mark.parametrize("options", [{}, {"correction_method": "valley"}])
def test_valley_repeats_association_and_removal_in_the_original_order(monkeypatch, case, options):
    stack, outlines, masks = observation(case)
    args = check_and_fill_concatenation3D_args(dict(options, min_cell_planes=2 if case == "minimum" else 0))
    assert args["correction_method"] == "valley"
    events = []
    for name in ("assign_labels", "detect_cell_barriers", "_remove_barrier_sections", "remove_short_cells"):
        original = getattr(tools, name)
        spy = Mock(wraps=original)
        monkeypatch.setattr(tools, name, spy)
        events.append((name, spy))
    ordered = Mock()
    for name, spy in events:
        ordered.attach_mock(spy, name)

    result = tools.concatenate_to_3D(stack, outlines, masks, args, 3.0, (0.8, 0.6))
    assert [entry[0] for entry in ordered.mock_calls] == [
        "assign_labels", "detect_cell_barriers", "_remove_barrier_sections",
        "assign_labels", "detect_cell_barriers", "_remove_barrier_sections",
        "assign_labels", "remove_short_cells",
    ]
    assert result == ([[], [], []] if case == "minimum" else [[0], [], [1]])
    assert not masks[1] and not outlines[1]


@pytest.mark.parametrize("value", ["", "Valley", "none", 0, False, [], np.array(["valley"])])
def test_invalid_correction_methods(value):
    with pytest.raises(ValueError, match='correction_method must be "valley" or None'):
        check_and_fill_concatenation3D_args({"correction_method": value})


@pytest.mark.parametrize("method,key,value", [
    ("valley", "relative_overlap", 1), ("valley", "use_full_matrix_to_compute_overlap", "true"),
    ("valley", "z_neighborhood", -1), ("valley", "near_th_cellbarriers", 1.5),
    ("valley", "overlap_gradient_th", np.nan), (None, "min_cell_planes", -1),
    (None, "distance_th", 0), (None, "distance_th_units", "voxels"),
])
def test_active_settings_keep_existing_validation(method, key, value):
    with pytest.raises(ValueError, match=key):
        check_and_fill_concatenation3D_args({"correction_method": method, key: value})


@pytest.fixture
def acquisition(tmp_path):
    stack, _, _ = observation("dim-neck")
    source = tmp_path / "source.ome.tif"
    tifffile.imwrite(source, stack, ome=True, photometric="minisblack", metadata={"axes": "ZYX"})
    return source, stack


def segment_plane(image):
    return (image[0] > 0).astype(np.uint16)


def segment_volume(image):
    return (image[:, 0] > 0).astype(np.uint16)


def segmentation_config(mode, options, model=segment_plane):
    source = dict(method="custom2D", model=model, input_channels=[0])
    if mode == "dictionary":
        return dict(segmentation_args=source, concatenation3D_args=options)
    if mode == "singleton":
        return dict(segmentation_args=[dict(source, name="first", concatenation3D_args=options)])
    first = dict(source, name="first", concatenation3D_args=options)
    second = dict(source, name="second", concatenation3D_args={"distance_th_units": "px"})
    operations = [
        dict(method="complementary", inputs=["first", "second"], output="joined", overlap_threshold=.5),
        dict(method="complementary", inputs=["joined", "first"], output="final", overlap_threshold=.5),
    ]
    return dict(segmentation_args=[first, second], combined_segmentation_args=operations)


@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined"])
@pytest.mark.parametrize("method", ["valley", None])
def test_public_workflows_and_model_free_reopening(tmp_path, monkeypatch, acquisition, mode, method):
    source, stack = acquisition
    source_bytes = source.read_bytes()
    options = dict(distance_th_units="px", correction_method=method)
    output = tmp_path / "result"
    concatenate = workflow.concatenate_to_3D
    observed = []

    def record(stack, outlines, masks, args, distance, scale):
        labels = concatenate(stack, outlines, masks, args, distance, scale)
        observed.append((args["correction_method"], labels))
        return labels

    monkeypatch.setattr(workflow, "concatenate_to_3D", record)
    tracker = cellSegTrack(source, str(output), **segmentation_config(mode, options))
    tracker.segment()
    corrected = [[0], [], [1]]
    expected = [[0], [0], [0]] if method is None else corrected
    assert observed == ([(method, expected), ("valley", corrected)] if mode == "combined"
                        else [(method, expected)])
    raster = np.load(output / "0.npy")
    assert raster.dtype == np.uint16
    expected_foreground = stack > 0
    if method == "valley":
        expected_foreground[1] = False
    np.testing.assert_array_equal(raster > 0, expected_foreground)
    assert len(np.unique(raster[raster > 0])) == (1 if method is None else 2)

    metadata = json.loads((output / "metadata.json").read_text())
    concat = metadata["args"]["conc3D_args"]
    if mode == "combined":
        assert concat == {}
    else:
        assert concat["correction_method"] == method
    saved_metadata = (output / "metadata.json").read_bytes()
    reopened = cellSegTrack(source, str(output))
    reopened.load()
    assert reopened._seg_args["model"] is None
    assert reopened.metadata.args["conc3D_args"] == concat
    assert (output / "metadata.json").read_bytes() == saved_metadata
    np.testing.assert_array_equal(
        compute_labels_stack(np.zeros_like(raster[None]), reopened.jitcells, validate_geometry=True)[0],
        raster, strict=True,
    )
    assert source.read_bytes() == source_bytes


@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined"])
def test_explicit_and_implicit_valley_save_identical_results(tmp_path, acquisition, mode):
    source, _ = acquisition
    result = []
    for name, options in (("default", {}), ("explicit", {"correction_method": "valley"})):
        output = tmp_path / name
        config = segmentation_config(mode, dict(options, distance_th_units="px"))
        cellSegTrack(source, str(output), **config).segment()
        result.append([(output / name).read_bytes() for name in ("0.npy", "metadata.json")])
    assert result[0] == result[1]


@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined"])
def test_invalid_public_setting_fails_before_inference(tmp_path, acquisition, mode):
    source, _ = acquisition
    model = Mock(side_effect=AssertionError("Unexpected inference."))
    options = dict(distance_th_units="px", correction_method="disabled")
    with pytest.raises(ValueError, match="correction_method"):
        cellSegTrack(source, str(tmp_path / "invalid"), **segmentation_config(mode, options, model))
    model.assert_not_called()


@pytest.mark.parametrize("method", ["custom2D", "custom3D"])
def test_association_disabled_and_direct_volume_bypass_correction(tmp_path, monkeypatch, acquisition, method):
    source, stack = acquisition
    monkeypatch.setattr(workflow, "concatenate_to_3D", Mock(side_effect=AssertionError("Unexpected association.")))
    model = segment_plane if method == "custom2D" else segment_volume
    output = tmp_path / "result"
    tracker = cellSegTrack(
        source, str(output), segmentation_args=dict(method=method, model=model, input_channels=[0]),
        concatenation3D_args=dict(do_3Dconcatenation=False, correction_method=None, z_neighborhood=-1),
    )
    tracker.segment()
    raster = np.load(output / "0.npy")
    np.testing.assert_array_equal(raster > 0, stack > 0)
    assert len(np.unique(raster[raster > 0])) == (3 if method == "custom2D" else 1)
    args = json.loads((output / "metadata.json").read_text())["args"]["conc3D_args"]
    if method == "custom2D":
        assert args["correction_method"] is None and args["z_neighborhood"] == -1
    else:
        assert args == {}



def test_new_selector_is_ignored_when_association_is_disabled():
    unused = object()
    args = check_and_fill_concatenation3D_args(dict(do_3Dconcatenation=False, correction_method=unused))
    assert args["correction_method"] is unused


def test_numpy_string_with_valid_value():
    args = check_and_fill_concatenation3D_args({"correction_method": np.str_("valley")})
    assert args["correction_method"] == "valley"


def test_named_direct_volume_still_rejects_cross_z_options(tmp_path, acquisition):
    source, _ = acquisition
    volume = Mock(side_effect=AssertionError("Unexpected inference."))
    sources = [
        dict(name="planes", method="custom2D", model=segment_plane, input_channels=[0],
             concatenation3D_args={"distance_th_units": "px"}),
        dict(name="volume", method="custom3D", model=volume, input_channels=[0],
             concatenation3D_args={"correction_method": None}),
    ]
    combination = dict(method="complementary", inputs=["planes", "volume"], output="final", overlap_threshold=.5)
    with pytest.raises(ValueError, match="Direct volumetric predictions already have Z identities"):
        cellSegTrack(source, str(tmp_path / "result"), segmentation_args=sources,
                     combined_segmentation_args=combination)
    volume.assert_not_called()



@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined"])
@pytest.mark.parametrize("enabled", [False, True])
def test_inactive_values_are_ignored_through_public_segmentation(tmp_path, monkeypatch, acquisition, mode, enabled):
    source, stack = acquisition
    source_bytes = source.read_bytes()
    options = dict(
        do_3Dconcatenation=enabled, distance_th_units="px", distance_th=3.0,
        correction_method=None, min_cell_planes=2, relative_overlap="unused",
        use_full_matrix_to_compute_overlap=0, z_neighborhood=-1,
        overlap_gradient_th="unused", near_th_cellbarriers=1.5, correction_passes="unused",
    )
    if not enabled:
        options.update(distance_th_units="unused", distance_th=0,
                       correction_method="unused", min_cell_planes=-1)
    output = tmp_path / "inactive"
    concatenate = workflow.concatenate_to_3D
    used = []

    def record(stack, outlines, masks, args, distance, scale):
        labels = concatenate(stack, outlines, masks, args, distance, scale)
        used.append((args["correction_method"], labels))
        return labels

    monkeypatch.setattr(workflow, "concatenate_to_3D", record)
    tracker = cellSegTrack(source, str(output), **segmentation_config(mode, options))
    tracker.segment()
    expected = [(None, [[0], [0], [0]])] if enabled else []
    if mode == "combined":
        expected.append(("valley", [[0], [], [1]]))
    assert used == expected
    labels = np.load(output / "0.npy")
    np.testing.assert_array_equal(labels > 0, stack > 0, strict=True)
    metadata = json.loads((output / "metadata.json").read_text())
    recorded = metadata["args"]["conc3D_args"]
    if mode == "combined":
        assert recorded == {}
    else:
        assert all(recorded[key] == value for key, value in options.items())
        assert len(np.unique(labels[labels > 0])) == (1 if enabled else 3)
    assert source.read_bytes() == source_bytes


@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined"])
@pytest.mark.parametrize("enabled,method", [(False, "unused"), (True, None), (True, "valley")])
def test_unknown_options_are_rejected_in_all_states(tmp_path, acquisition, mode, enabled, method):
    source, _ = acquisition
    model = Mock(side_effect=AssertionError("Unexpected inference."))
    options = dict(do_3Dconcatenation=enabled, correction_method=method,
                   distance_th_units="px", overlap_gradient_typo=0.3)
    with pytest.raises(ValueError, match="Unknown 3D concatenation argument.*overlap_gradient_typo"):
        cellSegTrack(source, str(tmp_path / "unknown"), **segmentation_config(mode, options, model))
    model.assert_not_called()


@pytest.mark.parametrize("value", [1, np.int32(2), np.int64(3), np.uint64(5)])
def test_active_correction_passes_accept_integer_scalars(value):
    args = check_and_fill_concatenation3D_args({"correction_passes": value})
    assert type(args["correction_passes"]) is int
    assert args["correction_passes"] == value


@pytest.mark.parametrize("value", [False, True, np.bool_(True), 0, np.uint32(0), -1, 2.0, 1.5,
                                   np.float32(2), np.inf, np.nan, "2", None, np.timedelta64(2, "D")])
def test_active_correction_passes_reject_invalid_values(value):
    with pytest.raises(ValueError, match="correction_passes must be a positive integer"):
        check_and_fill_concatenation3D_args({"correction_passes": value})


@pytest.mark.parametrize("enabled,method", [(False, "valley"), (True, None)])
def test_inactive_correction_passes_preserve_supplied_value(enabled, method):
    unused = object()
    args = check_and_fill_concatenation3D_args(dict(
        do_3Dconcatenation=enabled, correction_method=method, correction_passes=unused,
    ))
    assert args["correction_passes"] is unused


@pytest.mark.parametrize("passes", [1, 2, 3, 5])
@pytest.mark.parametrize("centroid", ["weighted", "geometric"])
@pytest.mark.parametrize("case", ["dim-neck", "empty"])
def test_fixed_pass_count_and_final_filter_order(monkeypatch, passes, centroid, case):
    stack, outlines, masks = observation(case)
    args = check_and_fill_concatenation3D_args(dict(correction_passes=passes, centroid_method=centroid))
    ordered = Mock()
    for name in ("assign_labels", "detect_cell_barriers", "_remove_barrier_sections", "remove_short_cells"):
        spy = Mock(wraps=getattr(tools, name))
        monkeypatch.setattr(tools, name, spy)
        ordered.attach_mock(spy, name)

    expected_pass = ["assign_labels", "detect_cell_barriers", "_remove_barrier_sections"]
    labels = tools.concatenate_to_3D(stack, outlines, masks, args, 3.0, (0.8, 0.6))
    assert [entry[0] for entry in ordered.mock_calls] == expected_pass * passes + [
        "assign_labels", "remove_short_cells",
    ]
    assert all(call.kwargs["centroid_method"] == centroid for call in ordered.assign_labels.call_args_list)
    assert labels == ([[], [], []] if case == "empty" else [[0], [], [1]])


@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined"])
def test_explicit_and_implicit_two_passes_save_identical_results(tmp_path, acquisition, mode):
    source, _ = acquisition
    artifacts = []
    for name, options in (("default", {}), ("explicit", {"correction_passes": np.int64(2)})):
        output = tmp_path / name
        config = segmentation_config(mode, dict(options, distance_th_units="px"))
        cellSegTrack(source, str(output), **config).segment()
        artifacts.append([(output / file).read_bytes() for file in ("0.npy", "metadata.json")])
    assert artifacts[0] == artifacts[1]


@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined"])
def test_public_correction_counts_and_model_free_reopening(tmp_path, monkeypatch, acquisition, mode):
    source, stack = acquisition
    source_bytes = source.read_bytes()
    output = tmp_path / "five-passes"
    options = dict(distance_th_units="px", centroid_method="geometric", correction_passes=np.uint32(5))
    associate = Mock(wraps=tools.assign_labels)
    correct = Mock(wraps=tools.separate_concatenated_cells)
    monkeypatch.setattr(tools, "assign_labels", associate)
    monkeypatch.setattr(tools, "separate_concatenated_cells", correct)
    cellSegTrack(source, str(output), **segmentation_config(mode, options)).segment()
    assert [call.args[-1]["correction_passes"] for call in correct.call_args_list] == (
        [5] * 5 + ([2, 2] if mode == "combined" else [])
    )
    assert [call.kwargs["centroid_method"] for call in associate.call_args_list] == (
        ["geometric"] * 6 + (["weighted"] * 3 if mode == "combined" else [])
    )
    metadata_bytes = (output / "metadata.json").read_bytes()
    args = json.loads(metadata_bytes)["args"]["conc3D_args"]
    if mode == "combined":
        assert args == {}
    else:
        assert args["correction_passes"] == 5
        assert type(args["correction_passes"]) is int
    reopened = cellSegTrack(source, str(output))
    reopened.load()
    assert reopened._seg_args["model"] is None
    assert reopened.metadata.args["conc3D_args"] == args
    assert (output / "metadata.json").read_bytes() == metadata_bytes
    raster = np.load(output / "0.npy")
    expected = stack > 0
    expected[1] = False
    np.testing.assert_array_equal(raster > 0, expected)
    np.testing.assert_array_equal(
        compute_labels_stack(np.zeros_like(raster[None]), reopened.jitcells, validate_geometry=True)[0],
        raster, strict=True,
    )
    assert source.read_bytes() == source_bytes


@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined"])
def test_invalid_correction_pass_count_fails_before_inference(tmp_path, acquisition, mode):
    source, _ = acquisition
    model = Mock(side_effect=AssertionError("Unexpected inference."))
    options = dict(distance_th_units="px", correction_passes=0)
    with pytest.raises(ValueError, match="correction_passes"):
        cellSegTrack(source, str(tmp_path / "invalid"), **segmentation_config(mode, options, model))
    model.assert_not_called()
