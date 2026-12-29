"""Centroid choice changes only the section positions used for cross-Z links."""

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


@pytest.mark.parametrize("intensities", [(5, 5, 5), (0, 0, 0), (1, 9, 2), (1, -3, 2)])
def test_mask_coordinates_against_arithmetic_centroids(intensities):
    stack = np.zeros((2, 10, 11), dtype=np.int16)
    xy = np.array([(1, 1), (5, 1), (1, 7)], dtype=np.uint16)
    x, y = xy.T
    stack[0, y, x] = intensities
    mask = [[xy], []]
    for method in ("weighted", "geometric"):
        rows, columns = tools.extract_cell_centers(stack, mask, mask, centroid_method=method)
        if method == "geometric" or sum(intensities) == 0:
            expected = (7 / 3, 3.)
        else:
            expected = (np.dot(x, intensities) / sum(intensities), np.dot(y, intensities) / sum(intensities))
        assert rows[1] == columns[1] == []
        np.testing.assert_array_equal([columns[0][0], rows[0][0]], expected)


@pytest.mark.parametrize("method", ["weighted", "geometric"])
@pytest.mark.parametrize("points,expected", [
    ([[(2, 4), (10, 4)], [(6, 4)]], [[0, 1], [0]]),
    ([[(4, 4)], [(4, 3), (4, 5)]], [[0], [0, 1]]),
    ([[(4, 4)], [(4, 7), (4, 5)]], [[0], [1, 0]]),
    ([[(4, 4)], [], [(4, 4)]], [[0], [], [1]]),
])
def test_predecessor_order_competition_and_missing_sections(method, points, expected):
    stack = np.ones((len(points), 12, 12), dtype=np.uint16)
    masks = [[np.array([xy], dtype=np.uint16) for xy in plane] for plane in points]
    assert tools.assign_labels(stack, masks, masks, 5., (1., 1.), centroid_method=method) == expected
    for plane in expected:
        assert len(plane) == len(set(plane))


@pytest.mark.parametrize("method", ["weighted", "geometric"])
@pytest.mark.parametrize("threshold,expected", [(5.0, [[0], [1]]), (np.nextafter(5., 6.), [[0], [0]])])
def test_calibrated_distance_cutoff_is_strict(method, threshold, expected):
    stack = np.ones((2, 8, 8), dtype=np.uint16)
    masks = [[np.array([[3, 3]], dtype=np.uint16)], [np.array([[4, 4]], dtype=np.uint16)]]
    assert tools.assign_labels(stack, masks, masks, threshold, (3., 4.), centroid_method=method) == expected


def asymmetric_stack():
    stack = np.zeros((3, 18, 19), dtype=np.uint16)
    stack[:, 7:11, 5:13] = 1
    stack[0, 7:11, 5] = 400
    stack[1, 7:11, 12] = 30
    stack[2, 7:11, 5] = 400
    return stack


@pytest.mark.parametrize("method", ["geometric", "weighted"])
@pytest.mark.parametrize("correction", ["valley", None])
def test_selected_centroid_is_used_for_every_pass(monkeypatch, method, correction):
    stack = asymmetric_stack()
    xy = np.array([(x, y) for y in range(7, 11) for x in range(5, 13)], dtype=np.uint16)
    masks = [[xy] for _ in stack]
    outlines = [[xy] for _ in stack]
    assign = Mock(wraps=tools.assign_labels)
    barriers = Mock(wraps=tools.detect_cell_barriers)
    remove = Mock(wraps=tools._remove_barrier_sections)
    monkeypatch.setattr(tools, "assign_labels", assign)
    monkeypatch.setattr(tools, "detect_cell_barriers", barriers)
    monkeypatch.setattr(tools, "_remove_barrier_sections", remove)

    options = check_and_fill_concatenation3D_args(dict(centroid_method=method, correction_method=correction))
    labels = tools.concatenate_to_3D(stack, outlines, masks, options, 3., (1., 1.))
    if method == "weighted":
        assert labels == [[0], [1], [2]]
    elif correction == "valley":
        assert labels == [[0], [], [1]]
    else:
        assert labels == [[0], [0], [0]]
    assert assign.call_count == (3 if correction == "valley" else 1)
    assert barriers.call_count == remove.call_count == (2 if correction == "valley" else 0)
    assert all(call.kwargs["centroid_method"] == method for call in assign.call_args_list)
    assert all(call.args[0] is stack for call in barriers.call_args_list)


@pytest.mark.parametrize("key,value", [
    ("association_method", "other"), ("association_method", None),
    ("association_method", ["centroid"]), ("association_method", False),
    ("centroid_method", "centroid"), ("centroid_method", None),
    ("centroid_method", np.array(["geometric"])), ("centroid_method", 1),
])
def test_validate_active_settings(key, value):
    with pytest.raises(ValueError, match=key):
        check_and_fill_concatenation3D_args({key: value, "correction_method": None})
    inactive = check_and_fill_concatenation3D_args({key: value, "do_3Dconcatenation": False})
    assert inactive[key] is value


@pytest.mark.parametrize("enabled", [False, True])
def test_unknown_names_remain_invalid(enabled):
    with pytest.raises(ValueError, match="Unknown 3D concatenation argument.*centroids"):
        check_and_fill_concatenation3D_args(dict(do_3Dconcatenation=enabled, centroids="geometric"))


@pytest.fixture
def acquisition(tmp_path):
    stack = asymmetric_stack()
    path = tmp_path / "source.ome.tif"
    tifffile.imwrite(path, stack, ome=True, photometric="minisblack", metadata={"axes": "ZYX"})
    return path, stack


def segment_plane(image):
    return (image[0] > 0).astype(np.uint16)


def segment_volume(image):
    return (image[:, 0] > 0).astype(np.uint16)


def workflow_args(mode, options, center="weighted_centroid"):
    config = dict(method="custom2D", model=segment_plane, input_channels=[0], compute_center_method=center)
    if mode == "dictionary":
        return dict(segmentation_args=config, concatenation3D_args=options)
    first = dict(config, name="first", concatenation3D_args=options)
    if mode == "singleton":
        return dict(segmentation_args=[first])
    second = dict(config, name="second", concatenation3D_args=dict(distance_th_units="px", correction_method=None))
    operations = [
        dict(method="complementary", inputs=["first", "second"], output="joined", overlap_threshold=.5),
        dict(method="complementary", inputs=["joined", "first"], output="final", overlap_threshold=.5),
    ]
    return dict(segmentation_args=[first, second], combined_segmentation_args=operations)


@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined"])
@pytest.mark.parametrize("correction", [None, "valley"])
def test_public_geometric_config_and_reopening(acquisition, tmp_path, monkeypatch, mode, correction):
    source, stack = acquisition
    source_bytes = source.read_bytes()
    options = dict(association_method="centroid", centroid_method="geometric",
                   correction_method=correction, distance_th_units="px")
    associate = Mock(wraps=tools.assign_labels)
    monkeypatch.setattr(tools, "assign_labels", associate)
    output = tmp_path / "geometric"
    cellSegTrack(source, str(output), **workflow_args(mode, options)).segment()
    calls = ["geometric"] * (1 if correction is None else 3)
    if mode == "combined":
        calls.append("weighted")
    assert [call.kwargs["centroid_method"] for call in associate.call_args_list] == calls

    raster = np.load(output / "0.npy")
    expected = stack > 0
    if mode != "combined" and correction == "valley":
        expected[1] = False
    np.testing.assert_array_equal(raster > 0, expected)
    metadata_path = output / "metadata.json"
    before = metadata_path.read_bytes()
    args = json.loads(before)["args"]["conc3D_args"]
    if mode == "combined":
        assert args == {}
    else:
        assert all(args[key] == value for key, value in options.items())
        assert len(np.unique(raster[raster > 0])) == (1 if correction is None else 2)
    reopened = cellSegTrack(source, str(output))
    reopened.load()
    observed = compute_labels_stack(np.zeros_like(raster[None]), reopened.jitcells, validate_geometry=True)
    np.testing.assert_array_equal(observed[0], raster, strict=True)
    assert reopened._seg_args["model"] is None
    assert reopened.metadata.args["conc3D_args"] == args
    assert metadata_path.read_bytes() == before and source.read_bytes() == source_bytes


@pytest.mark.parametrize("centroid", ["geometric", "weighted"])
@pytest.mark.parametrize("center", ["centroid", "weighted_centroid"])
def test_centroid_linking_is_independent_of_reported_center(acquisition, tmp_path, centroid, center):
    source, stack = acquisition
    output = tmp_path / "independent"
    options = dict(centroid_method=centroid, correction_method=None, distance_th_units="px")
    cellSegTrack(source, str(output), **workflow_args("dictionary", options, center)).segment()
    raster = np.load(output / "0.npy")
    assert len(np.unique(raster[raster > 0])) == (1 if centroid == "geometric" else 3)
    reopened = cellSegTrack(source, str(output))
    reopened.load()
    assert reopened._seg_args["compute_center_method"] == center
    first = reopened.jitcells[0]
    _, x = np.where(stack[0] > 0)
    weights = None if center == "centroid" else stack[0][stack[0] > 0]
    np.testing.assert_allclose(first.centersj[0][0], np.average(x, weights=weights), atol=1e-6)


@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined"])
@pytest.mark.parametrize("correction", [None, "valley"])
def test_implicit_and_explicit_weighted_are_byte_identical(acquisition, tmp_path, mode, correction):
    source, _ = acquisition
    files = []
    for name in ("default", "explicit"):
        settings = dict(distance_th_units="px", correction_method=correction)
        if name == "explicit":
            settings.update(association_method="centroid", centroid_method="weighted")
        output = tmp_path / name
        cellSegTrack(source, str(output), **workflow_args(mode, settings)).segment()
        files.append([(output / name).read_bytes() for name in ("0.npy", "metadata.json")])
    assert files[0] == files[1]


@pytest.mark.parametrize("setting", ["disabled", "volume"])
def test_disabled_and_native_3d_bypass_linking(acquisition, tmp_path, monkeypatch, setting):
    source, stack = acquisition
    monkeypatch.setattr(workflow, "concatenate_to_3D", Mock(side_effect=AssertionError("unexpected association")))
    options = dict(association_method="ignored", centroid_method="ignored")
    if setting == "disabled":
        options["do_3Dconcatenation"] = False
        config = workflow_args("dictionary", options)
    else:
        config = dict(segmentation_args=dict(method="custom3D", model=segment_volume, input_channels=[0]),
                      concatenation3D_args=options)
    output = tmp_path / setting
    cellSegTrack(source, str(output), **config).segment()
    labels = np.load(output / "0.npy")
    np.testing.assert_array_equal(labels > 0, stack > 0)
    assert len(np.unique(labels[labels > 0])) == (3 if setting == "disabled" else 1)
