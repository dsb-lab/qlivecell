from copy import deepcopy

import numpy as np
import pytest

from qlivecell.analysis import filter_instances, measure_instances, morph_instances, select_instance_ids
from qlivecell.celltrack.core.segmentation.postprocessing import check_postprocessing_args, postprocess_labels


WIDE_ID = 2**60 + 9
SPACING = (2.1, .6, .35)


@pytest.fixture
def plane():
    labels = np.zeros((19, 21), dtype=np.uint64)
    labels[3:12, 3:12] = WIDE_ID
    labels[6:8, 6:8] = 0
    labels[2, 15] = WIDE_ID
    labels[7:12, 14:18] = 17
    return labels


@pytest.fixture
def stack(plane):
    labels = np.stack((plane, plane, plane))
    labels[0][labels[0] == 17] = 0
    labels[2][labels[2] == WIDE_ID] = 0
    labels[2, 1, 0] = 15
    return labels


def run(labels, config, spacing=None):
    steps = check_postprocessing_args(config, spatial_shape=labels.shape, voxel_size_um=spacing)
    return postprocess_labels(labels, steps)


@pytest.mark.parametrize("config", [None, []])
def test_disabled_identity_without_copy(plane, config):
    view = plane[::-1]
    view.flags.writeable = False
    assert run(view, config) is view
    assert postprocess_labels(view) is view


@pytest.mark.parametrize("bounds, kept", [((20, None), [17, WIDE_ID]), ((None, 20), [17]),
                                        ((20, 20), [17]), ((None, None), [17, WIDE_ID])])
def test_inclusive_whole_instance_thresholds(plane, bounds, kept):
    start = plane.copy()
    result = run(plane, [{"method": "filter_instances", "criteria": {"count": bounds}}])
    np.testing.assert_array_equal(result, filter_instances(plane, kept))
    np.testing.assert_array_equal(plane, start)
    assert result.dtype == plane.dtype


@pytest.mark.parametrize("property_name", ["central_plane_area", "maximum_cross_sectional_area"])
def test_section_area_rejects_complete_zyx_instance(stack, property_name):
    labels = stack.copy()
    labels[1, 7:9, 14:18] = 0
    labels[0][labels[1] == 17] = 17
    measured = measure_instances(labels, spacing=(1, .5, .5),
                                 properties=(property_name, "central_plane"))
    assert measured[17]["central_plane"] == 1
    assert measured[17][property_name] == (3 if property_name == "central_plane_area" else 5)
    config = [{"method": "filter_instances", "criteria": {
        property_name: (5, None), "occupied_z_planes": (2, None),
    }}]
    result = run(labels, config, (None, .5, .5))
    # ID 17 has only 12 pixels on its representative plane and 20 on its
    # maximum section. The 5 µm² gate keeps its whole mask only in the latter.
    kept = [WIDE_ID] if property_name == "central_plane_area" else [17, WIDE_ID]
    np.testing.assert_array_equal(result, filter_instances(labels, kept))


@pytest.mark.parametrize("property_name, required", [
    ("count", ()), ("volume", (0, 1, 2)), ("equivalent_diameter", (0, 1, 2)),
    ("maximum_diameter", (0, 1, 2)), ("central_plane", ()),
    ("central_plane_area", (1, 2)), ("maximum_cross_sectional_area", (1, 2)),
    ("occupied_z_planes", ()), ("z_extent", (0,)), ("extent", ()),
    ("aspect_ratio", (0, 1, 2)), ("component_count", ()),
    ("largest_component_fraction", ()), ("border_distance", (0, 1, 2)), ("border_contact", ()),
])
def test_axes_for_each_zyx_scalar(stack, property_name, required):
    values = measure_instances(stack, spacing=SPACING, properties=property_name)
    minimum = max(float(row[property_name]) for row in values.values())
    criteria = {property_name: (minimum, None)}
    config = [{"method": "filter_instances", "criteria": criteria}]
    partial = tuple(value if axis in required else None for axis, value in enumerate(SPACING))
    expected = filter_instances(stack, select_instance_ids(values, criteria))
    np.testing.assert_array_equal(run(stack, config, partial), expected)
    for axis in required:
        missing = list(partial)
        missing[axis] = None
        with pytest.raises(ValueError, match=rf"{property_name}.*requires.*{'ZYX'[axis]}.*voxel_size_um.*units='px'"):
            run(stack, config, missing)


@pytest.mark.parametrize("property_name, physical", [
    ("area", True), ("solidity", False), ("aspect_ratio", True), ("maximum_diameter", True),
    ("equivalent_diameter", True), ("border_contact", False),
])
def test_yx_scalars_and_full_experiment_calibration(plane, property_name, physical):
    values = measure_instances(plane, spacing=SPACING[-2:], properties=property_name)
    threshold = max(float(row[property_name]) for row in values.values())
    criteria = {property_name: (threshold, None)}
    config = [{"method": "filter_instances", "criteria": criteria}]
    expected = filter_instances(plane, select_instance_ids(values, criteria))
    spacing = (None, *SPACING[-2:]) if physical else None
    np.testing.assert_array_equal(run(plane, config, spacing), expected)
    if physical:
        with pytest.raises(ValueError, match="requires physical calibration"):
            run(plane, config, (None, SPACING[-1]))


def test_singleton_maximum_diameter_needs_only_lateral_steps(plane):
    labels = plane[None]
    criteria = {"maximum_diameter": (1, None)}
    numeric = measure_instances(labels, properties=criteria, spacing=(23, .6, .35))
    expected = filter_instances(labels, select_instance_ids(numeric, criteria))
    config = [{"method": "filter_instances", "criteria": criteria}]
    np.testing.assert_array_equal(run(labels, config, (None, .6, .35)), expected)


def test_partial_union_and_border_selection(stack):
    config = [{"method": "filter_instances", "border_axes": "z",
               "criteria": {"central_plane_area": (.5, None), "border_distance": (0, None)}}]
    with pytest.raises(ValueError, match="central_plane_area, border_distance.*Z, X"):
        run(stack, config, (None, .6, None))
    config[0]["border_axes"] = "x"
    expected_numbers = measure_instances(stack, spacing=SPACING, border_axes="x",
                                         properties=config[0]["criteria"])
    expected = filter_instances(stack, select_instance_ids(expected_numbers, config[0]["criteria"]))
    np.testing.assert_array_equal(run(stack, config, (None, *SPACING[-2:])), expected)


def test_border_contact_and_distance_are_axis_selective(stack):
    config = [{"method": "filter_instances", "criteria": {"border_contact": (1, 1)},
               "border_axes": "x"}]
    expected = filter_instances(stack, [15])
    np.testing.assert_array_equal(run(stack, config), expected)
    config[0]["criteria"] = {"border_distance": (0, 0)}
    np.testing.assert_array_equal(run(stack, config, (None, None, .35)), expected)
    config[0]["border_axes"] = "z"
    assert np.array_equal(run(stack, config, (2.1, None, None)), stack)


@pytest.mark.parametrize("method, params", [
    ("erosion", {"radius": .7}), ("dilation", {"radius": .59, "ownership": "nearest"}),
    ("opening", {"radius": .7}), ("closing", {"radius": .7, "ownership": "conservative"}),
    ("fill_holes", {"max_hole_size": 5., "connectivity": 1}),
    ("remove_fragments", {"min_size": 1., "connectivity": 2}), ("largest_component", {"connectivity": 1}),
])
@pytest.mark.parametrize("scope", ["yx", "plane", "volume"])
def test_exact_morphology_dispatch(stack, method, params, scope):
    labels = stack[1] if scope == "yx" else stack
    original = labels.copy()
    labels.flags.writeable = False
    config = [dict(method=method, **params)]
    if scope != "yx":
        config[0]["scope"] = scope
    saved_config = deepcopy(config)
    if scope == "plane":
        expected = np.stack([morph_instances(p, method, spacing=SPACING[-2:], **params) for p in labels])
        spacing = (None, *SPACING[-2:])
    else:
        spacing = SPACING[-2:] if scope == "yx" else SPACING
        expected = morph_instances(labels, method, spacing=spacing, **params)
    if method == "largest_component":
        spacing = None
    result = run(labels, config, spacing)
    assert result.dtype == original.dtype
    assert config == saved_config
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(labels, original)
    assert set(np.unique(result)) <= set(np.unique(labels))
    changed = (result != 0) & (labels != 0)
    np.testing.assert_array_equal(result[changed], labels[changed])


@pytest.mark.parametrize("on_empty", ["remove", "keep", "raise"])
def test_plane_empty_policy_does_not_change_other_section_ids(on_empty):
    labels = np.zeros((2, 9, 9), dtype=np.uint64)
    labels[0, 4, 4] = WIDE_ID
    labels[1, 2:7, 2:7] = WIDE_ID
    source = labels.copy()
    config = [{"method": "erosion", "scope": "plane", "radius": 1, "radius_units": "px",
               "on_empty": on_empty}]
    if on_empty == "raise":
        with pytest.raises(ValueError, match=f"would remove instance {WIDE_ID}"):
            run(labels, config)
    else:
        result = run(labels, config)
        assert bool(result[0].any()) == (on_empty == "keep")
        assert result[1, 4, 4] == WIDE_ID
        assert np.count_nonzero(result[1]) == 9
    np.testing.assert_array_equal(labels, source)


@pytest.mark.parametrize("ownership", ["conservative", "nearest"])
def test_competing_additions_leave_ties_unowned(ownership):
    labels = np.zeros((2, 6, 8), dtype=np.uint64)
    labels[:, 2, 2] = WIDE_ID
    labels[:, 2, 4] = 4
    config = [{"method": "dilation", "scope": "plane", "radius": 1, "radius_units": "px",
               "ownership": ownership}]
    result = run(labels, config)
    assert not result[:, 2, 3].any()
    assert (result[:, 2, 2] == WIDE_ID).all()
    assert (result[:, 2, 4] == 4).all()


def test_order_uses_original_ids_and_current_geometry():
    labels = np.zeros((8, 8), dtype=np.uint64)
    labels[4, 4] = WIDE_ID
    dilate = {"method": "dilation", "radius": 1, "radius_units": "px"}
    filter_area = {"method": "filter_instances", "units": "px", "criteria": {"area": (3, None)}}
    expected = morph_instances(labels, "dilation", radius=1)
    np.testing.assert_array_equal(run(labels, [dilate, filter_area]), expected)
    assert not run(labels, [filter_area, dilate]).any()


@pytest.mark.parametrize("shape", [(0, 5), (5, 6), (0, 5, 6), (1, 5, 6)])
def test_empty_and_singleton_inputs(shape):
    labels = np.zeros(shape, dtype=np.uint16)
    config = [{"method": "opening", "scope": "plane", "radius": 1, "radius_units": "px"},
              {"method": "filter_instances", "criteria": {"count": (3, None)}}]
    result = run(labels, config)
    assert result.shape == shape and result.dtype == labels.dtype
    assert not result.any() and result is not labels


def test_volume_empty_policy_can_remove_one_section_while_instance_survives():
    labels = np.zeros((5, 9, 9), dtype=np.uint16)
    labels[0, 4, 4] = 7
    labels[1:4, 2:7, 2:7] = 7
    config = [{"method": "erosion", "scope": "volume", "on_empty": "raise",
               "radius": 1, "radius_units": "px"}]
    result = run(labels, config)
    assert not result[0].any() and result[2, 4, 4] == 7


@pytest.mark.parametrize("method, options, units_key", [
    ("erosion", {"radius": .4}, "radius_units"),
    ("fill_holes", {"max_hole_size": 3}, "units"),
    ("remove_fragments", {"min_size": 3}, "units"),
])
def test_plane_and_volume_missing_calibration(stack, method, options, units_key):
    config = [{"method": method, "scope": "plane", **options}]
    with pytest.raises(ValueError, match=f"{method}.*plane.*Y, X.*{units_key}='px'"):
        run(stack, config)
    run(stack, config, (None, .6, .35))
    config[0]["scope"] = "volume"
    with pytest.raises(ValueError, match=f"{method}.*volume.*requires.*Z"):
        run(stack, config, (None, .6, .35))
    config[0][units_key] = "px"
    expected = morph_instances(stack, method, **options)
    np.testing.assert_array_equal(run(stack, config), expected)


@pytest.mark.parametrize("config, error, match", [
    ({}, TypeError, "must be a list"),
    ((), TypeError, "must be a list"),
    ([None], TypeError, "must be a dictionary"),
    ([{}], ValueError, "method name"),
    ([{"method": []}], ValueError, "method name"),
    ([{"method": "kde_threshold"}], ValueError, "Unsupported"),
    ([{"method": "compact_labels"}], ValueError, "Unsupported"),
    ([{"method": "outer_regions"}], ValueError, "Unsupported"),
    ([{"method": "instance_contacts"}], ValueError, "Unsupported"),
    ([{"method": "filter_instances"}], ValueError, "nonempty"),
    ([{"method": "filter_instances", "criteria": {}}], ValueError, "nonempty"),
    ([{"method": "filter_instances", "criteria": {"area": (0, None)}}], ValueError, "unsupported for ZYX"),
    ([{"method": "filter_instances", "criteria": {"solidity": (0, None)}}], ValueError, "unsupported for ZYX"),
    ([{"method": "filter_instances", "criteria": {"bbox": (0, None)}}], ValueError, "unsupported"),
    ([{"method": "filter_instances", "criteria": {"count": 3}}], ValueError, "pair"),
    ([{"method": "filter_instances", "criteria": {"count": (4, 3)}}], ValueError, "minimum"),
    ([{"method": "filter_instances", "criteria": {"count": (float("nan"), 3)}}], ValueError, "finite"),
    ([{"method": "filter_instances", "criteria": {"count": (True, 3)}}], TypeError, "real number"),
    ([{"method": "filter_instances", "criteria": {"count": (1, None)}, "scope": "plane"}], ValueError, "inapplicable"),
    ([{"method": "filter_instances", "criteria": {"count": (1, None)}, "border_axes": "x"}], ValueError, "requires a border"),
    ([{"method": "filter_instances", "criteria": {"border_contact": (1, 1)}, "border_axes": "zz"}], ValueError, "distinct axes"),
    ([{"method": "filter_instances", "criteria": {"count": (1, None)}, "connectivity": 1}], ValueError, "requires a component"),
    ([{"method": "filter_instances", "criteria": {"count": (1, None)}, "units": ["px"]}], ValueError, "units must"),
    ([{"method": "erode", "scope": "plane", "radius": 1}], ValueError, "Unsupported"),
    ([{"method": "erosion", "radius": 1}], ValueError, "requires scope"),
    ([{"method": "erosion", "scope": "slice", "radius": 1}], ValueError, "requires scope"),
    ([{"method": "erosion", "scope": "plane"}], ValueError, "requires radius"),
    ([{"method": "erosion", "scope": "plane", "radius": True}], TypeError, "radius must be a real"),
    ([{"method": "erosion", "scope": "plane", "radius": -1}], ValueError, "nonnegative"),
    ([{"method": "erosion", "scope": "plane", "radius": 1, "units": "px"}], ValueError, "inapplicable"),
    ([{"method": "erosion", "scope": "plane", "radius": 1, "radius_units": "mm"}], ValueError, "radius_units must"),
    ([{"method": "fill_holes", "scope": "plane", "max_hole_size": 2, "units": "px", "connectivity": 3}], ValueError, "between 1 and 2"),
    ([{"method": "remove_fragments", "scope": "plane", "units": "px"}], ValueError, "requires min_size"),
    ([{"method": "largest_component", "scope": "plane", "units": "px"}], ValueError, "inapplicable"),
    ([{"method": "largest_component", "scope": "plane", "on_empty": "ignore"}], ValueError, "on_empty"),
    ([{"method": "dilation", "scope": "volume", "radius": 1, "radius_units": "px", "ownership": "any"}], ValueError, "ownership"),
])
def test_invalid_config_is_rejected_without_raster_processing(config, error, match):
    with pytest.raises(error, match=match):
        check_postprocessing_args(config, spatial_shape=(2, 3, 5), voxel_size_um=(1, 1, 1))


@pytest.mark.parametrize("shape", [(2,), (1, 2, 3, 4), (True, 2), (-1, 4), (3.2, 3)])
def test_invalid_spatial_shape(shape):
    with pytest.raises(ValueError, match="spatial_shape"):
        check_postprocessing_args([{"method": "largest_component"}], spatial_shape=shape)


@pytest.mark.parametrize("spacing, error, match", [
    ((0, 1), ValueError, "strictly positive"), ((object(), 1), TypeError, "voxel_size_um"),
    ((float("inf"), 1), ValueError, "finite"), ("yx", TypeError, "sequence"),
    (1, TypeError, "sequence"), ((1,), ValueError, "must match"),
])
def test_invalid_calibration(spacing, error, match):
    config = [{"method": "dilation", "radius": 1}]
    with pytest.raises(error, match=match):
        check_postprocessing_args(config, spatial_shape=(5, 5), voxel_size_um=spacing)


def test_yx_rejects_volume_scope_and_zyx_only_measurements(plane):
    with pytest.raises(ValueError, match="requires ZYX"):
        run(plane, [{"method": "largest_component", "scope": "volume"}])
    with pytest.raises(ValueError, match="unsupported for YX"):
        run(plane, [{"method": "filter_instances", "criteria": {"z_extent": (1, None)}}])


def test_nested_settings_are_detached_and_operations_can_repeat(plane):
    limits = [20, None]
    config = [{"method": "filter_instances", "criteria": {"count": limits}}] * 2
    steps = check_postprocessing_args(config, spatial_shape=plane.shape)
    limits[0] = 90
    assert len(steps) == 2 and steps[0]["criteria"] is not steps[1]["criteria"]
    expected = filter_instances(plane, [17, WIDE_ID])
    np.testing.assert_array_equal(postprocess_labels(plane, steps), expected)


def test_negative_labels_fail_for_active_plane_steps():
    labels = -np.ones((2, 5, 5), dtype=np.int16)
    with pytest.raises(ValueError, match="nonnegative"):
        run(labels, [{"method": "largest_component", "scope": "plane"}])


def test_explicit_none_uses_standalone_border_and_morphology_defaults(plane):
    config = [
        {"method": "fill_holes", "max_hole_size": 4, "units": "px", "connectivity": None},
        {"method": "filter_instances", "criteria": {"border_contact": (0, 0)}, "border_axes": None},
    ]
    edited = morph_instances(plane, "fill_holes", max_hole_size=4)
    numbers = measure_instances(edited, properties="border_contact")
    retained = select_instance_ids(numbers, config[1]["criteria"])
    np.testing.assert_array_equal(run(plane, config), filter_instances(edited, retained))


def test_singleton_z_volume_morphology_keeps_its_physical_scope(plane):
    labels = plane[None, :, :]
    config = [{"method": "erosion", "scope": "volume", "radius": .25}]
    with pytest.raises(ValueError, match="requires physical calibration for Z"):
        run(labels, config, (None, .6, .35))
    volume = run(labels, config, (.2, .6, .35))
    config[0]["scope"] = "plane"
    sliced = run(labels, config, (None, .6, .35))
    np.testing.assert_array_equal(volume, morph_instances(labels, "erosion", spacing=(.2, .6, .35), radius=.25))
    assert not volume.any()
    np.testing.assert_array_equal(sliced, labels)
