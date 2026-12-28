"""Cross-Z configuration checks through both segmentation entry points."""

import json
from unittest.mock import Mock

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.segmentation import check_and_fill_concatenation3D_args
from qlivecell.celltrack.core.segmentation.segmentation_tools import compute_overlap_measure


@pytest.mark.parametrize("key", ["do_3Dconcatenation", "relative_overlap", "use_full_matrix_to_compute_overlap"])
@pytest.mark.parametrize("value", [0, 1, "False", None])
def test_flags_require_booleans(key, value):
    with pytest.raises(ValueError, match=key):
        check_and_fill_concatenation3D_args({key: value})


@pytest.mark.parametrize("key", ["z_neighborhood", "near_th_cellbarriers", "min_cell_planes"])
@pytest.mark.parametrize("value", [-1, 1.5, 2.0, np.float32(1), np.nan, np.inf, "2", True, np.bool_(False),
                                   np.timedelta64(2, "D")])
def test_counts_require_nonnegative_integers(key, value):
    with pytest.raises(ValueError, match=key):
        check_and_fill_concatenation3D_args({key: value})


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, np.longdouble("inf"), "0.5", None, True, np.bool_(False),
                                   np.timedelta64(1, "D"), 0.3 + 0j, np.array(.3)])
def test_overlap_gradient_requires_a_finite_real(value):
    with pytest.raises(ValueError, match="overlap_gradient_th"):
        check_and_fill_concatenation3D_args({"overlap_gradient_th": value})


@pytest.mark.parametrize("value", [np.float32(np.nan), np.float64(np.inf), np.bool_(True),
                                   np.timedelta64(1, "D"), 10**400])
def test_distance_rejects_nonfinite_or_nonnumeric_values(value):
    with pytest.raises(ValueError, match="distance_th"):
        check_and_fill_concatenation3D_args({"distance_th": value})


@pytest.mark.parametrize("dtype", [int, np.int8, np.int64, np.uint32, np.uint64])
@pytest.mark.parametrize("gradient", [0, 1, np.float32(.3), np.float64(.25), np.longdouble(.4)])
def test_numeric_boundaries_and_numpy_scalars(dtype, gradient):
    args = check_and_fill_concatenation3D_args({
        "distance_th": np.float32(.25), "distance_th_units": np.str_("px"),
        "do_3Dconcatenation": np.bool_(True), "relative_overlap": np.bool_(False),
        "use_full_matrix_to_compute_overlap": np.bool_(True), "z_neighborhood": dtype(1),
        "near_th_cellbarriers": dtype(0), "min_cell_planes": dtype(0), "overlap_gradient_th": gradient,
    })
    assert args["overlap_gradient_th"] is gradient
    assert args["near_th_cellbarriers"] == args["min_cell_planes"] == 0
    stack = np.ones((3, 5, 5), dtype=np.uint16)
    masks = [[np.array([[2, 2]], dtype=np.uint16)] for _ in stack]
    assert compute_overlap_measure(stack, [[0], [0], [0]], masks, True, False,
                                   args["z_neighborhood"]) == [[100., 100., 100.]]


def test_disabled_association_ignores_unused_options():
    args = dict(do_3Dconcatenation=np.bool_(False), distance_th=-1, distance_th_units="legacy",
                z_neighborhood=-1, near_th_cellbarriers=.5, min_cell_planes=-10, overlap_gradient_th=np.nan)
    resolved = check_and_fill_concatenation3D_args(args)
    assert all(resolved[key] is value for key, value in args.items())
    with pytest.raises(ValueError, match="Unknown 3D concatenation argument"):
        check_and_fill_concatenation3D_args({**args, "unused_typo": 0})


@pytest.fixture
def images(tmp_path):
    plane = np.zeros((12, 12), dtype=np.uint16)
    plane[3:7, 4:8] = 100
    volume = np.stack([plane, plane, plane])
    source = tmp_path / "source.ome.tif"
    tifffile.imwrite(source, volume, ome=True, photometric="minisblack", metadata={"axes": "ZYX"})
    single = tmp_path / "single.ome.tif"
    tifffile.imwrite(single, plane, ome=True, photometric="minisblack", metadata={"axes": "YX"})
    return source, single, volume


@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined", "single-plane"])
@pytest.mark.parametrize("key,value", [("overlap_gradient_th", np.nan), ("z_neighborhood", -1),
                                       ("min_cell_planes", -1), ("distance_th_units", "voxels")])
def test_invalid_active_settings_fail_before_inference(tmp_path, images, mode, key, value):
    source, single, _ = images
    model = Mock(return_value=None)
    config = dict(method="custom2D", model=model, input_channels=[0])
    active = {key: value}
    kwargs = {}
    if mode == "singleton":
        config = [dict(config, name="first", concatenation3D_args=active)]
    elif mode == "combined":
        config = [dict(config, name="first", concatenation3D_args={"distance_th_units": "px"}),
                  dict(config, name="second", concatenation3D_args=active)]
        kwargs["combined_segmentation_args"] = dict(
            method="complementary", inputs=["first", "second"], output="final", overlap_threshold=.5,
        )
    else:
        kwargs["concatenation3D_args"] = active
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match=key):
        cellSegTrack(single if mode == "single-plane" else source, str(output), segmentation_args=config, **kwargs)
    model.assert_not_called()
    assert not output.exists()


def section(image):
    return (image[0] > 0).astype(np.uint16)


@pytest.mark.parametrize("mode", ["dictionary", "combined", "volume", "single-plane"])
def test_valid_workflows_retain_native_geometry(tmp_path, images, mode):
    source, single, volume = images
    invalid_inactive = dict(do_3Dconcatenation=False, overlap_gradient_th=np.nan, z_neighborhood=-1)
    config = dict(method="custom2D", model=section, input_channels=[0])
    kwargs = {}
    if mode == "combined":
        config = [dict(config, name="unlinked", concatenation3D_args=invalid_inactive),
                  dict(config, name="linked", concatenation3D_args=dict(
                      distance_th_units="px", z_neighborhood=np.uint64(0), min_cell_planes=np.uint8(0),
                  ))]
        kwargs["combined_segmentation_args"] = dict(
            method="complementary", inputs=["linked", "unlinked"], output="final", overlap_threshold=.5,
        )
    elif mode == "volume":
        def segment_volume(image):
            return (image[:, 0] > 0).astype(np.uint16)

        config.update(method="custom3D", model=segment_volume)
        kwargs["concatenation3D_args"] = dict(do_3Dconcatenation="ignored", min_cell_planes=-1)
    elif mode == "single-plane":
        kwargs["concatenation3D_args"] = dict(z_neighborhood=0, near_th_cellbarriers=0, overlap_gradient_th=1.)
    else:
        kwargs["concatenation3D_args"] = invalid_inactive
    output = tmp_path / "valid"
    tracker = cellSegTrack(single if mode == "single-plane" else source, str(output), segmentation_args=config, **kwargs)
    tracker.segment()
    labels = np.load(output / "0.npy")
    expected = volume[:1] if mode == "single-plane" else volume
    np.testing.assert_array_equal(labels > 0, expected > 0)
    assert np.unique(labels[labels > 0]).size == (3 if mode == "dictionary" else 1)


def test_combined_direct_volume_still_rejects_cross_z_options(tmp_path, images):
    source, _, _ = images
    model = Mock(return_value=None)
    sources = [dict(name="planes", method="custom2D", model=section, input_channels=[0],
                    concatenation3D_args={"distance_th_units": "px"}),
               dict(name="volume", method="custom3D", model=model, input_channels=[0],
                    concatenation3D_args={"do_3Dconcatenation": False})]
    with pytest.raises(ValueError, match="Direct volumetric predictions already have Z identities"):
        cellSegTrack(source, str(tmp_path / "invalid"), segmentation_args=sources,
                     combined_segmentation_args=dict(method="complementary", inputs=["planes", "volume"],
                                                     output="final", overlap_threshold=.5))
    model.assert_not_called()


@pytest.mark.parametrize("gradient", [np.longdouble(value) for value in (".3", "1.25", "1.75", "-.6", "-.4")])
def test_numpy_settings_work_through_segmentation_and_metadata(tmp_path, images, gradient):
    image, _, volume = images
    tracker = cellSegTrack(
        image, str(tmp_path / "numpy-options"),
        segmentation_args=dict(method="custom2D", model=section, input_channels=[0]),
        concatenation3D_args=dict(
            do_3Dconcatenation=np.bool_(True), distance_th=np.float32(3), distance_th_units=np.str_("px"),
            relative_overlap=np.bool_(True), use_full_matrix_to_compute_overlap=np.bool_(False),
            z_neighborhood=np.uint64(0), min_cell_planes=np.uint8(0), near_th_cellbarriers=np.int16(0),
            overlap_gradient_th=gradient,
        ),
    )
    tracker.segment()
    assert tracker._conc3D_args["overlap_gradient_th"] is gradient
    output = tmp_path / "numpy-options"
    np.testing.assert_array_equal(np.load(output / "0.npy") > 0, volume > 0)
    args = json.loads((output / "metadata.json").read_text())["args"]["conc3D_args"]
    assert args["do_3Dconcatenation"] is True and args["use_full_matrix_to_compute_overlap"] is False
    assert args["distance_th"] == 3 and args["overlap_gradient_th"] == float(gradient)

@pytest.mark.parametrize("gradient", [10**400, -(10**400), np.finfo(np.longdouble).max,
                                      np.nextafter(np.longdouble(1.5), np.longdouble(2))])
def test_finite_gradient_validation_does_not_narrow_the_scalar(gradient):
    args = check_and_fill_concatenation3D_args({"overlap_gradient_th": gradient})
    assert args["overlap_gradient_th"] is gradient


def signed_section(image):
    return (image[0] != 0).astype(np.uint16)


@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined"])
@pytest.mark.parametrize("profile,gradient,cut", [([10, -5, 10], 1.25, True),
                                                  ([10, -5, 10], 1.75, False),
                                                  ([-10, -15, -10], -.6, True),
                                                  ([-10, -15, -10], -.4, False)])
def test_signed_profiles_through_public_segmentation(tmp_path, mode, profile, gradient, cut):
    volume = np.zeros((3, 12, 12), dtype=np.int16)
    volume[:, 3:7, 4:8] = np.asarray(profile)[:, None, None]
    image = tmp_path / "signed.ome.tif"
    tifffile.imwrite(image, volume, ome=True, photometric="minisblack", metadata={"axes": "ZYX"})
    options = dict(distance_th_units="px", overlap_gradient_th=np.longdouble(gradient))
    source = dict(method="custom2D", model=signed_section, input_channels=[0])
    kwargs = {}
    if mode == "dictionary":
        kwargs["concatenation3D_args"] = options
    elif mode == "singleton":
        source = [dict(source, name="signed", concatenation3D_args=options)]
    else:
        source = [dict(source, name=name, concatenation3D_args=options) for name in ("first", "second")]
        kwargs["combined_segmentation_args"] = dict(method="complementary", inputs=["first", "second"],
                                                    output="result", overlap_threshold=.5)
    output = tmp_path / "result"
    tracker = cellSegTrack(image, str(output), segmentation_args=source, **kwargs)
    tracker.segment()
    labels = np.load(output / "0.npy")
    expected = volume != 0
    if cut:
        expected[1] = False
    np.testing.assert_array_equal(labels != 0, expected)
    if mode != "combined":
        args = json.loads((output / "metadata.json").read_text())["args"]["conc3D_args"]
        assert args["overlap_gradient_th"] == gradient
