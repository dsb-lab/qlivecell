from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import pytest
import tifffile

from qlivecell import tif_reader_5D
from qlivecell.celltrack.core.artifitial_data_utils.toy_data_utils import render_cells_to_tiff
from qlivecell.celltrack.core.tools.input_tools import resolve_image_files


@pytest.mark.parametrize("slices, voxel_size, xy_radius", [
    (1, (1.5, .30, .30), (10, 10)),
    (5, (1.5, .30, .20), (10, 15)),
])
def test_synthetic_tiff_preserves_axis_calibration_and_pixels(tmp_path, slices, voxel_size, xy_radius):
    shape = (2, slices, 1, 27, 38)
    centers_x = [17, 20]
    center_z = slices // 2
    positions = [{"x": [x], "y": [13], "z": [center_z], "r": [3.]} for x in centers_x]
    path = tmp_path / "synthetic.ome.tif"
    image = render_cells_to_tiff(path, positions, shape=shape, voxel_size=voxel_size,
                                 blur_sigma_um=0, background=0, center_mode="none", reflect_bounds=False)

    zz, yy, xx = np.indices(shape[1:2] + shape[-2:])
    ry, rx = xy_radius
    expected = np.zeros(shape, dtype=np.uint8)
    for t, center_x in enumerate(centers_x):
        ellipsoid = ((zz - center_z) / 2.)**2 + ((yy - 13) / ry)**2 + ((xx - center_x) / rx)**2 <= 1.
        expected[t, :, 0] = 255 * ellipsoid

    assert image.dtype == np.uint8
    np.testing.assert_array_equal(image, expected)
    actual, calibration = tif_reader_5D(path)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.uint8
    z = voxel_size[0] if slices > 1 else None
    assert calibration["voxel_size"] == [z, *voxel_size[1:]]
    assert calibration["time_interval_s"] is None and calibration["elapsed_times_s"] is None
    assert calibration["acquisition_datetime"] is None
    with tifffile.TiffFile(path) as tif:
        assert tif.series[0].kind == "ome"
        np.testing.assert_array_equal(tif.asarray().reshape(shape), expected)
        pixels = ElementTree.fromstring(tif.ome_metadata).find(".//{*}Pixels")
        for axis, value in zip("ZYX", voxel_size):
            assert float(pixels.get(f"PhysicalSize{axis}")) == value
            assert pixels.get(f"PhysicalSize{axis}Unit") == "µm"
        assert [int(pixels.get(f"Size{axis}")) for axis in "TZCYX"] == list(shape)


def test_separate_synthetic_frames_keep_compound_name_order(tmp_path):
    for t in (1, 0):
        positions = {"x": [12+t], "y": [12], "z": [0], "r": [3.]}
        render_cells_to_tiff(tmp_path / f"t{10+t:04d}.ome.tif", positions,
                             shape=(1, 1, 1, 27, 29), voxel_size=(1.5, .30, .30),
                             blur_sigma_um=0, center_mode="none", reflect_bounds=False)
    files, indices = resolve_image_files(tmp_path, "t{:04d}")
    assert indices == [10, 11]
    assert files == [str(tmp_path / f"t{t:04d}.ome.tif") for t in indices]
    first, _ = tif_reader_5D(files[0])
    second, _ = tif_reader_5D(files[1])
    np.testing.assert_array_equal(second, np.roll(first, 1, axis=-1))


def test_synthetic_writer_rejects_bad_destination_and_unknown_rendering_scale(tmp_path):
    with pytest.raises(ValueError, match=r"must end in \.ome\.tif"):
        render_cells_to_tiff(tmp_path / "synthetic.tif", {})
    with pytest.raises(ValueError, match="known, positive voxel sizes"):
        render_cells_to_tiff(tmp_path / "synthetic.ome.tif", {}, voxel_size=(None, .30, .20))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("late", [False, True])
def test_synthetic_writer_preserves_existing_destination(tmp_path, late):
    path = tmp_path / "old.ome.tif"
    positions = {"x": [12], "y": [12], "z": [0], "r": [3.]}
    contents = b"existing output"
    if not late:
        path.write_bytes(contents)

    def occupy_destination(volume, **kwargs):
        path.write_bytes(contents)
        return volume

    with patch("scipy.ndimage.gaussian_filter", side_effect=occupy_destination) as blur:
        with pytest.raises(FileExistsError):
            render_cells_to_tiff(path, positions, shape=(1, 1, 1, 27, 29), voxel_size=(1.5, .30, .30))
    assert blur.call_count == int(late)
    assert path.read_bytes() == contents
