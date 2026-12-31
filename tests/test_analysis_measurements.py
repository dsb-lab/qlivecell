from itertools import product

import numpy as np
import pytest
from scipy.spatial.distance import pdist
from skimage.measure import regionprops

from qlivecell.analysis import measure_instances


def test_native_calibration_and_empty_planes():
    wide = 2**64 - 2
    labels = np.zeros((6, 9, 12), dtype=np.uint64)
    labels[1, 2:4, 3:6] = wide
    labels[4, 2:4, 3:6] = wide
    labels[1, 0, 0] = 3
    rows = measure_instances(labels, spacing=(4, 2, 0.5), border_axes="yx")
    assert list(rows) == [3, wide]
    cell = rows[wide]
    assert cell["count"] == 12
    assert cell["volume"] == 48
    assert cell["equivalent_diameter"] == pytest.approx((6 * 48 / np.pi)**(1 / 3))
    assert cell["bbox"] == ((1, 5), (2, 4), (3, 6))
    assert cell["central_plane"] == 1
    assert cell["central_plane_area"] == cell["maximum_cross_sectional_area"] == 6
    assert cell["occupied_z_planes"] == 2
    assert cell["z_extent"] == 16
    assert cell["border_distance"] == 1.5
    assert rows[3]["border_contact"]
    assert cell["extent"] == .5
    assert cell["aspect_ratio"] == pytest.approx(16 / 1.5)
    assert measure_instances(labels, properties="central_plane", central_planes={wide: 4})[wide] == {"central_plane": 4}


@pytest.mark.parametrize("ndim", [2, 3])
def test_maximum_diameter_against_all_pairs(ndim):
    random = np.random.default_rng(814)
    spacing = np.linspace(.4, 2.2, ndim)
    for _ in range(10):
        labels = (random.random((9,) * ndim) > .67).astype(np.int32)
        rows = measure_instances(labels[:, ::-1], properties="maximum_diameter", spacing=spacing)
        expected = pdist(np.argwhere(labels[:, ::-1]) * spacing).max()
        assert rows[1]["maximum_diameter"] == pytest.approx(expected)


@pytest.mark.parametrize("direction", [(0, 1, 2), (1, 1, 1), (2, 1, 0)])
def test_rank_deficient_diameter(direction):
    points = np.arange(6)[:, None] * direction
    labels = np.zeros((11, 11, 11), int)
    labels[tuple(points.T)] = 1
    row = measure_instances(labels, properties="maximum_diameter", spacing=(3, 2, 1))[1]
    assert row["maximum_diameter"] == pytest.approx(np.linalg.norm(points[-1] * (3, 2, 1)))


def test_oblique_coplanar_diameter():
    points = np.array([(a, b, a + b) for a, b in product(range(4), repeat=2)])
    labels = np.zeros((4, 4, 7), int)
    labels[tuple(points.T)] = 6
    assert measure_instances(labels, properties="maximum_diameter")[6]["maximum_diameter"] == pytest.approx(pdist(points).max())


def test_2d_against_regionprops_and_component_adjacency():
    labels = np.zeros((10, 10), dtype=np.uint32)
    labels[1:4, 1:4] = 2
    labels[2, 2] = 0
    labels[4, 4] = 2
    labels.flags.writeable = False
    properties = ["count", "area", "solidity", "component_sizes", "component_count",
                  "largest_component_fraction", "extent", "equivalent_diameter"]
    row = measure_instances(labels, properties=properties, spacing=(2, 3))[2]
    region = regionprops(labels, spacing=(2, 3))[0]
    assert row["count"] == 9
    assert row["area"] == region.area == 54
    assert row["solidity"] == region.solidity
    assert row["equivalent_diameter"] == pytest.approx(region.equivalent_diameter_area)
    assert row["extent"] == region.extent
    assert row["component_sizes"] == (8, 1)
    assert row["component_count"] == 2
    assert row["largest_component_fraction"] == 8 / 9
    assert measure_instances(labels, connectivity=2, properties="component_sizes")[2]["component_sizes"] == (9,)


@pytest.mark.parametrize("shape", [(0, 4), (3, 2), (1, 4, 7)])
def test_empty_measurements(shape):
    assert measure_instances(np.zeros(shape, np.uint16)) == {}


@pytest.mark.parametrize("labels", [np.array([[-1]]), np.ones((1, 1), float), np.ma.ones((1, 1)), np.ones(2, int)])
def test_invalid_labels(labels):
    with pytest.raises((TypeError, ValueError)):
        measure_instances(labels)


def test_invalid_central_plane_and_spacing():
    labels = np.ones((2, 3, 4), np.uint64)
    with pytest.raises(ValueError, match="does not occupy"):
        measure_instances(labels, central_planes={1: 2})
    with pytest.raises(ValueError, match="present"):
        measure_instances(labels, central_planes={2: 1})
    with pytest.raises(ValueError, match="spacing"):
        measure_instances(labels, spacing=(0, 2, 3))
    with pytest.raises(TypeError, match="spacing"):
        measure_instances(labels, spacing=(True, 2, 3))
