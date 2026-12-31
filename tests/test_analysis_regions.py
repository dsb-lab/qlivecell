import numpy as np
import pytest
from scipy import ndimage as ndi

from qlivecell.analysis import boundary_bands, inner_regions, morph_instances, outer_regions


@pytest.mark.parametrize("shape,spacing", [((18, 19), (1, .5)), ((4, 18, 19), (2, 1, .5))])
def test_rings_match_full_grid_distance_and_morphology(shape, spacing):
    labels = np.zeros(shape, np.uint64)
    labels[(slice(0, 3),) * len(shape)] = 2**64 - 1
    labels[(slice(1, 2),) * len(shape)] = 0
    mask = labels != 0
    external = ndi.distance_transform_edt(~mask, sampling=spacing)
    exterior = outer_regions(labels, 2.5, inner_radius=1, spacing=spacing)
    np.testing.assert_array_equal(exterior != 0, (external > 1) & (external <= 2.5))
    dilation = morph_instances(labels, "dilation", radius=2.5, spacing=spacing)
    ring = outer_regions(labels, 2.5, spacing=spacing)
    assert np.all(ring[mask] == 0)
    np.testing.assert_array_equal(dilation, ring + labels)
    inside = inner_regions(labels, 1, spacing=spacing)
    core = inner_regions(labels, 1, mode="core", spacing=spacing)
    np.testing.assert_array_equal(core, morph_instances(labels, "erosion", radius=1, spacing=spacing))
    np.testing.assert_array_equal(inside + core, labels)
    np.testing.assert_array_equal(boundary_bands(labels, 1, 2.5, spacing=spacing), inside + ring)


def test_offset_clearance_acquisition_and_exclusion():
    labels = np.zeros((7, 9), np.uint32)
    labels[3, 0] = 3
    labels[3, 4] = 9
    exclusion = np.zeros_like(labels, dtype=bool)
    exclusion[4, 1] = True
    outer = outer_regions(labels, 3, inner_radius=1, exclude_mask=exclusion, ownership="nearest")
    assert outer[3, 1] == 9  # This location lies inside the gap of ID 3.
    assert outer[3, 2] == 0  # Equal-distance eligible claims.
    assert outer[4, 1] == 0
    assert outer[3, 0] == outer[3, 4] == 0
    assert outer[3, 7] == 9
    assert labels[3, 0] == 3


def test_empty_and_malformed_regions():
    labels = np.zeros((0, 4, 5), np.uint16)
    assert inner_regions(labels, 2).shape == labels.shape
    assert outer_regions(labels, 2).shape == labels.shape
    with pytest.raises(ValueError, match="inner_radius"):
        outer_regions(labels, 2, inner_radius=3)
    with pytest.raises(ValueError, match="raster shape"):
        outer_regions(labels, 2, exclude_mask=np.zeros((4, 5), bool))
    with pytest.raises(TypeError, match="Boolean"):
        outer_regions(labels, 2, exclude_mask=labels)
