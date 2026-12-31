import numpy as np
import pytest
from scipy import ndimage as ndi

from qlivecell.analysis import morph_instances


@pytest.mark.parametrize("operation", ["erosion", "dilation", "opening", "closing"])
@pytest.mark.parametrize("shape,spacing", [((23, 24), (.5, .8)), ((4, 17, 18), (1.3, .7, .5)),
                                           ((1, 16, 16), (2., .7, .5))])
@pytest.mark.parametrize("radius", [0.5, 1.6, 2.4])
def test_cropped_matches_full_scipy_footprint(operation, shape, spacing, radius):
    rng = np.random.default_rng(8142)
    mask = rng.random(shape) > .5
    mask[(slice(-4, None),) * len(shape)] = True
    mask[(slice(0, 4),) * len(shape)] = True
    labels = np.where(mask, np.uint64(2**63 + 3), np.uint64(0))
    labels.flags.writeable = False
    steps = np.ceil(radius / np.array(spacing)).astype(int)
    coords = np.ogrid[tuple(slice(-d, d + 1) for d in steps)]
    footprint = np.sqrt(sum((axis * step)**2 for axis, step in zip(coords, spacing))) <= radius
    pads = tuple((d + 1, d + 1) for d in steps)
    full = getattr(ndi, f"binary_{operation}")(np.pad(mask, pads), structure=footprint)
    full = full[tuple(slice(d + 1, -d - 1) for d in steps)]
    actual = morph_instances(labels, operation, spacing=spacing, radius=radius)
    np.testing.assert_array_equal(actual, np.where(full, np.uint64(2**63 + 3), np.uint64(0)))


@pytest.mark.parametrize("ownership", ["conservative", "nearest"])
def test_competing_additions_and_original_foreground(ownership):
    labels = np.zeros((5, 9), dtype=np.uint64)
    labels[2, 1] = 2**64 - 2
    labels[2, 5] = 2
    labels[1, 3] = 9
    result = morph_instances(labels, "dilation", radius=3, ownership=ownership)
    assert result[1, 3] == 9
    assert result[2, 3] == (9 if ownership == "nearest" else 0)
    assert result[2, 2] == (2**64 - 2 if ownership == "nearest" else 0)
    assert result[4, 3] == 0
    assert np.count_nonzero(labels) == 3


def test_nearest_leaves_exact_ties_and_a_third_tighter_claim_wins():
    labels = np.zeros((7, 9), np.int64)
    labels[3, 1] = 1
    labels[3, 5] = 2
    result = morph_instances(labels, "dilation", radius=3, ownership="nearest")
    assert result[3, 3] == 0
    labels[2, 3] = 3
    result = morph_instances(labels, "dilation", radius=3, ownership="nearest")
    assert result[3, 3] == 3


def test_bounded_cavities_protect_other_instances_and_open_background():
    labels = np.full((9, 12), 7, np.int32)
    labels[1:3, 1:3] = 0
    labels[1:4, 6:9] = 0
    labels[2, 7] = 5
    labels[5:9, 1:3] = 0
    result = morph_instances(labels, "fill_holes", max_hole_size=4)
    assert np.all(result[1:3, 1:3] == 7)
    np.testing.assert_array_equal(result[1:4, 6:9], labels[1:4, 6:9])
    np.testing.assert_array_equal(result[5:9, 1:3], labels[5:9, 1:3])
    limited = morph_instances(labels, "fill_holes", max_hole_size=3)
    np.testing.assert_array_equal(limited, labels)


def test_diagonal_background_connection_and_physical_hole_size():
    labels = np.ones((5, 5), np.uint16)
    labels[(0, 1, 2), (0, 1, 2)] = 0
    assert morph_instances(labels, "fill_holes", max_hole_size=6, spacing=(2, 3))[2, 2] == 0
    assert morph_instances(labels, "fill_holes", max_hole_size=6, spacing=(2, 3), connectivity=1)[2, 2] == 1
    assert morph_instances(labels, "fill_holes", max_hole_size=5.99, spacing=(2, 3), connectivity=1)[2, 2] == 0


def test_fragment_size_equality_and_empty_policies():
    labels = np.zeros((5, 5), np.uint16)
    labels[0, :2] = labels[-1, -2:] = 4
    labels[2, 2] = 4
    np.testing.assert_array_equal(morph_instances(labels, "remove_fragments", min_size=4, spacing=(1, 2)) != 0,
                                  (labels != 0) & (np.indices(labels.shape)[0] != 2))
    largest = morph_instances(labels, "largest_component")
    assert np.count_nonzero(largest) == 2
    assert np.all(largest[0, :2] == 4)
    assert not morph_instances(labels, "erosion", radius=1).any()
    np.testing.assert_array_equal(morph_instances(labels, "erosion", radius=1, on_empty="keep"), labels)
    with pytest.raises(ValueError, match="remove instance 4"):
        morph_instances(labels, "erosion", radius=1, on_empty="raise")
