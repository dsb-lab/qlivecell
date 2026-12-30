"""Check fixed ownership and read geometry without invoking segmentation."""

from itertools import islice
from math import prod

import numpy as np
import pytest

from qlivecell.celltrack.core.segmentation.tiling import _iter_fixed_tiles


def bounds(region):
    return tuple((part.start, part.stop) for part in region)


def test_corner_regions_and_x_fastest_order():
    descriptors = list(_iter_fixed_tiles((5, 8), (3, 5), (1, 2)))
    expected = [
        (((0, 4), (0, 7)), ((0, 3), (0, 5)), ((0, 3), (0, 5))),
        (((0, 4), (3, 8)), ((0, 3), (5, 8)), ((0, 3), (2, 5))),
        (((2, 5), (0, 7)), ((3, 5), (0, 5)), ((1, 3), (0, 5))),
        (((2, 5), (3, 8)), ((3, 5), (5, 8)), ((1, 3), (2, 5))),
    ]
    assert [tuple(bounds(region) for region in tile) for tile in descriptors] == expected


@pytest.mark.parametrize("shape, core_shape, halo", [
    ((5, 8), (3, 5), (1, 2)),
    ((9, 4), (7, 3), (0, 0)),
    ((11, 6), (4, 3), (25, 16)),
    ((9, 7), (9, 7), (5, 8)),
    ((7, 9), (50, 80), (0, 0)),
    ((1, 9), (7, 3), (0, 3)),
    ((9, 1), (3, 7), (3, 0)),
    ((1, 1), (1, 1), (0, 0)),
    ((4, 7, 11), (3, 2, 5), (1, 0, 3)),
    ((5, 3, 12), (2, 8, 1), (4, 1, 0)),
    ((1, 9, 11), (6, 3, 7), (2, 3, 0)),
    ((1, 1, 1), (2, 1, 3), (20, 0, 20)),
    ((13, 5, 9), (1, 2, 3), (0, 0, 0)),
    ((2, 3, 4), (1, 1, 1), (0, 1, 2)),
])
def test_ownership_partitions_acquired_grid_and_local_slices_align(shape, core_shape, halo):
    image = np.arange(prod(shape)).reshape(shape)
    usage = np.zeros(shape, dtype=np.int16)
    starts = []
    for read_region, core, local_core in _iter_fixed_tiles(shape, core_shape, halo):
        usage[core] += 1
        starts.append(tuple(part.start for part in core))
        np.testing.assert_array_equal(image[read_region][local_core], image[core])
        for length, step, context, read, owner, local in zip(
            shape, core_shape, halo, read_region, core, local_core
        ):
            assert read.step is owner.step is local.step is None
            assert 0 <= read.start <= owner.start < owner.stop <= read.stop <= length
            assert owner.start % step == 0
            assert owner.stop - owner.start == min(step, length - owner.start)
            assert owner.start - read.start == min(context, owner.start)
            assert read.stop - owner.stop == min(context, length - owner.stop)
    assert np.all(usage == 1)
    assert starts == sorted(set(starts))
    assert len(starts) == prod((length + step - 1) // step for length, step in zip(shape, core_shape))


def test_unbounded_halo_can_read_entire_image_in_multiple_tiles():
    shape = (3, 8, 11)
    tiles = list(_iter_fixed_tiles(shape, (2, 3, 5), (99, 99, 99)))
    assert len(tiles) == 18
    for read_region, core, local_core in tiles:
        assert bounds(read_region) == ((0, 3), (0, 8), (0, 11))
        assert core == local_core


def test_numpy_integer_sequences_preserve_width_and_are_not_modified():
    shape = np.array([4, 8, 11], dtype=np.uint64)
    core = [np.int32(3), np.int64(5), np.uint64(6)]
    halo = np.array([0, 1, 2], dtype=np.int16)
    actual = list(_iter_fixed_tiles(shape, core, halo))
    assert actual == list(_iter_fixed_tiles((4, 8, 11), (3, 5, 6), (0, 1, 2)))
    for tile in actual:
        for region in tile:
            for part in region:
                assert type(part.start) is type(part.stop) is int
    np.testing.assert_array_equal(shape, [4, 8, 11])
    assert core == [3, 5, 6]
    np.testing.assert_array_equal(halo, [0, 1, 2])


@pytest.mark.parametrize("parameter, value", [
    ("shape", ()),
    ("shape", (4,)),
    ("shape", (3, 4, 5, 6)),
    ("shape", np.array(6)),
    ("shape", np.array([[4, 6]])),
    ("shape", "56"),
    ("shape", 5),
    ("shape", (5, 0)),
    ("shape", (5, -2)),
    ("shape", (5, 6.0)),
    ("shape", (np.bool_(True), 2)),
    ("core_shape", (3,)),
    ("core_shape", (3, 2, 2)),
    ("core_shape", (3, 0)),
    ("core_shape", (3, -1)),
    ("core_shape", (3, 2.5)),
    ("core_shape", (3, True)),
    ("core_shape", {3, 5}),
    ("core_shape", np.array([[2, 4]])),
    ("halo", None),
    ("halo", {"y": 2, "x": 1}),
    ("halo", (0,)),
    ("halo", (-1, 0)),
    ("halo", (0, 1.0)),
    ("halo", (0, np.nan)),
    ("halo", (0, np.inf)),
    ("halo", (0, np.bool_(False))),
    ("halo", (0, "2")),
])
def test_invalid_values_are_rejected_before_first_tile(parameter, value):
    settings = dict(shape=(5, 8), core_shape=(3, 5), halo=(1, 2))
    settings[parameter] = value
    with pytest.raises(ValueError, match=parameter):
        next(_iter_fixed_tiles(**settings))


def test_clipping_and_ownership_beyond_signed_integer_limits():
    width = np.uint64(2**64 - 1)
    step = np.uint64(2**63 + 13)
    height = 2**80 + 17
    descriptors = list(_iter_fixed_tiles((height, width), (height - 1, step), (9, 2**90)))
    assert len(descriptors) == 4
    first_core = descriptors[0][1]
    read, last_core, local_core = descriptors[-1]
    assert bounds(first_core) == ((0, height - 1), (0, int(step)))
    assert bounds(last_core) == ((height - 1, height), (int(step), int(width)))
    assert bounds(read) == ((height - 10, height), (0, int(width)))
    assert bounds(local_core) == ((9, 10), (int(step), int(width)))
    assert sum(prod(part.stop - part.start for part in core)
               for _, core, _ in descriptors) == height * int(width)


def test_large_grid_can_be_consumed_lazily():
    length = 2**70
    tiles = _iter_fixed_tiles((length, length, length), (1, 1, 1), (2, 2, 2))
    first = list(islice(tiles, 3))
    assert [bounds(core) for _, core, _ in first] == [
        ((0, 1), (0, 1), (0, 1)),
        ((0, 1), (0, 1), (1, 2)),
        ((0, 1), (0, 1), (2, 3)),
    ]
    assert bounds(first[-1][0]) == ((0, 3), (0, 3), (0, 5))
