"""Directed geometry, ambiguity and input controls for tile stitching."""

from itertools import permutations

import numpy as np
import pytest

from qlivecell.celltrack.core.segmentation.tile_stitching import (
    _merge_tile_links, _stitch_tile_instances,
)


def full_reads(rasters, stops):
    shape = rasters[0].shape
    before_x = tuple(slice(0, length) for length in shape[:-1])
    read = before_x + (slice(0, shape[-1]),)
    return [(read, before_x + (slice(start, stop),), labels)
            for start, stop, labels in zip((0, *stops[:-1]), stops, rasters)]


def stitch(shape, tiles, threshold=.25, support=1, margin=0.):
    return _stitch_tile_instances(shape, tiles, overlap_threshold=threshold,
                                  min_intersection=support, ambiguity_margin=margin)


@pytest.mark.parametrize("volume", [False, True])
def test_shared_window_uses_only_common_coordinates_and_restores_a_long_chain(volume):
    whole = np.zeros((3, 17), dtype=np.uint16)
    whole[1, 1:16] = 100
    whole[0, 7:10] = 600
    if volume:
        whole = np.repeat(whole[None], 2, axis=0)
    axes = tuple(slice(0, n) for n in whole.shape[:-1])
    tiles = []
    for i, (start, stop) in enumerate(((0, 5), (5, 10), (10, 15), (15, 17))):
        read = axes + (slice(max(0, start - 1), min(17, stop + 1)),)
        core = axes + (slice(start, stop),)
        labels = whole[read].astype(np.uint64)
        labels[labels == 100] = 2**64 - 1 - i
        labels[labels == 600] = 2**62 + i
        labels.flags.writeable = False
        tiles.append((read, core, labels))
    expected = np.where(whole == 100, 1, np.where(whole == 600, 2, 0)).astype(np.uint32)
    for order in permutations(tiles):
        np.testing.assert_array_equal(stitch(whole.shape, order, 1.), expected, strict=True)


@pytest.mark.parametrize("threshold, support, margin, linked", [
    (.75, 6, .50, True),
    (np.nextafter(.75, 1.), 6, .5, False),
    (.75, 7, .5, False),
    (.75, 1, .500001, False),
    (.75, 3, 1., True),  # runner-up falls below the intersection support
    (.75, np.int64(1), np.float64(0.), True),
])
def test_support_threshold_margin_and_runner_below_score_threshold(threshold, support, margin, linked):
    a = np.ones((2, 4), dtype=np.uint16)
    b = np.full((2, 4), 9, dtype=np.int16)
    b[1, 2:] = 11
    tiles = full_reads([a, b], (2, 4))
    result = stitch(a.shape, tiles, threshold, support, margin)
    assert (result[0, 0] == result[0, 3]) == linked
    assert result[1, 3] != result[0, 3]
    assert np.all(result > 0)


def test_tied_split_abstains_in_both_directions_even_at_zero_margin():
    left = np.ones((2, 4), dtype=np.int16)
    right = np.ones_like(left) * 31
    right[1] = 18
    tiles = full_reads([left, right], (2, 4))
    expected = np.array([[1, 1, 2, 2], [1, 1, 3, 3]], dtype=np.uint32)
    np.testing.assert_array_equal(stitch(left.shape, tiles, .50), expected)
    np.testing.assert_array_equal(stitch(left.shape, tiles[::-1], .50), expected)


@pytest.mark.parametrize("first_width, expected", [
    (3, [1, 1, 1, 2, 2, 2, 3, 3, 3]),
    (4, [1, 1, 1, 1, 1, 1, 2, 2, 2]),
])
def test_equal_score_conflict_abstains_and_stronger_transitive_link_survives(first_width, expected):
    a, b, c = np.zeros((3, 1, 9), dtype=np.int32)
    a[:, :first_width] = 1
    b[:] = 1
    c[:, 6:] = 1
    tiles = full_reads((a, b, c), (3, 6, 9))
    for order in permutations(tiles):
        np.testing.assert_array_equal(stitch(a.shape, order)[0], expected)


def test_group_cannot_contain_two_labels_from_one_tile():
    a, b, c, other = (0, 1), (1, 1), (2, 1), (0, 2)
    roots = {v: v for v in (a, b, c, other)}
    members = {v: [v] for v in roots}
    _merge_tile_links(roots, members, {.9: [(a, b), (c, other)], .8: [(b, c)]}, {})
    assert roots[a] == roots[b] and roots[c] == roots[other] and roots[a] != roots[other]


def test_halo_only_winner_is_not_written_and_prevents_second_choice():
    a, b = np.zeros((2, 1, 8), dtype=np.uint64)
    a[:, :5] = 1
    b[:, :3] = 9223372036854775809
    b[:, 4:] = 8
    tiles = full_reads((a, b), (4, 8))
    np.testing.assert_array_equal(stitch(a.shape, tiles, 0.), [[1, 1, 1, 1, 2, 2, 2, 2]])


def test_halo_only_middle_label_cannot_bridge_nonoverlapping_read_windows():
    one = (slice(0, 1),)
    tiles = [
        (one + (slice(0, 4),), one + (slice(0, 3),), np.ones((1, 4), np.uint8)),
        (one + (slice(3, 7),), one + (slice(4, 6),), np.array([[7, 0, 0, 7]])),
        (one + (slice(6, 10),), one + (slice(7, 10),), np.ones((1, 4), np.uint8)),
        (one + (slice(3, 4),), one + (slice(3, 4),), np.zeros((1, 1), np.uint8)),
        (one + (slice(6, 7),), one + (slice(6, 7),), np.zeros((1, 1), np.uint8)),
    ]
    np.testing.assert_array_equal(stitch((1, 10), tiles, 1.), [[1, 1, 1, 0, 0, 0, 0, 2, 2, 2]])


def test_nonadjacent_cores_can_link_when_their_read_windows_overlap():
    a, b, c = np.zeros((3, 1, 9), dtype=np.uint16)
    a[:, (1, 7)] = 500
    c[:, (1, 7)] = 12
    tiles = full_reads((a, b, c), (3, 6, 9))
    np.testing.assert_array_equal(stitch(a.shape, tiles, 1.), [[0, 1, 0, 0, 0, 0, 0, 1, 0]])


def test_diagonal_cores_can_link_and_holes_and_background_are_preserved():
    a = np.eye(4, dtype=np.uint16)
    zeros = np.zeros_like(a)
    read = (slice(0, 4), slice(0, 4))
    tiles = [
        (read, (slice(0, 2), slice(0, 2)), a),
        (read, (slice(0, 2), slice(2, 4)), zeros),
        (read, (slice(2, 4), slice(0, 2)), zeros),
        (read, (slice(2, 4), slice(2, 4)), a * 100),
    ]
    np.testing.assert_array_equal(stitch(a.shape, tiles, 1.), a.astype(np.uint32))


def test_zero_halo_and_existing_local_merge_are_preserved():
    a = np.array([[7, 0, 7]], dtype=">u8")
    b = np.array([[7, 7]])
    tiles = [(np.s_[0:1, 0:3], np.s_[0:1, 0:3], a),
             (np.s_[0:1, 3:5], np.s_[0:1, 3:5], b)]
    np.testing.assert_array_equal(stitch((1, 5), tiles, 0.), [[1, 0, 1, 2, 2]])


def test_relabeling_noncontiguous_inputs_and_reordering_preserve_exact_output():
    a, b = np.zeros((2, 8, 3), dtype=np.uint64)
    a[1:6, 0] = 6
    a[1:6, 2] = 12
    b[1:6, 0] = 100
    b[1:6, 2] = 72
    rasters = [a.T, b.T]
    before = [r.copy() for r in rasters]
    result = stitch((3, 8), full_reads(rasters, (4, 8)), 1.)
    a[a == 6], a[a == 12] = 14, 2
    b[b == 100], b[b == 72] = 1, 77
    tiles = full_reads(rasters, (4, 8))
    originals = [r.copy() for r in rasters]
    np.testing.assert_array_equal(stitch((3, 8), tiles[::-1], 1.), result)
    for raster, original in zip(rasters, originals):
        np.testing.assert_array_equal(raster, original)
    assert np.array_equal(result[0] > 0, before[0][0] > 0)


@pytest.mark.parametrize("shape", [(3, 4), (1, 3, 4)])
def test_empty_foreground_returns_native_shape_and_uint32(shape):
    image = np.zeros(shape, dtype=np.int16)
    tiles = full_reads([image], (shape[-1],))
    np.testing.assert_array_equal(stitch(shape, tiles), np.zeros(shape, dtype=np.uint32), strict=True)


@pytest.mark.parametrize("option, invalid", [
    ("overlap_threshold", np.nan), ("overlap_threshold", -1), ("overlap_threshold", True),
    ("overlap_threshold", 1.01), ("ambiguity_margin", np.inf), ("ambiguity_margin", -.01),
    ("ambiguity_margin", False), ("ambiguity_margin", "0.1"), ("min_intersection", 0),
    ("min_intersection", 1.5), ("min_intersection", True),
])
def test_invalid_parameters(option, invalid):
    values = dict(overlap_threshold=.5, ambiguity_margin=.01, min_intersection=1)
    values[option] = invalid
    with pytest.raises(ValueError, match=option):
        _stitch_tile_instances((1, 1), [], **values)


@pytest.mark.parametrize("bad_shape", [(2,), (1, 2, 3, 4), (0, 3), (2, True), (2.0, 3)])
def test_invalid_shapes(bad_shape):
    with pytest.raises(ValueError, match="shape"):
        stitch(bad_shape, [])


@pytest.mark.parametrize("invalid", [
    np.ones((1, 4), dtype=bool), np.ones((1, 4), dtype=float),
    np.ma.array(np.ones((1, 4), dtype=int), mask=False),
])
def test_invalid_rasters(invalid):
    with pytest.raises(TypeError, match="raster|labels"):
        stitch((1, 4), full_reads([invalid], (4,)))


@pytest.mark.parametrize("code", ["gap", "overlap", "outside", "rank", "step", "float_step", "dimensions", "negative"])
def test_invalid_geometry_or_data(code):
    labels = np.ones((1, 4), dtype=np.int16)
    tiles = full_reads([labels.copy(), labels], (2, 4))
    read, core, image = tiles[0]
    if code == "gap":
        core = np.s_[0:1, 0:1]
    elif code == "overlap":
        core = np.s_[0:1, 1:3]  # same total area, but also leaves a gap
    elif code == "outside":
        read = np.s_[0:1, 1:4]
    elif code == "rank":
        read = (slice(0, 4),)
    elif code == "step":
        read = np.s_[0:1, 0:4:2]
    elif code == "float_step":
        read = (slice(0, 1), slice(0, 4, 1.0))
    elif code == "dimensions":
        image = image[:, :3]
    elif code == "negative":
        image[:, -1] = -1  # even in the halo
    tiles[0] = (read, core, image)
    with pytest.raises(ValueError):
        stitch((1, 4), tiles)
