"""Regression cases for native-grid physical protrusion reconnection."""

from heapq import heappop, heappush

import numpy as np
import pytest

from qlivecell import recover_protrusions


def test_recover_only_short_bridge_and_preserve_counts():
    original = np.ones((1, 13), dtype=bool)
    core = np.zeros_like(original)
    core[0, :2] = True
    candidates = np.zeros_like(original)
    candidates[0, 3:10] = True
    candidates[0, 11:] = True

    recovered, report = recover_protrusions(original, core, candidates, spacing=(4., .5),
                                             max_bridge_length=1.)
    np.testing.assert_array_equal(recovered, np.arange(13)[None] < 10)
    assert report == {
        "spacing": (4., .5), "max_bridge_length": 1.,
        "original_size": 13, "contracted_size": 2, "recovered_size": 10,
        "added_size": 8, "added_candidate_size": 7, "added_connector_size": 1,
        "candidate_component_count": 2, "accepted_components": 1, "unsuccessful_components": 1,
        "original_component_count": 1, "contracted_component_count": 1,
        "recovered_component_count": 1,
        "components": [
            {"label": 1, "candidate_size": 7, "connection_distance": 1.,
             "accepted": True, "reason": None},
            {"label": 2, "candidate_size": 2, "connection_distance": 5.,
             "accepted": False, "reason": "bridge_too_long"},
        ],
    }


def test_empty_core_and_extinct_original_component():
    original = np.array([[1, 1, 1, 0, 1, 1]], dtype=bool)
    core = np.array([[1, 0, 0, 0, 0, 0]], dtype=bool)
    candidates = np.array([[0, 0, 1, 0, 1, 1]], dtype=bool)
    result, report = recover_protrusions(original, core, candidates, spacing=(1., 1.),
                                         max_bridge_length=100.)
    np.testing.assert_array_equal(result, [[True, True, True, False, False, False]])
    assert report["original_component_count"] == 2
    assert report["components"][1]["connection_distance"] is None
    assert report["components"][1]["reason"] == "no_path_to_core"

    core.fill(False)
    result, report = recover_protrusions(original, core, candidates, spacing=(1., 1.),
                                         max_bridge_length=100.)
    assert not result.any() and report["recovered_component_count"] == 0
    assert report["accepted_components"] == 0 and report["unsuccessful_components"] == 2
    assert all(r["reason"] == "no_path_to_core" for r in report["components"])


@pytest.mark.parametrize("shape", [(0, 5), (1, 0, 4), (5, 6), (2, 4, 5)])
def test_empty_masks(shape):
    empty = np.zeros(shape, dtype=bool)
    result, report = recover_protrusions(empty, empty, empty, spacing=(1.,) * empty.ndim,
                                         max_bridge_length=0.)
    assert result.dtype == bool and result.shape == shape
    assert result is not empty and not result.any()
    assert report["components"] == [] and report["candidate_component_count"] == 0
    assert report["original_component_count"] == report["recovered_component_count"] == 0


def test_no_candidates_keeps_separate_contracted_components():
    original = np.ones((1, 5), dtype=bool)
    core = np.array([[True, False, False, False, True]])
    result, report = recover_protrusions(original, core, np.zeros_like(core),
                                         spacing=(1., 1.), max_bridge_length=99.)
    np.testing.assert_array_equal(result, core)
    assert not np.shares_memory(result, core)
    assert report["contracted_component_count"] == report["recovered_component_count"] == 2
    assert report["original_component_count"] == 1


@pytest.mark.parametrize("budget", [0., np.nextafter(.5, 0.), .5])
def test_zero_bridge_overlap_and_inclusive_adjacent_exterior(budget):
    original = np.ones((1, 10), dtype=bool)
    core = np.zeros_like(original)
    core[0, [0, 8]] = True
    candidates = np.zeros_like(original)
    candidates[0, :6] = True
    candidates[0, 9] = True
    result, report = recover_protrusions(original, core, candidates, spacing=(1., .5),
                                         max_bridge_length=budget)
    assert result[0, :6].all() and result[0, 8]
    assert bool(result[0, 9]) == (budget == .5)
    assert not result[0, 6:8].any()
    assert [row["connection_distance"] for row in report["components"]] == [0., .5]
    assert report["added_connector_size"] == 0


def test_shared_connectors_are_counted_once():
    original = np.zeros((5, 8), dtype=bool)
    original[2, :6] = True
    original[:, 5] = True
    original[[0, 4], 5:] = True
    core = np.zeros_like(original)
    core[2, 0] = True
    candidates = np.zeros_like(original)
    candidates[[0, 4], 6:] = True
    recovered, report = recover_protrusions(original, core, candidates, spacing=(1., 1.),
                                             max_bridge_length=8.)
    np.testing.assert_array_equal(recovered, original)
    assert report["accepted_components"] == 2
    assert report["added_candidate_size"] == 4 and report["added_connector_size"] == 9
    assert [c["connection_distance"] for c in report["components"]] == [8., 8.]


def test_anisotropic_route_can_prefer_more_steps():
    original = np.zeros((2, 5, 6), dtype=bool)
    original[0, :, 0] = original[0, :, 5] = original[0, 4, :] = True
    original[1, 0, :] = True
    core = np.zeros_like(original)
    core[0, 0, 0] = True
    candidates = np.zeros_like(original)
    candidates[0, 0, 5] = True
    recovered, report = recover_protrusions(original, core, candidates, spacing=(3., .5, .5),
                                             max_bridge_length=6.5)
    np.testing.assert_array_equal(recovered[0], original[0])
    assert not recovered[1].any()
    assert report["components"][0]["connection_distance"] == 6.5


@pytest.mark.parametrize("ndim", [2, 3])
def test_diagonal_contacts_cannot_form_bridges(ndim):
    original = np.zeros((3,) * ndim, dtype=bool)
    original[(0,) * ndim] = original[(1,) * ndim] = True
    core = np.zeros_like(original)
    core[(0,) * ndim] = True
    desired = original & ~core
    recovered, report = recover_protrusions(original, core, desired, spacing=(1.,) * ndim,
                                             max_bridge_length=100.)
    np.testing.assert_array_equal(recovered, core)
    assert report["components"][0]["reason"] == "no_path_to_core"


def test_equal_routes_repeat_on_shifted_and_noncontiguous_grids():
    original = np.ones((3, 5), dtype=bool)
    original[1, 1:-1] = False
    core = np.zeros_like(original)
    core[1, 0] = True
    candidates = np.zeros_like(original)
    candidates[1, -1] = True
    args = {"spacing": (1., 1.), "max_bridge_length": 6.}
    recovered, report = recover_protrusions(original, core, candidates, **args)
    assert report["components"][0]["connection_distance"] == 6.
    assert report["recovered_size"] == 7
    aligned = [np.asfortranarray(np.pad(mask, ((2, 4), (3, 2)))) for mask in
               (original, core, candidates)]
    copies = [mask.copy() for mask in aligned]
    for mask in aligned:
        mask.flags.writeable = False
    for _ in range(3):
        embedded, other = recover_protrusions(*aligned, **args)
        np.testing.assert_array_equal(embedded, np.pad(recovered, ((2, 4), (3, 2))))
        assert other == report
    for mask, before in zip(aligned, copies):
        np.testing.assert_array_equal(mask, before)
    for mask in aligned:
        assert not np.shares_memory(embedded, mask)


def test_native_candidate_endpoint_breaks_tie():
    original = np.ones((4, 3), dtype=bool)
    core = np.zeros_like(original)
    core[0, [0, -1]] = True
    candidates = np.zeros_like(original)
    candidates[-1] = True
    recovered, report = recover_protrusions(original, core, candidates, spacing=(1., 1.),
                                             max_bridge_length=3.)
    assert recovered[1:3, 0].all() and not recovered[1:3, 1:].any()
    assert report["components"][0]["connection_distance"] == 3.


def test_distinguish_disconnected_from_float64_path_overflow():
    original = np.array([[1, 1, 1, 0, 1]], dtype=bool)
    core = np.array([[1, 0, 0, 0, 0]], dtype=bool)
    desired = np.array([[0, 0, 1, 0, 1]], dtype=bool)
    maximum = np.finfo(float).max
    recovered, report = recover_protrusions(original, core, desired, spacing=(1., maximum),
                                             max_bridge_length=maximum)
    np.testing.assert_array_equal(recovered, core)
    assert report["components"][0]["connection_distance"] == np.inf
    assert report["components"][0]["reason"] == "bridge_too_long"
    assert report["components"][1]["connection_distance"] is None


@pytest.mark.parametrize("invalid", [
    [[True]], np.zeros((2, 2), dtype=np.uint8), np.ma.masked_array(np.zeros((2, 2), dtype=bool)),
])
@pytest.mark.parametrize("index", [0, 1, 2])
def test_reject_invalid_masks(invalid, index):
    valid = np.zeros((2, 2), dtype=bool)
    args = [valid, valid, valid]
    args[index] = invalid
    with pytest.raises(TypeError, match="unmasked Boolean"):
        recover_protrusions(*args, spacing=(1., 1.), max_bridge_length=0.)


@pytest.mark.parametrize("shapes", [[(2, 3)] * 2 + [(3, 2)], [(4,)] * 3, [(2, 2, 2, 2)] * 3])
def test_reject_unaligned_shapes_and_ranks(shapes):
    masks = [np.zeros(shape, dtype=bool) for shape in shapes]
    with pytest.raises(ValueError, match="same native"):
        recover_protrusions(*masks, spacing=(1., 1.), max_bridge_length=0.)


@pytest.mark.parametrize("index, name", [(1, "contracted_mask"), (2, "candidates")])
@pytest.mark.parametrize("outside", [(0, 0), (1, 1)])
def test_reject_outside_original_even_inside_bounding_box(index, name, outside):
    original = np.eye(4, dtype=bool)[::-1]
    empty = np.zeros_like(original)
    other = empty.copy()
    other[outside] = True
    masks = [original, empty, empty]
    masks[index] = other
    with pytest.raises(ValueError, match=name + " must be a subset"):
        recover_protrusions(*masks, spacing=(1., 1.), max_bridge_length=0.)


@pytest.mark.parametrize("spacing, error", [
    (1., TypeError), ("12", TypeError), ((True, 1.), TypeError), ((1j, 1.), TypeError),
    (np.ma.array([1., 1.]), TypeError), ((1.,), ValueError), (np.ones((2, 1)), ValueError),
    ((0., 1.), ValueError), ((-1., 1.), ValueError), ((np.nan, 1.), ValueError),
    ((np.inf, 1.), ValueError), ((10**400, 1.), ValueError),
])
def test_reject_invalid_spacing(spacing, error):
    mask = np.zeros((2, 2), dtype=bool)
    with pytest.raises(error, match="spacing"):
        recover_protrusions(mask, mask, mask, spacing=spacing, max_bridge_length=0.)


@pytest.mark.parametrize("budget, error", [
    (None, TypeError), (True, TypeError), (np.bool_(False), TypeError), ("1", TypeError),
    (1j, TypeError), (-1., ValueError), (np.nan, ValueError), (np.inf, ValueError),
    (10**400, ValueError),
])
def test_reject_invalid_bridge_limits(budget, error):
    mask = np.zeros((2, 2), dtype=bool)
    with pytest.raises(error, match="max_bridge_length"):
        recover_protrusions(mask, mask, mask, spacing=(1., 1.), max_bridge_length=budget)


def _neighbors(point, foreground, spacing):
    for axis, step in enumerate(spacing):
        for direction in (-1, 1):
            adjacent = list(point)
            adjacent[axis] += direction
            adjacent = tuple(adjacent)
            if adjacent in foreground:
                yield adjacent, step


def _oracle_distances(foreground, seeds, spacing):
    """Heap search directly over coordinate tuples, without SciPy or cropping."""
    distances = dict.fromkeys(seeds, 0.)
    queue = []
    for seed in sorted(seeds):
        heappush(queue, (0., seed))
    while queue:
        distance, point = heappop(queue)
        if distance != distances[point]:
            continue
        for adjacent, step in _neighbors(point, foreground, spacing):
            proposed = distance + step
            if proposed < distances.get(adjacent, np.inf):
                distances[adjacent] = proposed
                heappush(queue, (proposed, adjacent))
    return distances


@pytest.mark.parametrize("shape, spacing", [((5, 8), (.5, .75)), ((3, 4, 6), (1.5, .5, .75))])
@pytest.mark.parametrize("seed", range(18))
def test_independent_coordinate_oracle(shape, spacing, seed):
    rng = np.random.default_rng(seed)
    original = rng.random(shape) < .68
    core = original & (rng.random(shape) < .09)
    candidates = original & (rng.random(shape) < .27)
    foreground = set(zip(*np.nonzero(original)))
    sources = set(zip(*np.nonzero(core)))
    desired = set(zip(*np.nonzero(candidates)))
    distance = _oracle_distances(foreground, sources, spacing)

    unseen = desired.copy()
    groups = []
    while unseen:
        start = min(unseen)
        group = set(_oracle_distances(unseen, {start}, spacing))
        unseen -= group
        groups.append(group)

    for budget in (0., .75, 2.5, 8.):
        result, report = recover_protrusions(original, core, candidates, spacing=spacing,
                                             max_bridge_length=budget)
        restored = set(zip(*np.nonzero(result)))
        assert sources <= restored <= foreground
        assert report["added_size"] == len(restored - sources)
        assert len(groups) == len(report["components"])
        restored_distance = _oracle_distances(restored, sources, spacing)
        assert set(restored_distance) == restored
        valid_routes = set()
        for group, row in zip(groups, report["components"]):
            endpoint = min(group, key=lambda point: (distance.get(point, np.inf), point))
            length = distance.get(endpoint, np.inf)
            assert row["connection_distance"] == (length if np.isfinite(length) else None)
            assert row["candidate_size"] == len(group)
            assert row["accepted"] == (length <= budget)
            if length <= budget:
                assert group <= restored
                assert restored_distance[endpoint] == length
                # A tied predecessor is valid if it lies on a shortest path.
                backward = [endpoint]
                while backward:
                    point = backward.pop()
                    if point in valid_routes or point in sources:
                        continue
                    valid_routes.add(point)
                    for adjacent, step in _neighbors(point, foreground, spacing):
                        if distance.get(adjacent, np.inf) + step == distance[point]:
                            backward.append(adjacent)
            else:
                assert group.isdisjoint(restored)
        assert restored - (sources | desired) <= valid_routes
        assert report["added_connector_size"] == len(restored - (sources | desired))


def test_component_overlapping_two_seeds_can_join_cores():
    original = np.ones((1, 7), dtype=bool)
    core = np.zeros_like(original)
    core[0, [0, -1]] = True
    recovered, report = recover_protrusions(original, core, original, spacing=(1., 1.),
                                             max_bridge_length=0.)
    np.testing.assert_array_equal(recovered, original)
    assert report["contracted_component_count"] == 2 and report["recovered_component_count"] == 1
    assert report["added_candidate_size"] == 5 and report["added_connector_size"] == 0
