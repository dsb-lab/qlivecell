from itertools import combinations, product

import numpy as np
import pytest

from qlivecell import combine_segmentations


def symmetric(rasters, threshold=.5, count=2):
    return combine_segmentations(rasters, method="consensus", mode="symmetric",
                                 overlap_threshold=threshold, min_agreement=count)


@pytest.mark.parametrize("threshold, accepted", [(.5, True), (.51, False)])
def test_exact_threshold_and_below_threshold_intersections(threshold, accepted):
    a = np.array([[0, 0, 2, 2, 2, 2, 0, 0]])
    b = np.array([[5, 5, 5, 5, 0, 6, 6, 6]])
    combined, report = symmetric([a, b], threshold)
    np.testing.assert_array_equal(combined, (a != 0) * accepted)
    assert report["method"] == "consensus" and report["mode"] == "symmetric"
    assert report["overlap_threshold"] == threshold and report["min_agreement"] == 2
    assert report["source_count"] == 2 and report["instance_count"] == int(accepted)
    assert report["fits_qlivecell_label_capacity"]
    assert report["sources"] == [{2: 4}, {5: 4, 6: 3}]
    assert report["pairwise"] == {(0, 1): {
        (2, 5): {"intersection": 2, "iou": 2 / 6, "fraction_A": .5, "fraction_B": .5,
                 "relative_overlap": .5, "qualifies": accepted, "reciprocal": accepted},
        (2, 6): {"intersection": 1, "iou": 1 / 6, "fraction_A": .25, "fraction_B": 1 / 3,
                 "relative_overlap": 1 / 3, "qualifies": False, "reciprocal": False},
    }}
    if accepted:
        group, = report["groups"]
        assert group["members"] == ((0, 2), (1, 5))
        assert group["representative"] == (0, 2)
        assert group["agreement_count"] == 2 and group["shared_detections"] == ()
        assert group["original_size"] == group["retained_size"] == 4
        assert group["shared_size"] == group["removed_size"] == 0
        assert group["output_id"] == 1 and group["overlaps"] == []
        assert group["decision"] == "accepted_unchanged" and group["reason"]
        assert report["insufficient_consensus"] == ((1, 6),)
    else:
        assert report["groups"] == []
        assert report["insufficient_consensus"] == ((0, 2), (1, 5), (1, 6))


@pytest.mark.parametrize("reverse", [False, True])
def test_split_or_merge_never_creates_reciprocal_edges(reverse):
    single = np.array([[9, 9, 9, 9]])
    split = np.array([[7, 7, 8, 8]])
    rasters = [split, single] if reverse else [single, split]
    combined, report = symmetric(rasters, 1)
    assert not combined.any() and report["groups"] == []
    assert len(report["insufficient_consensus"]) == 3
    assert all(p["qualifies"] and not p["reciprocal"] for p in report["pairwise"][0, 1].values())


@pytest.mark.parametrize("count, expected", [(2, 2), (3, 1), (4, 1)])
def test_maximal_groups_and_lower_priority_recovery(count, expected):
    a = np.array([[9, 9, 0, 0, 0]])
    b = np.array([[0, 5, 0, 8, 8]])
    c = np.array([[7, 7, 0, 0, 3]])
    d = np.array([[2, 2, 0, 0, 0]])
    combined, report = symmetric([a, b, c, d], 1, count)
    np.testing.assert_array_equal(combined, [[1, 1, 0, 2 if expected == 2 else 0, 2 if expected == 2 else 0]])
    assert report["instance_count"] == expected
    assert len(report["groups"]) == expected
    group = report["groups"][0]
    assert group["members"] == ((0, 9), (1, 5), (2, 7), (3, 2))
    assert group["agreement_count"] == 4 and group["representative"] == (0, 9)
    assert group["shared_detections"] == ()
    if expected == 2:
        assert report["groups"][1]["representative"] == (1, 8)


@pytest.mark.parametrize("count", [2, 3])
def test_transitive_chain_and_independent_group(count):
    a = np.array([[2, 2, 2, 2, 0, 0, 0, 0, 10, 10]])
    b = np.array([[0, 0, 3, 3, 3, 3, 0, 0, 11, 11]])
    c = np.array([[0, 0, 0, 0, 4, 4, 4, 4, 12, 12]])
    combined, report = symmetric([a, b, c], .5, count)
    np.testing.assert_array_equal(combined, [[0, 0, 0, 0, 0, 0, 0, 0, 1, 1]])
    assert report["groups"][0 if count == 3 else 1]["members"] == ((0, 10), (1, 11), (2, 12))
    rejected = [g for g in report["groups"] if g["decision"] == "rejected_competing_groups"]
    if count == 2:
        assert [g["members"] for g in rejected] == [((0, 2), (1, 3)), ((1, 3), (2, 4))]
        for group in rejected:
            assert group["shared_detections"] == ((1, 3),)
            assert group["representative"] is group["output_id"] is None
            assert group["reason"]
        assert report["insufficient_consensus"] == ()
    else:
        assert not rejected
        assert report["insufficient_consensus"] == ((0, 2), (1, 3), (2, 4))


def test_interconnected_competing_groups_are_all_rejected_before_selection():
    rasters = np.zeros((4, 1, 10), dtype=np.uint8)
    for i, raster in enumerate(rasters):
        raster[0, 2 * i:2 * i + 4] = i + 1
    combined, report = symmetric(list(rasters))
    assert not combined.any()
    assert [g["members"] for g in report["groups"]] == [
        ((0, 1), (1, 2)), ((1, 2), (2, 3)), ((2, 3), (3, 4)),
    ]
    assert [g["shared_detections"] for g in report["groups"]] == [
        ((1, 2),), ((1, 2), (2, 3)), ((2, 3),),
    ]
    assert all(g["decision"] == "rejected_competing_groups" for g in report["groups"])


def test_two_maximal_triangles_share_an_edge_without_subgroup_fallback():
    a = np.array([[1, 1, 1, 1]])
    b = np.array([[2, 2, 2, 2]])
    c = np.array([[3, 3, 0, 0]])
    d = np.array([[0, 0, 4, 4]])
    combined, report = symmetric([a, b, c, d], 1, 2)
    assert not combined.any()
    assert [g["members"] for g in report["groups"]] == [
        ((0, 1), (1, 2), (2, 3)), ((0, 1), (1, 2), (3, 4)),
    ]
    assert all(g["shared_detections"] == ((0, 1), (1, 2)) for g in report["groups"])
    assert all(g["decision"] == "rejected_competing_groups" for g in report["groups"])


@pytest.mark.parametrize("extra, decision", [(True, "accepted_trimmed"), (False, "rejected_empty")])
def test_representative_trimming_uses_union_of_retained_pixels(extra, decision):
    a = np.array([[4, 4, 5, 5, 0], [4, 4, 5, 5, 0]])
    b = np.array([[7, 7, 7, 7, 7 * extra], [0, 0, 0, 0, 0]])
    combined, report = symmetric([a, b, b, a], .75)
    np.testing.assert_array_equal(combined, [[1, 1, 2, 2, 3 * extra], [1, 1, 2, 2, 0]])
    group = report["groups"][2]
    assert group["members"] == ((1, 7), (2, 7)) and group["representative"] == (1, 7)
    assert group["decision"] == decision and group["reason"]
    assert group["output_id"] == (3 if extra else None)
    assert group["original_size"] == 4 + extra and group["retained_size"] == extra
    assert group["removed_size"] == group["shared_size"] == 4
    assert [p["relative_overlap"] for p in group["overlaps"]] == [.5, .5]
    assert [(p["source_index"], p["original_id"], p["output_id"]) for p in group["overlaps"]] == [
        (0, 4, 1), (0, 5, 2),
    ]


def test_representative_high_overlap_at_threshold_rejects_without_replacing():
    a = np.array([[9, 9, 9, 9, 9, 9, 9, 9, 0, 0], [0, 0, 9, 0, 0, 0, 0, 0, 0, 0]])
    b = np.array([[0, 0, 0, 0, 7, 7, 7, 7, 7, 7], [0, 0, 8, 0, 0, 0, 7, 7, 0, 0]])
    c = np.array([[2, 2, 0, 0, 0, 0, 0, 0, 3, 3], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
    combined, report = symmetric([a, b, c])
    np.testing.assert_array_equal(combined, a != 0)
    assert [g["members"] for g in report["groups"]] == [((0, 9), (2, 2)), ((1, 7), (2, 3))]
    assert report["insufficient_consensus"] == ((1, 8),)
    group = report["groups"][1]
    assert group["representative"] == (1, 7)
    assert group["decision"] == "rejected_high_overlap" and group["reason"]
    assert group["output_id"] is None
    assert group["original_size"] == group["removed_size"] == 8 and group["retained_size"] == 0
    pair, = group["overlaps"]
    assert pair["intersection"] == 4 and pair["relative_overlap"] == .5


def test_native_geometry_wide_ids_noncontiguous_read_only_and_deterministic():
    a = np.zeros((4, 6, 7), dtype=">u8")
    main = 2**64 - 1
    a[0, :3, :3] = main
    a[0, 1, 1] = 0
    a[3, 4, 5] = main
    a[2, 3, 1] = 42
    b = np.zeros_like(a, dtype=np.uint64)
    b[0, 0, 0] = 2**63 + 4
    b[2, 3, 1] = 6
    rasters = [np.zeros_like(a), a[..., ::-1], b[..., ::-1]]
    copies = [r.copy() for r in rasters]
    for raster in rasters:
        raster.flags.writeable = False
    expected = np.where(rasters[1] == 42, 1, np.where(rasters[1] == main, 2, 0))
    combined, report = symmetric(rasters, 1)
    np.testing.assert_array_equal(combined, expected)
    assert combined.dtype == np.uint32
    assert combined.tobytes() == symmetric(rasters, 1)[0].tobytes()
    assert report == symmetric(rasters, 1)[1]
    assert report["groups"][1]["members"] == ((1, main), (2, 2**63 + 4))
    assert report["groups"][1]["retained_size"] == 9
    for raster, copy in zip(rasters, copies):
        np.testing.assert_array_equal(raster, copy)


@pytest.mark.parametrize("shape", [(2, 3), (0, 2, 3)])
def test_empty_segmentations(shape):
    empty = np.zeros(shape, dtype=np.uint8)
    combined, report = symmetric([empty, empty, empty], 0)
    np.testing.assert_array_equal(combined, empty)
    assert report["groups"] == [] and report["insufficient_consensus"] == ()
    assert report["pairwise"] == {(0, 1): {}, (0, 2): {}, (1, 2): {}}


def test_background_only_source_casts_no_vote_at_zero_threshold():
    empty = np.zeros((1, 4), dtype=int)
    a = np.array([[1, 1, 0, 0]])
    b = np.array([[0, 0, 2, 2]])
    combined, report = symmetric([empty, a, b], 0)
    assert not combined.any() and report["groups"] == []
    assert report["insufficient_consensus"] == ((1, 1), (2, 2))


@pytest.mark.parametrize("count", [None, 1, 4, True, 2.0])
def test_invalid_agreement_counts(count):
    with pytest.raises(ValueError, match="min_agreement"):
        symmetric([np.ones((2, 3), dtype=int)] * 3, count=count)


@pytest.mark.parametrize("threshold", [-.01, np.inf, np.nan, True])
def test_invalid_thresholds(threshold):
    with pytest.raises(ValueError, match="overlap_threshold"):
        symmetric([np.ones((2, 3), dtype=int)] * 2, threshold=threshold)


@pytest.mark.parametrize("bad, error, message", [
    (np.ones((3, 2), dtype=int), ValueError, "identical"),
    (np.ones((2, 3), dtype=float), TypeError, "integer dtype"),
    (np.ones((2, 3), dtype=int) * -1, ValueError, "nonnegative"),
    (np.ma.array(np.ones((2, 3), dtype=int)), TypeError, "without masks"),
])
def test_invalid_rasters(bad, error, message):
    with pytest.raises(error, match=message):
        symmetric([np.zeros((2, 3), dtype=int), bad])


def independent_consensus(rasters, threshold, count):
    """Exhaustively enumerate tiny masks and eligible groups without production helpers."""
    masks = [{int(i): a == i for i in np.unique(a) if i} for a in rasters]
    qualified = set()
    for i, j in combinations(range(len(masks)), 2):
        pairs = []
        for a, b in product(masks[i], masks[j]):
            first, second = masks[i][a], masks[j][b]
            shared = np.count_nonzero(first & second)
            if shared and shared / min(first.sum(), second.sum()) >= threshold:
                pairs.append((a, b))
        for a, b in pairs:
            if sum(x == a for x, _ in pairs) == sum(y == b for _, y in pairs) == 1:
                qualified.add(((i, a), (j, b)))

    eligible = []
    for size in range(count, len(masks) + 1):
        for subset in combinations(range(len(masks)), size):
            for ids in product(*(masks[i] for i in subset)):
                members = tuple(zip(subset, ids))
                if all(pair in qualified for pair in combinations(members, 2)):
                    eligible.append(members)
    maximal = sorted(g for g in eligible if not any(set(g) < set(h) for h in eligible))
    combined = np.zeros(rasters[0].shape, dtype=np.uint32)
    records = []
    output_id = 0
    for members in maximal:
        shared = tuple(v for v in members if sum(v in g for g in maximal) > 1)
        if shared:
            records.append((members, shared, None, "rejected_competing_groups", None))
            continue
        i, a = members[0]
        mask = masks[i][a]
        intersections = []
        for label in range(1, output_id + 1):
            existing = combined == label
            n_shared = np.count_nonzero(existing & mask)
            if n_shared:
                intersections.append(n_shared / min(existing.sum(), mask.sum()))
        free = mask & (combined == 0)
        if any(value >= threshold for value in intersections):
            decision, stored = "rejected_high_overlap", None
        elif not free.any():
            decision, stored = "rejected_empty", None
        else:
            decision = "accepted_trimmed" if intersections else "accepted_unchanged"
            output_id += 1
            stored = output_id
            combined[free] = stored
        records.append((members, shared, (i, a), decision, stored))
    return combined, records, qualified


@pytest.mark.parametrize("shape, sources", [((3, 7), 2), ((3, 7), 3), ((3, 7), 5), ((2, 3, 5), 4)])
@pytest.mark.parametrize("threshold", [0, .35, .5, .75, 1])
def test_symmetric_matches_independent_exhaustive_reference(shape, sources, threshold):
    rng = np.random.default_rng(42)
    for _ in range(10):
        template = rng.integers(0, 4, size=shape, dtype=np.uint16)
        rasters = []
        for source in range(sources):
            raster = np.roll(template, rng.integers(-2, 3), axis=-1)
            raster[rng.random(size=shape) < .3] = 0
            rasters.append(raster * (source + 1))
        for count in range(2, sources + 1):
            expected, groups, qualified = independent_consensus(rasters, threshold, count)
            combined, report = symmetric(rasters, threshold, count)
            np.testing.assert_array_equal(combined, expected)
            assert [(g["members"], g["shared_detections"], g["representative"], g["decision"], g["output_id"])
                    for g in report["groups"]] == groups
            edges = {((i, a), (j, b)) for (i, j), pairs in report["pairwise"].items()
                     for (a, b), pair in pairs.items() if pair["reciprocal"]}
            assert edges == qualified
