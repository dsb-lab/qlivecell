import numpy as np
import pytest

from qlivecell import combine_segmentations


def test_agreement_counts_by_distinct_source():
    reference = np.array([[10, 10, 20, 20, 30, 30, 40, 40, 0]])
    second = np.array([[7, 7, 8, 8, 0, 0, 0, 0, 9]])
    third = np.array([[7, 7, 0, 0, 8, 8, 0, 0, 9]])

    labels, report = combine_segmentations(
        [reference, second, third], method="consensus", mode="reference",
        overlap_threshold=.5, min_agreement=np.int64(2),
    )
    np.testing.assert_array_equal(labels, [[1, 1, 2, 2, 3, 3, 0, 0, 0]])
    assert report["method"] == "consensus" and report["mode"] == "reference"
    assert report["overlap_threshold"] == .5 and report["min_agreement"] == 2
    assert report["source_count"] == 3 and report["instance_count"] == 3
    assert report["fits_qlivecell_label_capacity"]
    records = report["reference_instances"]
    assert [r["agreement_count"] for r in records.values()] == [3, 2, 2, 1]
    assert records[20]["support"][1]["supporting_id"] == 8
    assert records[30]["support"][2]["supporting_id"] == 8
    assert records[40] == {
        "source_index": 0, "original_id": 40, "original_size": 2, "agreement_count": 1,
        "support": {}, "retained_size": 0, "output_id": None,
        "decision": "rejected_insufficient_agreement",
    }
    labels, report = combine_segmentations(
        [reference, second, third], method="consensus", overlap_threshold=.5, min_agreement=3,
    )
    np.testing.assert_array_equal(labels, [[1, 1, 0, 0, 0, 0, 0, 0, 0]])
    assert report["instance_count"] == 1


@pytest.mark.parametrize("threshold, kept", [(.5, True), (.51, False)])
def test_threshold_equality_and_below_threshold_competitors(threshold, kept):
    reference = np.array([[0, 0, 2, 2, 2, 2, 0, 0]])
    source = np.array([[5, 5, 5, 5, 0, 6, 6, 6]])
    combined, report = combine_segmentations([reference, source], method="consensus",
                                              overlap_threshold=threshold, min_agreement=2)
    np.testing.assert_array_equal(combined, (reference > 0) * kept)
    record = report["reference_instances"][2]["support"][1]
    assert record["status"] == ("supported" if kept else "insufficient_overlap")
    assert record["supporting_id"] == (5 if kept else None)
    pairs = {p["original_id"]: p for p in record["overlaps"]}
    assert pairs[5] == {"original_id": 5, "intersection": 2, "iou": 2 / 6,
                       "fraction_A": .5, "fraction_B": .5, "relative_overlap": .5, "qualifies": kept}
    assert pairs[6]["intersection"] == 1 and not pairs[6]["qualifies"]


def test_complete_containment_keeps_the_whole_reference():
    reference = np.full((2, 7), 99, dtype=np.uint16)
    source = np.zeros_like(reference)
    source[1, 1] = 8
    combined, report = combine_segmentations([reference, source], method="consensus",
                                              overlap_threshold=1, min_agreement=2)
    np.testing.assert_array_equal(combined, np.ones_like(reference))
    pair, = report["reference_instances"][99]["support"][1]["overlaps"]
    assert pair["relative_overlap"] == 1 and pair["iou"] == 1 / 14


@pytest.mark.parametrize("merged", [True, False], ids=["many-to-one", "one-to-many"])
def test_split_and_merge_are_ambiguous_even_with_strong_agreement(merged):
    one = np.array([[9, 9, 9, 9, 0]])
    two = np.array([[7, 7, 8, 8, 0]])
    reference, ambiguous = (two, one) if merged else (one, two)
    combined, report = combine_segmentations([reference, ambiguous], method="consensus",
                                              overlap_threshold=1, min_agreement=2)
    assert not combined.any()
    for r in report["reference_instances"].values():
        assert r["agreement_count"] == 1
        assert r["support"][1]["status"] == "ambiguous"
        assert r["support"][1]["supporting_id"] is None
        assert all(pair["qualifies"] for pair in r["support"][1]["overlaps"])

    combined, report = combine_segmentations([reference, ambiguous, reference], method="consensus",
                                              overlap_threshold=1, min_agreement=2)
    assert report["instance_count"] == len(np.unique(reference)) - 1
    assert all(r["agreement_count"] == 2 for r in report["reference_instances"].values())


@pytest.mark.parametrize("direct", [True, False])
def test_direct_agreement_does_not_require_supporters_to_match(direct):
    reference = np.zeros((1, 8), dtype=np.uint8)
    a = np.zeros_like(reference)
    b = np.zeros_like(reference)
    reference[0, :4] = 1
    a[0, 2:6] = 7
    b[0, 4:] = 8
    if direct:
        reference[0] = [0, 0, 1, 1, 1, 1, 0, 0]
        a[0] = [7, 7, 7, 7, 0, 0, 0, 0]
    combined, report = combine_segmentations([reference, a, b], method="consensus",
                                              overlap_threshold=.5, min_agreement=3)
    np.testing.assert_array_equal(combined, (reference > 0) * direct)
    record = report["reference_instances"][1]
    assert record["agreement_count"] == (3 if direct else 2)
    assert (2 in record["support"]) is direct


def test_empty_reference_and_empty_support():
    empty = np.zeros((2, 3), dtype=np.uint8)
    populated = np.ones_like(empty)
    for rasters in ([empty, populated], [populated, empty], [empty, empty]):
        combined, report = combine_segmentations(rasters, method="consensus",
                                                  overlap_threshold=0, min_agreement=2)
        np.testing.assert_array_equal(combined, empty)
        assert report["instance_count"] == 0
        assert all(r["support"] == {} for r in report["reference_instances"].values())
    with pytest.raises(ValueError, match="nonnegative"):
        combine_segmentations([empty, np.full((2, 3), -1)], method="consensus",
                              overlap_threshold=0, min_agreement=2)


def test_native_geometry_wide_ids_and_input_immutability():
    reference = np.zeros((4, 6, 7), dtype=">u8")
    main = 2**64 - 1
    reference[0, :3, :3] = main
    reference[0, 1, 1] = 0
    reference[3, 4, 5] = main
    reference[2, 3, 1] = 42
    source = np.zeros_like(reference, dtype=np.uint64)
    source[0, 0, 0] = 2**63 + 4
    source[2, 3, 1] = 6

    rasters = [reference[..., ::-1], source[..., ::-1]]
    copies = [a.copy() for a in rasters]
    for raster in rasters:
        raster.flags.writeable = False
    expected = np.where(rasters[0] == 42, 1, np.where(rasters[0] == main, 2, 0))
    combined, report = combine_segmentations(rasters, method="consensus",
                                              overlap_threshold=1, min_agreement=2)
    np.testing.assert_array_equal(combined, expected)
    _, second_report = combine_segmentations(rasters, method="consensus",
                                               overlap_threshold=1, min_agreement=2)
    assert report == second_report
    r = report["reference_instances"][main]
    assert r["output_id"] == 2 and r["retained_size"] == 9
    assert r["support"][1]["supporting_id"] == 2**63 + 4
    for raster, copy in zip(rasters, copies):
        np.testing.assert_array_equal(raster, copy)


@pytest.mark.parametrize("count", [None, 1, 0, -5, 3, True, np.bool_(True), 2., "2", np.nan])
def test_invalid_agreement_counts(count):
    labels = [np.zeros((2, 3), dtype=np.uint8)] * 2
    with pytest.raises(ValueError, match="min_agreement"):
        combine_segmentations(labels, method="consensus", overlap_threshold=.5, min_agreement=count)


@pytest.mark.parametrize("threshold", [-.01, 1.01, np.inf, np.nan, True, ".5"])
def test_invalid_consensus_thresholds(threshold):
    labels = [np.zeros((2, 3), dtype=np.uint8)] * 2
    with pytest.raises(ValueError, match="overlap_threshold"):
        combine_segmentations(labels, method="consensus", overlap_threshold=threshold, min_agreement=2)


def test_consensus_options_and_input_validation():
    labels = [np.zeros((2, 3), dtype=np.uint8)] * 2
    with pytest.raises(TypeError, match="overlap_threshold"):
        combine_segmentations(labels, method="consensus", min_agreement=2)
    with pytest.raises(ValueError, match="min_agreement"):
        combine_segmentations(labels[:1], method="consensus", overlap_threshold=.5, min_agreement=2)
    with pytest.raises(ValueError, match="mode"):
        combine_segmentations(labels, method="consensus", mode="symmetric", overlap_threshold=.5, min_agreement=2)
    with pytest.raises(TypeError, match="only supported for consensus"):
        combine_segmentations(labels, overlap_threshold=.5, min_agreement=2)
    with pytest.raises(TypeError, match="without masks"):
        combine_segmentations([labels[0], np.ma.array(labels[1])], method="consensus",
                              overlap_threshold=.5, min_agreement=2)
    with pytest.raises(ValueError, match="identical"):
        combine_segmentations([labels[0], labels[1].T], method="consensus",
                              overlap_threshold=.5, min_agreement=2)


def independent_consensus(rasters, threshold, min_agreement):
    """Enumerate tiny masks, using explicit sets of threshold-qualified partners."""
    reference = rasters[0]
    sizes = {int(label): reference == label for label in np.unique(reference) if label}
    agreements = {label: 1 for label in sizes}
    for source in rasters[1:]:
        masks = {int(label): source == label for label in np.unique(source) if label}
        left = {label: set() for label in sizes}
        right = {label: set() for label in masks}
        for a, first in sizes.items():
            for b, second in masks.items():
                intersection = np.count_nonzero(first & second)
                if intersection and intersection / min(first.sum(), second.sum()) >= threshold:
                    left[a].add(b)
                    right[b].add(a)
        for a, matches in left.items():
            if len(matches) == 1 and len(right[next(iter(matches))]) == 1:
                agreements[a] += 1
    combined = np.zeros(reference.shape, dtype=np.uint32)
    output_id = 0
    for label, mask in sizes.items():
        if agreements[label] >= min_agreement:
            output_id += 1
            combined[mask] = output_id
    return combined, agreements


@pytest.mark.parametrize("shape", [(5, 7), (3, 4, 6)])
@pytest.mark.parametrize("threshold", [0, .3, .5, .8, 1])
def test_consensus_matches_independent_reference(shape, threshold):
    rng = np.random.default_rng(42)
    for _ in range(10):
        labels = [rng.integers(0, 6, size=shape, dtype=np.uint16) for i in range(4)]
        for min_agreement in (2, 3, 4):
            expected, votes = independent_consensus(labels, threshold, min_agreement)
            observed, report = combine_segmentations(
                labels, method="consensus", overlap_threshold=threshold, min_agreement=min_agreement,
            )
            np.testing.assert_array_equal(observed, expected)
            assert {label: r["agreement_count"] for label, r in report["reference_instances"].items()} == votes
