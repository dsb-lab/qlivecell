import numpy as np
import pytest

from qlivecell import combine_segmentations
from qlivecell.celltrack.core.dataclasses import MAX_CELL_LABEL


def test_single_input_keeps_hole_and_disconnected_components():
    labels = np.zeros((5, 6), dtype=np.uint64)
    labels[:3, :3] = 2**64 - 1
    labels[1, 1] = 0
    labels[4, 5] = 2**64 - 1
    labels[3, 0] = 7
    labels.flags.writeable = False
    expected = np.where(labels == 7, 1, np.where(labels != 0, 2, 0))

    combined, report = combine_segmentations([labels], overlap_threshold=0.5)

    np.testing.assert_array_equal(combined, expected)
    assert not np.shares_memory(combined, labels)
    assert report["sources"][0][2**64 - 1] == {
        "source_index": 0, "original_id": 2**64 - 1, "output_id": 2,
        "original_size": 9, "retained_size": 9, "shared_size": 0, "removed_size": 0,
        "decision": "accepted_unchanged", "overlaps": [],
    }


def test_empty_and_disjoint_sources_reuse_external_ids():
    empty = np.zeros((2, 3), dtype=np.uint8)
    a = np.array([[7, 7, 0], [0, 0, 0]], dtype=np.uint8)
    b = np.array([[0, 0, 0], [0, 7, 7]], dtype=np.uint8)

    combined, report = combine_segmentations([empty, a, empty, b], overlap_threshold=0)

    np.testing.assert_array_equal(combined, [[1, 1, 0], [0, 2, 2]])
    assert report["sources"][0] == report["sources"][2] == {}
    assert report["sources"][1][7]["output_id"] == 1
    assert report["sources"][3][7]["output_id"] == 2

    combined, report = combine_segmentations([empty, empty], overlap_threshold=1)
    np.testing.assert_array_equal(combined, empty)
    assert report == {"method": "complementary", "overlap_threshold": 1.0,
                      "sources": [{}, {}], "instance_count": 0,
                      "fits_qlivecell_label_capacity": True}


def test_matrix_inputs_are_treated_as_label_arrays():
    first = np.array([[3, 3, 0, 0], [3, 0, 0, 0]], dtype=np.uint16)
    second = np.array([[0, 7, 7, 0], [0, 0, 7, 0]], dtype=np.uint16)
    combined, report = combine_segmentations(
        [first.view(np.matrix), second.view(np.matrix)],
        method="complementary", overlap_threshold=np.float32(0.5),
    )

    assert type(combined) is np.ndarray
    np.testing.assert_array_equal(combined, [[1, 1, 2, 0], [1, 0, 2, 0]])
    assert report["method"] == "complementary"
    assert type(report["overlap_threshold"]) is float
    assert report["overlap_threshold"] == 0.5
    assert report["sources"][1][7]["decision"] == "accepted_trimmed"


@pytest.mark.parametrize("secondary, intersection", [
    ([[8, 8, 8, 0], [8, 8, 8, 0]], 6),
    ([[0, 8, 8, 0], [0, 8, 8, 0]], 4),
])
def test_identical_and_contained_instances_at_threshold_one(secondary, intersection):
    primary = np.array([[3, 3, 3, 0], [3, 3, 3, 0]])
    combined, report = combine_segmentations([primary, np.array(secondary)], overlap_threshold=1)

    np.testing.assert_array_equal(combined, primary > 0)
    instance = report["sources"][1][8]
    assert instance["decision"] == "rejected_high_overlap"
    assert instance["output_id"] is None
    assert instance["retained_size"] == 0
    assert instance["overlaps"] == [{
        "source_index": 0, "original_id": 3, "output_id": 1, "retained_size": 6,
        "intersection": intersection, "iou": intersection / 6,
        "fraction_A": intersection / 6, "fraction_B": 1.0, "relative_overlap": 1.0,
    }]


@pytest.mark.parametrize("threshold, accepted", [
    (0, False), (0.25, False), (0.5, False), (0.51, True), (1, True),
])
def test_partial_overlap_and_threshold_equality(threshold, accepted):
    primary = np.array([[0, 2, 2, 2, 2, 0, 0, 0]])
    secondary = np.array([[0, 0, 0, 7, 7, 7, 7, 0]])
    combined, report = combine_segmentations([primary, secondary], overlap_threshold=threshold)

    np.testing.assert_array_equal(combined, [[0, 1, 1, 1, 1, 2 * accepted, 2 * accepted, 0]])
    instance = report["sources"][1][7]
    assert instance["shared_size"] == 2
    assert instance["removed_size"] == (2 if accepted else 4)
    assert instance["decision"] == ("accepted_trimmed" if accepted else "rejected_high_overlap")


def test_evaluate_all_pairs_and_report_cumulative_trimming():
    first = np.array([[1, 1, 2, 2, 0], [1, 1, 2, 2, 0]])
    second = np.array([[7, 7, 7, 7, 7], [0, 0, 0, 0, 0]])
    combined, report = combine_segmentations([first, second], overlap_threshold=0.75)

    np.testing.assert_array_equal(combined, [[1, 1, 2, 2, 3], [1, 1, 2, 2, 0]])
    instance = report["sources"][1][7]
    assert instance["shared_size"] == instance["removed_size"] == 4
    assert instance["retained_size"] == 1
    assert {pair["output_id"]: pair["relative_overlap"] for pair in instance["overlaps"]} == {1: .5, 2: .5}

    second[0, 4] = 0
    combined, report = combine_segmentations([first, second], overlap_threshold=0.75)
    np.testing.assert_array_equal(combined, first)
    instance = report["sources"][1][7]
    assert instance["decision"] == "rejected_empty"
    assert instance["shared_size"] == instance["removed_size"] == 4


def test_one_high_pair_rejects_all_remaining_pixels():
    first = np.array([[3, 3, 4, 4, 0], [0, 0, 4, 4, 0]])
    second = np.array([[7, 7, 7, 0, 7], [0, 0, 0, 0, 0]])
    combined, report = combine_segmentations([first, second], overlap_threshold=0.75)

    np.testing.assert_array_equal(combined, [[1, 1, 2, 2, 0], [0, 0, 2, 2, 0]])
    instance = report["sources"][1][7]
    assert instance["decision"] == "rejected_high_overlap"
    assert instance["shared_size"] == 3 and instance["removed_size"] == 4
    assert [pair["relative_overlap"] for pair in instance["overlaps"]] == [1, .25]


def test_two_incoming_instances_compare_to_same_retained_mask():
    first = np.array([[1, 1, 1, 1, 0], [0, 0, 0, 0, 0]])
    second = np.array([[7, 7, 8, 8, 0], [7, 7, 8, 8, 0]])
    combined, report = combine_segmentations([first, second], overlap_threshold=0.75)

    np.testing.assert_array_equal(combined, [[1, 1, 1, 1, 0], [2, 2, 3, 3, 0]])
    for label in (7, 8):
        record = report["sources"][1][label]
        assert record["decision"] == "accepted_trimmed"
        assert record["overlaps"][0]["output_id"] == 1

    # Reordering source IDs changes numeric output IDs, but not accepted geometry.
    renamed = np.where(second == 7, 88, second)
    renamed_combined, renamed_report = combine_segmentations([first, renamed], overlap_threshold=0.75)
    for old_id, new_id in ((7, 88), (8, 8)):
        old_output = report["sources"][1][old_id]["output_id"]
        new_output = renamed_report["sources"][1][new_id]["output_id"]
        np.testing.assert_array_equal(combined == old_output, renamed_combined == new_output)


def test_later_source_compares_to_trimmed_geometry():
    first = np.array([[1, 1, 1, 1, 0, 0, 0, 0, 0, 0]])
    second = np.array([[0, 0, 2, 2, 2, 2, 2, 2, 0, 0]])
    third = np.array([[0, 0, 0, 0, 9, 9, 9, 0, 9, 9]])
    first_two, _ = combine_segmentations([first, second], overlap_threshold=0.75)
    combined, report = combine_segmentations([first, second, third], overlap_threshold=0.75)

    np.testing.assert_array_equal(combined, first_two)
    record = report["sources"][2][9]
    assert record["decision"] == "rejected_high_overlap"
    assert record["overlaps"] == [{
        "source_index": 1, "original_id": 2, "output_id": 2, "retained_size": 4,
        "intersection": 3, "iou": .5, "fraction_A": .75, "fraction_B": .6,
        "relative_overlap": .75,
    }]


def test_volume_preserves_cross_plane_identity_and_trimming_can_disconnect():
    a = np.zeros((3, 3, 5), dtype=np.uint16)
    a[:, :, 2] = 300
    b = np.zeros_like(a)
    b[[0, 2], 1, :] = 300
    combined, report = combine_segmentations([a, b], overlap_threshold=.5)
    np.testing.assert_array_equal(combined == 1, a != 0)
    np.testing.assert_array_equal(combined == 2, (b != 0) & (a == 0))
    assert report["sources"][1][300]["retained_size"] == 8
    assert report["sources"][1][300]["overlaps"][0]["intersection"] == 2


def test_strided_mixed_endian_wide_labels_and_input_immutability():
    a = np.array([[0, 2**63 + 787, 0], [0, 2**63 + 787, 0]], dtype=">u8")[:, ::-1]
    b = np.array([[0, 2**64 - 1, 0], [0, 0, 9]], dtype=np.uint64).T
    a = a.T
    before = [raster.copy() for raster in [a, b]]
    a.flags.writeable = b.flags.writeable = False
    first = combine_segmentations((a, b), overlap_threshold=1)
    second = combine_segmentations((a, b), overlap_threshold=1)
    np.testing.assert_array_equal(first[0], [[0, 0], [1, 1], [0, 2]])
    np.testing.assert_array_equal(first[0], second[0])
    assert first[1] == second[1]
    assert first[1]["sources"][1][2**64 - 1]["overlaps"][0]["original_id"] == 2**63 + 787
    for raster, original in zip([a, b], before):
        np.testing.assert_array_equal(raster, original)


@pytest.mark.parametrize("over_capacity", [False, True])
def test_output_capacity_is_separate_from_persistence(over_capacity):
    labels = np.arange(1, 65_537, dtype=np.uint64).reshape(256, 256)
    if not over_capacity:
        labels[0, 0] = 0
    combined, report = combine_segmentations([labels], overlap_threshold=0.5)
    assert combined.dtype == np.uint32
    assert int(combined.max()) == report["instance_count"] == int(MAX_CELL_LABEL) + 1 + over_capacity
    assert report["fits_qlivecell_label_capacity"] is (not over_capacity)
    np.testing.assert_array_equal(combined > 0, labels > 0)
    assert len(np.unique(combined[combined > 0])) == report["instance_count"]


@pytest.mark.parametrize("threshold", [-0.01, 1.01, np.inf, -np.inf, np.nan, True, np.bool_(False), None, "0.5", .5j])
def test_invalid_thresholds(threshold):
    with pytest.raises(ValueError, match="overlap_threshold"):
        combine_segmentations([np.zeros((2, 2), dtype=np.uint8)], overlap_threshold=threshold)


def test_threshold_is_required_and_unknown_method_is_rejected():
    labels = [np.zeros((2, 2), dtype=np.uint8)]
    with pytest.raises(TypeError, match="overlap_threshold"):
        combine_segmentations(labels)
    with pytest.raises(ValueError, match="complementary"):
        combine_segmentations(labels, method="unknown", overlap_threshold=0.5)


@pytest.mark.parametrize("labels, error", [
    ([], ValueError),
    ([np.zeros((1, 2, 3, 4), dtype=int)], ValueError),
    ([np.zeros((2, 3), dtype=int), np.zeros((1, 2, 3), dtype=int)], ValueError),
    ([np.zeros((2, 3), dtype=int), np.zeros((3, 2), dtype=int)], ValueError),
    ([np.zeros((2, 3), dtype=int), np.full((2, 3), -1)], ValueError),
    ([np.zeros((2, 3), dtype=float)], TypeError),
    ([np.zeros((2, 3), dtype=bool)], TypeError),
    ([np.zeros((2, 3), dtype=object)], TypeError),
    ([np.ma.array([[1, 0]], mask=[[False, True]])], TypeError),
    ([[[1, 0]]], TypeError),
])
def test_invalid_inputs(labels, error):
    with pytest.raises(error):
        combine_segmentations(labels, overlap_threshold=.5)


def reference(segmentations, threshold):
    """Small per-mask reference with direct set ownership and pair counts."""
    output = np.zeros(segmentations[0].shape, dtype=np.int64)
    sources = []
    retained = {}
    for raster in segmentations:
        source = {}
        accepted = []
        for label in sorted(set(raster.flat) - {0}):
            pixels = set(np.flatnonzero(raster.ravel() == label))
            shared = 0
            remaining = pixels.copy()
            high_overlap = False
            for other in retained.values():
                intersection = len(pixels & other)
                shared += intersection
                if intersection and intersection / min(len(pixels), len(other)) >= threshold:
                    high_overlap = True
                remaining -= other
            if high_overlap:
                source[label] = (None, shared, 0, "rejected_high_overlap")
            elif not remaining:
                source[label] = (None, shared, 0, "rejected_empty")
            else:
                new_id = len(retained) + len(accepted) + 1
                accepted.append((new_id, remaining))
                decision = "accepted_trimmed" if shared else "accepted_unchanged"
                source[label] = (new_id, shared, len(remaining), decision)
        for new_id, pixels in accepted:
            retained[new_id] = pixels
            for pixel in pixels:
                output.flat[pixel] = new_id
        sources.append(source)
    return output, sources


@pytest.mark.parametrize("shape", [(6, 9), (3, 5, 7)])
@pytest.mark.parametrize("threshold", [0, .25, .5, .75, 1])
def test_matches_independent_reference(shape, threshold):
    rng = np.random.default_rng(42)
    for _ in range(10):
        labels = [rng.integers(0, 5, size=shape, dtype=np.int32) for i in range(4)]
        expected, expected_sources = reference(labels, threshold)
        combined, report = combine_segmentations(labels, overlap_threshold=threshold)
        np.testing.assert_array_equal(combined, expected)
        for source_index, source in enumerate(report["sources"]):
            observed = {label: (r["output_id"], r["shared_size"], r["retained_size"], r["decision"])
                        for label, r in source.items()}
            assert observed == expected_sources[source_index]

        # Verify every previously accepted pixel across every subsequent prefix.
        for n in range(1, len(labels)):
            earlier, _ = combine_segmentations(labels[:n], overlap_threshold=threshold)
            np.testing.assert_array_equal(combined[earlier != 0], earlier[earlier != 0])
