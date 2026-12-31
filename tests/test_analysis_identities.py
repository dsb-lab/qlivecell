import numpy as np
import pytest

from qlivecell.analysis import compact_labels, instance_contacts, merge_instances, split_disconnected_instances


def test_compaction_and_merge_keep_wide_ids_exact():
    a, b = 2**53 + 1, 2**64 - 1
    labels = np.array([[a, 0, b], [a, b, 7]], dtype=np.uint64)
    labels.flags.writeable = False
    compact, mapping = compact_labels(labels)
    assert mapping == {7: 1, a: 2, b: 3}
    np.testing.assert_array_equal(compact, [[2, 0, 3], [2, 3, 1]])
    merged, mapping = merge_instances(labels, (a, b), target_id=b)
    assert mapping == {a: b, b: b}
    np.testing.assert_array_equal(merged, np.array([[b, 0, b], [b, b, 7]], dtype=np.uint64))
    with pytest.raises(ValueError, match="present"):
        merge_instances(labels, [a, 8], target_id=a)
    with pytest.raises(ValueError, match="target_id"):
        merge_instances(labels, [a, b], target_id=7)


def test_split_largest_scan_ties_and_promotion():
    labels = np.zeros((6, 8), np.uint8)
    labels[0, 0] = 255
    labels[2, 0:3] = 255
    labels[4, 0:3] = 255
    labels[4, 5] = 17
    split, mapping = split_disconnected_instances(labels)
    assert split.dtype == np.uint64
    assert mapping == {17: (17,), 255: (255, 256, 257)}
    assert split[2, 0] == 255 and split[0, 0] == 256 and split[4, 0] == 257
    np.testing.assert_array_equal(split != 0, labels != 0)
    with pytest.raises(OverflowError, match="uint64"):
        split_disconnected_instances(np.where(labels == 255, np.uint64(2**64 - 1), np.uint64(0)))


def test_last_assignable_uint64():
    maximum = 2**64 - 1
    labels = np.array([[maximum - 1, 0, maximum - 1]], dtype=np.uint64)
    split, mapping = split_disconnected_instances(labels)
    assert mapping == {maximum - 1: (maximum - 1, maximum)}
    assert int(split[0, -1]) == maximum


def test_physical_face_contacts_and_region_labels():
    first, second = 2**53 + 1, 2**64 - 1
    labels = np.zeros((3, 4, 6), np.uint64)
    labels[:2, 1:3, 1:3] = first
    labels[:2, 1:3, 3:5] = second
    contacts, region = instance_contacts(labels, spacing=(4, 2, .5), return_regions=True)
    assert contacts == {(first, second): 32}
    assert int(region.max()) == second
    assert np.count_nonzero(region) == 8
    assert np.all(region[:, :, 0] == 0)
    assert instance_contacts(labels[0], spacing=(2, .5)) == {(first, second): 4}


def test_diagonal_contacts_and_empty_outputs():
    labels = np.array([[2, 0], [0, 3]])
    assert instance_contacts(labels) == {}
    empty = labels[:0]
    assert compact_labels(empty)[1] == split_disconnected_instances(empty)[1] == {}
