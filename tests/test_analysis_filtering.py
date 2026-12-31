import numpy as np
import pytest

from qlivecell.analysis import filter_instances, measure_instances, select_instance_ids


def test_measure_select_and_filter_at_exact_boundaries():
    labels = np.zeros((3, 5, 6), dtype=np.uint64)
    labels[:, 1, 1:3] = 2**64 - 2
    labels[1, 2, 1:5] = 2**53 + 1
    labels[0, 0, 4] = 9
    source = labels.copy()
    rows = measure_instances(labels, spacing=(2, .5, 1), border_axes="yx")
    good = select_instance_ids(rows, {"volume": (4, 6), "border_contact": (0, 0), "occupied_z_planes": (1, 3)})
    assert good == (2**53 + 1, 2**64 - 2)
    result = filter_instances(labels[:, :, ::-1], good)
    expected = labels.copy()
    expected[expected == 9] = 0
    np.testing.assert_array_equal(result, expected[:, :, ::-1])
    np.testing.assert_array_equal(filter_instances(labels, [9], keep=False), expected)
    np.testing.assert_array_equal(labels, source)


def test_absent_and_unrepresentable_ids_do_not_wrap():
    labels = np.array([[0, 1, 2, 255]], np.uint8)
    np.testing.assert_array_equal(filter_instances(labels, [257, 511]), np.zeros_like(labels))
    np.testing.assert_array_equal(filter_instances(labels, [257], keep=False), labels)
    assert not np.shares_memory(filter_instances(labels, [], keep=False), labels)


def test_measurement_lookup_and_integer_precision():
    rows = {1: {"size": np.uint64(2**63 + 1)}, 2: {"size": np.uint64(2**63 + 2)}, 3: {"size": float("nan")}}
    assert select_instance_ids(rows, {"size": (2**63 + 1, 2**63 + 1)}) == (1,)
    assert select_instance_ids(rows, {"size": (None, None)}) == (1, 2)
    assert select_instance_ids({}, {"count": (1, None)}) == ()
    with pytest.raises(ValueError, match="minimum"):
        select_instance_ids(rows, {"size": (3, 2)})
    with pytest.raises(KeyError):
        select_instance_ids(rows, {"area": (1, None)})
    with pytest.raises(TypeError):
        filter_instances(np.zeros((3, 4), int), [True])
