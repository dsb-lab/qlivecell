import numpy as np
import pytest
from scipy import ndimage as ndi

from qlivecell.analysis import filter_instances, measure_instances, morph_instances, outer_regions, select_instance_ids


@pytest.mark.parametrize("operation", [measure_instances, lambda labels, **kw: outer_regions(labels, 2, **kw)])
@pytest.mark.parametrize("spacing", [(1., 1e190), (1e-170, 1.), (1., np.nan), (0., 1.)])
def test_unusable_calibration_is_explicit(operation, spacing):
    with pytest.raises(ValueError, match="spacing"):
        operation(np.ones((2, 4), dtype=int), spacing=spacing)


def test_native_memmap_input_and_owner_order_invariance(tmp_path):
    labels = np.zeros((2, 13, 14), np.uint64)
    labels[:, 9:11, 9] = 2**64 - 1
    labels[:, 7, 5:9] = 2**53 + 1
    labels[0, 3, 5] = 12
    path = tmp_path / "source.npy"
    np.save(path, labels)
    original_bytes = path.read_bytes()
    source = np.load(path, mmap_mode="r")[:, ::-1, ::-1]
    result = morph_instances(source, "dilation", radius=4, spacing=(2.1, 1.5, .5), ownership="nearest")
    assert result.dtype == labels.dtype
    result = result[:, ::-1, ::-1]
    replacement = {12: 2**64 - 1, 2**53 + 1: 12, 2**64 - 1: 2**53 + 1, 0: 0}
    renumbered = np.zeros_like(labels)
    for old, new in replacement.items():
        renumbered[labels == old] = new
    reverse_order = morph_instances(renumbered, "dilation", radius=4, spacing=(2.1, 1.5, .5), ownership="nearest")
    for old, new in replacement.items():
        np.testing.assert_array_equal(result == old, reverse_order == new)
    assert path.read_bytes() == original_bytes
    np.testing.assert_array_equal(result[labels != 0], labels[labels != 0])


def test_group_counts_and_selection_match_direct_scans():
    random = np.random.default_rng(16)
    ids = np.array([0, 8, 2**53 + 3, 2**64 - 2], dtype=np.uint64)
    labels = ids[random.integers(len(ids), size=(9, 17, 15))]
    labels = labels[:, ::2, ::-1]
    spacing = (2.1, .9, .7)
    rows = measure_instances(labels, properties=("central_plane", "central_plane_area", "component_sizes"), spacing=spacing)
    for label, row in rows.items():
        mask = labels == label
        assert row["central_plane_area"] == pytest.approx(mask[row["central_plane"]].sum() * spacing[1] * spacing[2])
        fragments, _ = ndi.label(mask)
        assert sorted(row["component_sizes"]) == sorted(np.bincount(fragments.ravel())[1:])
    keep = select_instance_ids(rows, {"central_plane_area": (12., 20.)})
    result = filter_instances(labels, keep)
    for label in ids[1:]:
        assert np.array_equal(result == label, labels == label) if label in keep else not np.any(result == label)


def test_empty_region_or_morphology_does_not_invent_foreground():
    labels = np.zeros((0, 0, 0), dtype=np.int16)
    assert morph_instances(labels, "closing", radius=2).shape == labels.shape
    assert outer_regions(labels, 2).shape == labels.shape
