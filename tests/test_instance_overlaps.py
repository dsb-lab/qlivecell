"""Exact native-raster overlap regression tests, independent of model backends."""

from collections import Counter
import builtins
from pathlib import Path

import numpy as np
import pytest

from qlivecell import compute_instance_overlaps, compute_instance_overlaps_from_files
from qlivecell.celltrack.core.segmentation import overlap


def reference(a, b):
    """Count coordinates individually using Python integers and dictionaries."""
    sizes_a, sizes_b, intersections = Counter(), Counter(), Counter()
    for x, y in zip(a.flat, b.flat):
        x, y = int(x), int(y)
        if x:
            sizes_a[x] += 1
        if y:
            sizes_b[y] += 1
        if x and y:
            intersections[x, y] += 1
    pairs = {
        (x, y): dict(intersection=n, iou=n / (sizes_a[x] + sizes_b[y] - n),
                     fraction_A=n / sizes_a[x], fraction_B=n / sizes_b[y])
        for (x, y), n in intersections.items()
    }
    return dict(sizes_a), dict(sizes_b), pairs


def check_result(result, expected):
    assert result == expected
    for sizes in result[:2]:
        assert type(sizes) is dict
        assert all(type(k) is int and type(v) is int for k, v in sizes.items())
    assert type(result[2]) is dict
    for (x, y), metrics in result[2].items():
        assert type(x) is int and type(y) is int
        assert type(metrics) is dict and type(metrics["intersection"]) is int
        for key in ("iou", "fraction_A", "fraction_B"):
            assert type(metrics[key]) is float and 0 < metrics[key] <= 1


def write_pair(tmp_path, a, b):
    paths = tmp_path / "a.npy", tmp_path / "b.npy"
    for path, array in zip(paths, (a, b)):
        np.save(path, array)
    return paths


def archived_cases():
    """The COMB-00 edge fixture arrays, with their original external IDs."""
    a = np.zeros((5, 7), np.uint16)
    yield "empty", a, a.copy()
    b = a.copy()
    b[1:3, 2:4] = 234
    yield "empty_A", a.copy(), b
    yield "empty_B", b.copy(), a.copy()
    a = np.zeros((5, 7), np.uint64)
    a[1:4, 1:4] = 2**64 - 2
    a[2, 2] = 0
    a[4, 6] = 2**64 - 2
    b = np.zeros_like(a)
    b[0:2, 2:4] = 2**63 + 7
    b[3:5, 1:3] = 25
    b[0, 6] = 2**64 - 1
    yield "hole_disconnected_partial_uint64", a, b
    yield "identical_different_ids", a, np.where(a > 0, np.uint64(100003), np.uint64(0))
    b = np.zeros_like(a)
    b[0, 6] = 17
    yield "disjoint", a.copy(), b
    a = np.zeros((3, 5, 8), np.uint16)
    a[:, 1:4, 1:7] = 9
    a[1, 2, 2] = 0
    a[2, 4, 0] = 17
    a[0, 0, 7] = 19
    b = np.zeros_like(a)
    b[:, 1:4, 1:4] = 100
    b[:, 1:4, 4:7] = 200
    b[2, 4, 0] = 100
    yield "volume_one_to_many_many_to_one_unlinked", a, b
    yield "reverse_volume", b.copy(), a.copy()
    for seed in range(5):
        rng = np.random.default_rng(seed)
        a = rng.choice(np.array([0, 5, 11, 2**63 + 9, 2**64 - 1], np.uint64), size=(2, 7, 9))
        b = rng.choice(np.array([0, 7, 2**64 - 2], np.uint64), size=a.shape)
        yield f"random_{seed}", a, b


@pytest.mark.parametrize("name,a,b", list(archived_cases()),
                         ids=[case[0] for case in archived_cases()])
def test_archived_edge_cases(name, a, b, tmp_path):
    expected = reference(a, b)
    a.flags.writeable = b.flags.writeable = False
    paths = write_pair(tmp_path, a, b)
    original = [path.read_bytes() for path in paths]
    for chunk in (1, 3, 11, 1_048_576):
        check_result(compute_instance_overlaps(a, b, chunk_size=chunk), expected)
        check_result(compute_instance_overlaps_from_files(*paths, chunk_size=chunk), expected)
    assert [path.read_bytes() for path in paths] == original
    np.testing.assert_array_equal(a, np.load(paths[0]))
    np.testing.assert_array_equal(b, np.load(paths[1]))


@pytest.mark.parametrize("shape", [(0, 5), (2, 0, 3), (0, 0), (1, 1, 0)])
def test_zero_size_grid(shape, tmp_path):
    a, b = np.zeros(shape, np.int32), np.zeros(shape, np.uint64)
    assert compute_instance_overlaps(a, b) == ({}, {}, {})
    assert compute_instance_overlaps_from_files(*write_pair(tmp_path, a, b)) == ({}, {}, {})


@pytest.mark.parametrize("dtype_a,dtype_b", [
    (np.int8, np.uint8), (np.uint8, np.int16), (np.uint16, np.int32),
    (np.int32, np.uint32), (np.uint32, np.int64),
    (np.int64, np.uint64), (np.uint64, np.int64),
    (np.uint64, np.uint64), (">u8", ">i4"), (">i8", "<u8"),
])
def test_mixed_dtypes_and_extreme_ids(dtype_a, dtype_b, tmp_path):
    max_a, max_b = np.iinfo(dtype_a).max, np.iinfo(dtype_b).max
    a = np.array([[max_a, 0, max_a], [7, 7, 0]], dtype=dtype_a)
    b = np.array([[max_b, max_b, max_b], [0, 8, 8]], dtype=dtype_b)
    before = a.tobytes(), b.tobytes()
    expected = reference(a, b)
    check_result(compute_instance_overlaps(a, b, chunk_size=4), expected)
    check_result(compute_instance_overlaps_from_files(*write_pair(tmp_path, a, b),
                                                      chunk_size=4), expected)
    assert (a.tobytes(), b.tobytes()) == before


@pytest.mark.parametrize("layout", ["strided", "reversed", "transpose", "fortran", "broadcast"])
def test_noncontiguous(layout):
    a = np.arange(60, dtype=np.int16).reshape(6, 10) % 7
    b = np.arange(60, dtype=np.uint64).reshape(6, 10) % 3
    if layout == "strided":
        a, b = a[::2, 1::2], b[1::2, ::2]
    elif layout == "reversed":
        a, b = a[::-1, ::-1], b[:, ::-1]
    elif layout == "transpose":
        a, b = a.T, b.T.copy()
    elif layout == "fortran":
        a, b = np.asfortranarray(a), np.asfortranarray(b)
    else:
        a, b = np.broadcast_to(a[:1], a.shape), np.broadcast_to(b[:, :1], b.shape)
    before = a.copy(), b.copy()
    check_result(compute_instance_overlaps(a, b, chunk_size=7), reference(a, b))
    np.testing.assert_array_equal(a, before[0])
    np.testing.assert_array_equal(b, before[1])


def test_chunk_boundaries_and_last_run(tmp_path):
    a = np.array([[0] * 5 + [42] * 28 + [0] * 4 + [13] * 3], np.uint16)
    b = np.array([[0] * 7 + [99] * 24 + [5] * 6 + [17] * 3], np.uint16)
    expected = reference(a, b)
    paths = write_pair(tmp_path, a, b)
    for chunk in (1, 4, 8, 17, 40, 100):
        check_result(compute_instance_overlaps(a, b, chunk_size=chunk), expected)
        check_result(compute_instance_overlaps_from_files(*paths, chunk_size=chunk), expected)
    assert expected[2][13, 17]["intersection"] == 3


def test_volume_coordinates_not_projected():
    a, b = np.zeros((3, 2, 4), np.uint16), np.zeros((3, 2, 4), np.uint16)
    a[0, 1, :], b[2, 1, :] = 21, 100
    assert compute_instance_overlaps(a, b) == ({21: 4}, {100: 4}, {})


@pytest.mark.parametrize("shape", [(), (5,), (1, 2, 3, 4)])
def test_bad_dimensions(shape, tmp_path):
    a = np.zeros(shape, np.int16)
    with pytest.raises(ValueError, match="2D YX or 3D ZYX"):
        compute_instance_overlaps(a, a)
    with pytest.raises(ValueError, match="2D YX or 3D ZYX"):
        compute_instance_overlaps_from_files(*write_pair(tmp_path, a, a))


@pytest.mark.parametrize("shapes", [((2, 3), (3, 2)), ((2, 3), (1, 2, 3))])
def test_mismatched_shapes(shapes, tmp_path):
    a, b = (np.zeros(shape, np.uint16) for shape in shapes)
    with pytest.raises(ValueError, match="identical spatial shapes"):
        compute_instance_overlaps(a, b)
    with pytest.raises(ValueError, match="identical spatial shapes"):
        compute_instance_overlaps_from_files(*write_pair(tmp_path, a, b))


@pytest.mark.parametrize("dtype", [float, complex, bool, object, "U4", [("label", "i4")]])
def test_invalid_dtype(dtype, tmp_path):
    a, b = np.zeros((2, 3), dtype=dtype), np.zeros((2, 3), np.uint16)
    with pytest.raises(TypeError, match="integer dtype"):
        compute_instance_overlaps(a, b)
    with pytest.raises(TypeError, match="integer dtype"):
        compute_instance_overlaps_from_files(*write_pair(tmp_path, a, b))


@pytest.mark.parametrize("a", [[[0, 1]], ((0, 1),), np.ma.array([[0, 1]])])
def test_invalid_array_type(a):
    with pytest.raises(TypeError, match="NumPy arrays"):
        compute_instance_overlaps(a, np.zeros((1, 2), np.uint16))


@pytest.mark.parametrize("negative_side,position", [(0, 0), (1, 0), (0, 11), (1, 11)])
def test_negative_before_unsigned_conversion(negative_side, position, tmp_path):
    signed = np.ones((3, 4), np.int64)
    signed.flat[position] = -1
    unsigned = np.full((3, 4), 2**64 - 1, np.uint64)
    a, b = (signed, unsigned) if negative_side == 0 else (unsigned, signed)
    with pytest.raises(ValueError, match="nonnegative integers"):
        compute_instance_overlaps(a, b, chunk_size=4)
    paths = write_pair(tmp_path, a, b)
    before = [path.read_bytes() for path in paths]
    with pytest.raises(ValueError, match="nonnegative integers"):
        compute_instance_overlaps_from_files(*paths, chunk_size=4)
    assert [path.read_bytes() for path in paths] == before


@pytest.mark.parametrize("chunk", [0, -1, 1.5, True, np.bool_(False), "4"])
def test_invalid_chunk_size(chunk, tmp_path):
    a = np.ones((2, 3), np.int32)
    with pytest.raises(ValueError, match="positive integer"):
        compute_instance_overlaps(a, a, chunk_size=chunk)
    with pytest.raises(ValueError, match="positive integer"):
        compute_instance_overlaps_from_files(*write_pair(tmp_path, a, a), chunk_size=chunk)


def test_counter_capacity():
    with pytest.raises(OverflowError, match="int64 overlap count capacity"):
        overlap._grid_size((2**32, 2**32))
    assert overlap._grid_size((1, 2**63 - 1)) == 2**63 - 1


def test_npy_v2_offset_and_byte_order(tmp_path):
    a = np.arange(99, dtype=">i4").reshape(9, 11)
    b = np.arange(99, dtype=">u8").reshape(9, 11) + np.uint64(2**63)
    b = b.astype(">u8")
    paths = write_pair(tmp_path, a, b)
    with paths[1].open("wb") as stream:
        np.lib.format.write_array(stream, b, version=(2, 0))
    check_result(compute_instance_overlaps_from_files(*paths, chunk_size=7), reference(a, b))


@pytest.mark.parametrize("problem", ["fortran", "v3", "truncated", "trailing", "npz", "invalid_magic"])
def test_unsupported_npy_files(problem, tmp_path):
    a = np.ones((3, 5), np.uint16)
    path_a, path_b = write_pair(tmp_path, a, a)
    expected = {
        "fortran": "C-order", "v3": "versions 1.0 and 2.0",
        "truncated": "file length", "trailing": "file length",
        "npz": "magic", "invalid_magic": "magic",
    }
    if problem == "fortran":
        np.save(path_b, np.asfortranarray(a))
    elif problem == "v3":
        with path_b.open("wb") as stream:
            np.lib.format.write_array(stream, a, version=(3, 0))
    elif problem == "truncated":
        path_b.write_bytes(path_b.read_bytes()[:-1])
    elif problem == "trailing":
        path_b.write_bytes(path_b.read_bytes() + b"x")
    elif problem == "npz":
        path_b = path_b.with_suffix(".npz")
        np.savez(path_b, labels=a)
    else:
        path_b.write_bytes(b"invalid file")
    with pytest.raises(ValueError, match=expected[problem]):
        compute_instance_overlaps_from_files(path_a, path_b)


@pytest.mark.parametrize("failure", [None, "negative", "second_map", "second_header", "second_open"])
def test_read_only_file_resource_cleanup(monkeypatch, tmp_path, failure):
    a = np.ones((3, 9), np.int16)
    b = np.full(a.shape, 2**64 - 1, np.uint64)
    if failure == "negative":
        a.flat[-1] = -1
    paths = write_pair(tmp_path, a, b)
    if failure == "second_header":
        paths[1].write_bytes(b"invalid file")
    if failure == "second_open":
        paths[1].unlink()

    maps, handles = [], []
    original_mmap = overlap.mmap

    def track_open(path, mode):
        assert mode == "rb"
        handle = builtins.open(path, mode)
        handles.append(handle)
        return handle

    def track_map(fd, length, *, access, offset):
        assert access == overlap.ACCESS_READ
        assert offset % overlap.ALLOCATIONGRANULARITY == 0
        assert length <= 4 * max(a.itemsize, b.itemsize) + overlap.ALLOCATIONGRANULARITY
        if failure == "second_map" and len(maps) == 1:
            raise OSError("simulated failure opening B window")
        mapping = original_mmap(fd, length, access=access, offset=offset)
        maps.append(mapping)
        return mapping

    monkeypatch.setattr(overlap, "open", track_open, raising=False)
    monkeypatch.setattr(overlap, "mmap", track_map)
    if failure:
        error = OSError if failure in ("second_map", "second_open") else ValueError
        with pytest.raises(error):
            compute_instance_overlaps_from_files(*paths, chunk_size=4)
    else:
        check_result(compute_instance_overlaps_from_files(*paths, chunk_size=4), reference(a, b))
        assert len(maps) == 14
    assert len(handles) == (1 if failure == "second_open" else 2)
    assert all(handle.closed for handle in handles)
    assert all(mapping.closed for mapping in maps)
