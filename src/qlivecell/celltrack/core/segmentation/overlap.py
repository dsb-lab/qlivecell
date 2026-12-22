"""Exact instance overlaps on aligned native YX or ZYX label rasters."""

import math
import os
from mmap import ACCESS_READ, ALLOCATIONGRANULARITY, mmap
from operator import index

import numpy as np
from numba import njit, types
from numba.typed import Dict


_DEFAULT_CHUNK_SIZE = 1_048_576
_PAIR_TYPE = types.UniTuple(types.uint64, 2)


@njit(inline="always")
def _add_run(a, b, length, sizes_a, sizes_b, intersections):
    if a != 0:
        sizes_a[a] = sizes_a.get(a, 0) + length
    if b != 0:
        sizes_b[b] = sizes_b.get(b, 0) + length
    if a != 0 and b != 0:
        pair = (a, b)
        intersections[pair] = intersections.get(pair, 0) + length


@njit
def _scan_runs(a, b, sizes_a, sizes_b, intersections):
    if len(a) == 0:
        return
    if a[0] < 0 or b[0] < 0:
        raise ValueError("Label rasters must contain nonnegative integers.")
    run_a, run_b = np.uint64(a[0]), np.uint64(b[0])
    start = 0
    for i in range(1, len(a)):
        if a[i] < 0 or b[i] < 0:
            raise ValueError("Label rasters must contain nonnegative integers.")
        x, y = np.uint64(a[i]), np.uint64(b[i])
        if x != run_a or y != run_b:
            _add_run(run_a, run_b, i - start, sizes_a, sizes_b, intersections)
            run_a, run_b, start = x, y, i
    _add_run(run_a, run_b, len(a) - start, sizes_a, sizes_b, intersections)


@njit
def _export_counts(sizes_a, sizes_b, intersections):
    # Iterate inside compiled code to preserve uint64 keys above INT64_MAX
    # across Numba's Python dictionary boundary.
    a = np.empty((len(sizes_a), 2), dtype=np.uint64)
    b = np.empty((len(sizes_b), 2), dtype=np.uint64)
    pairs = np.empty((len(intersections), 3), dtype=np.uint64)
    for i, (label, size) in enumerate(sizes_a.items()):
        a[i, 0], a[i, 1] = label, size
    for i, (label, size) in enumerate(sizes_b.items()):
        b[i, 0], b[i, 1] = label, size
    for i, (pair, count) in enumerate(intersections.items()):
        pairs[i, 0], pairs[i, 1], pairs[i, 2] = pair[0], pair[1], count
    return a, b, pairs


def _new_counts():
    return (Dict.empty(types.uint64, types.int64),
            Dict.empty(types.uint64, types.int64),
            Dict.empty(_PAIR_TYPE, types.int64))


def _overlap_result(counts):
    a, b, pairs = _export_counts(*counts)
    sizes_a = {int(label): int(size) for label, size in a}
    sizes_b = {int(label): int(size) for label, size in b}
    overlaps = {}
    for i, j, count in pairs:
        i, j, count = int(i), int(j), int(count)
        size_a, size_b = sizes_a[i], sizes_b[j]
        overlaps[i, j] = {
            "intersection": count,
            "iou": count / (size_a + size_b - count),
            "fraction_A": count / size_a,
            "fraction_B": count / size_b,
        }
    return sizes_a, sizes_b, overlaps


def _check_dtype(dtype):
    if dtype.kind not in "iu" or dtype.itemsize not in (1, 2, 4, 8):
        raise TypeError("Label rasters must have an integer dtype of at most 64 bits.")


def _grid_size(shape):
    if len(shape) not in (2, 3) or any(length < 0 for length in shape):
        raise ValueError("Label rasters must have 2D YX or 3D ZYX spatial dimensions.")
    size = math.prod(shape)
    # Every per-instance and intersection count is at most the grid size.
    if size > np.iinfo(np.int64).max:
        raise OverflowError("Label raster exceeds the int64 overlap count capacity.")
    return size


def _check_chunk_size(chunk_size):
    if isinstance(chunk_size, (bool, np.bool_)):
        raise ValueError("chunk_size must be a positive integer.")
    try:
        chunk_size = index(chunk_size)
    except TypeError as exc:
        raise ValueError("chunk_size must be a positive integer.") from exc
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    return chunk_size


def compute_instance_overlaps(labels_A, labels_B, *, chunk_size=_DEFAULT_CHUNK_SIZE):
    """Return exact sizes and overlaps between two independent label rasters.

    Parameters
    ----------
    labels_A, labels_B : numpy.ndarray
        Aligned 2D YX or 3D ZYX arrays of identical shape. Integer labels
        must be nonnegative, with zero denoting background. Positive IDs
        are independent between arrays; repeated IDs represent the same
        instance, including disconnected components. Mixed integer dtypes
        through uint64, read-only and noncontiguous arrays are supported.
        Equal array dimensions alone do not establish spatial alignment;
        the caller must ensure corresponding native spatial coordinates.
    chunk_size : int, optional
        Maximum number of positions processed per block. Noncontiguous or
        non-native-byte-order inputs may require bounded block copies.

    Returns
    -------
    sizes_A, sizes_B, overlaps : dict
        One size dictionary per input, keyed by every original positive ID
        including instances without intersections. The overlap dictionary
        is keyed by (ID_A, ID_B) for positive intersections only, each with
        ``intersection`` (integer pixel/voxel count), ``iou``, ``fraction_A``
        and ``fraction_B`` (intersection divided by the respective whole
        instance size). IDs and counts are Python integers; ratios are
        binary64 Python floats. Volumetric counts use the entire ZYX grid,
        matching coordinates at the same Z, rather than projected sections.
        Inputs are left untouched. Alignment, matching and biological
        decisions are the caller's responsibility.
    """
    if any(not isinstance(a, np.ndarray) or np.ma.isMaskedArray(a)
           for a in (labels_A, labels_B)):
        raise TypeError("Label rasters must be NumPy arrays without masks.")
    labels_A, labels_B = np.asarray(labels_A), np.asarray(labels_B)
    _check_dtype(labels_A.dtype)
    _check_dtype(labels_B.dtype)
    size = _grid_size(labels_A.shape)
    if labels_A.shape != labels_B.shape:
        raise ValueError("Label rasters must have identical spatial shapes and dimensionality.")
    chunk_size = _check_chunk_size(chunk_size)
    if size == 0:
        return {}, {}, {}

    # C-order positions align even when the two arrays have different strides.
    flat_a = labels_A.reshape(-1) if labels_A.flags.c_contiguous else labels_A.flat
    flat_b = labels_B.reshape(-1) if labels_B.flags.c_contiguous else labels_B.flat
    native_a = labels_A.dtype.newbyteorder("=")
    native_b = labels_B.dtype.newbyteorder("=")
    counts = _new_counts()
    for start in range(0, size, chunk_size):
        stop = min(start + chunk_size, size)
        a = flat_a[start:stop].astype(native_a, copy=False)
        b = flat_b[start:stop].astype(native_b, copy=False)
        _scan_runs(a, b, *counts)
    return _overlap_result(counts)


def _npy_header(stream):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError(f"{stream.name}: only NPY format versions 1.0 and 2.0 are supported.")
    if fortran_order:
        raise ValueError(f"{stream.name}: label NPY files must use C-order storage.")
    _check_dtype(dtype)
    size = _grid_size(shape)
    offset = stream.tell()
    if os.fstat(stream.fileno()).st_size != offset + size * dtype.itemsize:
        raise ValueError(f"{stream.name}: NPY file length does not match its single-array header.")
    return shape, dtype, offset, size


def _map_window(stream, byte_offset, nbytes):
    # Windows requires offsets aligned to ALLOCATIONGRANULARITY as well.
    delta = byte_offset % ALLOCATIONGRANULARITY
    return mmap(stream.fileno(), delta + nbytes, access=ACCESS_READ,
                offset=byte_offset - delta)


def compute_instance_overlaps_from_files(path_A, path_B, *, chunk_size=_DEFAULT_CHUNK_SIZE):
    """Return instance overlaps for two aligned, saved NPY label rasters.

    Uses the same integer counts, independent IDs, and ratio definitions as
    :func:`compute_instance_overlaps`. Files must contain single C-order
    YX or ZYX arrays in NPY format 1.0 or 2.0, with identical shapes and
    nonnegative integer dtypes up to uint64. Nonnative byte order is
    converted per block. Fortran-order, unsupported formats and mismatched
    file lengths are rejected. The caller must ensure spatial alignment.

    Files and mapping windows are opened read-only. Each window contains
    at most ``chunk_size`` positions per input (plus mapping alignment);
    byte-swapping also uses bounded blocks. All mappings and file handles
    are released on completion or failure. No fluorescence images or cell
    objects are loaded, and neither original NPY file is modified.
    """
    chunk_size = _check_chunk_size(chunk_size)
    with open(path_A, "rb") as file_a, open(path_B, "rb") as file_b:
        shape_a, dtype_a, offset_a, size = _npy_header(file_a)
        shape_b, dtype_b, offset_b, _ = _npy_header(file_b)
        if shape_a != shape_b:
            raise ValueError("Label rasters must have identical spatial shapes and dimensionality.")
        if size == 0:
            return {}, {}, {}

        native_a, native_b = dtype_a.newbyteorder("="), dtype_b.newbyteorder("=")
        counts = _new_counts()
        for start in range(0, size, chunk_size):
            length = min(chunk_size, size - start)
            pos_a = offset_a + start * dtype_a.itemsize
            pos_b = offset_b + start * dtype_b.itemsize
            with _map_window(file_a, pos_a, length * dtype_a.itemsize) as map_a, \
                    _map_window(file_b, pos_b, length * dtype_b.itemsize) as map_b:
                a = b = None
                try:
                    a = np.ndarray((length,), dtype=dtype_a, buffer=map_a,
                                   offset=pos_a % ALLOCATIONGRANULARITY)
                    b = np.ndarray((length,), dtype=dtype_b, buffer=map_b,
                                   offset=pos_b % ALLOCATIONGRANULARITY)
                    _scan_runs(a.astype(native_a, copy=False), b.astype(native_b, copy=False), *counts)
                finally:
                    del a, b
        return _overlap_result(counts)
