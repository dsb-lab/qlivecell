import numba as nb
import numpy as np
from numba import jit, njit, types
from numba.core.errors import TypingError
from numba.extending import overload, register_jitable
from numba.np.numpy_support import as_dtype

from ..dataclasses import (LABEL_DTYPE, MAX_CELL_LABEL, _check_cell_label,
                           _check_cell_label_value)


@overload(np.all)
def np_all(x, axis=None):
    # ndarray.all with axis arguments for 2D arrays.

    @register_jitable
    def _np_all_axis0(arr):
        out = np.logical_and(arr[0], arr[1])
        for v in iter(arr[2:]):
            for idx, v_2 in enumerate(v):
                out[idx] = np.logical_and(v_2, out[idx])
        return out

    @register_jitable
    def _np_all_flat(x):
        out = x.all()
        return out

    @register_jitable
    def _np_all_axis1(arr):
        out = np.logical_and(arr[:, 0], arr[:, 1])
        for idx, v in enumerate(arr[:, 2:]):
            for v_2 in iter(v):
                out[idx] = np.logical_and(v_2, out[idx])
        return out

    if isinstance(axis, types.Optional):
        axis = axis.type

    if not isinstance(axis, (types.Integer, types.NoneType)):
        raise TypingError("'axis' must be 0, 1, or None")

    if not isinstance(x, types.Array):
        raise TypingError("Only accepts NumPy ndarray")

    if not (1 <= x.ndim <= 2):
        raise TypingError("Only supports 1D or 2D NumPy ndarrays")

    if isinstance(axis, types.NoneType):

        def _np_all_impl(x, axis=None):
            return _np_all_flat(x)

        return _np_all_impl

    elif x.ndim == 1:

        def _np_all_impl(x, axis=None):
            return _np_all_flat(x)

        return _np_all_impl

    elif x.ndim == 2:

        def _np_all_impl(x, axis=None):
            if axis == 0:
                return _np_all_axis0(x)
            else:
                return _np_all_axis1(x)

        return _np_all_impl

    else:

        def _np_all_impl(x, axis=None):
            return _np_all_flat(x)

        return _np_all_impl


@jit(nopython=True)
def nb_unique(input_data, axis=0):
    """2D np.unique(a, return_index=True, return_counts=True)

    Parameters
    ----------
    input_data : 2D numeric array
    axis : int, optional
        axis along which to identify unique slices, by default 0
    Returns
    -------
    2D array
        unique rows (or columns) from the input array
    1D array of ints
        indices of unique rows (or columns) in input array
    1D array of ints
        number of instances of each unique row
    """

    # don't want to sort original data
    if axis == 1:
        data = input_data.T.copy()

    else:
        data = input_data.copy()

    # so we can remember the original indexes of each row
    orig_idx = np.array([i for i in range(data.shape[0])])

    # sort our data AND the original indexes
    for i in range(data.shape[1] - 1, -1, -1):
        sorter = data[:, i].argsort(kind="mergesort")

        # mergesort to keep associations
        data = data[sorter]
        orig_idx = orig_idx[sorter]
    # get original indexes
    idx = [0]

    if data.shape[1] > 1:
        bool_idx = ~np.all((data[:-1] == data[1:]), axis=1)
        additional_uniques = np.nonzero(bool_idx)[0] + 1

    else:
        additional_uniques = np.nonzero(~(data[:-1] == data[1:]))[0] + 1

    idx = np.append(idx, additional_uniques)
    # get counts for each unique row
    counts = np.append(idx[1:], data.shape[0])
    counts = counts - idx
    return data[idx]


# from https://stackoverflow.com/a/53651418/7546279
@njit
def numba_delete(arr, idx):
    mask = np.zeros(arr.shape[0], dtype=np.int64) == 0
    mask[idx] = False
    return arr[mask]


@njit()
def set_cell_color(
    cell_stack, points, cell_times, cell_zs, color, native_yx, times, z
):
    ny, nx = native_yx
    dy, dx = cell_stack.shape[2:4]
    native_grid = dy == ny and dx == nx
    if not native_grid:
        # Display samples j in [s*p - 0.5, s*(p+1) - 0.5) sample pixel p.
        row_edges = (2 * np.arange(ny + 1) * dy + ny - 1) // (2 * ny)
        col_edges = (2 * np.arange(nx + 1) * dx + nx - 1) // (2 * nx)
    for tid in nb.prange(len(cell_times)):
        tc = cell_times[tid]
        if tc in times:
            for zid in nb.prange(len(cell_zs[tid])):
                zc = cell_zs[tid][zid]
                if z < 0 or z == zc:
                    outline = points[tid][zid]
                    for pid in nb.prange(len(outline)):
                        pid = nb.int64(pid)
                        x, y = outline[pid]
                        if native_grid:
                            cell_stack[tc, zc, y, x] = color
                        else:
                            row, col = row_edges[y], col_edges[x]
                            # Downsampling gives each native pixel at most one sample.
                            if row < row_edges[y + 1] and col < col_edges[x + 1]:
                                for channel in range(len(color)):
                                    cell_stack[tc, zc, row, col, channel] = color[channel]


def get_cell_color(jitcell, labels_colors, alpha, blocked_cells):
    if jitcell.label in blocked_cells:
        return np.array([1.0, 1.0, 1.0, alpha])
    return np.append(labels_colors[jitcell.label], alpha)


import time


# @njit
def compute_point_stack(
    point_stack,
    jitcells,
    times,
    unique_labs,
    native_yx,
    labels_colors,
    blocked_cells=[],
    alpha=1,
    labels=None,
    mode=None,
    rem=False,
):
    if labels is None:
        for t in times:
            point_stack[t] = 0
        _labels = unique_labs
    else:
        _labels = np.unique(labels)

    for lab in _labels:
        start1 = time.time()
        jitcell = get_cell(jitcells, lab)

        if rem:
            color = np.zeros(4)
        else:
            color = get_cell_color(jitcell, labels_colors, alpha, blocked_cells)

        color = np.rint(color * 255).astype("uint8")
        if mode == "outlines":
            points = jitcell.outlines
        elif mode == "masks":
            points = jitcell.masks

        set_cell_color(
            point_stack,
            points,
            jitcell.times,
            jitcell.zs,
            color,
            native_yx,
            times,
            -1,
        )

    return point_stack


def get_cell(cells, label):
    for cell in cells:
        if cell.label == label:
            return cell
    return None


_SPATIAL_MERGE_GAP = "ERROR: cells must be contiguous over z"


def _validate_spatial_merge(selection, get_cell):
    t = selection[0][2]
    cells = []
    planes = []
    for label, _, time in selection:
        if time != t:
            return None, "ERROR: cells must be selected on same time"
        cell = get_cell(label)
        if cell is not None and t in cell.times:
            tid = cell.times.index(t)
            zs = cell.zs[tid]
            if len(zs):
                cells.append((cell, tid))
                planes.append(zs)
                continue
        return None, "ERROR: selected cells must have observations at the selected time"

    occupied = {z for zs in planes for z in zs}
    if len(occupied) != sum(len(zs) for zs in planes):
        return None, "ERROR: cells overlap in z"
    if len(occupied) != max(occupied) - min(occupied) + 1:
        return None, _SPATIAL_MERGE_GAP
    return cells, None


@njit
def _check_raster_values(labels):
    for value in labels.flat:
        if not 0 <= value < np.inf or value % 1 != 0:
            raise ValueError("Raster labels must be non-negative integers.")
        if value > MAX_CELL_LABEL + 1:
            raise OverflowError("Maximum cell label capacity exceeded.")


def _check_label_raster(labels):
    dtype = labels.dtype
    if np.can_cast(dtype, LABEL_DTYPE, casting="safe"):
        return
    if dtype.kind not in "iuf":
        raise ValueError("Raster labels must be non-negative integers.")
    if dtype.isnative and dtype.type not in (np.float16, np.longdouble):
        _check_raster_values(labels)
    else:
        _check_raster_values.py_func(labels)


@overload(_check_label_raster)
def _check_label_raster_numba(labels):
    dtype = as_dtype(labels.dtype)
    if np.can_cast(dtype, LABEL_DTYPE, casting="safe"):
        return lambda labels: None
    if dtype.kind not in "iuf":
        def reject(labels):
            raise ValueError("Raster labels must be non-negative integers.")
        return reject
    return _check_raster_values.py_func


def _as_label_raster(labels):
    if labels.dtype == LABEL_DTYPE:
        return labels
    _check_label_raster(labels)
    return labels.astype(LABEL_DTYPE, copy=False)


def _check_label_destination(labels):
    if not np.can_cast(LABEL_DTYPE, labels.dtype, casting="safe"):
        raise ValueError("Destination raster cannot represent all label values.")


@overload(_check_label_destination)
def _check_label_destination_numba(labels):
    if np.can_cast(LABEL_DTYPE, as_dtype(labels.dtype), casting="safe"):
        return lambda labels: None

    def reject(labels):
        raise ValueError("Destination raster cannot represent all label values.")
    return reject


@njit
def _check_label_changes(changes):
    for source, destination in changes:
        _check_cell_label_value(source)
        _check_cell_label_value(destination)


def _as_label_changes(changes):
    changes = np.asarray(changes).reshape(-1, 2)
    dtype = changes.dtype
    if dtype.isnative and dtype.kind in "iuf" and dtype.type not in (np.float16, np.longdouble):
        _check_label_changes(changes)
    else:
        for source, destination in changes:
            _check_cell_label(source)
            _check_cell_label(destination)
    return changes.astype(LABEL_DTYPE, copy=False)


@njit
def _apply_label_changes(labels, out, changes):
    for source, destination in changes:
        z, x, y = np.where(labels == int(source) + 1)
        for q in range(len(z)):
            out[z[q], x[q], y[q]] = int(destination) + 1
    return out


@njit
def compute_labels_stack(point_stack, jitcells, validate_geometry=False):
    _check_label_destination(point_stack)
    for jitcell in jitcells:
        _check_cell_label_value(jitcell.label)

    for jitcell in jitcells:
        color = jitcell.label + 1
        if validate_geometry and (len(jitcell.times) != len(jitcell.zs)
                                  or len(jitcell.times) != len(jitcell.masks)):
            raise ValueError("Cell times, slices and masks must have matching lengths.")
        for tid, t in enumerate(jitcell.times):
            zs = jitcell.zs[tid]
            masks = jitcell.masks[tid]
            if validate_geometry:
                if not 0 <= t < point_stack.shape[0]:
                    raise ValueError("Cell time is outside the export raster.")
                if len(zs) != len(masks):
                    raise ValueError("Cell slices and masks must have matching lengths.")
            for zid, z in enumerate(zs):
                points = masks[zid]
                if validate_geometry:
                    if not 0 <= z < point_stack.shape[1]:
                        raise ValueError("Cell slice is outside the export raster.")
                    if points.shape[1] != 2:
                        raise ValueError("Cell masks must contain XY coordinate pairs.")
                for p in points:
                    if validate_geometry and not (0 <= p[1] < point_stack.shape[2]
                                                  and 0 <= p[0] < point_stack.shape[3]):
                        raise ValueError("Cell mask coordinate is outside the export raster.")
                    x = np.uint16(np.floor(p[1]))
                    y = np.uint16(np.floor(p[0]))
                    point_stack[t, z, x, y] = color
    return point_stack


from copy import deepcopy


def check_and_override_args(args_preferred, args_unpreferred, raise_exception=True):
    new_args = deepcopy(args_unpreferred)
    for arg in args_preferred.keys():
        if arg not in new_args.keys():
            if raise_exception:
                raise Exception("argument %s is not a supported argument" % arg)
        else:
            new_args[arg] = args_preferred[arg]

    return new_args
