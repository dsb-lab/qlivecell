"""Fixed-grid geometry for prepared planes and volumes."""

from numbers import Integral

import numpy as np


def _iter_fixed_tiles(shape, core_shape, halo):
    """Yield the read, ownership and read-local ownership slices for each tile.

    Parameters
    ----------
    shape : sequence of int
        Positive sizes on the working grid, in YX or ZYX order.
    core_shape : sequence of int
        Positive core lengths in the same axis order.
    halo : sequence of int
        Nonnegative context per side of each core, in the same axis order.

    Yields
    ------
    tuple of tuple of slice
        Three tuples of half-open slices: read region, ownership core and
        ownership core relative to the read region. All regions are clipped
        to the image. Starts are visited in axis order with X changing fastest.

    Notes
    -----
    Input settings are checked before the first tile is yielded. Geometry
    uses Python integers and only the current tile's slices are constructed.
    """
    settings = []
    for name, sizes, minimum in (("shape", shape, 1), ("core_shape", core_shape, 1),
                                 ("halo", halo, 0)):
        if not isinstance(sizes, (tuple, list, np.ndarray)) or (
            isinstance(sizes, np.ndarray) and sizes.ndim != 1
        ):
            raise ValueError(f"{name} must be a one-dimensional sequence of integers.")
        if name == "shape" and len(sizes) not in (2, 3):
            raise ValueError("shape must have two (YX) or three (ZYX) dimensions.")
        if len(sizes) != len(shape):
            raise ValueError(f"{name} must have one length per spatial axis.")
        if any(not isinstance(size, Integral) or isinstance(size, (bool, np.bool_))
               or size < minimum for size in sizes):
            sign = "positive" if minimum else "nonnegative"
            raise ValueError(f"{name} must contain only {sign} integers.")
        settings.append(tuple(int(size) for size in sizes))
    shape, core_shape, halo = settings

    starts = [0] * len(shape)
    while True:
        read_region, core, local_core = [], [], []
        for start, length, context, size in zip(starts, core_shape, halo, shape):
            stop = min(start + length, size)
            read_start = max(start - context, 0)
            read_stop = min(stop + context, size)
            read_region.append(slice(read_start, read_stop))
            core.append(slice(start, stop))
            local_core.append(slice(start - read_start, stop - read_start))
        yield tuple(read_region), tuple(core), tuple(local_core)

        # Advance X first and carry into Y and Z at the end of each axis.
        for axis in range(len(shape) - 1, -1, -1):
            starts[axis] += core_shape[axis]
            if starts[axis] < shape[axis]:
                break
            starts[axis] = 0
        else:
            return
