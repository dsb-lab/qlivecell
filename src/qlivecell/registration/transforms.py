"""Equal-grid pull maps compatible with the registration_tools v1 interchange.

Array coordinates are YX or ZYX in sample indices. A map evaluates a reference
position in the moving image. qlivecell implements this interchange
independently. The format comes from gatocor/registration_tools revision
458be625c2b14f1aa0f38f76d281d467c5c873a3, a later implementation in the
Guignard Lab registration-tools software lineage. See the package docstring
and examples/registration/README.md for attribution.
"""
from collections.abc import Mapping
import json
from math import prod
from numbers import Integral, Real
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.ndimage import map_coordinates


_FORMAT = "registration_tools.registration"
_METADATA = ("kind", "shape", "moving_shape", "scale", "frames", "transformation", "backend",
             "mode", "reference_index", "accumulate")
_CHUNK_SIZE = 65_536


def _integer(value, name, minimum):
    if (not isinstance(value, Integral) or isinstance(value, (bool, np.bool_, np.timedelta64))
            or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _real(value, name):
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_, np.timedelta64)):
        raise ValueError(f"{name} must be a finite real number.")
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} exceeds float64 range.") from error
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real number.")
    return value


def _shape(values):
    try:
        shape = tuple(_integer(value, "grid size", 1) for value in values)
    except TypeError as error:
        raise ValueError("Supply the spatial shape in YX or ZYX order.") from error
    if len(shape) not in (2, 3) or prod(shape) > np.iinfo(np.intp).max:
        raise ValueError("Supply an addressable YX or ZYX grid.")
    return shape


def _scale(values, ndim):
    try:
        scale = tuple(_real(value, "scale") for value in values)
    except TypeError as error:
        raise ValueError("Supply explicit scale in spatial axis order.") from error
    if len(scale) != ndim or any(value <= 0 for value in scale):
        raise ValueError("Supply one finite positive scale per spatial axis.")
    return scale


def _finite(array):
    # Bound the Boolean validation buffer even for a memory-mapped field.
    return all(np.isfinite(block).all() for block in np.nditer(
        array, flags=["external_loop", "buffered", "zerosize_ok"], buffersize=_CHUNK_SIZE,
    ))


def _validated_registration(registration):
    if not isinstance(registration, Mapping):
        raise TypeError("Expected a registration_tools v1 mapping.")
    kind = registration.get("kind")
    if not isinstance(kind, str) or kind not in ("affine", "field"):
        raise ValueError("Registration kind must be affine or field.")
    shape = _shape(registration.get("shape"))
    moving_shape = _shape(registration.get("moving_shape"))
    if moving_shape != shape:
        raise ValueError("Registration requires equal spatial grids.")
    ndim = len(shape)
    scale = _scale(registration.get("scale"), ndim)
    order = "YX" if ndim == 2 else "ZYX"
    coordinate_order = registration.get("coordinate_order", order)
    direction = registration.get("direction", "reference_to_moving")
    if not isinstance(coordinate_order, str) or coordinate_order != order:
        raise ValueError(f"Registration coordinates must use {order} ordering.")
    if not isinstance(direction, str) or direction != "reference_to_moving":
        raise ValueError("Registration direction must be reference_to_moving (pull).")
    frames = registration.get("frames")
    if frames is not None:
        frames = _integer(frames, "frames", 1)
    reference_index = registration.get("reference_index")
    if reference_index is not None:
        reference_index = _integer(reference_index, "reference_index", 0)
        if frames is None or reference_index >= frames:
            raise ValueError("reference_index requires a valid stack observation.")
    for name in ("transformation", "backend", "mode"):
        if registration.get(name) is not None and not isinstance(registration[name], str):
            raise ValueError(f"{name} must be a string or None.")
    accumulate = registration.get("accumulate")
    if accumulate is not None and not isinstance(accumulate, (bool, np.bool_)):
        raise ValueError("accumulate must be Boolean or None.")

    key = "matrix" if kind == "affine" else "field"
    data = np.asarray(registration.get(key))
    leading = () if frames is None else (frames,)
    if data.dtype.kind not in "iuf":
        raise ValueError(f"{key} must contain real numeric values.")
    if kind == "affine":
        if data.shape != leading + (ndim + 1, ndim + 1):
            raise ValueError("Unexpected homogeneous matrix dimensions.")
        data = np.asarray(data, dtype=np.float64)
        if (not np.isfinite(data).all() or not np.all(data[..., -1, :] == np.r_[np.zeros(ndim), 1.])
                or np.any(np.linalg.slogdet(data[..., :-1, :-1])[0] == 0)):
            raise ValueError("Require finite, nonsingular affine matrices with canonical homogeneous rows.")
    else:
        grid = data.shape[len(leading):-1]
        if (len(grid) != ndim or data.shape[:len(leading)] != leading or data.shape[-1] != ndim
                or any(size == 0 or (n == 1 and size != 1) for n, size in zip(shape, grid))):
            raise ValueError("Displacement field dimensions do not match the grid and frame count.")
        if data.dtype not in (np.dtype("float32"), np.dtype("float64")):
            data = data.astype(np.float64)
        if not _finite(data):
            raise ValueError("Displacements must be finite sample-index vectors.")

    result = {name: registration.get(name) for name in _METADATA}
    result.update(shape=shape, moving_shape=moving_shape, scale=scale, frames=frames,
                  reference_index=reference_index, accumulate=None if accumulate is None else bool(accumulate))
    result[key] = data
    return result


def _new_registration(shape, scale, *, matrix=None, field=None, transformation=None, backend=None, **temporal):
    kind, key, data = ("affine", "matrix", matrix) if matrix is not None else ("field", "field", field)
    return _validated_registration(dict(kind=kind, shape=shape, moving_shape=shape,
                                        scale=scale, transformation=transformation, backend=backend,
                                        **{key: data}, **temporal))


def _frame_registration(registration, frame):
    key = "matrix" if registration["kind"] == "affine" else "field"
    if registration["frames"] is None:
        if frame is not None:
            raise ValueError("A pair registration has no frame to select.")
        return registration
    frame = _integer(frame, "frame", 0)
    if frame >= registration["frames"]:
        raise ValueError("frame is outside the registration stack.")
    return dict(registration, **{key: registration[key][frame]}, frames=None,
                mode=None, reference_index=None, accumulate=None)


def _inside(points, shape):
    return np.all((points >= 0) & (points <= np.asarray(shape) - 1), axis=-1)


def _mapped(registration, points):
    if registration["kind"] == "affine":
        matrix = registration["matrix"]
        return points @ matrix[:-1, :-1].T + matrix[:-1, -1]
    field = registration["field"]
    factors = (np.asarray(field.shape[:-1]) - 1) / np.maximum(np.asarray(registration["shape"]) - 1, 1)
    locations = (points * factors).T
    offset = np.empty_like(points)
    for axis in range(points.shape[1]):
        map_coordinates(field[..., axis], locations, output=offset[:, axis], order=1, mode="nearest")
    return points + offset


def _same_grid(first, second):
    if first["shape"] != second["shape"] or first["scale"] != second["scale"]:
        raise ValueError("Registration stages must share a spatial shape and scale.")


def _support_chain(registration, support_chain):
    stages = []
    if support_chain is not None:
        for stage in support_chain:
            stage = _validated_registration(stage)
            if stage["frames"] is not None:
                raise ValueError("Support chains require observation-specific pair maps.")
            _same_grid(registration, stage)
            stages.append(stage)
    return stages


def _mapping_route(registration, support_chain):
    if not isinstance(registration, (list, tuple)):
        first = _validated_registration(registration)
        return first, _support_chain(first, support_chain), False
    if not registration or support_chain is not None:
        raise ValueError("Supply a nonempty route of pair maps without a separate support_chain.")
    first = _validated_registration(registration[0])
    if first["frames"] is not None:
        raise ValueError("A pull route requires observation-specific pair maps.")
    return first, _support_chain(first, registration[1:]), True


def _valid_mapping(registration, points, stages, compose_route=False):
    with np.errstate(over="ignore", invalid="ignore"):
        mapped = _mapped(registration, points)
        valid = _inside(points, registration["shape"]) & _inside(mapped, registration["moving_shape"])
        if compose_route:
            for stage in stages:
                mapped = _mapped(stage, mapped)
                valid &= _inside(mapped, stage["moving_shape"])
        else:
            for stage in stages:
                # Previously invalid points cannot become acquired later in the route.
                propagated = points[valid]
                points[valid] = _mapped(stage, propagated)
                valid &= _inside(points, stage["moving_shape"])
    return mapped, valid


def map_points(registration, points, *, frame=None, support_chain=None):
    """Return moving sample positions and support for an (N, D) set of reference points.

    Supply a frame for a v1 stack. An optional support chain lists pair maps
    in reference-to-moving traversal order. The returned support then also
    requires every intermediate acquisition. Alternatively pass a nonempty
    tuple or list of pair maps as registration. The output is their exact
    pointwise composition in traversal order, with support checked at each
    step. Observation IDs live outside v1.
    """
    registration, stages, compose_route = _mapping_route(registration, support_chain)
    registration = _frame_registration(registration, frame)
    points = np.asarray(points)
    ndim = len(registration["shape"])
    if points.ndim != 2 or points.shape[1] != ndim or points.dtype.kind not in "iuf":
        raise ValueError("points must be a real (N, D) array in native axis order.")
    points = points.astype(np.float64, copy=True)
    if not np.isfinite(points).all():
        raise ValueError("points must be finite.")
    return _valid_mapping(registration, points, stages, compose_route)


def _grid_batches(grid, shape, chunk_size):
    factors = (np.asarray(shape) - 1) / np.maximum(np.asarray(grid) - 1, 1)
    for start in range(0, prod(grid), chunk_size):
        stop = min(start + chunk_size, prod(grid))
        points = np.asarray(np.unravel_index(np.arange(start, stop), grid)).T * factors
        yield slice(start, stop), points


def _fill(fill_value, dtype, labels):
    if labels:
        if isinstance(fill_value, (bool, np.bool_)):
            fill_value = int(fill_value)
        fill_value = _integer(fill_value, "label fill_value", 0)
        maximum = 1 if dtype.kind == "b" else np.iinfo(dtype).max
        if fill_value > maximum:
            raise ValueError("Label fill_value exceeds the native dtype.")
        return fill_value
    if isinstance(fill_value, (float, np.floating)) and np.isnan(fill_value):
        return np.nan
    value = _real(fill_value, "fill_value")
    if abs(value) > np.finfo(dtype).max:
        raise ValueError("fill_value exceeds the output dtype.")
    return value


def apply_registration(image, registration, *, order=1, fill_value=0, support_chain=None, chunk_size=_CHUNK_SIZE):
    """Pull moving pixels onto the reference grid and return (image, support).

    Order one gives floating-point intensities. Order zero samples stored
    integer labels exactly, including uint64. Extra axes lead all spatial
    axes, with time first for a v1 stack. Support is spatial or time-spatial.
    An optional pair support chain supplies the acquired intermediate route.
    A nonempty tuple or list of pair maps can instead define the registration.
    The maps are composed at sample points in each chunk, and original pixels
    are sampled once at the final locations.
    """
    registration, stages, compose_route = _mapping_route(registration, support_chain)
    shape = registration["shape"]
    frames = registration["frames"]
    ndim = len(shape)
    image = np.asarray(image)
    if image.shape[-ndim:] != shape or image.ndim < ndim:
        raise ValueError("Image trailing spatial axes must match the moving grid.")
    leading = image.shape[:-ndim]
    if frames is not None and (not leading or leading[0] != frames):
        raise ValueError("A stack registration requires time as the first image axis.")
    if frames is not None and support_chain is not None:
        raise ValueError("Select one frame before specifying a support chain.")
    order = _integer(order, "order", 0)
    if order == 0 and image.dtype.kind in "biu":
        dtype = image.dtype
    elif order == 1 and image.dtype.kind in "iuf":
        dtype = np.dtype("float32" if image.dtype.itemsize <= 2 or image.dtype == np.float32 else "float64")
        if image.dtype.kind == "f" and image.dtype not in (np.dtype("float32"), np.dtype("float64")):
            image = image.astype(dtype)
    else:
        raise ValueError("Use order=0 for integer labels or order=1 for real intensities.")
    fill = _fill(fill_value, dtype, order == 0)
    chunk_size = _integer(chunk_size, "chunk_size", 1)
    result = np.full(image.shape, fill, dtype=dtype).reshape(leading + (prod(shape),))
    support = np.empty((prod(shape),) if frames is None else (frames, prod(shape)), dtype=bool)

    for t in (None,) if frames is None else range(frames):
        current = _frame_registration(registration, t)
        valid_output = support if t is None else support[t]
        image_frames = image if t is None else image[t]
        destination = result if t is None else result[t]
        for block, points in _grid_batches(shape, shape, chunk_size):
            mapped, valid = _valid_mapping(current, points, stages, compose_route)
            valid_output[block] = valid
            if not np.any(valid):
                continue
            locations = mapped[valid].T
            if order == 0:
                sites = tuple(np.floor(locations + .5).astype(np.intp))
            for index in np.ndindex(image_frames.shape[:-ndim]):
                samples = (image_frames[index][sites] if order == 0
                           else map_coordinates(image_frames[index], locations, output=dtype, order=1))
                destination[index][block][valid] = samples
    return result.reshape(image.shape), support.reshape((() if frames is None else (frames,)) + shape)


def compose_registrations(first, second, *, grid_spacing=None, chunk_size=_CHUNK_SIZE):
    """Compose in image-application order, producing the pull first(second(x)).

    Affines compose exactly in floating arithmetic. A field uses the supplied
    maximum index-grid step or the second field's grid (first field's grid
    when second is affine). A float64 input field produces a float64 field.
    The composed map retains endpoint geometry. Keep the original route
    separately to evaluate intermediate acquired support.
    """
    first = _validated_registration(first)
    second = _validated_registration(second)
    _same_grid(first, second)
    frames = first["frames"] or second["frames"]
    if first["frames"] is not None and second["frames"] is not None:
        if any(first[name] != second[name] for name in ("frames", "mode", "reference_index", "accumulate")):
            raise ValueError("Stack composition requires matching frame metadata.")
    stacked = second if second["frames"] is not None else first
    metadata = {name: stacked[name] for name in ("frames", "mode", "reference_index", "accumulate")}
    for name in ("transformation", "backend"):
        left, right = first[name], second[name]
        metadata[name] = left if left == right else f"{left} + {right}"
    shape, scale = second["shape"], second["scale"]
    if first["kind"] == second["kind"] == "affine":
        if grid_spacing is not None:
            raise ValueError("grid_spacing applies to field composition.")
        return _new_registration(shape, scale, matrix=first["matrix"] @ second["matrix"], **metadata)

    chunk_size = _integer(chunk_size, "chunk_size", 1)
    if grid_spacing is None:
        template = second if second["kind"] == "field" else first
        grid = template["field"].shape[-len(shape)-1:-1]
    else:
        spacing = (grid_spacing,) * len(shape) if np.isscalar(grid_spacing) else grid_spacing
        spacing = _scale(spacing, len(shape))
        grid = tuple(1 + int(np.ceil((n - 1) / step)) for n, step in zip(shape, spacing))
        _shape(grid)
    fields = [registration["field"] for registration in (first, second)
              if registration["kind"] == "field"]
    field_dtype = np.result_type(*(field.dtype for field in fields))
    result = np.empty((() if frames is None else (frames,)) + grid + (len(shape),), dtype=field_dtype)
    for t in (None,) if frames is None else range(frames):
        left = _frame_registration(first, t if first["frames"] is not None else None)
        right = _frame_registration(second, t if second["frames"] is not None else None)
        destination = (result if t is None else result[t]).reshape(-1, len(shape))
        for block, points in _grid_batches(grid, shape, chunk_size):
            destination[block] = _mapped(left, _mapped(right, points)) - points
    return _new_registration(shape, scale, field=result, **metadata)


def _npz_path(path):
    path = Path(path).expanduser()
    return path if path.suffix == ".npz" else path.with_suffix(path.suffix + ".npz")


def save_registration(registration, path, *, overwrite=False):
    """Write the v1 NPZ layout, with exclusive publication by default.

    A composed map's intermediate acquired support is absent from the v1 NPZ.
    After reopening, pass the separately retained route as support_chain to
    evaluate acquired support at each intermediate step.
    """
    registration = _validated_registration(registration)
    path = _npz_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    key = "matrix" if registration["kind"] == "affine" else "field"
    metadata = {name: registration[name] for name in _METADATA}
    metadata.update(format=_FORMAT, version=1)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.") as temporary:
        np.savez(temporary, meta=np.array(json.dumps(metadata, allow_nan=False)), **{key: registration[key]})
        temporary.flush()
        if overwrite:
            # A hard link lets the temporary file retain its context-managed cleanup.
            replacement = Path(temporary.name + ".replace")
            os.link(temporary.name, replacement)
            try:
                os.replace(replacement, path)
            finally:
                replacement.unlink(missing_ok=True)
        else:
            os.link(temporary.name, path)
    return path


def load_registration(path):
    """Read and validate a v1 NPZ without enabling pickle or loading a backend."""
    path = Path(path).expanduser()
    if not path.exists():
        path = _npz_path(path)
    with np.load(path, allow_pickle=False) as archive:
        if "meta" not in archive:
            raise ValueError("Missing v1 registration metadata.")
        raw_metadata = archive["meta"]
        if raw_metadata.ndim != 0 or raw_metadata.dtype.kind not in "SU":
            raise ValueError("Registration metadata must be scalar JSON text.")
        metadata = json.loads(raw_metadata.item())
        if (not isinstance(metadata, dict) or metadata.get("format") != _FORMAT
                or type(metadata.get("version")) is not int or metadata["version"] != 1):
            raise ValueError("Expected registration_tools format version 1.")
        kind = metadata.get("kind")
        if kind not in ("affine", "field"):
            raise ValueError("Unknown v1 registration kind.")
        key = "matrix" if kind == "affine" else "field"
        if key not in archive:
            raise ValueError(f"Registration archive is missing {key}.")
        metadata[key] = archive[key]
    return _validated_registration(metadata)
