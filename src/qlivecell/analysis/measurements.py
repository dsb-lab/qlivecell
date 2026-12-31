"""Measurements on acquired YX and ZYX label rasters."""
from numbers import Integral

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import cdist

from ._labels import bounding_box, distances, label_sites, labels_array, validate_connectivity


def _maximum_diameter(coords, spacing):
    # The farthest pair belongs to the convex hull of the foreground centers.
    points = np.column_stack(coords).astype(np.float64)
    points -= points[0].copy()
    if len(points) > 2:
        _, singular_values, axes = np.linalg.svd(points, full_matrices=False)
        rank = np.count_nonzero(singular_values > singular_values[0] * np.finfo(float).eps * max(points.shape))
        if rank == 1:
            projection = points @ axes[0]
            points = points[[projection.argmin(), projection.argmax()]]
        elif rank > 1 and len(points) > rank + 1:
            try:
                projected = points @ axes[:rank].T if rank < points.shape[1] else points
                points = points[ConvexHull(projected).vertices]
            except QhullError:
                # Direct distances also cover rare failures of hull construction.
                pass
    points *= spacing
    maximum = 0.0
    for i in range(0, len(points), 256):
        block = points[i:i + 256]
        for j in range(i, len(points), 256):
            maximum = max(maximum, float(cdist(block, points[j:j + 256]).max()))
    return maximum


def measure_instances(labels, *, properties=None, spacing=None, connectivity=1,
                      border_axes=None, central_planes=None):
    """Return one measurement dictionary per original ID in ascending order.

    See the analysis API reference for property names, units and conventions.
    The default covers counts, size, equivalent diameter, bounds, border
    distance, extent, aspect ratio and, in 3D, section size and Z extent.
    Components, maximum center-to-center diameter, 2D solidity and per-axis
    border distances are available by explicit request.
    Per-axis tuples use native axis order, restricted to border_axes.
    Face distances give the low and high face for each of those axes.
    """
    labels = labels_array(labels)
    ndim = labels.ndim
    spacing = distances(spacing, labels.shape)
    connectivity = validate_connectivity(connectivity, ndim)
    axis_names = "yx" if ndim == 2 else "zyx"
    if border_axes is None:
        border_axes = axis_names
    if (not isinstance(border_axes, str) or not border_axes
            or any(axis not in axis_names for axis in border_axes)
            or len(set(border_axes)) != len(border_axes)):
        raise ValueError(f"border_axes must select distinct axes from {axis_names!r}.")
    axes = [i for i, axis in enumerate(axis_names) if axis in border_axes]

    size = "area" if ndim == 2 else "volume"
    default = {"count", size, "equivalent_diameter", "bbox", "border_distance",
               "border_contact", "extent", "aspect_ratio"}
    plane_properties = {"central_plane", "central_plane_area", "maximum_cross_sectional_area",
                        "occupied_z_planes", "z_extent"}
    if ndim == 3:
        default.update(plane_properties)
    elif central_planes is not None:
        raise ValueError("central_planes requires ZYX labels.")
    component_properties = {"component_count", "component_sizes", "largest_component_fraction"}
    border_properties = {"border_distance", "border_contact", "border_axis_distances", "border_face_distances"}
    optional = component_properties | {"maximum_diameter"} | border_properties
    if ndim == 2:
        optional.add("solidity")
    if properties is None:
        properties = default
    else:
        if isinstance(properties, str):
            properties = (properties,)
        properties = set(properties)
        unknown = properties - default - optional
        if unknown:
            raise ValueError(f"Unsupported measurements for {axis_names.upper()}: {sorted(unknown)}.")

    sample_size = float(np.prod(spacing))
    counts_only = {"count", size, "equivalent_diameter"}
    use_coords = bool(properties - counts_only)
    if use_coords:
        groups = ((label, len(sites), sites) for label, sites in label_sites(labels))
    else:
        ids, counts = np.unique(labels[labels != 0], return_counts=True)
        groups = ((int(label), int(count), None) for label, count in zip(ids, counts))
    measurements = {}
    seen_planes = set()
    for label, count, sites in groups:
        result = {}
        if properties & counts_only:
            physical_size = count * sample_size
            result.update(count=count)
            result[size] = physical_size
            if ndim == 2:
                result["equivalent_diameter"] = 2 * np.sqrt(physical_size / np.pi)
            else:
                result["equivalent_diameter"] = 2 * np.cbrt(3 * physical_size / (4 * np.pi))
        if use_coords:
            coords = np.unravel_index(sites, labels.shape)
            box = bounding_box(coords)
            lengths = [axis.stop - axis.start for axis in box]
            side_lengths = np.asarray(lengths) * spacing
            result["bbox"] = tuple((axis.start, axis.stop) for axis in box)
            if properties & border_properties:
                faces = []
                for axis in axes:
                    start = box[axis].start * spacing[axis]
                    end = (labels.shape[axis] - box[axis].stop) * spacing[axis]
                    faces.append((start, end))
                axis_distances = tuple(min(pair) for pair in faces)
                border = min(axis_distances)
                result.update(border_distance=border, border_contact=border == 0,
                              border_axis_distances=axis_distances, border_face_distances=tuple(faces))
            result.update(extent=count / np.prod(lengths), aspect_ratio=side_lengths.max() / side_lengths.min())
            if "maximum_diameter" in properties:
                result["maximum_diameter"] = _maximum_diameter(coords, spacing)
            if properties & component_properties or "solidity" in properties:
                mask = labels[box] == label
                if properties & component_properties:
                    elements, components = ndi.label(mask, ndi.generate_binary_structure(ndim, connectivity))
                    sizes = np.sort(np.bincount(elements.ravel())[1:])[::-1]
                    result.update(component_count=components, component_sizes=tuple(map(int, sizes)),
                                  largest_component_fraction=int(sizes[0]) / count)
                if "solidity" in properties:
                    from skimage.morphology import convex_hull_image

                    result["solidity"] = count / int(convex_hull_image(mask).sum())
            if ndim == 3 and properties & plane_properties:
                planes, plane_counts = np.unique(coords[0], return_counts=True)
                if central_planes is not None and label in central_planes:
                    central_plane = central_planes[label]
                    if isinstance(central_plane, (bool, np.bool_)) or not isinstance(central_plane, Integral):
                        raise TypeError("central_planes values must be integer Z indices.")
                    if central_plane not in planes:
                        raise ValueError(f"Instance {label} does not occupy central plane {central_plane}.")
                    index = np.searchsorted(planes, central_plane)
                    seen_planes.add(label)
                else:
                    # Choose an occupied section, with the smaller Z winning a tie.
                    # Work in bbox-local coordinates to keep the arithmetic compact.
                    z_sum = sum(int(z) * int(n) for z, n in zip(planes, plane_counts))
                    index = min(range(len(planes)), key=lambda i: abs(int(planes[i]) * count - z_sum))
                pixel_area = spacing[1] * spacing[2]
                result.update(central_plane=int(planes[index]), central_plane_area=int(plane_counts[index]) * pixel_area,
                              maximum_cross_sectional_area=int(plane_counts.max()) * pixel_area,
                              occupied_z_planes=len(planes), z_extent=lengths[0] * spacing[0])
        measurements[label] = {key: value for key, value in result.items() if key in properties}
    if central_planes is not None and (properties & plane_properties) and set(central_planes) != seen_planes:
        raise ValueError("central_planes may only name IDs present in labels.")
    return measurements
