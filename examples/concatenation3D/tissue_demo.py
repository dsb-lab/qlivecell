"""Small static cell-agent scenes and display tools for the cross-Z notebooks."""

from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, PowerNorm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from qlivecell import add_circle_safe, add_ellipsoid_safe
from qlivecell.celltrack.celltrack import _native_source_raster
from qlivecell.celltrack.core.segmentation import segmentation_tools as ztools
from qlivecell.celltrack.core.segmentation.segmentation import (
    check_and_fill_concatenation3D_args, resolve_concatenation_distance,
)
from qlivecell.celltrack.core.tools.cell_tools import extract_plane_masks, outline_from_mask_nb


SPACING = (1.6, 0.8, 0.8)  # Z, Y, X in µm
PALETTE = ("#f5f5f5", "#0072b2", "#e69f00", "#009e73", "#cc79a7", "#56b4e9",
           "#7871aa", "#8cb369", "#af5b45", "#515966", "#6b4c9a")
COLORS = ListedColormap(PALETTE)
NORM = BoundaryNorm(np.arange(len(PALETTE) + 1) - 0.5, len(PALETTE))
CUT_COLORS = ("#cc6b1a", "#147c74", "#a13b7e")
VIEW = (39, -82)


def tissue(stacked=False):
    """Render five static agents on the native grid with calibrated ellipsoidal support."""
    shape = (21, 59, 76)
    # Each agent has a center (voxel indices), radii (µm), tilt dx/dz,
    # fluorescence amplitude, and lateral bright-focus behavior.
    if stacked:
        # The three axial bodies are disjoint in physical Z, yet their end
        # caps appear on consecutive sampled planes. The third tuple value
        # is the lateral tilt, and the last is the axial fluorescent focus.
        agents = [
            ((5.0, 24, 27), (3.47, 4.91, 4.64), 0.0, 136, -1.39),
            ((9.58, 24, 27), (3.06, 5.38, 4.39), 0.0, 56, 0.99),
            ((14.28, 24, 27), (4.12, 4.39, 5.79), 0.0, 137, 0.49),
            ((11, 24, 49), (6.0, 6.0, 6.0), 0.0, 82, 0.0),
            ((8, 41, 18), (5.0, 4.8, 5.6), 0.0, 100, 0.0),
        ]
    else:
        agents = [
            ((10, 24, 20), (9.5, 5.1, 4.6), 0.12, 72, 1.0),
            ((13, 24, 33), (6.0, 4.2, 4.2), 0.0, 105, 0.0),
            ((10, 24, 54), (6.4, 6.4, 6.4), 0.0, 98, 0.0),
            ((8, 43, 21), (5.6, 5.6, 5.6), 0.0, 94, 0.0),
            ((12, 42, 43), (6.1, 4.9, 6.4), -0.15, 88, 0.0),
        ]

    truth = np.zeros(shape, dtype=np.uint16)
    rng = np.random.default_rng(2026)
    signal = np.full(shape, 7., dtype=np.float32)
    pitch = np.asarray(SPACING)
    for label, (center, radii, tilt, amplitude, switching_focus) in enumerate(agents, start=1):
        rz, ry, rx = radii
        integer_center = np.rint(center).astype(int)
        fractional = np.asarray(center) - integer_center
        bounds = np.ceil(
            (rz / pitch[0], ry / pitch[1], (rx + abs(tilt) * rz) / pitch[2]) + np.abs(fractional)
        ).astype(int)
        zz, yy, xx = np.ogrid[-bounds[0]:bounds[0] + 1, -bounds[1]:bounds[1] + 1,
                              -bounds[2]:bounds[2] + 1]
        z = (zz - fractional[0]) * pitch[0]
        y = (yy - fractional[1]) * pitch[1]
        x = (xx - fractional[2]) * pitch[2] - tilt * z
        radius_fraction = (z / rz) ** 2 + (y / ry) ** 2 + (x / rx) ** 2
        support = radius_fraction <= 1
        if stacked:
            focus = np.exp(-0.5 * ((x - 0.25) ** 2 + (y + 0.6) ** 2 + (z - switching_focus) ** 2) / 1.5 ** 2)
            fluorescence = amplitude * (1 - 0.4 * radius_fraction) + 55 * focus
        else:
            focus_x = 0.25 + 2.85 * switching_focus * np.where(zz < 0, -1, 1)
            focus = np.exp(-0.5 * ((x - focus_x) ** 2 + (y + 0.6) ** 2) / 1.3 ** 2)
            fluorescence = amplitude * (0.6 + 0.4 * (1 - radius_fraction)) + (35 + 370 * switching_focus) * focus
        layer = np.zeros(shape, dtype=np.uint8)
        add_ellipsoid_safe(layer, support.astype(np.uint8), *integer_center, *bounds, *shape)
        occupied = layer > 0
        if np.any(truth[occupied]):
            raise ValueError("The teaching agents must occupy disjoint native voxels.")
        truth[occupied] = label
        add_ellipsoid_safe(signal, (fluorescence * support).astype(np.float32), *integer_center, *bounds, *shape)
    signal = gaussian_filter(signal, sigma=np.asarray((0.42, 0.48, 0.48)) / pitch)
    if not stacked:
        signal = signal + rng.normal(0, 1, shape)
    image = np.rint(signal).clip(0, None).astype(np.uint16)
    return image, truth, SPACING


def section_inputs(truth):
    """Cut the volume into independent local labels and extract native sparse masks."""
    sections = np.zeros_like(truth)
    masks, outlines, owners = [], [], []
    for z, plane in enumerate(truth):
        present = np.unique(plane[plane > 0])
        # Number each plane by left-to-right order, independently of reference ID.
        present = sorted(present, key=lambda label: np.where(plane == label)[1].mean())
        for local, label in enumerate(present, start=1):
            sections[z][plane == label] = local
        sparse, _ = extract_plane_masks(sections[z])
        masks.append(sparse)
        outlines.append([outline_from_mask_nb(mask) for mask in sparse])
        owners.append(present)
    return sections, outlines, masks, owners


def axial_fixture():
    """Add one fluorescent speck and its false plane detection before linking."""
    image, truth, spacing = tissue(stacked=True)
    sections, outlines, masks, _ = section_inputs(truth)
    z, y, x = 11, 24, 66  # native voxel indices, just right of the axial pair
    rad = 2
    yy, xx = np.ogrid[-rad:rad+1, -rad:rad+1]
    disk = (xx*xx + yy*yy <= rad*rad).astype(np.uint16)
    speck = np.zeros(truth.shape[1:], dtype=np.uint16)
    add_circle_safe(speck, disk, y, x, rad, *speck.shape)
    image[z] += 74 * speck
    sections[z][speck > 0] = sections[z].max() + 1
    masks[z], _ = extract_plane_masks(sections[z])
    outlines[z] = [outline_from_mask_nb(mask) for mask in masks[z]]
    return image, truth, spacing, sections, outlines, masks


def cross_z(image, outlines, masks, spacing, method, cutoff, correction=None, trace=False,
            min_cell_planes=0, removal_inputs=None, **valley_settings):
    """Call the production workflow. Optionally keep its native intermediate rasters."""
    args = check_and_fill_concatenation3D_args(dict(
        centroid_method=method, distance_th=cutoff, correction_method=correction,
        min_cell_planes=min_cell_planes, **valley_settings,
    ))
    distance, scale = resolve_concatenation_distance(args, spacing, len(image))
    borders = [plane.copy() for plane in outlines]
    sparse = [plane.copy() for plane in masks]
    stages = []
    assign = ztools.assign_labels
    remove = ztools._remove_barrier_sections
    association, removal = 0, 0

    def observe_association(stack, border, mask, *args, **kwargs):
        nonlocal association
        labels = assign(stack, border, mask, *args, **kwargs)
        association += 1
        stages.append((f"Association {association}", _native_source_raster(stack.shape, mask, labels)))
        return labels

    def observe_removal(labels, border, mask, *args):
        nonlocal removal
        if removal_inputs is not None:
            removal_inputs.append(([plane.copy() for plane in labels], [plane.copy() for plane in mask], args[2]))
        remove(labels, border, mask, *args)
        removal += 1
        stages.append((f"After removal {removal}", _native_source_raster(image.shape, mask, labels)))

    with redirect_stdout(StringIO()):
        if trace:
            with patch.object(ztools, "assign_labels", new=observe_association),                  patch.object(ztools, "_remove_barrier_sections", new=observe_removal):
                labels = ztools.concatenate_to_3D(image, borders, sparse, args, distance, scale)
        else:
            labels = ztools.concatenate_to_3D(image, borders, sparse, args, distance, scale)
    native = _native_source_raster(image.shape, sparse, labels)
    if trace:
        stages.append(("After minimum-plane filter", native))
    return native, labels, stages


def display_ids(labels, truth):
    """Use reference colors for matched IDs, purple for mergers and new colors for fragments."""
    display = np.zeros_like(labels, dtype=np.uint8)
    used = set()
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    for label in ids[np.argsort(-counts, kind="stable")]:
        region = labels == label
        overlapping = np.unique(truth[region])
        overlapping = overlapping[overlapping > 0]
        if len(overlapping) == 1 and int(overlapping[0]) not in used:
            color = int(overlapping[0])
        elif len(overlapping) > 1:
            color = 10
        else:
            color = next((value for value in (6, 7, 8, 9) if value not in used), 9)
        display[region] = color
        used.add(color)
    return display


def extent(shape, pitch):
    return (-0.5 * pitch[1], (shape[1] - .5) * pitch[1],
            -0.5 * pitch[0], (shape[0] - .5) * pitch[0])


def draw_surface(ax, volume, spacing, title, focus=None, limits=None):
    """Render colored native boundaries on equal physical axes; draw one cut plane if requested."""
    for label in np.unique(volume[volume > 0]):
        vertices, faces, _, _ = marching_cubes(np.pad(volume == label, 1).astype(np.uint8),
                                               level=.5, spacing=spacing, allow_degenerate=False)
        zyx = vertices - np.asarray(spacing)
        mesh = Poly3DCollection(zyx[:, ::-1][faces], facecolors=PALETTE[int(label)], linewidth=0,
                                alpha=.62 if focus is not None else .93, shade=True)
        ax.add_collection3d(mesh)
    if limits is None:
        limits = [(0., (n - 1) * pitch) for n, pitch in zip(volume.shape, spacing)]
    if focus is not None:
        axis, index = focus
        other = [i for i in range(3) if i != axis]
        points = np.tile([(lo + hi) / 2 for lo, hi in limits], (4, 1))
        points[:, axis] = index * spacing[axis]
        points[:, other[0]] = [limits[other[0]][i] for i in (0, 1, 1, 0)]
        points[:, other[1]] = [limits[other[1]][i] for i in (0, 0, 1, 1)]
        plane = Poly3DCollection([points[:, ::-1]], facecolor=CUT_COLORS[axis], alpha=.22,
                                 edgecolor=CUT_COLORS[axis], linewidth=1.35)
        ax.add_collection3d(plane)
    ax.set(title=title, xlim=limits[2], ylim=limits[1], zlim=limits[0],
           xlabel="X (µm)", ylabel="Y (µm)", zlabel="Z (µm)")
    ax.set_box_aspect([hi - lo for lo, hi in limits[::-1]])
    ax.set_proj_type("ortho")
    ax.view_init(elev=VIEW[0], azim=VIEW[1])


def section_views(truth, image, spacing, cuts):
    """Pair each orthogonal XY/XZ/YZ view with its own plane in the original tissue."""
    fig = plt.figure(figsize=(12, 6.5), layout="constrained")
    names = ("XY", "XZ", "YZ")
    normal = "ZYX"
    vmax = np.percentile(image[truth > 0], 99.3)
    for axis, index in enumerate(cuts):
        pos = index * spacing[axis]
        title = f"{names[axis]} at {normal[axis]} = {pos:g} µm"
        ax = fig.add_subplot(2, 3, 1 + axis, projection="3d")
        draw_surface(ax, truth, spacing, title, focus=(axis, index))
        ax = fig.add_subplot(2, 3, 4 + axis)
        pitch = tuple(s for i, s in enumerate(spacing) if i != axis)
        native = np.take(image, index, axis=axis)
        labels = np.take(truth, index, axis=axis)
        ax.imshow(native, cmap="gray", origin="lower", extent=extent(native.shape, pitch),
                  norm=PowerNorm(.55, vmin=0, vmax=vmax))
        for label in np.unique(labels[labels > 0]):
            ax.contour((labels == label).astype(float), levels=[.5], colors=[PALETTE[int(label)]],
                       linewidths=1.25, extent=extent(native.shape, pitch), origin="lower")
        names_xy = [coordinate for i, coordinate in enumerate(normal) if i != axis]
        ax.set(xlabel=f"{names_xy[1]} (µm)", ylabel=f"{names_xy[0]} (µm)")
        for spine in ax.spines.values():
            spine.set_color(CUT_COLORS[axis])
            spine.set_linewidth(1.7)
    return fig


def native_view(ax, volume, spacing, axis, index, title):
    pitch = tuple(s for i, s in enumerate(spacing) if i != axis)
    pixels = np.take(volume, index, axis=axis)
    labels = [coordinate for i, coordinate in enumerate("ZYX") if i != axis]
    ax.imshow(pixels, origin="lower", interpolation="nearest", extent=extent(pixels.shape, pitch),
              cmap=COLORS, norm=NORM)
    ax.set(title=title, xlabel=f"{labels[1]} (µm)", ylabel=f"{labels[0]} (µm)")


def selected_cuts(truth):
    """Use B's first sampled section and planes through agent A's body."""
    z = int(np.flatnonzero(np.any(truth == 2, axis=(1, 2)))[0])
    _, yy, xx = np.where(truth == 1)
    return z, int(np.median(yy)), int(np.median(xx))


def association_figure(masks, owners, centers, choices, all_pairs, labels, z, spacing, cutoff):
    """Plot actual distances and link outcomes for A, B and distant cell C."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    rows, cols = centers
    candidate_ids, _ = choices
    all_ids, distances = all_pairs
    previous = [i for i, owner in enumerate(owners[z - 1]) if owner in (1, 3)]
    current = [i for i, owner in enumerate(owners[z]) if owner in (1, 2, 3)]
    y_scale, x_scale = spacing[1:]
    styles = {"Retained": ("#0072b2", "-"), "Eligible, lost competition": ("#c45100", "--"),
              "Outside cutoff": ("#999999", ":")}
    fig, (graph, xy) = plt.subplots(1, 2, figsize=(10.8, 4.1), layout="constrained")
    records = []
    for curr in current:
        now = (cols[z][curr] * x_scale, rows[z][curr] * y_scale)
        xy.add_patch(Circle(now, cutoff, fill=False, color="#a6a6a6", linewidth=1))
        for prev, distance in zip(all_ids[z][curr][0], distances[z][curr][0]):
            if prev not in previous:
                continue
            then = (cols[z-1][prev] * x_scale, rows[z-1][prev] * y_scale)
            if prev not in candidate_ids[z][curr][0]:
                status = "Outside cutoff"
            elif labels[z - 1][prev] == labels[z][curr]:
                status = "Retained"
            else:
                status = "Eligible, lost competition"
            color, line = styles[status]
            graph.plot([then[0], now[0]], [(z - 1) * spacing[0], z * spacing[0]], line, color=color)
            if status != "Outside cutoff":
                xy.plot([then[0], now[0]], [then[1], now[1]], line, color=color, linewidth=1.6)
            records.append((chr(64 + owners[z-1][prev]), chr(64 + owners[z][curr]), distance, status))

    for plane, indices in ((z - 1, previous), (z, current)):
        offset = -13 if plane < z else 8
        marker = "o" if plane < z else "+"
        for i in indices:
            owner = owners[plane][i]
            x, y = cols[plane][i] * x_scale, rows[plane][i] * y_scale
            graph.scatter(x, plane * spacing[0], marker=marker, color=PALETTE[owner], zorder=4)
            graph.annotate(f"{chr(64 + owner)} · mask {i + 1}", (x, plane * spacing[0]),
                           xytext=(0, offset), textcoords="offset points", ha="center", fontsize=9)
            xy.scatter(x, y, marker=marker, color=PALETTE[owner], zorder=4)
            pixel_x, pixel_y = masks[plane][i].T
            left, right = int(pixel_x.min()) - 1, int(pixel_x.max()) + 1
            near, far = int(pixel_y.min()) - 1, int(pixel_y.max()) + 1
            patch = np.zeros((far - near + 1, right - left + 1), dtype=bool)
            patch[pixel_y - near, pixel_x - left] = True
            xy.contour(np.arange(left, right + 1) * x_scale, np.arange(near, far + 1) * y_scale,
                       patch.astype(float), levels=[.5], colors=[PALETTE[owner]],
                       linewidths=1, linestyles="--" if plane < z else "-")
    graph.set(title="All inspected pairs in XZ projection", xlabel="X (µm)", ylabel="Z (µm)",
              xlim=(10, 48), ylim=((z - 1) * spacing[0] - .65, z * spacing[0] + .65),
              yticks=[(z - 1) * spacing[0], z * spacing[0]])
    xy.set(title=f"Native XY · circles have radius {cutoff:g} µm", xlabel="X (µm)", ylabel="Y (µm)",
           xlim=(0, 58), ylim=(5, 33), aspect="equal")
    fig.legend(handles=[Line2D([0], [0], color=c, linestyle=l, label=k)
                        for k, (c, l) in styles.items()], loc="outside lower center", ncols=3, frameon=False)
    return fig, records


def measure_barrier_profile(image, labels, masks, **valley_settings):
    """Record the production detector's extrema, screening inputs, and accepted barriers."""
    import inspect
    import sys

    options = check_and_fill_concatenation3D_args(valley_settings)
    overlap_args = [options[key] for key in ("use_full_matrix_to_compute_overlap", "relative_overlap", "z_neighborhood")]
    detector_args = overlap_args + [options["overlap_gradient_th"], options["near_th_cellbarriers"]]
    ids, planes = ztools.label_per_z(len(image), labels)
    counts = ztools.nuclear_intensity_cell_z(image, labels, masks)
    overlaps = ztools.compute_overlap_measure(image, labels, masks, *overlap_args)
    detector = ztools.detect_cell_barriers
    lines, first = inspect.getsourcelines(detector)
    extrema_line = first + next(i for i, line in enumerate(lines) if "for Zlevel_cb in datavalleys_idx:" in line)
    threshold_line = first + next(i for i, line in enumerate(lines) if "inten_cb = intensity[Zlevel_cb]" in line) + 1
    extrema, screened = {}, {}

    def record(frame, event, arg):
        if event != "line":
            return record
        local = frame.f_locals
        if frame.f_lineno == extrema_line and local["c"] not in extrema:
            extrema[local["c"]] = [local[key].copy() for key in ("intensity", "datavalleys_idx", "datapeaks_idx")]
        elif frame.f_lineno == threshold_line:
            screened[local["c"], int(local["Zlevel_cb"])] = (float(local["inten_peak"]), float(local["inten_cb"]))
        return record

    def trace(frame, event, arg):
        if event == "call" and frame.f_code == detector.__code__:
            return record
        return None

    previous_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        barriers = detector(image, labels, masks, *detector_args)
    finally:
        sys.settrace(previous_trace)
    return ids, planes, counts, overlaps, extrema, screened, barriers


def show_axial_profiles(passes, spacing, gradient):
    """Show the actual input profile for the flagged chain in each pass."""
    fig, axes = plt.subplots(3, len(passes), figsize=(10.5, 6), sharex=True, layout="constrained")
    for number, (records, column) in enumerate(zip(passes, axes.T), start=1):
        ids, planes, counts, overlaps, extrema, screened, barriers = records
        index = next(i for i, positions in enumerate(barriers) if positions)
        profile, valleys, peaks = extrema[index]
        zz = np.asarray(planes[index]) * spacing[0]
        for ax, values, units in zip(column, (counts[index], overlaps[index], profile),
                                    ("Integrated counts", "Mean XY overlap (%)", "Counts × overlap (%)")):
            ax.plot(zz, values, "o-", color="#7871aa")
            if number == 1:
                ax.set_ylabel(units)
            ax.grid(axis="y", alpha=.2)
            for position in barriers[index]:
                ax.axvline(zz[position], color="#cc3b32", linestyle="--")
        profile_ax = column[2]
        inner = valleys[(valleys > 0) & (valleys < len(zz)-1)]
        profile_ax.scatter(zz[inner], profile[inner], marker="v", facecolors="none", edgecolors="#d55e00",
                           s=75, label="Interior valley")
        profile_ax.scatter(zz[peaks], profile[peaks], marker="^", color="#009e73", label="Peak")
        for (chain, position), (peak, actual) in screened.items():
            if chain == index:
                cutoff = peak * (1 - gradient)
                profile_ax.hlines(cutoff, zz[position]-.7, zz[position]+.7, color="#a13b7e", linewidth=2)
                profile_ax.scatter(zz[position], actual, marker="+", color="#a13b7e", s=70)
        name = "A–B–C" if number == 1 else "B–C"
        column[0].set_title(f"Pass {number} · {name} provisional chain")
        profile_ax.set_xlabel("Native Z (µm)")
    axes[2, 0].legend(loc="upper left", fontsize=8)
    return fig


def microscopy_example(data_path, method, correction):
    """Draw the existing native zebrafish excerpt with the same calibrated operation."""
    with np.load(data_path, allow_pickle=False) as data:
        image, sections, spacing = data["image"], data["sections"], tuple(data["spacing"])
    masks, outlines = [], []
    for plane in sections:
        sparse, _ = extract_plane_masks(plane)
        masks.append(sparse)
        outlines.append([outline_from_mask_nb(mask) for mask in sparse])
    before, _, _ = cross_z(image, outlines, masks, spacing, method, 3.)
    after, _, _ = cross_z(image, outlines, masks, spacing, method, 3., correction)
    removed = (before > 0) & (after == 0)
    z = int(np.argmax(removed.sum(axis=(1, 2)))) if removed.any() else 5
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.5), layout="constrained")
    axes[0].imshow(image[z], cmap="gray", origin="lower", extent=extent(image[z].shape, spacing[1:]))
    if removed[z].any():
        axes[0].imshow(np.ma.masked_where(~removed[z], removed[z]), cmap=ListedColormap(["#cc3b32"]),
                       alpha=.65, origin="lower", extent=extent(image[z].shape, spacing[1:]))
    axes[0].set(title=f"Native fluorescence · acquisition Z {z + 96}", xlabel="X (µm)", ylabel="Y (µm)")
    display = np.where(after > 0, 1 + (after - 1) % (len(PALETTE) - 1), 0)
    native_view(axes[1], display, spacing, 0, z, "Reconstructed labels · palette cycles")
    return fig, int(np.count_nonzero(removed))
