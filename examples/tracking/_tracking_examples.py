"""Small teaching helpers for native tracking notebooks."""
from collections import Counter
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import tifffile

from qlivecell import cellSegTrack


LINK_COLORS = {"correct": "#1b9e77", "incorrect": "#d64c48", "missed": "#d58900", "unscored": "#738597"}


def track_saved_masks(images, labels, tracking_args, *, spacing=None, elapsed_s=None):
    """Call the public workflow and return the saved TZYX identities and track time."""
    calibration = {}
    if spacing is not None:
        calibration["voxel_size_um"] = list(spacing)
    if elapsed_s is not None:
        calibration["elapsed_times_s"] = list(elapsed_s)
    with TemporaryDirectory(prefix="qlivecell-tracking-example-") as directory, redirect_stdout(StringIO()):
        source = Path(directory) / "input.ome.tif"
        output = Path(directory) / "result"
        tifffile.imwrite(source, images, ome=True, photometric="minisblack", metadata={"axes": "TZYX"})
        experiment = cellSegTrack(source, str(output), tracking_args=tracking_args, calibration=calibration)
        experiment.import_segmentation(labels, label_scope="stack", axes="TZYX")
        start = perf_counter()
        experiment.track()
        seconds = perf_counter() - start
        tracked = np.stack([np.load(output / f"{index}.npy") for index in range(len(labels))])
    return tracked, seconds


def ellipse_pair(earlier, later, shape=(44, 58)):
    """Generate two single-plane observations from (ID, y, x, ry, rx) records."""
    y, x = np.indices(shape)
    labels = np.zeros((2, 1, *shape), dtype=np.uint16)
    for frame, cells in zip(labels[:, 0], (earlier, later)):
        for identity, cy, cx, ry, rx in cells:
            inside = ((y - cy) / ry)**2 + ((x - cx) / rx)**2 <= 1
            if np.any(frame[inside]):
                raise ValueError("Synthetic masks overlap.")
            frame[inside] = identity
    images = np.where(labels > 0, 1000, 80).astype(np.uint16)
    return images, labels


def dense_pair():
    """A crowded field translated five pixels on an eight-pixel pitch."""
    earlier = [(1 + 6*row + column, 8 + 8*row, 8 + 8*column, 2, 2)
               for row in range(4) for column in range(6)]
    later = [(identity, y, x + 5, ry, rx) for identity, y, x, ry, rx in earlier]
    return ellipse_pair(earlier, later)


def detections(local, tracked, observation):
    """Display centroids in native ZYX order and one stored value per detection."""
    frame = local[observation]
    return {int(identity): (np.argwhere(frame == identity).mean(axis=0),
                            int(tracked[observation][frame == identity][0]))
            for identity in np.unique(frame) if identity > 0}


def plot_transition(ax, images, local, tracked, *, time=0, mapping=None, candidates=(),
                    plane_scale=(1., 1.), units="px", identity_text=True, view="XY"):
    """Overlay two acquisitions in XY or XZ with each axis scaled independently."""
    earlier = detections(local, tracked, time)
    later = detections(local, tracked, time + 1)
    end_by_track = {sid: local_id for local_id, (_, sid) in later.items()}
    vertical_scale, x_scale = plane_scale
    collapse_axis, vertical_axis = (0, 1) if view == "XY" else (1, 0)

    def xy(zyx):
        return zyx[2] * x_scale, zyx[vertical_axis] * vertical_scale

    plane = images[time + 1].max(axis=collapse_axis)
    height, width = plane.shape
    extent = (-.5*x_scale, (width-.5)*x_scale, (height-.5)*vertical_scale, -.5*vertical_scale)
    low, high = np.percentile(plane, (2, 99.9))
    ax.imshow(plane, cmap="gray", extent=extent, vmin=low, vmax=high, alpha=.34)
    for t, color, line_style in ((time, "#667888", "--"), (time + 1, "#15364e", "-")):
        foreground = (local[t] > 0).any(axis=collapse_axis)
        if foreground.any():
            ax.contour(np.arange(width)*x_scale, np.arange(height)*vertical_scale, foreground, levels=[.5],
                       colors=[color], linestyles=line_style, linewidths=.65)
    selected = {(local_id, end_by_track[sid]) for local_id, (_, sid) in earlier.items() if sid in end_by_track}
    for left, right in candidates:
        a, b = xy(earlier[left][0]), xy(later[right][0])
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#9b9b9b", lw=.9, zorder=2)
    if mapping is not None:
        later_by_truth = {mapping[(time + 1, local_id)]: local_id for local_id in later
                          if (time + 1, local_id) in mapping}
        for left in earlier:
            right = later_by_truth.get(mapping.get((time, left)))
            if right is not None and (left, right) not in selected:
                a, b = xy(earlier[left][0]), xy(later[right][0])
                ax.plot([a[0], b[0]], [a[1], b[1]], color=LINK_COLORS["missed"], lw=1.5, ls=":", zorder=3)
    for left, right in sorted(selected):
        a, b = xy(earlier[left][0]), xy(later[right][0])
        status = "unscored"
        if mapping is not None and (time, left) in mapping and (time + 1, right) in mapping:
            status = "correct" if mapping[(time, left)] == mapping[(time + 1, right)] else "incorrect"
        ax.annotate("", xy=b, xytext=a,
                    arrowprops=dict(arrowstyle="->", color=LINK_COLORS[status], lw=1.6), zorder=4)
    for frame, marker in ((earlier, "o"), (later, "^")):
        for center, identity in frame.values():
            color = plt.colormaps["tab20"]((identity - 1) % 20)
            point = xy(center)
            ax.scatter(*point, marker=marker, s=22, facecolors="white" if marker == "o" else [color],
                       edgecolors=[color], linewidths=1., zorder=5)
            if identity_text and marker == "^":
                ax.annotate(str(identity), point, xytext=(3, -9), textcoords="offset points", fontsize=8,
                            color="#143248", zorder=6)
    ax.set(xlabel=f"X ({units})", ylabel=f"{view[1]} ({units})", xlim=extent[:2], ylim=extent[2:])


def ctc_clip(dataset, indices):
    """Read an optional local CTC ZIP read-only and preserve the native intensities."""
    data_dir = os.environ.get("QLIVECELL_CTC_DIR")
    path = Path(data_dir) / f"{dataset}.zip" if data_dir else None
    if path is None or not path.is_file():
        return None
    entries = ("01/t{:03d}.tif", "01_ST/SEG/man_seg{:03d}.tif", "01_GT/TRA/man_track{:03d}.tif")
    arrays = []
    with ZipFile(path) as archive:
        for pattern in entries:
            frames = [tifffile.imread(BytesIO(archive.read(f"{dataset}/{pattern.format(index)}")))
                      for index in indices]
            movie = np.stack(frames)
            arrays.append(movie[:, None] if movie.ndim == 3 else movie)
    return tuple(arrays)


def marker_reference(reference, local):
    """Match marker and silver mask IDs only when pixel overlap is reciprocal unique."""
    mapped, expected, observed = {}, 0, 0
    for time, (markers, masks) in enumerate(zip(reference, local)):
        expected += np.count_nonzero(np.unique(markers))
        observed += np.count_nonzero(np.unique(masks))
        shared = (markers > 0) & (masks > 0)
        pairs = np.unique(np.column_stack((masks[shared], markers[shared])), axis=0)
        by_mask = Counter(pairs[:, 0])
        by_marker = Counter(pairs[:, 1])
        for mask_id, marker_id in pairs:
            if by_mask[mask_id] == by_marker[marker_id] == 1:
                mapped[(time, int(mask_id))] = int(marker_id)
    return mapped, expected, observed
