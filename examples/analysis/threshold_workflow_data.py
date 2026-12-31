"""Example-only fixture creation and observation-level TIFF previews."""
from pathlib import Path

import numpy as np
from tifffile import TiffFile, imwrite, memmap

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.tools.input_tools import _as_tzcyx, _resolve_tiff_series
from teaching_data import debris_field, tissue


def prepare_demo(root, demo):
    """Create one disposable TIFF directory and its existing qlivecell labels."""
    acquisition = root / "images"
    acquisition.mkdir()
    results = root / "original-results"

    if demo == "2d":
        image, labels, spacing, _ = debris_field()
        offsets = (0, 1, 2)
    elif demo == "3d":
        image, labels, spacing = tissue()
        labels[8:10, 32:35, 70:73] = 7
        offsets = (0, 1, 2)
    elif demo in ("mouse", "zebrafish"):
        filenames = {"mouse": "nis3d_mouse_nuclei.npz", "zebrafish": "nis3d_zebrafish_cells.npz"}
        with np.load(Path("data") / filenames[demo], allow_pickle=False) as fixture:
            image, labels, spacing = fixture["image"], fixture["labels"], fixture["spacing"]
        offsets = (0,)
    else:
        raise ValueError("Choose demo='2d', '3d', 'mouse', 'zebrafish' or None.")

    axes = "YX" if labels.ndim == 2 else "ZYX"
    metadata = {"axes": axes, "PhysicalSizeY": spacing[-2], "PhysicalSizeX": spacing[-1]}
    if axes == "ZYX" and demo != "3d":
        metadata["PhysicalSizeZ"] = spacing[0]
    # The synthetic 3D TIFF intentionally records YX but omits Z calibration.
    for index, shift in enumerate(offsets, start=10):
        imwrite(acquisition / f"t{index:04d}.ome.tif", np.roll(image, shift, axis=-1).astype(np.float32),
                ome=True, photometric="minisblack", metadata=metadata)

    def label_observations():
        for shift in offsets:
            yield np.roll(labels, shift, axis=-1)

    batch = {"name_format": "t{:04d}"}
    importer = cellSegTrack(acquisition, str(results), batch_args=batch)
    importer.import_segmentation(label_observations(), label_scope="stack", axes=axes, background_label=0)
    return acquisition, results


def read_preview(path, position, channel, axes):
    """Read the selected channel and observation without decoding other times."""
    with TiffFile(path) as tif:
        series, file_axes = _resolve_tiff_series(tif, path, axes)
        if "T" not in file_axes or series.shape[file_axes.index("T")] == 1:
            if position != 0:
                raise IndexError(f"{path}: expected one observation.")
            pixels = series.asarray()
            return _as_tzcyx(pixels, file_axes)[0, :, channel].copy()

        try:
            pixels = memmap(path, series=0, mode="r")
        except ValueError:
            pixels = None
        if pixels is not None:
            return _as_tzcyx(pixels, file_axes)[position, :, channel].copy()

        # Supported compressed movies store one scalar YX section per page.
        if (not file_axes.endswith("YX") or tuple(series.keyframe.shape) != series.shape[-2:]
                or len(series.pages) != int(np.prod(series.shape[:-2]))):
            raise ValueError(
                f"{path}: selective preview requires a memory-mappable TIFF movie or one YX section "
                "per TIFF page. Use a directory with one TIFF per observation for this layout."
            )
        leading = file_axes[:-2]
        depth = series.shape[leading.index("Z")] if "Z" in leading else 1
        stack = np.empty((depth, *series.shape[-2:]), dtype=series.dtype)
        for z in range(depth):
            coordinates = {"T": position, "C": channel, "Z": z}
            page_index = np.ravel_multi_index(tuple(coordinates[axis] for axis in leading), series.shape[:-2])
            page = series.pages[page_index]
            if page is None:
                raise ValueError(f"{path}: missing TIFF page for observation {position}, Z={z}.")
            stack[z] = page.asarray()
        return stack
