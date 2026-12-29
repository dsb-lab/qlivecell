"""Compare cross-Z centroid choices on identical synthetic fluorescence sections."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, PowerNorm
import numpy as np
import tifffile

from qlivecell import cellSegTrack


def segment_section(image):
    return (image[0] > 0).astype(np.uint16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the TIFF, labels and figure.")
    args = parser.parse_args()
    args.output.mkdir()

    # Each native plane contains the same rectangle. Bright fluorescence moves laterally.
    # The middle plane is deliberately dimmer, so it can also trigger a valley.
    image = np.zeros((3, 18, 19), dtype=np.uint16)
    image[:, 7:11, 5:13] = 1
    image[0, 7:11, 5] = 400
    image[1, 7:11, 12] = 30
    image[2, 7:11, 5] = 400
    source = args.output / "asymmetric-fluorescence.ome.tif"
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "ZYX"})
    original = source.read_bytes()
    spacing = (2.4, .8, 1.)

    predictions = {}
    rows = []
    for correction in (None, "valley"):
        for centroid in ("weighted", "geometric"):
            name = f"{centroid}-{'off' if correction is None else 'valley'}"
            output = args.output / name
            experiment = cellSegTrack(
                source, str(output), calibration={"voxel_size_um": spacing},
                segmentation_args=dict(method="custom2D", model=segment_section, input_channels=[0]),
                concatenation3D_args=dict(association_method="centroid", centroid_method=centroid,
                                         distance_th=3., distance_th_units="um", correction_method=correction),
            )
            experiment.segment()
            labels = np.load(output / "0.npy")
            assert np.all((labels == 0) | (image > 0))
            predictions[centroid, correction] = labels
            rows.append(dict(centroid=centroid, correction="off" if correction is None else correction,
                             identities=np.unique(labels[labels > 0]).size, foreground_voxels=np.count_nonzero(labels),
                             sections=np.count_nonzero(np.any(labels > 0, axis=(1, 2)))))
    assert source.read_bytes() == original
    assert [int(row["identities"]) for row in rows] == [3, 1, 3, 2]
    assert [int(row["foreground_voxels"]) for row in rows] == [96, 96, 96, 64]
    with (args.output / "centroid-comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    fig = plt.figure(figsize=(10.5, 7.6), layout="constrained")
    grid = fig.add_gridspec(3, 6, height_ratios=(1.65, 1, 1))
    top = []
    for z in range(len(image)):
        ax = fig.add_subplot(grid[0, 2*z:2*z+2])
        top.append(ax)
        counts = ax.imshow(image[z], cmap="gray", norm=PowerNorm(.35, vmin=0, vmax=400))
        y, x = np.where(image[z] > 0)
        weights = image[z, y, x]
        ax.plot(np.average(x, weights=weights), np.average(y, weights=weights), "o", color="#E69F00",
                label="Weighted")
        ax.plot(x.mean(), y.mean(), marker="D", markerfacecolor="none", markeredgecolor="#56B4E9",
                markersize=8, linestyle="none", label="Geometric")
        ax.set(title=f"Native fluorescence, Z {z}", xlim=(3.5, 13.5), ylim=(12, 4), xlabel="X (pixels)")
        if z == 0:
            ax.set_ylabel("Y (pixels)")
        if z == 1:
            ax.legend(loc="upper center", ncols=2, fontsize=8)
    fig.colorbar(counts, ax=top, shrink=.65, label="Native intensity (counts)")

    cmap = ListedColormap(["#f4f4f4", "#0072B2", "#CC79A7", "#009E73"])
    norm = BoundaryNorm(np.arange(-.5, 4.5), cmap.N)
    for row, correction in enumerate((None, "valley"), start=1):
        for col, centroid in enumerate(("weighted", "geometric")):
            ax = fig.add_subplot(grid[row, 3*col:3*col+3])
            labels = predictions[centroid, correction]
            ax.imshow(labels[:, 8], interpolation="nearest", cmap=cmap, norm=norm, aspect="auto")
            count = np.unique(labels[labels > 0]).size
            setting = "correction off" if correction is None else "valley correction"
            ax.set(title=f"{centroid.capitalize()}, {setting} · {count} identities",
                   xlim=(3.5, 13.5), yticks=[0, 1, 2], xlabel="X (pixels)")
            if col == 0:
                ax.set_ylabel("Z (planes)")
    fig.suptitle("Cross-Z centroid association on identical masks", fontsize=15)
    fig.savefig(args.output / "centroid-comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
