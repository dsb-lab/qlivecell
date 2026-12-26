"""Show complementary combination of aligned 2D label rasters."""

import argparse
from pathlib import Path
from pprint import pprint

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from qlivecell import combine_segmentations


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("paired_rasters", nargs="?", type=Path,
                    help="Optional saved NPZ with Cellpose-SAM_usual and StarDist2D_usual rasters")
parser.add_argument("--output", type=Path, default=Path("complementary_segmentation.png"))
args = parser.parse_args()

if args.paired_rasters is None:
    # Each array is an independent segmentation of the same 24 × 36 YX grid.
    first = np.zeros((24, 36), dtype=np.uint16)
    first[2:10, 2:12] = 10
    first[11:21, 12:22] = 40

    second = np.zeros_like(first)
    second[3:11, 3:13] = 101   # Substantial overlap with primary 10.
    second[14:23, 19:29] = 102  # Trim only the part shared with primary 40.
    second[1:4, 26:30] = 103   # Disjoint detection.

    third = np.zeros_like(first)
    third[16:22, 23:28] = 102  # Contained in the retained pixels of secondary 102.
    third[7:9, 30:34] = 101   # Independent detection with a reused external ID.

    labels = [first, second, third]
    names = ["Primary", "Secondary", "Third"]
else:
    # The paired archive uses the same native teaching frame for both arrays.
    with np.load(args.paired_rasters, allow_pickle=False) as data:
        labels = [data["Cellpose-SAM_usual"], data["StarDist2D_usual"]]
    names = ["Cellpose-SAM", "StarDist2D"]
    print("Paired prediction input", args.paired_rasters)

threshold = 0.5
combined, report = combine_segmentations(
    labels, method="complementary", overlap_threshold=threshold,
)
print("Combination method", report["method"])
print("Relative overlap threshold", report["overlap_threshold"])
print("Retained instances", report["instance_count"])
print("Fits qlivecell label capacity", report["fits_qlivecell_label_capacity"])
for name, instances in zip(names, report["sources"]):
    counts = {}
    for record in instances.values():
        decision = record["decision"]
        counts[decision] = counts.get(decision, 0) + 1
    print(name, counts)
if args.paired_rasters is None:
    pprint(report, sort_dicts=False)

# Color the original secondary pixels by decision. In the combined raster,
# color each positive output ID by its original source. Shared pixels keep
# the color of the retained source that already owns them.
decision_codes = {
    "accepted_unchanged": 1,
    "accepted_trimmed": 2,
    "rejected_high_overlap": 3,
    "rejected_empty": 3,
}
secondary_status = np.zeros(labels[1].shape, dtype=np.uint8)
for label, record in report["sources"][1].items():
    secondary_status[labels[1] == label] = decision_codes[record["decision"]]

source_codes = np.zeros(report["instance_count"] + 1, dtype=np.uint8)
for source, records in enumerate(report["sources"], start=1):
    for record in records.values():
        if record["output_id"] is not None:
            source_codes[record["output_id"]] = source

source_colors = ["#20232a", "#55a8db", "#e7a43a", "#80b991"]
status_colors = ["#20232a", "#80b991", "#e7a43a", "#dc7070"]
panels = len(labels) + 2
fig, axes = plt.subplots(1, panels, figsize=(3.15 * panels, 4.1), layout="constrained")
for i, (name, raster) in enumerate(zip(names, labels)):
    axes[i].imshow(np.where(raster != 0, i + 1, 0),
                   cmap=ListedColormap(source_colors), vmin=0, vmax=3, interpolation="nearest")
    axes[i].set_title(name + " input")
axes[-2].imshow(secondary_status, cmap=ListedColormap(status_colors),
                vmin=0, vmax=3, interpolation="nearest")
axes[-2].set_title("Secondary decisions")
fig.legend(handles=[
    Patch(color=status_colors[1], label="Unchanged"),
    Patch(color=status_colors[2], label="Trimmed"),
    Patch(color=status_colors[3], label="Rejected"),
], loc="outside lower center", ncol=3, fontsize=9)
axes[-1].imshow(source_codes[combined], cmap=ListedColormap(source_colors),
                vmin=0, vmax=3, interpolation="nearest")
axes[-1].set_title(f"Combined · {report['instance_count']} instances")
# Mark boundaries between touching positive labels of the same display color.
for ax, raster in zip(axes, [*labels, labels[1], combined]):
    borders = np.zeros(raster.shape, dtype=bool)
    borders[:, 1:] |= (raster[:, 1:] != raster[:, :-1]) & (raster[:, 1:] > 0) & (raster[:, :-1] > 0)
    borders[1:, :] |= (raster[1:, :] != raster[:-1, :]) & (raster[1:, :] > 0) & (raster[:-1, :] > 0)
    ax.imshow(np.ma.masked_where(~borders, borders), cmap=ListedColormap(["#15232d"]),
              interpolation="nearest", alpha=0.85)
    ax.set_xlabel("X (pixels)")
axes[0].set_ylabel("Y (pixels)")
fig.suptitle(f"Priority follows input order · Relative overlap threshold {threshold:.2f}")
fig.savefig(args.output, dpi=160)
plt.show()
