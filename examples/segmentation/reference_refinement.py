"""Show keep and reject policies for reference-guided instance refinement."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from qlivecell import refine_segmentation_to_reference


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("paired_rasters", nargs="?", type=Path,
                    help="NPZ with aligned target/reference YX label rasters and optional image")
parser.add_argument("--output", type=Path, default=Path("reference_refinement.png"))
args = parser.parse_args()
image = None
if args.paired_rasters is None:
    target = np.zeros((74, 108), dtype=np.uint16)
    reference = np.zeros_like(target)
    target[7:27, 8:28] = 10
    target[17, 28:38] = 10
    reference[9:25, 10:26] = 101

    target[8:21, 49:62] = 20

    target[10:30, 78:98] = 30
    reference[12:28, 79:87] = 103
    reference[12:28, 89:97] = 104

    target[-14:, 9:27] = 40
    reference[-12:, 11:25] = 105

    target[48:63, 50:64] = 50
    reference[48:63, 50:64] = 106
    constraints = dict(max_erosion_px=6, boundary_tolerance_px=0, border_margin_px=0)
else:
    with np.load(args.paired_rasters, allow_pickle=False) as data:
        target = data["target"]
        reference = data["reference"]
        if "image" in data:
            image = data["image"]
    # Original microscopy QC settings, with reciprocal matching selected below.
    constraints = dict(max_erosion_px=15, boundary_tolerance_px=2, border_margin_px=2,
                       min_reference_coverage=.5, min_boundary_recall=.25, min_overlap_purity=.8)

keep, keep_report = refine_segmentation_to_reference(
    target, reference, overlap_threshold=.5, on_failure="keep", **constraints,
)
reject, reject_report = refine_segmentation_to_reference(
    target, reference, overlap_threshold=.5, on_failure="reject", **constraints,
)

print("| Target | Matched reference | Match | Radius (px) | Keep | Reject | Reasons |")
print("|---:|---:|---|---:|---|---|---|")
for key, item in sorted(keep_report["instances"].items()):
    other = reject_report["instances"][key]
    radius = item["contraction"]["selected_radius_px"] if item["contraction"] else "—"
    reference_id = item["reference_id"] if item["reference_id"] is not None else "—"
    reasons = ", ".join(item["reasons"])
    print(f"| {key} | {reference_id} | {item['matching_status']} | {radius} | "
          f"{item['decision']} ({item['final_size']} px) | "
          f"{other['decision']} ({other['final_size']} px) | {reasons} |")

fig, axes = plt.subplots(1, 4, figsize=(14, 4), layout="constrained")
target_ids = np.unique(target[target != 0])
reference_ids = np.unique(reference[reference != 0])
cmap = ListedColormap(["#20232a", *plt.colormaps["tab20"].colors])
for ax, raster, ids, title in zip(
    axes, (target, reference, keep, reject),
    (target_ids, reference_ids, target_ids, target_ids),
    ("Original target", "Reference", "Keep on failure", "Reject on failure"),
):
    display = np.zeros(target.shape, dtype=np.uint8)
    foreground = raster != 0
    display[foreground] = np.searchsorted(ids, raster[foreground]) % 20 + 1
    if image is None:
        ax.imshow(display, cmap=cmap, vmin=0, vmax=20, interpolation="nearest")
    else:
        ax.imshow(image, cmap="gray", interpolation="nearest")
        ax.imshow(np.ma.masked_equal(display, 0), cmap=cmap, vmin=0, vmax=20,
                  alpha=.6, interpolation="nearest")
    for label in ids:
        y, x = np.where(raster == label)
        if y.size:
            ax.text(x.mean(), y.mean(), str(label), ha="center", va="center", color="white",
                    fontsize=8, bbox=dict(facecolor="black", edgecolor="none", alpha=.55, pad=1))
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("X (px)")
    ax.set_ylabel("Y (px)")
fig.suptitle("Reference-guided instance refinement · relative overlap threshold 0.50")
fig.savefig(args.output, dpi=160)
plt.show()
