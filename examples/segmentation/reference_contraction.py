"""Show reference-guided contraction on planted masks or one saved native pair."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from qlivecell import contract_mask_to_reference


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("paired_masks", nargs="?", type=Path,
                    help="NPZ with aligned Boolean target and reference arrays")
parser.add_argument("--max-erosion-px", type=int, required=True)
parser.add_argument("--boundary-tolerance-px", type=float, required=True)
parser.add_argument("--output", type=Path, default=Path("reference_contraction.png"))
args = parser.parse_args()

image = None
origin = (0, 0)
if args.paired_masks is None:
    target = np.zeros((90, 112), dtype=bool)
    target[18:72, 16:68] = True
    target[45, 68:97] = True
    reference = np.zeros_like(target)
    reference[21:69, 19:65] = True

    # Appending a thin branch to the reference body leaves every reference
    # boundary pixel within one pixel of the resulting inner boundary.
    branch = np.zeros_like(target)
    branch[45, 65:97] = True
    for name, mask in [("Reference body", reference), ("Reference body plus branch", reference | branch)]:
        _, comparison = contract_mask_to_reference(
            mask, reference, max_erosion_px=0, boundary_tolerance_px=1.,
        )
        print(f"{name} · radius zero boundary recall {comparison['selected_score']:.3f}")
else:
    with np.load(args.paired_masks, allow_pickle=False) as data:
        target = data["target"]
        reference = data["reference"]
        if "image" in data:
            image = data["image"]
        if "yx_origin" in data:
            origin = data["yx_origin"]

contracted, report = contract_mask_to_reference(
    target, reference, max_erosion_px=args.max_erosion_px,
    boundary_tolerance_px=args.boundary_tolerance_px,
)
removed = target & ~contracted
print(f"Selected radius {report['selected_radius_px']} px")
print(f"Reference boundary recall {report['selected_score']:.6f}")
print(f"Original {report['target_size']} px, retained {report['contracted_size']} px, "
      f"removed {report['removed_size']} px")

fig, axes = plt.subplots(1, 5, figsize=(15, 3.8), layout="constrained")
y0, x0 = origin
height, width = target.shape
for ax, mask, title, color in zip(
    axes[:4], [target, reference, contracted, removed],
    ["Original target", "Reference", "Contracted target", "Removed target pixels"],
    ["cyan", "orange", "lime", "magenta"],
):
    if image is None:
        ax.imshow(mask, cmap="gray", interpolation="nearest", vmin=0, vmax=1)
    else:
        ax.imshow(image, cmap="gray", interpolation="nearest")
        ax.imshow(np.ma.masked_where(~mask, mask), cmap=ListedColormap([color]),
                  interpolation="nearest", alpha=.55, vmin=0, vmax=1)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(f"X (px), origin {x0}")
    ax.set_ylabel(f"Y (px), origin {y0}")
    ax.set(xlim=(-.5, width-.5), ylim=(height-.5, -.5))

axes[4].plot(report["radii_px"], report["boundary_recall"], "o-", color="tab:blue", markersize=3)
axes[4].axvline(report["selected_radius_px"], color="tab:green", label="Selected")
axes[4].set(xlabel="Contraction radius (px)", ylabel="Reference boundary recall", ylim=(-.03, 1.03))
axes[4].legend()
fig.suptitle("Reference-guided mask contraction")
fig.savefig(args.output, dpi=160)
plt.show()
