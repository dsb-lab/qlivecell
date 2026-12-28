"""Refine synthetic native ZYX instances with physical border QC."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from qlivecell import refine_segmentation_to_reference


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path("volume_refinement.png"))
args = parser.parse_args()

spacing = (1.5, .5, .75)
target = np.zeros((11, 51, 65), dtype=np.uint64)
reference = np.zeros_like(target)

# A thick target contracts toward a smaller reference. Both are sampled on
# the same synthetic native grid with calibrated Z, Y and X distances.
target[1:10, 6:24, 6:24] = 10
target[5, 14, 24:29] = 10
reference[2:9, 9:21, 8:22] = 101
target[3:8, 33:42, 6:16] = 20

target[2:9, 8:23, 35:56] = 30
reference[2:9, 8:23, 35:45] = 103
reference[2:9, 8:23, 46:56] = 104

target[2:10, -8:, 26:41] = 40
reference[2:10, -7:, 27:40] = 105

# Axial contact is diagnostic here; the Z margin is explicitly disabled.
target[:7, 33:42, 49:60] = 50
reference[:7, 33:42, 49:60] = 106

options = dict(voxel_spacing_um=spacing, max_erosion_um=3.,
               boundary_tolerance_um=.6, border_margin_um=(None, 1., 1.))
keep, keep_report = refine_segmentation_to_reference(
    target, reference, **options, overlap_threshold=.5, on_failure="keep",
)
reject, reject_report = refine_segmentation_to_reference(
    target, reference, **options, overlap_threshold=.5, on_failure="reject",
)
explicit, explicit_report = refine_segmentation_to_reference(
    target, reference, **options, pairs={10: 101, 30: 103, 40: 105, 50: 106}, on_failure="reject",
)

print("| Target | Auto reference | Radius (µm) | Auto keep | Auto reject | Explicit reject |")
print("| ---: | ---: | ---: | --- | --- | --- |")
for label, item in keep_report["instances"].items():
    contraction = item["contraction"]
    radius = f"{contraction['selected_radius_um']:.3g}" if contraction is not None else "—"
    auto = reject_report["instances"][label]
    given = explicit_report["instances"][label]
    print(f"| {label} | {item['reference_id']} | {radius} | {item['decision']} "
          f"({item['final_size']} voxels) | {auto['decision']} | "
          f"{given['decision']} (reference {given['reference_id']}) |")
print(f"Lateral border rejection for target 40: {keep_report['instances'][40]['failed_criteria']}")
print(f"Target 50 contacts axial border: {keep_report['instances'][50]['qc']['target_touches_border_axes'][0]}")

fig, axes = plt.subplots(3, 5, figsize=(16, 8.5), layout="constrained",
                         gridspec_kw={"height_ratios": [1.15, 1., .9]})
palette = ListedColormap(["#20232a", *plt.colormaps["tab20"].colors])
target_ids = np.unique(target[target != 0])
reference_ids = np.unique(reference[reference != 0])
for column, (volume, ids, title) in enumerate(zip(
    (target, reference, keep, reject, explicit),
    (target_ids, reference_ids, target_ids, target_ids, target_ids),
    ("Original target", "Reference", "Automatic · keep", "Automatic · reject", "Explicit · reject"),
)):
    for row, (plane, step, axis) in enumerate((
        (volume[5], spacing[1], "Y"),
        (volume[:, 14], spacing[0], "Z"),
    )):
        ax = axes[row, column]
        display = np.zeros(plane.shape, dtype=np.uint8)
        foreground = plane > 0
        display[foreground] = np.searchsorted(ids, plane[foreground]) + 1
        height, width = plane.shape
        ax.imshow(display, origin="lower", extent=(0, width*spacing[2], 0, height*step),
                  cmap=palette, vmin=0, vmax=20, interpolation="nearest")
        ax.set_xlabel("X (µm)")
        if column == 0:
            ax.set_ylabel(f"{axis} (µm)")
        else:
            ax.tick_params(labelleft=False)
        if row == 0:
            ax.set_title(title)
        for label in ids:
            y, x = np.where(plane == label)
            if y.size:
                ax.text((x.mean()+.5)*spacing[2], (y.mean()+.5)*step, str(label), color="white",
                        ha="center", va="center", fontsize=8,
                        bbox=dict(facecolor="black", edgecolor="none", alpha=.55, pad=1))

spec = axes[2, 0].get_subplotspec().get_gridspec()
for ax in axes[2]:
    ax.remove()
curve = fig.add_subplot(spec[2, :])
proposal = keep_report["instances"][10]["contraction"]
curve.step(proposal["radii_um"], proposal["boundary_recall"], where="post", label="Target 10 → reference 101")
curve.axvline(proposal["selected_radius_um"], color="tab:green",
              label=f"Selected {proposal['selected_radius_um']:.4g} µm")
curve.set(xlabel="Erosion radius (µm)", ylabel="Directional face recall", ylim=(-.03, 1.03))
curve.legend()
fig.suptitle("Native volumetric instance refinement · synthetic ZYX grid")
fig.savefig(args.output, dpi=155)
plt.show()
