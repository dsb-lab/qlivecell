"""Contract an aligned synthetic native volume using calibrated face recall."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from qlivecell import contract_volume_to_reference


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--max-erosion-um", type=float, default=3.)
parser.add_argument("--boundary-tolerance-um", type=float, default=.6)
parser.add_argument("--output", type=Path, default=Path("volume_contraction.png"))
args = parser.parse_args()

# Sample a tilted ellipsoid and thin extension directly on the native ZYX grid.
spacing = (1.5, .45, .6)
shape = (15, 41, 47)
coordinates = [(np.arange(size) - (size - 1) / 2) * step for size, step in zip(shape, spacing)]
z, y, x = np.meshgrid(*coordinates, indexing="ij", sparse=True)
length = .8 * x + .6 * z
height = .8 * z - .6 * x
reference = (length / 7)**2 + (y / 4.5)**2 + (height / 3.8)**2 <= 1
target = ndi.distance_transform_edt(~reference, sampling=spacing) <= 1.4
target |= (x > 4.5) & (x <= 11) & ((z - 1.5)**2 + y*y <= .55**2)

contracted, report = contract_volume_to_reference(
    target, reference, voxel_spacing_um=spacing,
    max_erosion_um=args.max_erosion_um, boundary_tolerance_um=args.boundary_tolerance_um,
)
print(f"Selected radius {report['selected_radius_um']:.6g} µm")
print(f"Directional face recall {report['selected_score']:.6f}")
print(f"Native voxels {report['target_size']} → {report['contracted_size']} "
      f"with {report['removed_size']} removed")
print(f"26-connected components {report['target_components']} → {report['contracted_components']}")
print(f"{report['distinct_geometries']} distinct contraction geometries")
print(f"Maximum at cap {report['maximum_at_limit']}")

fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout="constrained",
                         gridspec_kw={"height_ratios": [1., 1., .85]})
for column, (mask, title) in enumerate(zip(
    [target, reference, contracted], ["Original target", "Reference", "Contracted target"],
)):
    for row, (section, step, axis) in enumerate([
        (mask[shape[0]//2 + 1], spacing[1], "Y"),
        (mask[:, shape[1]//2], spacing[0], "Z"),
    ]):
        ax = axes[row, column]
        sy, sx = section.shape
        ax.imshow(section, cmap="gray", interpolation="nearest", origin="lower",
                  extent=(0, sx*spacing[2], 0, sy*step), vmin=0, vmax=1)
        ax.set(xlabel="X (µm)", ylabel=f"{axis} (µm)")
        if row == 0:
            ax.set_title(title)

grid = axes[2, 0].get_subplotspec().get_gridspec()
for ax in axes[2]:
    ax.remove()
curve = fig.add_subplot(grid[2, :])
curve.step(report["radii_um"], report["boundary_recall"], where="post", color="tab:blue")
curve.axvline(report["selected_radius_um"], color="tab:green",
              label=f"Selected {report['selected_radius_um']:.4g} µm")
curve.plot(report["selected_radius_um"], report["selected_score"], "o", color="tab:green")
curve.set(xlabel="Erosion radius (µm)", ylabel="Directional face recall", ylim=(-.025, 1.025))
curve.legend()
fig.suptitle(f"Reference-guided contraction · ZYX spacing {spacing} µm")
fig.savefig(args.output, dpi=160)
plt.show()
