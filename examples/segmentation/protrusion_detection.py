"""Identify protrusion candidates on synthetic native YX and ZYX masks."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy import ndimage as ndi

from qlivecell import compute_local_thickness, detect_protrusions


def phantom(spacing, shape, imperfect_reference):
    """Sample a body, a genuine thin branch and a thin false branch."""
    coordinates = np.ogrid[tuple(slice(n) for n in shape)]
    coordinates = [(axis - (size - 1) / 2) * step
                   for axis, size, step in zip(coordinates, shape, spacing)]
    y, x = coordinates[-2:]
    z = coordinates[0] if len(shape) == 3 else 0.
    body = (z / 4.1)**2 + (y / 5.6)**2 + (x / 6.8)**2 <= 1.
    branch = (x > 5.5) & (x <= 16.8) & (y*y + z*z <= .65**2) & ~body
    false = (x < -5.5) & (x >= -16.8) & (y*y + z*z <= .65**2) & ~body
    if len(shape) == 3:
        wider = (x >= 4.) & (x <= 14.4) & ((y - .38*x)**2 + z*z <= 1.38**2)
        branch |= wider & ~body
    original = (ndi.distance_transform_edt(~body, sampling=spacing) <= 1.2) | branch | false
    reference = body.copy()
    if imperfect_reference:
        reference = ndi.distance_transform_edt(body, sampling=spacing) >= .9
    return original, reference, body, branch, false


def outline(ax, mask, extent, color, linestyle="-"):
    if mask.any() and not mask.all():
        ny, nx = mask.shape
        y = (np.arange(ny) + .5) * extent[3] / ny
        x = (np.arange(nx) + .5) * extent[1] / nx
        ax.contour(x, y, mask, [.5], colors=[color], linewidths=1., linestyles=linestyle)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--max-radius-um", type=float, default=1.5)
parser.add_argument("--min-body-distance-um", type=float, default=1.4)
parser.add_argument("--output", type=Path, default=Path("protrusion_detection.png"))
args = parser.parse_args()

plane_spacing = (.6, .6)
volume_spacing = (1.8, .6, .9)
plane = phantom(plane_spacing, (45, 69), False)
volume = phantom(volume_spacing, (13, 45, 47), True)
scenes = [("YX", plane_spacing, plane), ("Anisotropic ZYX", volume_spacing, volume)]

panels = []
sensitivity = []
ceilings = (.9, 1.5, 2.1, 2.7)
clearances = (None, 0., 1.4, 2.8)
for name, spacing, (original, reference, body, branch, false) in scenes:
    candidates, report = detect_protrusions(original, reference, spacing=spacing,
                                             max_radius=args.max_radius_um,
                                             min_body_distance=args.min_body_distance_um)
    thickness = compute_local_thickness(original, spacing=spacing)
    distance = ndi.distance_transform_edt(~reference, sampling=spacing)
    genuine = np.count_nonzero(candidates & branch)
    incorrect = np.count_nonzero(candidates & ~(body | branch))
    print(f"{name}: {report['candidate_size']} candidates, {genuine} genuine branch sites, "
          f"{incorrect} sites outside truth, {np.count_nonzero(candidates & body)} body sites.")
    arrays = (original, reference, body, branch, false, candidates, thickness, distance)
    if original.ndim == 2:
        panels.append(("2D · YX", "Y", spacing, arrays))
    else:
        z = original.shape[0] // 2
        y = original.shape[1] // 2
        panels.append(("Anisotropic volume · YX", "Y", spacing[1:], [a[z] for a in arrays]))
        panels.append(("Anisotropic volume · XZ", "Z", (spacing[0], spacing[2]), [a[:, y] for a in arrays]))

    counts = np.zeros((len(ceilings), len(clearances)), dtype=int)
    true = np.zeros_like(counts)
    for i, radius in enumerate(ceilings):
        for j, clearance in enumerate(clearances):
            selected, details = detect_protrusions(original, reference, spacing=spacing,
                                                   max_radius=radius, min_body_distance=clearance)
            counts[i, j] = details["candidate_size"]
            true[i, j] = np.count_nonzero(selected & branch)
    sensitivity.append((name, counts, true))

fig = plt.figure(figsize=(15.4, 10.1), layout="constrained")
grid = fig.add_gridspec(4, 10, height_ratios=(1., 1., 1., 1.12))
body_color, true_color, false_color, ref_color = "#9c6aae", "#379769", "#e7893c", "#274e9b"
palette = ListedColormap(["#ffffff", "#d9dde1", true_color, body_color, false_color])
for row, (title, vertical, spacing, arrays) in enumerate(panels):
    original, reference, body, branch, false, candidates, thickness, distance = arrays
    ny, nx = original.shape
    extent = (0., nx * spacing[1], 0., ny * spacing[0])
    display = dict(origin="lower", extent=extent, interpolation="nearest")
    axes = [fig.add_subplot(grid[row, 2*j:2*j+2]) for j in range(5)]
    axes[0].imshow(original, cmap="gray_r", **display)
    outline(axes[0], reference, extent, ref_color)
    axes[0].set_title(title)
    axes[0].set_ylabel(f"{vertical} (µm)")
    thickness_image = axes[1].imshow(np.where(original, thickness, np.nan),
                                     cmap="viridis", vmin=0, **display)
    distance_image = axes[2].imshow(np.where(original, distance, np.nan),
                                    cmap="magma", vmin=0, **display)
    fig.colorbar(thickness_image, ax=axes[1], orientation="horizontal", shrink=.85, label="Radius (µm)")
    fig.colorbar(distance_image, ax=axes[2], orientation="horizontal", shrink=.85, label="Distance (µm)")
    axes[1].set_title("Exact local thickness")
    axes[2].set_title("Distance to reference")
    axes[3].imshow(candidates, cmap="gray_r", **display)
    outline(axes[3], reference, extent, ref_color)
    axes[3].set_title("Candidate mask")
    category = original.astype(np.uint8)
    category[candidates & branch] = 2
    category[candidates & body] = 3
    category[candidates & ~(body | branch)] = 4
    axes[4].imshow(category, cmap=palette, vmin=0, vmax=4, **display)
    outline(axes[4], branch, extent, true_color)
    outline(axes[4], false, extent, false_color, "--")
    axes[4].set_title("Candidates vs. truth")
    for ax in axes:
        ax.tick_params(labelsize=8)
        ax.set_xlabel("X (µm)")

for column, (name, counts, true) in enumerate(sensitivity):
    ax = fig.add_subplot(grid[3, column*5:(column+1)*5])
    precision = np.divide(true, counts, out=np.full(counts.shape, np.nan), where=counts>0)
    ax.imshow(precision, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, j in np.ndindex(counts.shape):
        color = "white" if precision[i, j] > .65 else "#222222"
        ax.text(j, i, f"{true[i,j]}/{counts[i,j]}", ha="center", va="center", color=color)
    ax.set_xticks(range(len(clearances)), ["Off", "Exterior", "1.4", "2.8"])
    ax.set_yticks(range(len(ceilings)), [f"{r:g}" for r in ceilings])
    ax.set(xlabel="Minimum body distance (µm)", ylabel="Local radius ceiling (µm)",
           title=f"{name} · genuine branch sites / all candidates")

fig.legend(handles=[Line2D([], [], color=ref_color, label="Reference boundary"),
                    Line2D([], [], color=true_color, label="Genuine branch outline"),
                    Line2D([], [], color=false_color, ls="--", label="False branch outline"),
                    Patch(facecolor=true_color, label="Genuine candidate"),
                    Patch(facecolor=body_color, label="True body selected"),
                    Patch(facecolor=false_color, label="Outside truth selected")],
           loc="outside lower center", ncols=3, fontsize=9)
clearance_label = (f"clearance ≥{args.min_body_distance_um:g} µm"
                   if args.min_body_distance_um else "exterior foreground")
fig.suptitle(f"Exact protrusion candidates · radius <{args.max_radius_um:g} µm · {clearance_label}")
fig.savefig(args.output, dpi=155)
plt.show()
