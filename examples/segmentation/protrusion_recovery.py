"""Show shortest native-grid bridges on controlled YX and ZYX masks."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from qlivecell import recover_protrusions


def phantom(shape, spacing):
    """Sample an eroded body, two branches and an extinct detached component."""
    indices = np.ogrid[tuple(slice(n) for n in shape)]
    y, x = indices[-2:]
    cy, cx = 13, 14
    cz = 4 if len(shape) == 3 else 0
    z = (indices[0] - cz) * spacing[0] if len(shape) == 3 else 0.
    core = ((y - cy) / 4.5)**2 + ((x - cx) / 5.)**2 + (z / 3.4)**2 <= 1.
    original = ((y - cy) / 6.5)**2 + ((x - cx) / 7.5)**2 + (z / 4.4)**2 <= 1.

    # Start the right branch one plane above the center in the volume.
    branch_plane = indices[0] == cz + 1 if len(shape) == 3 else True
    right = branch_plane & (y == cy) & (x >= 17) & (x < 37)
    left = branch_plane & (y == cy) & (x >= 2) & (x <= 11)
    detached = branch_plane & (y >= cy + 8) & (y < cy + 10) & (x >= 26) & (x < 29)
    original |= right | left | detached
    start = 22 if len(shape) == 3 else 23
    candidates = (right & (x >= start)) | (left & (x <= 3)) | detached
    return original, core, candidates


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--max-bridge-length-um", type=float, default=2.8)
parser.add_argument("--output", type=Path, default=Path("protrusion_recovery.png"))
args = parser.parse_args()
scenes = [((27, 44), (.6, .6), "2D YX"),
          ((9, 27, 44), (1.8, .6, .65), "Anisotropic 3D")]
panels = []
for shape, spacing, name in scenes:
    original, core, candidates = phantom(shape, spacing)
    recovered, report = recover_protrusions(
        original, core, candidates, spacing=spacing, max_bridge_length=args.max_bridge_length_um,
    )
    accepted = candidates & recovered
    unsuccessful = candidates & ~recovered
    connectors = recovered & ~candidates & ~core
    print(f"{name}: {report['added_candidate_size']} candidate sites and "
          f"{report['added_connector_size']} connector sites restored.")
    for row in report["components"]:
        distance = row["connection_distance"]
        length = f"{distance:.2f} µm" if distance is not None else "no path"
        print(f"  Component {row['label']}: {row['candidate_size']} sites, {length}, "
              f"{'accepted' if row['accepted'] else row['reason']}.")
    arrays = (original, core, candidates, recovered, accepted, unsuccessful, connectors)
    if original.ndim == 2:
        panels.append(("2D YX", "Y", spacing, arrays))
    else:
        z, y = 5, 13
        panels.append((f"3D YX · z={z}", "Y", spacing[1:], [a[z] for a in arrays]))
        panels.append((f"3D XZ · y={y}", "Z", (spacing[0], spacing[2]), [a[:, y] for a in arrays]))

light_gray, dark_gray, purple = "#e3e7e9", "#64748b", "#9d75b6"
green, orange, red = "#379769", "#e7893c", "#b74756"
palette = ListedColormap(["#ffffff", light_gray, dark_gray, purple, green, orange, red])
titles = ["Original mask", "Contracted core", "Identified candidates",
          "Selected bridges and decisions", "Recovered mask"]
fig, axes = plt.subplots(len(panels), len(titles), figsize=(15.4, 8.3), layout="constrained")
for row, (name, vertical, spacing, arrays) in enumerate(panels):
    original, core, candidates, recovered, accepted, unsuccessful, connectors = arrays
    ny, nx = original.shape
    extent = (0., nx * spacing[1], 0., ny * spacing[0])
    original_view = original.astype(np.uint8)
    core_view = original_view.copy()
    core_view[core] = 2
    candidate_view = original_view.copy()
    candidate_view[candidates] = 3
    decision_view = core_view.copy()
    decision_view[accepted] = 4
    decision_view[connectors] = 5
    decision_view[unsuccessful] = 6
    recovered_view = np.zeros_like(original_view)
    recovered_view[recovered] = 2
    for ax, image in zip(axes[row], [original_view, core_view, candidate_view, decision_view, recovered_view]):
        ax.imshow(image, cmap=palette, vmin=0, vmax=6, extent=extent,
                  origin="lower", interpolation="nearest")
        ax.set_xlabel("X (µm)")
        ax.tick_params(labelsize=8)
    axes[row, 0].set_ylabel(f"{name}\n{vertical} (µm)")
for ax, title in zip(axes[0], titles):
    ax.set_title(title, fontsize=11)

fig.suptitle(f"Native-grid protrusion recovery · maximum bridge {args.max_bridge_length_um:g} µm")
fig.legend(handles=[Patch(facecolor=light_gray, label="Original foreground"),
                    Patch(facecolor=dark_gray, label="Core or final foreground"),
                    Patch(facecolor=purple, label="Identified candidate"),
                    Patch(facecolor=green, label="Accepted candidate"),
                    Patch(facecolor=orange, label="Additional connector"),
                    Patch(facecolor=red, label="Unsuccessful candidate")],
           loc="outside lower center", ncols=3, fontsize=9)
fig.savefig(args.output, dpi=155)
plt.show()
