"""Show instance recovery QC in native YX and anisotropic ZYX."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from qlivecell import detect_protrusions, refine_segmentation_to_reference


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path("reference_protrusion_recovery.png"))
args = parser.parse_args()
panels = []
for ndim in (2, 3):
    shape = (26, 45) if ndim == 2 else (11, 26, 45)
    target = np.zeros(shape, dtype=np.uint16)
    reference = np.zeros_like(target)
    # The long strip belongs to the target, but overlaps a different reference ID.
    if ndim == 2:
        body = (slice(6, 17), slice(5, 14))
        assigned = (slice(8, 15), slice(7, 12))
        foreign = (slice(10, 12), slice(14, 41))
        spacing, units = (1., 1.), "px"
        contraction = dict(max_erosion_px=6, boundary_tolerance_px=1.)
        ceiling, clearance = 4.2, 3.
    else:
        body = (slice(2, 9), slice(6, 17), slice(5, 14))
        assigned = (slice(3, 8), slice(8, 15), slice(7, 12))
        foreign = (slice(4, 7), slice(10, 12), slice(14, 41))
        spacing, units = (1.5, .75, .75), "um"
        contraction = dict(voxel_spacing_um=spacing, max_erosion_um=3., boundary_tolerance_um=.6)
        ceiling, clearance = 3.1, 2.25
    target[body] = target[foreign] = 10
    reference[assigned], reference[foreign] = 20, 21
    qc = dict(pairs={10: 20}, min_reference_coverage=.5, min_boundary_recall=.25,
              min_overlap_purity=.8, on_failure="reject")
    recovery = {f"max_radius_{units}": ceiling, f"min_body_distance_{units}": clearance,
                f"max_bridge_length_{units}": 2.8}

    core, _ = refine_segmentation_to_reference(target, reference, **contraction, **qc)
    reject, _ = refine_segmentation_to_reference(
        target, reference, **contraction, **qc,
        protrusion_recovery_args={**recovery, "on_failure": "reject"},
    )
    keep, report = refine_segmentation_to_reference(
        target, reference, **contraction, **qc,
        protrusion_recovery_args={**recovery, "on_failure": "keep"},
    )
    candidate, _ = detect_protrusions(target == 10, reference == 20, spacing=spacing,
                                      max_radius=ceiling, min_body_distance=clearance)
    item = report["instances"][10]
    proposal = item["protrusion_recovery"]
    print(f"{ndim}D: purity {item['qc']['overlap_purity']:.3f} → "
          f"{proposal['proposed_qc']['overlap_purity']:.3f}. "
          f"Boundary recall {item['qc']['boundary_recall']:.3f} → "
          f"{proposal['proposed_qc']['boundary_recall']:.3f}.")
    print(f"  Reject writes {np.count_nonzero(reject)} sites. Keep writes {item['final_size']} sites.")
    print(f"  Failed proposal criteria: {', '.join(proposal['failed_criteria'])}.")

    arrays = [target > 0, reference, core > 0, candidate, reject > 0, keep > 0]
    if ndim == 2:
        panels.append(("2D YX", "Y", "px", spacing, arrays))
    else:
        panels.append(("3D YX · z=4", "Y", "µm", spacing[1:], [a[4] for a in arrays]))
        panels.append(("3D XZ · y=10", "Z", "µm", (spacing[0], spacing[2]), [a[:, 10] for a in arrays]))

colors = ["white", "#e3e7e9", "#64748b", "#9d75b6", "#379769", "#e7893c", "#274e9b", "#b74756"]
palette = ListedColormap(colors)
titles = ["Original target", "Reference IDs", "Contracted", "Candidates", "Recovery proposal",
          "Final · reject", "Final · keep"]
fig, axes = plt.subplots(len(panels), len(titles), figsize=(17.2, 7.5), layout="constrained")
for row, (name, axis, units, spacing, arrays) in enumerate(panels):
    target, reference, core, candidates, reject, keep = arrays
    ny, nx = target.shape
    extent = (0., nx * spacing[1], 0., ny * spacing[0])
    original_view = target.astype(np.uint8)
    reference_view = np.zeros_like(original_view)
    reference_view[reference == 20] = 6
    reference_view[reference == 21] = 7
    core_view = original_view.copy()
    core_view[core] = 2
    candidate_view = original_view.copy()
    candidate_view[candidates] = 3
    proposal_view = core_view.copy()
    proposal_view[keep & ~core & candidates] = 4
    proposal_view[keep & ~core & ~candidates] = 5
    images = [original_view, reference_view, core_view, candidate_view, proposal_view,
              reject.astype(np.uint8) * 2, keep.astype(np.uint8) * 2]
    for ax, image in zip(axes[row], images):
        ax.imshow(image, cmap=palette, vmin=0, vmax=len(colors) - 1, extent=extent,
                  origin="lower", interpolation="nearest")
        ax.set_xlabel(f"X ({units})")
        ax.tick_params(labelsize=8)
    axes[row, 0].set_ylabel(f"{name}\n{axis} ({units})")
for ax, title in zip(axes[0], titles):
    ax.set_title(title, fontsize=11)
fig.suptitle("Post-recovery QC · reference overlap purity threshold 0.80")
legend = [("Target context", 1), ("Retained core or final foreground", 2),
          ("Identified candidate", 3), ("Restored candidate", 4), ("Additional connector", 5),
          ("Assigned reference ID", 6), ("Other reference ID", 7)]
fig.legend(handles=[Patch(facecolor=colors[index], label=label) for label, index in legend],
           loc="outside lower center", ncols=4, fontsize=9)
fig.savefig(args.output, dpi=155)
plt.show()
