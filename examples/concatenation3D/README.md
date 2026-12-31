# Visual cross-Z association and correction

Open any notebook in a Python Jupyter kernel with qlivecell and Matplotlib available. Start from a fresh kernel. The examples generate and reconstruct small native 3D tissues in memory. The weighted-centroid microscopy panel has an additional local data requirement described below.

| User-facing method | Notebook | What to inspect |
| --- | --- | --- |
| Weighted centroids | [Weighted centroid association](association/weighted_centroid.ipynb) | How fluorescence moves a centroid, how two sections can compete for one preceding section, and how a tight physical cutoff can split one cell. |
| Geometric centroids | [Geometric centroid association](association/geometric_centroid.ipynb) | How mask geometry determines the links when the fluorescent focus shifts, using the same tissue and competing sections. |
| Reciprocal overlap | [Reciprocal overlap](association/reciprocal_overlap.ipynb) | How IoU and smaller-mask overlap score a contained cap, how reciprocal matching handles competition and ties, and how the resulting native identities differ. |
| Hybrid Hungarian | [Hybrid Hungarian](association/hybrid_hungarian.ipynb) | How lateral distance and projected Dice contribute to the score, how joint assignment handles competition, and where valley correction changes the result. |
| Valley correction | [Valley correction](correction/valley_correction.ipynb) | A single walkthrough of the two detector decisions, both whole-section removals, three associations, and final filtering. The notebook compares pass counts and shows how `barrier_section_policy="closest"` can restore a removed cap before minimum-plane filtering. |

[Associate external sections](associate_external_sections.ipynb) shows the standalone API on a native ZYX label raster produced outside qlivecell, with optional fluorescence and a map from external detections to stored IDs.

## Synthetic tissues

The shared [teaching helper](tissue_demo.py) places five fixed cell agents on a 1.6 × 0.8 × 0.8 µm ZYX grid using qlivecell's `add_ellipsoid_safe()` raster placement utility. Agent positions, radii and tilt specify spheres or ellipsoids. A broad intracellular signal, an off-center fluorescent focus and blur supply the intensity image. The association scene also includes seeded detector noise. The known volumes are cut into independently numbered plane-local masks. qlivecell receives those masks and the native image. The known volumes are used for the teaching views and display colors. The positions are intentionally chosen for clear static teaching examples.

The plotted planes locate the relevant cells in the original 3D tissue. The geometric and weighted examples use the same tissue and physical axes. In a trusted Jupyter frontend the association notebooks' embedded Matplotlib players offer a rotatable view of the reconstructed tissue.

## Microscopy fixture

The weighted-centroid notebook's final microscopy panel expects a local
`data/zebrafish_sections.npz` beside this guide. A fresh source checkout
contains the synthetic notebooks and the stored microscopy figure. To
rerun that final cell, provide the local teaching fixture with fields
`image`, `sections` and `spacing`. For the original panel these are the
native NIS3D v1 Zebrafish_2 fluorescence and a plane-local label raster
derived from the annotations. Use original half-open indices Z 96:106,
Y 142:190 and X 142:190, and spacing (1, 1, 1) µm in ZYX order. Keep zero
as background and interpret positive labels independently per section.
The preceding synthetic cells and the other notebooks run without the
microscopy fixture. [NIS3D v1, Zenodo](https://zenodo.org/records/11456029) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
