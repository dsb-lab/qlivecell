# Visual cross-Z association and correction

Open any notebook in a Python Jupyter kernel with qlivecell and Matplotlib available. Run all cells from a fresh kernel. The examples generate and reconstruct small native 3D tissues in memory without model checkpoints or a separate visualization dependency.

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

[Data file](data/zebrafish_sections.npz) contains `image`, `sections`, and `spacing`. The image is a native fluorescence crop from NIS3D v1, Zebrafish_2. The section labels were derived from the annotations and are local to each plane. The crop uses original half-open indices Z 96:106, Y 142:190, X 142:190 at 1 µm ZYX spacing. The inputs were cropped and section IDs organized plane by plane. The notebook uses the native images and prepared sections directly. The crop and labels are provided for descriptive teaching. Source and licence credit to Wei Zheng and the NIS3D authors. [NIS3D v1, Zenodo](https://zenodo.org/records/11456029) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Adding a method

Include one visual notebook per user-facing cross-Z association or correction method under `association/` or `correction/`. Explain its internal steps together. Use the production implementation for numerical results, show relevant calibration and intermediate decisions, and retain representative controls, final native identities and fresh-kernel outputs with the candidate.
