# Tiled segmentation examples

Choose native backend tiling for a model's own context windows, prediction
blending or stitching. Choose external qlivecell tiling to run independent
model calls on a fixed working-grid layout and reconcile tile-local labels.

| Notebook or guide | Example |
| --- | --- |
| [Native model tiling](native/README.md) | StarDist and Cellpose-SAM inputs, actual inference patch geometry and segmentation overlays |
| [Instance stitching](instance_stitching.ipynb) | Owner cores, halo context, shared-window IoU, successful identity links and ambiguity |
| [External 2D tiling](external_tiling_2D.ipynb) | Independent tiled predictions, stitched planes and final 3D identities |
| [External 3D tiling](external_tiling_3D.ipynb) | Full volumetric versus full-depth XY tiling on anisotropic native stacks |

The external notebooks use synthetic tissue and deterministic controls to
make the tile effects visible. For settings, supported backends and the
order of preprocessing, association and reconstruction, read the
[external tiling reference](../../docs/segmentation.md#external-tiling).
