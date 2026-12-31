# Cross-Z association

Plane-wise segmentation produces independent XY instances. Cross-Z
association links sections within one spatial stack. Temporal tracking
links between observations and has its own settings. Direct 3D methods
already return volumetric identities.

## Active settings and defaults

| Option | Default and meaning |
| --- | --- |
| `do_3Dconcatenation` | `True`, enable spatial association. |
| `association_method` | `"centroid"`. Also accepts `"reciprocal_overlap"` and `"hybrid_hungarian"`. |
| `centroid_method` | `"weighted"` for centroid association, `"geometric"` for hybrid. |
| `distance_th`, `distance_th_units` | `3.0`, `"um"` for centroid association, `5.0`, `"um"` for hybrid. Both accept `"px"`. |
| `overlap_metric`, `overlap_threshold` | Reciprocal overlap defaults to `"iou"`. An explicit threshold is required. |
| `hybrid_distance_weight`, `hybrid_score_threshold` | `0.5` and `0.25`, respectively. |
| `correction_method`, `correction_passes` | `"valley"` and 2 passes. Set the method to `None` to skip correction. |
| `relative_overlap` | `False`, use Dice overlap (multiplied by 100) in the valley profile. |
| `use_full_matrix_to_compute_overlap` | `True`, use the existing full-mode profile convention. The triangular option preserves its separate directional-zero convention. |
| `z_neighborhood`, `overlap_gradient_th`, `near_th_cellbarriers` | 2, 0.3 and 4, respectively. These govern neighboring planes in the profile, relative valley criterion and nearby valley grouping. |
| `barrier_section_policy` | `"remove"`. Use `"closest"` for deferred restoration. |
| `min_cell_planes` | 0, the minimum-plane filter is inactive. |

## Matching and correction

Native-grid segmentation and manual drawing work on native image pixels
and planes. For 2D-to-3D concatenation, `distance_th=3.0` and
`distance_th_units="um"` set a 3 µm lateral threshold.
Objects on adjacent Z planes are candidates when their lateral centroid
distance is strictly less than the threshold. The calculation scales X
and Y independently using their pixel sizes from the experiment calibration
and uses the same units to rank candidates. Z determines which planes are
adjacent. Its spacing does not enter the calculation.

Physical concatenation across multiple planes requires known X and Y pixel
sizes. Supply missing values via `calibration["voxel_size_um"]` in ZYX
order or explicitly select `distance_th_units="px"`. Direct 3D segmentation,
single-plane segmentation, and workflows with concatenation disabled need
no calibration for concatenation.

Set cross-Z options in `concatenation3D_args`, including separately for each
named 2D segmentation source. `do_3Dconcatenation`, `relative_overlap` and
`use_full_matrix_to_compute_overlap` accept Boolean values when active. With
centroid or hybrid Hungarian association enabled, `distance_th` must be
finite and positive in `"px"` or `"um"`.
`z_neighborhood`, `near_th_cellbarriers` and `min_cell_planes` accept
nonnegative integers in section or plane counts. Zero disables the overlap
band, proximity-based merging of candidate valleys and minimum-plane
filtering, respectively. `overlap_gradient_th` accepts any finite real value.
Signed intensity profiles can require values outside [0, 1]. Numeric options
exclude Boolean values.

`association_method="centroid"` selects centroid association.
`centroid_method="weighted"` is the default and uses native intensities from
the analysis channel. Choose `centroid_method="geometric"` to use the
arithmetic mean of the native mask pixel coordinates. Both choices use the
same lateral calibration, distance cutoff, and assignment rules. These
choices set the centers used to link neighboring sections.
`segmentation_args["compute_center_method"]` separately controls the centers
calculated for the resulting cells. Valley correction uses the native
intensity × overlap profile with either centroid choice.

Choose `association_method="reciprocal_overlap"` to link projected native XY
masks across consecutive Z planes. Set an explicit `overlap_threshold` in
[0, 1]. `overlap_metric="iou"` (the default) divides the intersection by the
union. `overlap_metric="relative"` divides the intersection by the smaller
section area. qlivecell only links positive intersections at or above the
threshold when both sections uniquely prefer each other. An exact tie leaves
the competing link unresolved. A missing plane breaks the association. This
method uses native pixel ownership and does not require lateral calibration,
`distance_th`, `distance_th_units` or `centroid_method`.

`overlap_metric` controls association and reassociation. The separate
`relative_overlap` setting still controls the valley-correction profile.
With valley correction enabled, barrier-section removal and final
minimum-plane filtering use the same workflow as with centroid association.

```python
concatenation3D_args = {
    "association_method": "reciprocal_overlap",
    "overlap_metric": "iou",
    "overlap_threshold": 0.35,
    "correction_method": None,
}
```

[See both metrics on the same tissue](../examples/concatenation3D/association/reciprocal_overlap.ipynb).
The illustrated threshold is specific to the example.

Choose `association_method="hybrid_hungarian"` for joint one-to-one assignment
between consecutive planes. The candidate score combines projected Dice
with a distance score that decreases from 1 at coincidence to 0 at
`distance_th`. Its defaults are geometric centroids, `distance_th=5.0` µm,
`hybrid_distance_weight=0.5` and `hybrid_score_threshold=0.25`. Set
`centroid_method="weighted"` to use native fluorescence in the centroid
calculation. Distances use calibrated lateral spacing with
`distance_th_units="um"`, or native pixel units with `"px"`.

The distance must be strictly below `distance_th` and the score strictly
above `hybrid_score_threshold`. Both hybrid parameters accept values in
[0, 1]. Weight 0 uses only Dice within the same distance gate, while weight
1 uses only the distance score. Assignment maximizes the sum of margins
above the score cutoff. Sections can remain unmatched, including when two
eligible choices conflict. Fixed input order and SciPy determine the
choice among exactly equal optima. An empty plane ends the links from the
preceding plane. The matching itself preserves section masks.

```python
concatenation3D_args = {
    "association_method": "hybrid_hungarian",
    "centroid_method": "geometric",
    "distance_th": 5.0,
    "distance_th_units": "um",
    "hybrid_distance_weight": 0.5,
    "hybrid_score_threshold": 0.25,
    "correction_method": "valley",
    "correction_passes": 2,
}
```

[See hybrid scoring and assignment on a teaching example](../examples/concatenation3D/association/hybrid_hungarian.ipynb).
Dice is the hybrid overlap term. The reciprocal-association `overlap_metric`
and the valley-correction `relative_overlap` setting control their own paths.

`correction_method="valley"` is the default. Set `correction_passes` to a
positive integer to choose how many times qlivecell associates sections and
then detects and removes sections at possible axial mergers. The default is
`correction_passes=2`. qlivecell runs the requested passes even if a pass
removes no sections. It then associates the surviving sections one last time
and applies `min_cell_planes`. Additional passes may leave the result
unchanged or remove genuine foreground at a narrow or dim part of a cell.
To keep the centroid-based links and skip valley correction, set
`correction_method=None`:

```python
concatenation3D_args = {
    "distance_th_units": "px",
    "distance_th": 3.0,
    "centroid_method": "geometric",
    "correction_method": None,
    "min_cell_planes": 2,
}
```

With this configuration qlivecell associates sections once and still filters
groups occupying fewer than two planes. With `correction_method=None`,
qlivecell validates the selected association method and its active settings,
and `min_cell_planes`.
It ignores `correction_passes`, `barrier_section_policy` and the other valley settings until correction is enabled.

With valley correction active, `barrier_section_policy="remove"` is the
existing default. Set `barrier_section_policy="closest"` to consider restoring
whole removed sections after the final association. Both original adjacent
sections must survive and have different final identities. The closer one
is determined by geometric centroid distance on the acquired native grid,
using calibrated Y and X pixel sizes in µm even when association uses `"px"`
or reciprocal overlap. Ties, occupied receiving planes and competing
restorations stay removed. qlivecell does not reassociate after restoration.
Restored sections count towards `min_cell_planes`. A whole section can include
foreground from the other cell, as the [valley correction notebook](../examples/concatenation3D/correction/valley_correction.ipynb)
illustrates. Use the existing `calibration["voxel_size_um"]` setting if native
lateral calibration is absent from the acquisition.
With `do_3Dconcatenation=False`, qlivecell validates the enable flag and
option names and ignores the remaining values. Unknown names are rejected
for all 2D cross-Z configurations. Direct 3D methods retain the volumetric
identities returned by their backend.

[Run the synthetic centroid comparison](../examples/segmentation/compare_z_centroids.py)
to see how shifting fluorescence changes the linked identities and how valley
correction can remove a dim section with geometric centroids.

[Open the visual cross-Z notebooks](../examples/concatenation3D/README.md) for native
centroids, calibrated candidate links, valley profiles, and section removal.

## Standalone association

To link external plane-local masks for one observation, import
`associate_z_sections` from `qlivecell`. Pass a native ZYX integer raster
with zero background and the same `concatenation3D_args` described above.
Pass the aligned native analysis image for weighted centroids or valley
correction, and `voxel_size_um` in ZYX order when physical calibration is
needed. The result is a native uint16 raster. Set `return_report=True` to
also get counts and per-plane external-to-stored ID mappings after correction
and filtering. Removed sections map to zero. See the
[external sections notebook](../examples/concatenation3D/associate_external_sections.ipynb).

The standalone signature is shown below.

```text
associate_z_sections(
    section_labels, analysis_image=None, *, voxel_size_um=None,
    concatenation3D_args=None, return_report=False,
)
```

The optional report includes `input_sections`, `retained_sections`,
`removed_sections` and `section_to_output`. For each plane, it maps original
external IDs to the positive stored ID or zero for removal, including the
effect of minimum-plane filtering. Inputs must be aligned on their native
grid. Shape agreement alone does not establish registration.
