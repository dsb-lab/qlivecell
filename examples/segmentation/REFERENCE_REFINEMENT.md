# Reference-guided instance refinement

Refine target boundaries using a second segmentation on the same native
YX grid. Both rasters contain nonnegative integers. Zero is background.
Positive IDs identify instances within each raster independently. The
caller establishes alignment. Wide IDs, including uint64, remain unchanged
in the result.

```python
from qlivecell import refine_segmentation_to_reference

refined, report = refine_segmentation_to_reference(
    target_labels,
    reference_labels,
    max_erosion_px=15,
    boundary_tolerance_px=2,
    overlap_threshold=0.5,
    on_failure="keep",
)
```

The two pixel distances are required. The maximum is a nonnegative
integer, and tolerance is a finite nonnegative distance. Values above
illustrate one study. Each valid pair uses the [paired mask contraction
primitive](REFERENCE_CONTRACTION.md).

Automatic correspondence requires an explicit threshold in [0, 1].
Positive intersections qualify when intersection divided by the smaller
instance size reaches the threshold. The only accepted pairs have a
single qualified partner in both directions. Split and merge ambiguities
are recorded. Even at threshold zero, disjoint masks are unmatched.

To bypass automatic matching, use `pairs={10: 101, 20: 104}` in place of
`overlap_threshold`. Each positive original ID must exist. A reference ID
can be used once. Targets omitted from the mapping stay unmatched. A
supplied pair with no positive intersection cannot provide a contraction.

## Quality and decisions

| Optional parameter | Quantity |
|---|---|
| `min_reference_coverage` | Fraction of the original reference area covered by the original target |
| `min_boundary_recall` | Optimal directional boundary-recall score |
| `min_overlap_purity` | Fraction of positive reference-label pixels under the contracted candidate that belong to its matched reference. Unlabeled background contributes zero to the denominator. |
| `border_margin_px` | Inclusive nonnegative integer distance from the actual image edge. Either original mask within the margin fails this criterion. |

The three minimum thresholds use [0, 1] and are inclusive. All criteria
are disabled at `None`. Undefined purity is recorded as `None` if the
contracted mask has zero positive reference overlap. It fails an enabled
purity check. The original IoU and edge contact are diagnostic. Empty
original target or reference boundaries, or an all-zero recall curve,
leave the pair without usable refinement evidence. An optimum at the
radius limit or a changed component count stays visible in diagnostics.

`on_failure="keep"` preserves original instances on unmatched,
ambiguous, degenerate or QC-failed attempts. `on_failure="reject"`
removes those original instances, including any targets omitted from
an explicit mapping. With `pairs={}` and `on_failure="reject"`, every
target is unmatched, so the result is an all-background raster.

A successful zero-radius choice is
reported as accepted and unchanged. A successful positive-radius choice
removes target pixels while preserving its original ID and raster dtype.
Refinement cannot recover missed foreground or create a detection.

The returned `report["instances"]` is keyed by original target ID. It
contains the pair status, positive overlap records, contraction curve,
QC observations, failed criteria, decision reasons and output ID.
`contraction` describes the numerical proposal even when QC prevents
the edit. `contraction_applied` describes the actual output.
On an unattempted pair, contraction-derived measurements are `None`.
Unmatched and disjoint pairs keep their matching reason and any available
original measurements. Bounds only affect performance. The output
geometry and score calculations follow the native grid.

## Executable example

```bash
python examples/segmentation/reference_refinement.py --output /tmp/reference-refinement.png
```

The synthetic case shows successful contraction, a missing match, a split,
border QC failure, a zero-radius match and both failure policies. A table
lists every target outcome. To display a real field, pass an NPZ with
`target` and `reference` integer arrays. An optional `image` supplies the
aligned fluorescence background. The accompanying archive documents the
historical explicit pairing and QC replay on three original fields.

## Volumetric instance refinement

Pass aligned native ZYX instance rasters and supply the physical
parameters for the acquired grid. Establish cross-Z associations before
refinement. The procedure applies the
[standalone volume contraction](REFERENCE_CONTRACTION.md#volumetric-contraction)
to each matched pair and keeps its complete optimization report.

```python
refined, report = refine_segmentation_to_reference(
    target_labels,
    reference_labels,
    voxel_spacing_um=(1.5, 0.2, 0.2),
    max_erosion_um=3.0,
    boundary_tolerance_um=0.4,
    border_margin_um=(None, 1.0, 1.0),
    overlap_threshold=0.5,
    on_failure="keep",
)
```

YX calls require `max_erosion_px` and `boundary_tolerance_px`.
ZYX calls require `voxel_spacing_um`, `max_erosion_um` and
`boundary_tolerance_um`. The signature defaults these keywords to
`None` and checks the required set for the raster dimensionality.
Supply only parameters for that dimensionality, including the margin.
Use `pairs={10: 101}` in place of the automatic overlap threshold to
prescribe the entire mapping explicitly.

In ZYX, coverage, IoU and purity use counts of native voxels. Voxel
volume cancels in the ratios. Directional recall compares exposed face
centers within the physical tolerance and weights reference faces by
their area. This numerical agreement depends on the paired reference
and does not establish biological accuracy. Existing failure policies,
original ID ownership and optional QC remain the same for either grid.

### Physical border margin and diagnostics

`border_margin_um=None` disables the criterion. A finite, nonnegative
scalar applies to every axis. A three-element ZYX sequence uses individual
physical margins, with `None` disabling that axis. For both original
masks, the distance on an axis is the smaller number of voxel-center steps
from the occupied extrema to either acquired edge, multiplied by that
axis's spacing. The comparison is inclusive. Zero rejects actual contact
on an enabled axis. Every nonempty instance touches a singleton axis, so
disable that axis where its contact is expected. Native acquisition limits
apply even when the calculation uses a tight crop.

The ZYX report records `voxel_spacing_um`, `max_erosion_um` and
`boundary_tolerance_um` at the top level. Under `qc_criteria`,
`border_margin_um` is `None` or the effective ZYX tuple, with scalar
values repeated across the axes. Each instance's `qc` provides
the existing aggregate touch and within-margin flags, plus:

| ZYX diagnostic keys | Values |
| --- | --- |
| `target_border_distances_um`, `reference_border_distances_um` | Physical distance to the closer native edge on each axis. |
| `target_touches_border_axes`, `reference_touches_border_axes` | Boolean contact with either native edge on each axis, even when the margin is disabled. |
| `target_within_border_margin_axes`, `reference_within_border_margin_axes` | Inclusive test on each enabled axis, with `None` on disabled axes. |

Reference tuples are `None` if no reference was assigned. An aggregate
within-margin flag is `None` when every axis is disabled or the mask
is absent. Otherwise it indicates a hit on any enabled axis. A disjoint
explicit pair can still report geometry and original overlap diagnostics.
The `contraction` record is the proposed edit, including the full curve,
even when QC prevents application. `decision` and `contraction_applied`
describe the resulting output. The YX report retains its existing schema.

### Executable volumetric example

```bash
MPLBACKEND=Agg python examples/segmentation/volume_refinement.py --output /tmp/volume-refinement.png
```

The example uses a synthetic calibrated grid with explicitly placed shapes.
The XY and XZ panels compare the original rasters, both automatic failure
policies, and an explicit reject run. The table shows how the ambiguous,
unmatched and border-failed targets are handled. The selected masks keep
their original IDs, and the figure includes the complete curve for one
accepted contraction.
