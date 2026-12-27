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
