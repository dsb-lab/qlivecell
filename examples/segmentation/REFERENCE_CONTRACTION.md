# Reference-guided contraction

Use this operation to shrink an explicitly paired target mask towards a
reference boundary. Both masks are Boolean NumPy arrays on the same
native two-dimensional YX grid. Pairing and alignment are established
by the caller.

```python
from qlivecell import contract_mask_to_reference

contracted, report = contract_mask_to_reference(
    target, reference, max_erosion_px=15, boundary_tolerance_px=2,
)
```

Both numerical parameters are required. The radius is a nonnegative
integer in pixels. The tolerance is a finite nonnegative Euclidean
distance in pixels. These example values reproduce a historical workflow.
Choose values for the image and experiment under study.

Each trial retains the target pixels whose interior Euclidean distance
exceeds its radius. Radius zero retains the whole target. The score is
the fraction of reference inner-boundary pixels at or within the
tolerance of the candidate's inner boundary. Boundaries use face
connectivity and in-image background. The first maximum is selected,
so the smallest tied radius wins. If either boundary is empty, the score
is zero. An all-zero curve selects radius zero. This includes empty
targets, empty references and many disjoint pairs. No exterior
background is introduced at image edges.

The Boolean output is on the original YX grid. Its pixels are a subset
of the target, and the inputs remain unchanged. The report gives the
complete curve, selected radius and score, pixel counts and boundary
flags. Its component counts use eight-neighbour connectivity. The
`maximum_at_limit` flag includes ties at the search limit. All-zero
curves can therefore have the flag set while selecting radius zero.
These fields support review of the geometry and include no automatic
rejection.

The score measures coverage of the reference boundary. Extra candidate
edges do not directly penalize it. Uniform erosion can still destroy a
thin protrusion or split an existing mask. Inspect the removed pixels
alongside the reference and the score curve.

## Executable example

Run from the repository root in an environment with qlivecell installed.

```bash
python examples/segmentation/reference_contraction.py \
    --max-erosion-px 7 --boundary-tolerance-px 0 --output /tmp/reference-contraction.png
```

The example shows the original target, reference, selected mask, removed
pixels and complete score curve. It also compares directional recall of
a reference body with and without a thin distal branch at zero
contraction and a one-pixel tolerance.

To show a microscopy pair, pass an NPZ with aligned Boolean `target` and
`reference` arrays. An optional aligned grayscale `image` is used as the
background of the mask panels. An optional `yx_origin` records the native
crop origin in pixels.

## Volumetric contraction

Use paired Boolean masks on the same aligned native ZYX grid for a
volumetric instance. Establish correspondence and cross-Z association
before contraction. Supply native Z, Y and X spacings in micrometres,
including when the image contains only one acquired Z plane.

```python
from qlivecell import contract_volume_to_reference

contracted, report = contract_volume_to_reference(
    target_mask, reference_mask,
    voxel_spacing_um=(1.5, 0.2, 0.2),
    max_erosion_um=3.0,
    boundary_tolerance_um=0.4,
)
```

All three physical inputs are required. The radius cap and boundary
tolerance must be finite and nonnegative. At a positive radius the
candidate retains target voxels whose centers are strictly farther than
that radius from acquired background voxel centers. Radius zero retains
the original target. The tolerance measures distance between exposed
face centers. Each recalled reference face contributes its physical area.
A face is observable when two acquired voxels share a face and exactly one
is foreground. Only the reference supplies weights, so additional target
surface is not penalized directly.

The operation scores every distinct geometry through the cap. The
complete step curve includes radius zero, each reachable float64 depth
transition and the actual cap. If the cap falls on a plateau, its score
is reused. Ties choose the smallest radius. An empty observable surface
scores zero. A field-filling target stays unchanged because there is no
acquired background for erosion. The `maximum_at_limit` flag includes
ties at the actual cap. Sizes count native voxels and component counts
use 26-connected foreground. The output is a new native Boolean subset
of the target. No mask is resampled or expanded.

This guarantees the optimum of the numerical face-agreement objective.
Biological accuracy depends on the masks and the acquisition. Uniform
erosion can remove thin structures or split a mask, so review the
reference, output and topology diagnostics together. An in-grid crop
around both masks limits temporary allocations. Runtime increases with
crop size, surface complexity and the number of distinct physical depth
transitions. Fine or unequal voxel spacing can produce more transitions
within the same physical cap.

```bash
MPLBACKEND=Agg python examples/segmentation/volume_contraction.py \
    --max-erosion-um 3 --boundary-tolerance-um 0.6 \
    --output /tmp/volume_contraction.png
```

This example samples a synthetic tilted ellipsoid and thin extension on
a calibrated native grid. The figure shows XY and XZ sections of the
target, reference and contracted target, alongside the full optimization
curve. The terminal reports the selected radius, voxel counts and
component counts.
