# Symmetric consensus

Use symmetric consensus to retain detections supported by multiple aligned
segmentations of the same observation. Any source can contribute to a group.
Input order sets the priority of original masks and of final pixel ownership.

```python
from qlivecell import combine_segmentations

combined, report = combine_segmentations(
    [cellpose_labels, stardist_labels, cytonucs_labels],
    method="consensus",
    mode="symmetric",
    overlap_threshold=0.5,
    min_agreement=2,
)
```

All inputs are integer YX or ZYX rasters with background zero on the same
native grid. Original positive IDs are independent across sources. The
threshold is required and lies in [0, 1]. Each pair with a positive
intersection qualifies at or above the threshold, using intersection divided
by the smaller instance size. A qualified pair votes only if both detections
have exactly one qualified partner in the other source. Even at threshold
zero, disjoint masks never vote.

`min_agreement` is a required integer from two to the number of sources.
Each group must have a direct reciprocal vote between every pair of members.
Only maximal groups are considered. If A, B and C all agree directly, the
three-member group counts once. If only A–B and B–C agree, the two pairs are
competing groups at `min_agreement=2`. Both are rejected because they share B.
A larger minimum excludes these pairs from consideration altogether.

An unambiguous group starts with the original mask of its highest-priority
source. [Complementary segmentation's spatial rules](COMPLEMENTARY.md)
protect previously retained masks. When all positive overlaps are below
the threshold, any shared pixels are removed from the incoming mask.
Rejection occurs if a pair reaches the threshold or trimming leaves no
pixels. Output IDs are consecutive, ordered by representative source and
then by original ID. The input labels remain unchanged. For filtering
only detections from the first source, see [reference-based consensus](REFERENCE_CONSENSUS.md).

## Inspecting decisions

- `sources[source_index][original_id]` is the original pixel or voxel count.
- `pairwise[(source_a, source_b)][(id_a, id_b)]` records each positive
  intersection, IoU, both fractional overlaps, relative overlap, and
  `qualifies` and `reciprocal` flags.
- `insufficient_consensus` lists detections in no eligible group.
- `groups` records member identities, agreement counts, shared detections,
  the selected representative, output ID, decision and reason. A competing
  group has shared detections and no selected representative or output ID.
  For groups with a representative, the report records the full original
  size, shared size, retained size and removed size, plus overlap with each
  preceding retained mask. A missing output ID after selection means the
  representative failed spatial conflict resolution.
- `instance_count` and `fits_qlivecell_label_capacity` describe the output.
  The combination does not write or import results.

The method compares all distinct source pairs on the native grid. The graph
stores only reciprocal edges. Exact enumeration of maximal groups can be
expensive for many sources with dense ambiguous agreement. Scientific
agreement is conditional on the supplied segmentations and criteria. It
does not establish biological identity or quantify boundary accuracy.

## Executable example

Run from the repository root in an environment with qlivecell installed.

```bash
python examples/segmentation/symmetric_consensus.py --output-dir /tmp/qlivecell-consensus
```

The example shows the individual inputs, planted truth, complementary
segmentation and both consensus modes. Symmetric consensus recovers the
planted cell missing from the primary source through direct support by
sources 1 and 2. Precision, recall and F1 use exact mask matches to the
planted truth. A second figure distinguishes competing groups, trimming
and high-overlap rejection. To use the optional aligned teaching-frame
input, provide an NPZ with `Cellpose-SAM_usual` and `StarDist2D_usual` label
rasters. In that case the example shows geometry and counts, since there is
no independent truth raster.
