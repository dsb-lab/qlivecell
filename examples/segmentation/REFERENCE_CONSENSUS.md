# Reference-based consensus

Use reference-based consensus to keep instances from a designated reference prediction when other predictions support them. The first raster supplies every candidate identity and every retained pixel. Later rasters vote independently for reference instances. Their masks supply no pixels to the output.

```python
from qlivecell import combine_segmentations

combined, report = combine_segmentations(
    [cellpose_labels, stardist_labels, cytonucs_labels],
    method="consensus",
    mode="reference",
    overlap_threshold=0.5,
    min_agreement=2,
)
```

All sources must be integer arrays on the same aligned YX or ZYX grid, with zero as background. Input IDs are independent across sources. The caller establishes the spatial correspondence and selects predictions of the same population. The optional mode defaults to `"reference"`. Choose an explicit threshold in [0, 1] and integer agreement count from 2 through the number of sources.

A positive overlap qualifies when its intersection, divided by the smaller instance size, reaches or exceeds the threshold. Containment gives a relative overlap of one. A small detection wholly within a much larger mask can thus qualify even with a small IoU. Each reference-to-source pair used as a vote must be unique in both directions among qualified pairs. A split can cause several qualifying detections for one reference instance, and a merge can cause several qualifying reference instances for one detector label. These cases are ambiguous for that source. Small below-threshold intersections do not break a unique vote.

The reference contributes one vote per instance and a supporting source contributes at most one. For three sources, two votes suffice at `min_agreement=2`. Three votes are required at `min_agreement=3`. Supporting predictions can vote for the same reference even if they do not intersect each other. In a chain, support never passes through another supporting source.

The result gives consecutive IDs from one to retained instances in ascending original reference-ID order. Each retained mask keeps its complete reference pixels, holes and disconnected components. An empty reference yields an empty output. [Complementary segmentation](COMPLEMENTARY.md) uses priority to add detections and can trim incoming masks. Consensus instead filters the reference population.

## Provenance and ambiguities

The report records the method, mode, threshold, `min_agreement` and `source_count`. Look up `report["reference_instances"][reference_id]` for vote count, decision, output ID and native pixel or voxel counts. `output_id` is `None` on rejection. Each record's `support` dictionary uses the original source index as key. It has an entry wherever that source intersects the reference instance.

| Support value | Interpretation |
|---|---|
| Source index absent | No positive intersection with a detection in that source |
| `insufficient_overlap` | Positive intersections exist below the threshold |
| `ambiguous` | One or more qualified edges have competing partners |
| `supported` | One reciprocal vote, with the original detection ID in `supporting_id` |

Every positive pair records the supporting ID, intersection, IoU, directional fractions, relative overlap and qualification flag. `fraction_A` uses the full reference mask and `fraction_B` the full supporting mask. Qualified IDs across the reference records identify the competitors in a many-to-one ambiguity. These are geometric measurements. A vote does not establish biological identity or accuracy. The report is returned in memory.

## Executable example

```bash
PYTHONPATH=src python examples/segmentation/reference_consensus.py --output /tmp/reference-consensus.png
```

The example constructs known masks independently of the combination routine. Reference ID 40 is a planted false positive. Source 1 splits ID 50, misses some reference instances and finds truth ID 80 outside the reference. Source 2 merges IDs 60 and 70. Compare the original predictions with the decisions, two agreement thresholds and complementary combination. Exact-mask precision and recall use the planted geometry. Rejection can remove false positives and true detections, and recall can fall with increasing consensus.

Pass a saved aligned NPZ with `Cellpose-SAM_usual` and `StarDist2D_usual` keys as a positional argument to run the two-method example. It uses Cellpose as reference and does not infer a ground truth from the model agreement.
