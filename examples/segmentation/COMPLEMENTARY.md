# Complementary segmentation

Use complementary segmentation to add detections from independently computed label rasters on the same native spatial grid. Place the highest-priority prediction first. Each later source can add unoccupied pixels. The chosen order and threshold change the result, so record both with the experiment.

```python
from qlivecell import combine_segmentations

combined, report = combine_segmentations(
    [cellpose_labels, stardist_labels, cytonucs_labels],
    method="complementary",
    overlap_threshold=0.5,
)
```

Pass a nonempty list or tuple of aligned YX or ZYX NumPy integer arrays. The operation reads subclasses such as `numpy.matrix` as ordinary arrays and rejects masked arrays. Zero is background. Every positive ID is independent across sources, and disconnected voxels with the same ID belong to one instance. The caller establishes alignment, acquisition correspondence and a common biological target. One call combines one image or volume. Choose a threshold in [0, 1]. The value 0.5 illustrates the interface.

For an incoming instance B and retained instance A, use relative overlap

$$
r(A,B) = \frac{|A \cap B|}{\min(|A|, |B|)}
       = \max\left(\frac{|A \cap B|}{|A|}, \frac{|A \cap B|}{|B|}\right).
$$

Each positive intersection is tested separately. Any pair at or above the threshold suppresses B entirely, including any pixels outside the intersection. Below the threshold, A keeps its pixels and B retains the part outside every accepted mask. B can be rejected when those removals exhaust it, even when each overlap is individually below threshold. A threshold of 0 rejects every positively overlapping candidate. A threshold of 1 rejects a pair when either positive mask is fully contained in the other. Disjoint instances remain eligible at either endpoint.

Decisions for one source use the same retained raster. In a third source, overlap fractions use the actual geometry retained from sources one and two, including trimming in source two. No morphology is applied after trimming. The output preserves holes and disconnected pieces except where occupied pixels are removed.

## IDs and conflicts

The report records the settings in `report["method"]` and `report["overlap_threshold"]`.

Positive output IDs are consecutive, first by source order and then by ascending external ID among accepted instances in each source. A single input keeps its instance geometry while using the same compact ID convention. The result uses uint32, with uint64 available when grid size could exceed the uint32 limit. The `fits_qlivecell_label_capacity` flag checks whether the retained instance count fits the current persistence format for this observation. Multi-observation import and tracking have their own capacity checks.

Look up an incoming instance using `report["sources"][source_index][original_id]`. This gives its original size, retained size and output ID, with `None` on rejection. The decision is one of `accepted_unchanged`, `accepted_trimmed`, `rejected_high_overlap` or `rejected_empty`. The latter two can both yield a zero retained size. `shared_size` sums intersections with disjoint retained masks. `removed_size` includes the entire mask on rejection and equals the shared size for a trimmed detection. Sizes count native pixels or voxels.

The overlap records locate the other mask by source index, original ID and output ID. `fraction_A` uses that retained mask's current size and `fraction_B` uses the incoming mask's original size. The records include IoU and the individual relative fractions, including pairs below threshold when another pair caused rejection. High overlap records geometric agreement. Conflicts can involve several instances, and the original predictions are needed to review their geometry.

## Run the example

From the repository root with qlivecell installed, run:

```bash
PYTHONPATH=src python examples/segmentation/complementary_segmentation.py --output /tmp/complementary.png
```

The example shows the original masks, the incoming decisions and the pixel ownership in the combined raster. The duplicate secondary detection is rejected. Another secondary detection loses only its shared pixels. The third source compares against that trimmed result. A saved NPZ with `Cellpose-SAM_usual` and `StarDist2D_usual` keys can be supplied as a positional argument to compare aligned predictions directly. The example uses Cellpose first in that case.

For filtering a reference prediction using independent support, see [reference-based consensus](REFERENCE_CONSENSUS.md).
