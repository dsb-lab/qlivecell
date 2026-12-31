# Architecture and numerical contracts

## Native membership and persistence

A working intensity image may be corrected or sampled on a prepared grid.
Authoritative pixel or voxel membership is extracted from the reconstructed
native label raster. A cell record stores sparse plane masks associated with
Z positions and time points. Outlines and centers support display,
interactive editing and certain calculations, including the legacy shape
cost in tracking. An outline is never a substitute for the authoritative
mask of an imported or inferred instance. Such a substitution can fill a
hole, bridge disconnected islands or change ownership.

Stored NPY observations carry ZYX `uint16` raster values, with zero
background and positive object values. A logical cell label is the stored
value minus one. The maximum positive stored value is 65,535 and the
largest logical label is 65,534. Counts or native IDs from an external
algorithm may require compaction before persistence. Acquisition filename
indices, global time indices and batch-local positions are distinct.
Consult the source calibration and interpretation metadata when comparing
saved experiments. [Persistence reference](images-and-results.md)

Never change specimen image or label files to make a validation pass.
Calibrate physical distances from the native sample sizes in the appropriate
axis order. An achieved working-grid spacing can differ from a requested
spacing after array dimensions are rounded. Preserve native image data and
geometry when the adapted model only changes its sampling.

## From inputs to results

1. Resolve acquisition layout, source indices, calibration and channel
   choices. Select model input channels, keeping the native analysis channel
   independent.
2. Apply explicitly requested source preprocessing. Predict on the working
   grid with the initialized backend. For external tiling, stitch a
   complete plane or volume before native reconstruction.
3. Reconstruct the native label raster and extract sparse masks. For
   plane-wise models, optionally associate and correct the native sections
   across Z. Direct 3D predictions keep volumetric identities.
4. For named-source workflows, reconcile aligned native predictions one
   observation at a time. Save the final instance raster and release their
   intermediates after last use.
5. Associate consecutive observations from the saved labels. Apply temporal
   label correspondences while preserving geometry. Reopen using the
   original image data, calibration and saved masks without inference.

## Overlap and correspondence

Let $A$ and $B$ be the sets of occupied sites of two masks on an aligned
grid, $a$ and $b$ their site counts, and $i$ the count of their intersection.
IoU is $i/(a+b-i)$, Dice is $2i/(a+b)$ and smaller-mask overlap is
$i/\min(a,b)$. Directional coverage uses $i/a$ or $i/b$. For example, if
$i=20$, $a=20$, and $b=80$, then IoU is 0.25, Dice is 0.4 and the
smaller-mask overlap is 1. The scientific question determines the metric.
Exact overlap calls record positive intersection evidence. Establish physical
registration independently from raster shape.

**Cross-Z association.** Candidate sections are on adjacent acquired
planes. Weighted centroid mode uses fluorescence to position lateral
centers. Geometric centroid mode uses the arithmetic mean of mask
coordinates. Reciprocal overlap uses positive projected intersections and
unique reciprocal preference. The hybrid method uses
$s=w(1-d/D)+(1-w)q$ for $d<D$, where $d$ is the lateral distance, $D$ the
distance threshold, $w$ the distance weight and $q$ projected Dice.
Assignment maximizes total positive score margins above the score
threshold. Dummy assignments allow sections to remain unmatched.
[Association contract](cross-z-association.md)

**Valley correction.** For each provisional identity, multiply the
integrated native fluorescence in a section by its mean overlap with
neighboring sections of that identity. The default profile uses
$100\,\mathrm{Dice}$, and the relative option uses smaller-mask overlap
times 100. Triangular mode retains the future zero entries in the
averaging denominator. The detector considers interior minima with
flanking peaks and a relative-depth threshold. A correction removes
whole sections and reruns the selected association method. Deferred
closest restoration uses surviving anchor identities after final
association and before minimum-plane filtering. It retains original
section geometry and abstains when ownership is tied or conflicts.
Additional passes can remove genuine dim or narrow cell parts.

**External tiling.** Exclusive half-open owner cores supply foreground.
IoU is computed on the aligned shared read window, including the local
values of $a$, $b$ and $i$. The stitcher requires reciprocal unique
matches, minimum support and a score margin. Halo-only detections can
affect competition but do not supply final IDs. Transitive reconciliation
rejects groups with distinct detections from the same tile or co-visible
contradictory matches. The progressive path releases predictions after
their final required comparison and keeps all evidence needed for the
final assignment. It writes provisional owner-core values and assigns
deterministic final labels after reconciliation. This controls prediction
memory separately from preprocessing, backend activations and the
native result allocation. [Tiling workflows](../examples/tiling/README.md)

## Combine and refine

Combination uses aligned native predictions for the same observation
and intended target. Complementary combination uses declared priority
and may trim new geometry at already-owned sites. Reference consensus
uses the first source for candidate masks and later unique votes for
support. Symmetric consensus assembles conflict-free agreeing groups
and keeps a priority representative. Agreement is geometric evidence
rather than independent biological accuracy.
[Combination references](segmentation.md#standalone-combination-refinement-and-analysis)

Contraction uses the subset of original target sites whose interior
distance exceeds a candidate radius. A zero radius preserves the
original target. The 2D boundary objective counts recalled reference
boundary sites. The volumetric objective weights exposed reference
voxel faces by their calibrated areas and measures distance between
face centers. Both are directional and resolve score ties at the
smallest radius. Refinement applies matching, contraction and optional
QC to instance rasters. Geometry-based protrusion recovery can restore
only original target foreground and applies its own ownership and
failure checks. [2D and 3D contraction](../examples/segmentation/REFERENCE_CONTRACTION.md) ·
[Instance refinement and recovery](../examples/segmentation/REFERENCE_REFINEMENT.md)

The approved local-thickness primitive measures a covering digital-ball
radius on the acquired grid. Its acquired-background convention gives
undefined thickness for a nonempty field-filling mask.
`qlivecell.analysis` takes integer YX or ZYX label arrays and optional native
spacing. Its numerical functions are independent of experiment objects and
model inference. Call them directly to derive measurements, geometry or
new label rasters. [Analysis API](../examples/analysis/API_REFERENCE.md)

## Validation practice

Use controlled phantoms to check definitions and acquisition-specific
controls to understand limitations, and preserve native raster evidence.
For optimizations, compare complete identities, pixel ownership, relevant
intermediate evidence and output files when a saved result is part of the
contract. Measure allocations where they arise. Distinguish process RSS,
device allocations, runtime, and data or model loading. Reuse earlier
frozen predictions when they answer the comparison. Record the source
revision, dependency and device settings and input provenance.

Keep parameter assumptions and ties visible in educational examples yet
leave regression assertions in tests. Historical modernization reports
and unresolved experiments belong in the development archive.
