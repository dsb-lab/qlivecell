# Tracking and curation

The [tracking notebook catalogue](../examples/tracking/README.md) includes worked
examples for [Greedy](../examples/tracking/greedy.ipynb),
[historical Hungarian](../examples/tracking/hungarian.ipynb) and
[comparison on identical masks](../examples/tracking/tracking_comparison.ipynb).

## Track saved observations

`cellSegTrack(...).track()` links instances in saved native segmentations.
`run()` tracks automatically when an experiment has at least two observations.
Tracking compares consecutive observations by default. An empty observation
is valid. Native LAP can optionally reconnect an eligible identity across
[missing observations](#reconnect-across-missing-observations). A missing
detection carries no division or death annotation. Manual links and events
are recorded during curation.

For calibrated hard gates and explicit unmatched costs, choose
[native LAP](#native-linear-assignment-lap). The table gives the settings for
Greedy and historical Hungarian.

| Setting | Greedy | Hungarian |
| --- | --- | --- |
| `method` | `"greedy"` (default when omitted) | `"hungarian"` |
| Lateral units | `lateral_distance_units="um"`, also `"px"` | `lateral_distance_units="um"`, also `"px"` |
| Lateral cutoff | `max_lateral_displacement=7.5`, finite positive and strict | Distance is a cost term with no lateral cutoff. |
| Axial threshold | `max_axial_displacement=2.0` is a hard limit. | `axial_penalty_threshold=2.0` activates a penalty when distance has a nonzero weight. |
| Axial units | `axial_distance_units="um"` or `"planes"`. Displacement equal to the threshold is allowed. | Same units. The penalty applies above the threshold. |
| Costs | Mutual nearest neighbors | Munkres assignment with `cost_weights={"distance": 0.6, "representative_plane_area": 0.2, "outline_distance": 0.2}`. |

Physical lateral distances use the individual Y and X pixel sizes.
Physical axial comparison uses Z spacing. Single-plane images need no
axial calibration. With the Hungarian distance term omitted or zero-weighted,
the distance calculation and its calibration requirements are inactive.

Greedy excludes pairs whose axial displacement exceeds `max_axial_displacement` before
comparing lateral distances. When the distance term is active, Hungarian
uses a finite distance cost of 100 for these pairs, so they can still be
selected. The Hungarian `"representative_plane_area"` term
compares pixel counts on representative planes. The `"outline_distance"` term uses
directed Hausdorff distance between native outlines. Mixing distance,
outline geometry and pixel counts combines different numerical scales.
Hungarian weights can be signed and enter the sum at their supplied scale.
A change in physical calibration can change the best assignment even when
the ranking by displacement alone is unchanged.

Set acquisition timestamps in `calibration`, with `time_interval_s` or
`elapsed_times_s`. Timing is used in saved calibration and display. Native LAP can also use it for [constant-velocity prediction](#optional-elapsed-time-motion). [Calibration reference](images-and-results.md#experiment-calibration)

### Reuse historical configurations

| Method | Historical name | Canonical name |
| --- | --- | --- |
| Greedy | `distance_th`, `z_th` | `max_lateral_displacement`, `max_axial_displacement` |
| Greedy | `distance_th_units`, `z_th_units` | `lateral_distance_units`, `axial_distance_units` |
| Hungarian | `z_th` | `axial_penalty_threshold` |
| Hungarian and LAP | `distance_units`, `z_th_units` | `lateral_distance_units`, `axial_distance_units` |
| Hungarian | `cost_attributes` with `cost_ratios` | `cost_weights` mapping |
| Hungarian cost terms | `"volume"`, `"shape"` | `"representative_plane_area"`, `"outline_distance"` |
| LAP | `method="assignment"` | `method="lap"` |

Either spelling remains accepted where listed. When both parameter names
are supplied, their values must agree. Equivalent Hungarian vector and
mapping configurations may be supplied together. The original vectors
take precedence in this case, retaining their numerical types and
the last weight for repeated cost names. Resolved settings can be reused
and reopening requires no metadata migration.

## Choose tracking centers

Add `center_method="geometric"` and `center_scope="volume"` to
`tracking_args` to measure the center of all native foreground voxels.
`center_method="weighted"` weights the coordinate mean by native
analysis-channel fluorescence. The alternative `center_scope="representative_plane"`
measures only one occupied XY section. Set `plane_selection` independently
in that scope:

| Plane selection | Rule |
| --- | --- |
| `"maximum_fluorescence"` | Greatest summed native analysis-channel fluorescence. |
| `"maximum_area"` | Largest number of foreground pixels. |
| `"geometric_center"` | Occupied Z index nearest the volumetric geometric centroid. |

For equal choices the lowest native Z index wins. Volumetric centers may
have fractional Z. The existing `"um"` and native distance units determine
whether calibration is needed when comparing centers. Specifying
`plane_selection` together with `center_scope="volume"` raises an error.
Hungarian center settings require an active distance cost. For active
`"representative_plane_area"` or `"outline_distance"` costs, Hungarian still uses the original
fluorescence-selected section for representative pixel counts and outlines.

Omitting all three center keys keeps historical fluorescence-weighted
tracking on the brightest occupied section, including historical image and
intensity preparation. An explicit representative-plane configuration
uses `"maximum_area"` when `plane_selection` is omitted, for example
`tracking_args={"method": "greedy", "center_scope": "representative_plane", "center_method": "geometric"}`.
Explicit weighted centers use finite, nonnegative native foreground
intensities, with a geometric fallback for all-zero weights. Geometric
tracking centers can be used without reading fluorescence for center
preparation when selection also uses geometry.

The segmentation setting `compute_center_method` still controls the
centers used for saved cell structures and visualization. See the
[tracking centers notebook](../examples/tracking/tracking_centers.ipynb)
for synthetic and native microscopy views and a public `track()` example.

## Inspect and correct

Open `plot()` on a loaded experiment with a supported interactive
Matplotlib backend. The window shows one XY plane at a time. Use the Z
and time sliders to navigate. `plot_args["channels"]` defaults to all
source channels. It changes display only. With more than three channels,
additional channels reuse the RGB slots in order. `plot_scale` defaults to
`1.0` and accepts finite values in `(0, 1]`. Reduced display sampling can
hide a thin feature while preserving its underlying native mask. Use zoom
for magnification. [Display setup](installation.md#troubleshooting)

| Action | Control |
| --- | --- |
| List actions and possible conflicts | **Actions** and **Hints** buttons |
| Select | Right-click for one section, double right-click for all planes of the cell, or Ctrl plus right-click for the cell across time. |
| View overlays | `m` masks, `o` outlines, `l` centers and `L` labels |
| Navigate | Wheel for Z, Ctrl plus wheel for time, Ctrl plus Shift plus wheel for batches |
| Edit geometry or identity | `a` add, `d` delete, `j` join, `c` connect in Z, `C` connect in time, `S` separate in time. Follow the active mode's selection prompts. |
| Annotate events | `M` mitosis and `A` apoptosis |
| Save | `u` updates the current labels. `U` updates and propagates across batches. Closing the plot also runs batch updates. |
| Return to view | Escape |

The existing 3D Napari preview is available through the curation window's
`3` key when the supported viewer environment is installed. The separate
`arboretum_napari(experiment)` function opens the Napari lineage viewer.
Matplotlib remains the active correction interface.

Keep a copy of the complete result set before editing. The existing save
process can update a `backup/` directory, but undo callbacks are disabled
in the current interface. The old plotting arguments `plot_stack_dims`,
`plot_layout` and `plot_overlap` are rejected on current API calls. Their
appearance in older metadata is separate from the current plotting API.

## Native linear assignment (LAP)

Choose `method="lap"` and supply `max_lateral_displacement`,
`max_axial_displacement` and `unmatched_cost`. The default center for this
method is volumetric geometric. Explicit TRACK-05 settings can select a
different center. The displacement limits are inclusive. Lateral units
are `lateral_distance_units="um"` or `"px"`, and axial units are `axial_distance_units="um"`
or `"planes"`. An optional `max_displacement` adds a Euclidean limit and
requires compatible axial and lateral units in stacks. This opt-in method
combines explicit hard gates with the ability to leave either endpoint
unmatched. The historical Hungarian path retains its existing cost terms,
axial distance penalty and assignment behavior.

Leaving either endpoint unmatched costs `unmatched_cost`. A link must strictly improve on
leaving both endpoints unmatched. Unmatched detections in the current
observation receive fresh IDs. Tied optima follow SciPy's solver order on the
stable detection ordering. Equal scores can reflect ambiguous biology.

Native LAP accepts `cost_weights={"distance": 1., "overlap": 1.}`.
The normalized weights multiply dimensionless components. Overlap cost is one minus
native IoU, or one minus intersection divided by the smaller instance for
`overlap_metric="relative"`. Size cost is one minus smaller over larger
whole-instance area or volume. Uniform voxel dimensions cancel in these
ratios. Masks stay in acquired coordinates. This makes overlap sensitive
to translation, even when shape is unchanged.

Resolved tracking settings include defaults `distance_metric="lateral"`
and `distance_cost="linear"` when distance has a positive weight, and
`overlap_metric="iou"` when overlap has a positive weight. With a missing or zero weight, the corresponding option is
omitted. Supplying an option for a disabled term raises an error, even if its
value is the usual default for that term. A resolved dictionary can be passed
back as `tracking_args` without editing it.

Saved records expose these settings in `metadata.args["track_args"]`. Open a
saved experiment with `load()` to inspect its current labels and metadata.
To reuse its tracking settings for another run, pass that dictionary to the
new `cellSegTrack(..., tracking_args=...)` object. Reopening does not rerun
tracking. Older configurations with `method="assignment"` are accepted as an
alias. Newly written tracking configurations use `"lap"`. Opening an
existing experiment preserves its saved metadata. Distance-only linear
costs retain the TRACK-06 assignment behavior.

qlivecell solves the rectangular assignment with SciPy using its own gates,
endpoint penalties, and native mask measurements. The framewise LAP
methodology is described by [Jaqaman et al. (2008)](https://www.nature.com/articles/nmeth.1237).
See [SciPy's linear assignment reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)
for the solver implementation.


### Choose a distance metric

Let $L$ be the calibrated lateral displacement, $Z$ the absolute axial
displacement, and $R_{XY}$ and $R_Z$ the lateral and axial eligibility limits.
The eligibility limits remain in effect with any distance metric. After
normalization, `distance_cost="squared"` squares the complete fraction.

| `distance_metric` | Linear distance cost |
| --- | --- |
| `"lateral"` | $L/R_{XY}$ |
| `"euclidean"` | $\sqrt{L^2+Z^2}/R_{XY}$ |
| `"anisotropic"` | $\sqrt{((L/R_{XY})^2+(Z/R_Z)^2)/2}$ |

Euclidean cost can exceed one because its denominator is the lateral limit.
It uses compatible physical units or native per-axis sample steps across
axes when Z contributes. Separately normalized anisotropic fractions can
combine physical displacement on one axis with sample steps on the other.
For a singleton-Z acquisition or zero axial tolerance, the anisotropic
metric uses the lateral fraction on eligible pairs. Calibrated lateral
distances use independent X and Y pixel sizes.

For equal lateral and axial bounds, the 3D anisotropic fraction equals the
Euclidean fraction divided by $\sqrt{2}$. With fixed unmatched penalties
this difference can change the accepted links. Neither distance definition
changes the tracking-center selection, the hard gates, or how shifted masks
are compared by overlap. Use a distance definition and thresholds that match
the expected biological displacement and sampling for the acquisition.

[Distance metrics notebook](../examples/tracking/assignment_distance_metrics.ipynb)

### Dense and connected-component solvers

The default `solver="dense"` retains the ordinary rectangular solve. Set
`solver="connected_components"` to enumerate possible XY neighbors with a KD-tree and
recheck the exact calibrated lateral, axial and optional Euclidean gates.
The solver computes active costs only for eligible pairs. Native overlap
and instance sizes are computed once for a pair of observations when the
corresponding features are active. The solver drops associations that do
not improve on leaving both endpoints unmatched, then assigns each
independent connected group using the ordinary dense solver. A cost matrix
is allocated within each group. Large, densely connected groups can still
need substantial time and memory.

The component solver minimizes the same objective. Equal-cost solutions can
return different identities when switching solvers. Deterministic results
for a chosen solver and fixed input do not establish which biological cell
continued. The dense solver remains the compatibility reference. Extreme
coordinates or lateral radii can use the dense reference when the spatial
search cannot reproduce its numerical boundary behavior.

The implementation uses [SciPy's KD-tree](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html)
and [connected-components routine](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.connected_components.html).
[TrackMate](https://doi.org/10.1016/j.ymeth.2016.09.016) and
[LapTrack](https://doi.org/10.1093/bioinformatics/btac799) were external
comparators in the archived tracking investigation. qlivecell's standalone
experiments with their alternative-cost strategies are separate from this
implementation.

[Component assignment notebook](../examples/tracking/assignment_components.ipynb)

### Optional elapsed-time motion

With `motion_model="constant_velocity"` and `method="lap"`, velocity is
estimated from the last two observed centers and their elapsed times. A track
with one detection uses its last observed position. The prediction supplies
the position for displacement gates and distance costs. Acquired masks
supply overlap and size. Both LAP solvers support this option.

Constant velocity requires finite, strictly increasing acquisition times in
seconds, including at observations with no detections. Supply acquisition
timestamps or a calibrated regular interval. `motion_model="last"` is the
default.

Prediction still changes the spatial gate when the distance cost has zero weight.

[Elapsed-time motion notebook](../examples/tracking/elapsed_time_motion.ipynb)

### Reconnect across missing observations

Set `max_missing_observations` to a positive count to enable gap reconnection.
Current adjacent LAP links have priority. Unassigned detections and lost
identities can reconnect only when each has exactly one eligible partner.
No detection is inserted for a missing observation. An optional
`max_gap_seconds` caps the time between the two real observations.

The position-based gap score uses the selected LAP distance metric and power
plus an explicit, finite, nonnegative `gap_cost_penalty`. Gap closing is disabled
when `max_missing_observations` is omitted or zero. If the ordinary LAP distance
weight is zero, explicitly select both `gap_distance_metric` and `gap_distance_cost`
as strings using the same options as ordinary LAP distance scoring.
The original spatial limits also apply to gap candidates.
For details and an editable example see the [gap notebook](../examples/tracking/gap_reconnection.ipynb).
