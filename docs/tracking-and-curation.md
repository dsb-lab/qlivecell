# Tracking and curation

## Track saved observations

`cellSegTrack(...).track()` links instances in saved native segmentations.
`run()` tracks automatically when an experiment has at least two observations.
Each tracking method compares consecutive observations. An empty observation
is a valid outcome. Objects after an empty observation receive new identities.
The trackers do not bridge empty observations or infer divisions or biological
death from missing detections. Manual links and events are recorded during
curation.

| Setting | Greedy | Hungarian |
| --- | --- | --- |
| `method` | `"greedy"` (default when omitted) | `"hungarian"` |
| Lateral units | `distance_th_units="um"`, also `"px"` | `distance_units="um"`, also `"px"` |
| Lateral cutoff | `distance_th=7.5`, finite positive and strict | Distance is a cost term with no lateral cutoff. |
| Axial limit | `z_th=2.0`, `z_th_units="um"` | Same defaults when distance is active. |
| Axial units | `"um"` or whole `"planes"`, with a finite nonnegative limit. Equality is allowed. | Same when distance is active. |
| Costs | Mutual nearest neighbors | Munkres assignment with `cost_attributes=["distance", "volume", "shape"]` and `cost_ratios=[0.6, 0.2, 0.2]`. |

Physical lateral distances use the individual Y and X pixel sizes.
Physical axial comparison uses Z spacing. Single-plane images need no
axial calibration. With the Hungarian distance term omitted or zero-weighted,
the distance calculation and its calibration requirements are inactive.

Greedy excludes pairs whose axial displacement exceeds `z_th` before
comparing lateral distances. When the distance term is active, Hungarian
uses a finite distance cost of 100 for these pairs, so they can still be
selected. The Hungarian `"volume"` term
compares pixel counts on representative planes. The `"shape"` term uses
directed Hausdorff distance between native outlines. Mixing distance,
outline geometry and pixel counts combines different numerical scales.
A change in physical calibration can change the best assignment even when
the ranking by displacement alone is unchanged.

Set acquisition timestamps in `calibration`, with `time_interval_s` or
`elapsed_times_s`. Timing is used in saved calibration and display;
association still uses adjacent observation positions. [Calibration reference](images-and-results.md#experiment-calibration)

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
`"volume"` or `"shape"` costs, Hungarian still uses the original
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

## Native assignment candidate

Choose `method="assignment"` and supply `max_lateral_displacement`,
`max_axial_displacement` and `unmatched_cost`. The default center for this
method is volumetric geometric. Explicit TRACK-05 settings can select a
different center. The displacement limits are inclusive. Lateral units
are `distance_units="um"` or `"px"`, and axial units are `z_th_units="um"`
or `"planes"`. An optional `max_displacement` adds a Euclidean limit and
requires compatible axial and lateral units in stacks. A valid link costs
lateral distance divided by `max_lateral_displacement`. Leaving either
endpoint unmatched costs `unmatched_cost`. A link must strictly improve on
leaving both endpoints unmatched. Unmatched detections in the current
observation receive fresh IDs. Tied optima follow SciPy's solver order on the
stable detection ordering. Equal scores can reflect ambiguous biology.
