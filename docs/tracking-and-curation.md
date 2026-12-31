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

In both trackers an axial displacement above the threshold substitutes a
finite distance of 100. It can still pass a larger Greedy lateral cutoff
or be selected in Hungarian assignment. The Hungarian `"volume"` term
compares pixel counts on representative planes. The `"shape"` term uses
directed Hausdorff distance between native outlines. Mixing distance,
outline geometry and pixel counts combines different numerical scales.
A change in physical calibration can change the best assignment even when
the ranking by displacement alone is unchanged.

Set acquisition timestamps in `calibration`, with `time_interval_s` or
`elapsed_times_s`. Timing is used in saved calibration and display;
association still uses adjacent observation positions. [Calibration reference](images-and-results.md#experiment-calibration)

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
