# qlivecell.analysis API

Import the functions from `qlivecell.analysis`. Labels are integer NumPy arrays of shape YX or ZYX with zero background and positive instance IDs. One ID can occupy several disconnected components. A 3D ID has the same meaning in each plane. To analyze independently numbered 2D sections, pass each section separately. All raster results are independent arrays. Existing IDs and dtypes are preserved unless the requested identity edit requires an explicit change.

Specify `spacing=(sy, sx)` for YX or `(sz, sy, sx)` for ZYX, where each element is the size of one sample interval along that axis. Use positive finite values in one common unit, normally µm. Omit spacing to use unit sample steps. Linear, areal and volumetric results then use sample lengths, square samples and cubic samples respectively. The tests use float64 geometry. The API rejects explicit calibration outside its usable float64 range.

## Measurements

```python
measure_instances(labels, *, properties=None, spacing=None, connectivity=1,
                  border_axes=None, central_planes=None)
```

Returns a dictionary keyed by original Python integer ID, in ascending ID order. Each value is a dictionary of the chosen properties. Select a string for one property or an iterable of names. The default omits maximum diameter, components and solidity. The count-only family uses distinct label counts. The geometric path groups foreground indices once and crops only when it needs a mask. Empty rasters produce an empty dictionary.

| Property | Definition and units |
| --- | --- |
| `count` | Number of pixels in YX or voxels in ZYX. |
| `area`, `volume` | Count times the product of spacings. These properties are specific to YX and ZYX respectively. |
| `equivalent_diameter` | Diameter of a circle of the measured area or a sphere of the measured volume. |
| `maximum_diameter` | Maximum calibrated Euclidean distance between acquired foreground centers, including disconnected parts of an ID. A singleton has zero diameter. This is the convex-hull vertex distance used by the inspected tilesegment workflow. It differs from a subpixel contour Feret diameter and from distance within an object. |
| `central_plane` | Occupied Z plane nearest the mean foreground Z index, choosing the lower Z on a tie. Give `central_planes={external_id: z_index}` to measure an explicitly chosen occupied plane instead. |
| `central_plane_area`, `maximum_cross_sectional_area` | Number of sites on the selected or largest XY section times lateral pixel area. |
| `occupied_z_planes` | Count of different occupied Z indices. Empty intervening planes contribute zero. |
| `z_extent` | Inclusive axial span times Z spacing. It includes gaps and is one slice thickness for a single occupied plane. |
| `bbox` | Half-open intervals `((start, stop), ...)` in native axis order, in indices. |
| `border_contact`, `border_distance` | Any contact, or the minimum center-to-edge-sample-center distance over either face of each selected axis. Use `border_axes="yx"` in ZYX for lateral faces. Defaults to all axes. Contact is exactly distance zero, including singleton axes when selected. |
| `border_axis_distances`, `border_face_distances` | Optional tuples for the selected axes in native YX or ZYX order. The first property gives the minimum distance on each axis. The second gives `(low, high)` distances on each axis. Both use the scalar border measurement's units and center-to-edge-sample-center convention. An occupied singleton axis contributes zero at both faces. |
| `component_count`, `component_sizes`, `largest_component_fraction` | Connected component count, descending component sample counts, and largest count divided by instance count. Connectivity 1 uses shared faces. Connectivity 2 admits edges and in 2D corners. Connectivity 3 admits corners in 3D. |
| `extent` | Count divided by bounding-box sample count. |
| `aspect_ratio` | Longest over shortest calibrated side of the axis-aligned bounding box, including one interval for a singleton axis. It depends on orientation. |
| `solidity` | YX count divided by the pixel count in the rasterized scikit-image convex hull. Defined for individual IDs, including concavities and disconnected components. |

`central_planes` allows exact project-specific section selection without reading fluorescence inside the toolbox. Geometry-derived choices can differ from historical weighted centers. Alternative surface estimators, curvature, 3D solidity and local thickness are discussed in the campaign decision record.

## Distribution thresholds

```python
kde_threshold(values, *, bandwidth, kernel="linear", grid=None, grid_size=1024,
              min_prominence=0, selection="unique", minimum_mode="plateau")
gmm_threshold(values, *, criterion="valley", random_state=0, n_init=5,
              grid=None, grid_size=1024)
otsu_threshold(values, *, nbins=256)
percentile_threshold(values, percentile)
```

Pass a finite one-dimensional numerical sample. Thresholds have the input measurement's units. These numerical distributions are converted to float64. Keep IDs in the measurement dictionary and pass its measurement values separately.

- **KDE** uses linear or Gaussian kernels. Bandwidth is in measurement units. The optional strictly increasing grid controls resolution. When omitted, the grid spans the observed range. Candidate cuts are interior density minima between detected peaks. `min_prominence` is a peak prominence in density units. With the default `minimum_mode="plateau"`, a flat minimum uses the center grid sample chosen by SciPy. Set `minimum_mode="strict"` to require a sample strictly below both neighbors. Both modes require a minimum between detected peaks. `"first"` explicitly selects the earliest candidate.
- **GMM** fits two Gaussians with independent means and variances, weighted by fitted proportions. The fit uses $z=(x-\mu)/\sigma$, where $\mu$ is the sample mean and $\sigma$ is the sample standard deviation with one degree of freedom removed. The covariance regularizer $10^{-6}$ applies in these dimensionless units. The grid, means, standard deviations, valleys and intersections are reported in the supplied measurement units. The component densities and their sum are divided by $\sigma$ when converted back. Each component integrates to its mixture weight over the real line. The grid can truncate Gaussian tails. With `criterion="valley"`, the cut is a sampled minimum of the fitted weighted sum between the means. With `criterion="intersection"`, it solves $w_0 f_0(x)=w_1 f_1(x)$ between the means, where $w_i$ is component $i$'s fitted weight, $f_i$ its Gaussian density, and $x$ a measurement value. Inspect both candidate lists. An active selection also requires a resolved valley of the mixture on the evaluation grid.
- **Otsu** selects the two-class split from a float histogram of `nbins` bins. It can split a unimodal distribution and has no requirement for two density peaks.
- **Percentile** uses linear interpolation of the ordered observations for a percentile in [0, 100]. A singleton or constant sample still has a descriptive percentile.

Every report includes `threshold`, `status`, independent `values`, `candidates` and `method`. KDE and GMM add the grid, density and peak positions after estimation. GMM adds the ordered component densities, means, standard deviations, weights, valleys and intersections. Otsu adds counts and bin centers after building a histogram. The cut is `None` if a relevant method has too little data, a constant sample, no supported valley or cut, an unsuccessful fit or an unresolved choice. A GMM can report a weighted intersection even when its sum is unimodal and no threshold is selected. Fitting is reproducible with a fixed seed, input order and library versions. None of these methods filters masks or establishes a biological class.

## Whole-instance filtering

```python
select_instance_ids(measurements, criteria)
filter_instances(labels, instance_ids_to_filter, *, keep=True)
```

Give criteria as `{property: (minimum, maximum)}`. Each supplied bound is inclusive. Use `None` for one unbounded side. All criteria must pass. Boolean measurements can be selected with 0 and 1 bounds. Nonfinite measurements do not pass an active criterion. The selection returns a tuple of original IDs. Use `keep=False` to remove those IDs instead. A requested ID absent from the source has no effect. Every kept pixel and ID is copied exactly.

## Instance mask edits

```python
morph_instances(labels, operation, *, spacing=None, radius=None, min_size=None,
                max_hole_size=None, connectivity=None, ownership="conservative",
                on_empty="remove")
```

| Operation | Relevant parameter and exact action |
| --- | --- |
| `"erosion"` | Keep original foreground whose distance to background centers is strictly greater than `radius`. |
| `"dilation"` | Add eligible centers at distance at most `radius` from original foreground. |
| `"opening"` | Erosion followed by dilation of the eroded mask at the same radius. |
| `"closing"` | Dilation followed by erosion of the dilated mask on a zero-extended grid, clipped to the acquisition afterward. |
| `"fill_holes"` | Fill connected cavities whose area or volume is at most `max_hole_size`. The bound is required. Leave exterior-connected regions and cavities containing any other ID unchanged. |
| `"remove_fragments"` | Keep components with area or volume at least `min_size`, including equality. |
| `"largest_component"` | Keep the largest component, with ties going to the first component in native scan order. |

Distance operations use the calibrated native sample-center ball. Radius zero returns a copy. Interior distance treats the first unacquired axial sample beyond each face as background. This convention can affect thin stacks and border-touching instances. Component connectivity defaults to 1. Hole connectivity instead defaults to full diagonal connectivity so a cavity with a diagonal route to the exterior remains open. Specify connectivity explicitly when reproducing a different convention.

Additions may only claim original background. `ownership="conservative"` leaves sites claimed by multiple IDs unassigned. `"nearest"` chooses the smallest computed calibrated distance to the original masks, with exact computed ties left at zero. An original owner remains protected even if another edit removes its original foreground. `on_empty="remove"` allows an erased ID, `"keep"` restores that entire original mask, and `"raise"` reports the ID and stops. A closing crop may need temporary padding proportional to the radius in grid samples.

## Derived regions

```python
inner_regions(labels, radius, *, spacing=None, mode="ring")
outer_regions(labels, outer_radius, *, inner_radius=0, spacing=None,
              ownership="conservative", exclude_mask=None, exclude_cavities=False)
boundary_bands(labels, inside_radius, outside_radius, *, spacing=None,
               ownership="conservative", exclude_mask=None, exclude_cavities=False)
```

Inner bands select foreground with positive distance to background at most the radius. `mode="core"` selects the eroded remainder. Shells and rings use the same operations in ZYX and YX respectively. Exterior bands are restricted to original background with distance $d$ in $(r_i,r_o]$, where $d$ is the calibrated distance to the original mask, $r_i$ the inner offset and $r_o$ the outer limit. This is the difference of two closed-ball dilations for each original mask before assigning ownership. `boundary_bands` combines interior and exterior regions in one label raster.

Set `exclude_cavities=True` to keep only original background connected to an acquisition face. The test uses 8-connectivity in YX and 26-connectivity in ZYX, so a diagonal opening or a tunnel through another plane can connect to the exterior. It uses the union of all positive labels, so neighboring instances can enclose a cavity together. A nested labelled instance also contributes to this union. Extra `exclude_mask` sites block sampling after the cavity test. They do not determine connectivity. For `boundary_bands()`, this option changes only the exterior portion. A singleton Z axis places every voxel on an acquired face.

External regions exclude all original labelled sites and any site marked in the optional aligned Boolean `exclude_mask`. Use the latter to block extracellular space, edges or other segmentations when they are known. With nearest ownership, competition is among instances whose requested intervals contain that location. An offset shell can therefore belong to an eligible instance even if a closer instance excludes it with its own inner offset. All competing-distance policies match the morphology operations.

For a slice-based ERK-KTR geometry proxy, pass one XY segmentation and select the inner nuclear core and an offset exterior ring. When measured whole-cell boundaries are available, restrict the exterior to the intended cytoplasmic support. This operation does not reproduce the historical convex radial polygon expansion, measure fluorescence, or establish that a site is cytoplasm. For pure distance-based expansion, use `morph_instances(..., "dilation", ownership="nearest")`.

## Explicit identity edits and contacts

```python
compact_labels(labels)
merge_instances(labels, ids, *, target_id)
split_disconnected_instances(labels, *, connectivity=1)
instance_contacts(labels, *, spacing=None, return_regions=False)
```

- Compaction returns `(raster, old_to_new)` with ascending original IDs mapped to 1 through the number of IDs.
- Merge returns `(raster, old_to_new)` for the explicitly selected IDs. All selected IDs must be present. The target must belong to the selection.
- Split returns `(raster, old_to_ids)` with each original ID first in its result tuple. The largest component keeps the original ID, choosing the first in scan order on a tie. Other components get consecutive new IDs above the input maximum, in original-ID and component scan order. The result promotes to uint64 if needed. If capacity is exhausted it raises without changing the source.
- Contacts return a dictionary with sorted ID pairs. Each face between two nonzero labels contributes once. Its measure is the product of the spacings tangent to that face, giving length in YX and area in ZYX. Diagonal touches do not contribute. With `return_regions=True`, the result also contains a labelled raster of the original samples on both sides of each measured interface.
