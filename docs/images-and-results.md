# Images, calibration and saved experiments

An **image** is a YX plane. A **stack** is a spatial ZYX array. A **hyperstack**
contains time and/or channels and is normalized internally to TZCYX. A native
**label raster** stores the integer ID of the instance at each acquired pixel
or voxel. Segmentation IDs within an observation and temporal tracking IDs
have distinct scopes.

## TIFF filenames and time indices

`cellSegTrack` accepts a single TIFF containing the experiment or a directory
with one TIFF per time point. In a directory, the file sequence supplies the
movie's time axis. Each TIFF must represent a single time point.
TIFFs must be self-contained. Linked OME-TIFF datasets that depend on
other files for image data are rejected.

The input path determines whether qlivecell opens a single file or discovers
files in a directory. The extensions `.tif`, `.tiff`, `.ome.tif` and
`.ome.tiff` are recognized regardless of case.
For a directory, set `batch_args["name_format"]` to identify one numerical
field in the filename stem. For example, `{}` matches numerical stems,
`t{:04d}` matches names such as `t0010.tif`, and `well7_t{}_ch2` identifies
the time field between fixed literals. The field matches digits, and qlivecell
opens the actual filenames with their original padding. Subdirectories and
filenames outside the pattern are skipped. The pattern `{}` matches both
`10.tif` and `10.ome.tif`. An explicit suffix such as `{}.ome` still
matches the literal filename stem. Two files that match the same
numeric ID are rejected, including when their extensions differ.

The original filename IDs must be unique and consecutive. They can start
at any nonnegative integer. qlivecell sorts the paths numerically, so
`t0010.tif` through `t0012.tif` correspond to global internal indices 0 through
2. At each position, `image_files[t]` holds the resolved path and
`source_indices[t]` its original filename ID. Acquisition time comes from calibrated timestamps or intervals. Batch-local indices are positions within the loaded
batch. A single TIFF uses positions along its normalized T axis as source
indices.

Changing batch size or overlap reuses the same source order. The lower-level
reader selects positions in this order, including repeated or reordered
positions. Set `batch_args={"name_format": "t{:04d}"}` to read names such as
`t0010.tif`.

## Internal raster filenames

Choose the results directory when constructing `cellSegTrack`. Each internal
label raster is named `{source_index}.npy`, using the unpadded acquisition
index. For example, `t0010.tif`, `t0011.tif`, and `t0012.tif` produce
`10.npy`, `11.npy`, and `12.npy`. Tracking and annotations still use global
positions 0, 1, and 2. A loaded batch uses its own positions starting at zero.
For a single TIFF the source indices are positions on the normalized T axis,
so its raster filenames start with `0.npy`.

Segmentation can start in an empty results directory. Tracking and reopening
access the expected rasters directly by source index. Missing raster errors
include the source-index filename. Files outside the expected set are ignored.
`name_format` selects input TIFFs. Exported TIFFs, including TIFFs written
by `separate_times_hyperstack()`, retain their own filename controls.

Use a separate results directory for each independently tracked experiment
or temporal section. Each session has its own metadata and cell labels.

## Source association on reopening

Finishing segmentation stores a `source` record in `metadata.json`. For a
TIFF directory, it records the ordered relative filenames and the acquisition
index of each observation. For a single TIFF, it records the filename and
uses positions on the normalized time axis. The saved frame count and Z, Y,
and X dimensions are reused. The source record adds the channel count,
resolved non-singleton axis order, native dtype, analysis channel, and
any effective intensity scaling. A common axis order or dtype is stored once.

When reopening, qlivecell compares the source record with the experiment
supplied to the new tracker before reading or rewriting label rasters.
`load(restore_metadata=False)` still reads saved metadata to check the source
and calibration. In-memory annotations are retained. Batch size, overlap, and
display settings can change. Moving intact inputs is supported when their
relative filenames and interpretation are preserved. Equivalent filename
patterns and axis or conversion settings are accepted when they resolve to
the same association and effective interpretation. Supply input settings when
constructing the tracker. Header information is captured at construction, so
use stable input files for the duration of a tracker session.

Original microscopy files are immutable inputs. qlivecell must never
overwrite or modify them. Source association validation checks filenames,
acquisition indices, structural compatibility, and effective image
interpretation. Pixel content identity remains unverified. Researchers must
preserve the original microscopy images and use them when reopening results.

Saved results need compatible source and calibration records. qlivecell accepts
the legacy `info.json` filename when that file contains the required metadata.
A successful save migrates it to `metadata.json`. The simultaneous presence
of both names is a conflict. For a legacy result without compatible records,
use the original software environment or compute a new result in a separate
directory.

## TIFF input axes

`batch_args["axes"]` defaults to `None`. qlivecell uses reliable axis metadata
or an unambiguous layout, such as a single grayscale plane, automatically.
If the axes of a multidimensional TIFF are ambiguous, supply an axis string
in the order of the decoded dimensions of **each individual TIFF**. Use
`T` (time), `Z` (depth), `C` (channel), `Y` (row) and `X` (column). Each
letter can appear once, and `Y` and `X` are required.

| Input | Axis setting |
| --- | --- |
| Conventional 2D grayscale TIFF | Default (`None`) |
| Single volume with declared `ZYX` axes | Default (`None`) |
| Single 2D time-lapse TIFF with an unidentified frame axis | `batch_args={"axes": "TYX"}` |
| Multichannel OME-TIFF with reliable axis metadata | Default (`None`) |
| Directory of unlabeled grayscale volumes stored as `ZYX` | `batch_args={"axes": "ZYX"}` |
| Directory of unlabeled multichannel volumes stored as `ZCYX` | `batch_args={"axes": "ZCYX"}` |

Set `axes` when constructing `cellSegTrack`. qlivecell transposes the decoded
array to `TZCYX` and inserts length-one axes for missing dimensions, preserving
pixel values and dtype. It rejects unresolved ambiguity, declarations that
conflict with known axes, unsupported axes such as RGB samples (`S`), and
files with multiple image series.

## TIFF directory compatibility

Each TIFF must contain exactly one time point after axis normalization. All
files must have the same normalized Z, C, Y, and X dimensions. Different
declared axis orders and omitted singleton axes are accepted when those
dimensions match. Native loading and automatic full-range scaling require a
common source dtype. Explicit intensity bounds allow mixed source dtypes
when each file supports rescaling.

The tracker checks all resolved TIFF headers once at initialization, before
decoding images or writing segmentation rasters. The reader also checks
decoded arrays before selecting channels or stacking them. Rescaling rejects
non-finite values in the selected pixels.

## Experiment calibration

The tracker resolves one calibration from the TIFF headers when it is
constructed. Read it in `cST.calibration`. It stays the same when the batch
size, overlap, or loaded observations change.

Supply a `calibration` dictionary when you know values that are missing from the
TIFFs. Spatial sizes are in micrometres in `(Z, Y, X)` order. Time is in seconds.

```python
calibration = {"voxel_size_um": (1.5, None, None), "time_interval_s": 300}
cST = cellSegTrack("path/to/image_data", "path/to/output", calibration=calibration)

# Alternatively, for a four-observation acquisition with irregular timing:
irregular_calibration = {"elapsed_times_s": [0, 300, 610, 920]}
```

`None` leaves a value unspecified. Supply either `time_interval_s` or
`elapsed_times_s`. Sizes and intervals must be finite and positive. Elapsed
times must be finite, nonnegative and strictly increasing. Manual values
agreeing with TIFF metadata are accepted. Set `override_metadata=True` with
the replacement value to override a disagreement and receive a warning.
This override applies to valid values compared during experiment calibration.
An individual TIFF with malformed calibration can still be rejected during
metadata extraction.

Directory TIFFs must agree on each known spatial dimension after unit
conversion. A consistently declared value can supply that dimension for
other files, with a warning. qlivecell combines complementary declarations
before making any assumption. If exactly one lateral size is still missing,
qlivecell warns and assumes it equals the known lateral size. Independently
known X and Y sizes are preserved. Unknown Z or entirely unknown XY sizes
stay unspecified.

Reliable recorded observation times take precedence over nominal intervals.
A single OME-TIFF can provide recorded plane times for each observation.
For a directory, qlivecell uses a complete sequence of strictly increasing,
timezone-qualified OME acquisition timestamps. With incomplete timestamps,
a consistent declared interval can be used if the known timestamp gaps
agree. Filenames, filesystem times and per-file relative plane offsets
supply no elapsed timeline. ImageJ `finterval` describes the acquisition
interval. ImageJ `fps` controls playback.

`cST.calibration["elapsed_times_s"]` is relative to the first processed
observation for both recorded and manual times. For example, observation
times `[5, 35, 95, 125]` produce `[0, 30, 90, 120]` seconds. Changing the
origin preserves the gaps. The calibration retains one effective frame
interval or elapsed-time vector. Both are `None` when timing is unknown.

`cST.calibration` is the authoritative experiment calibration. The tracker
resolves it during source header inspection. Batch loading reads pixels
without reinterpreting calibration. `tif_reader_5D()` returns pixels and
normalized source calibration for a standalone TIFF. `read_split_times()`
returns the requested pixel or raster array.

Native spacing follows ZYX order. Some legacy internal cell centers carry
ZXY indices. Physical
lateral distances multiply X by the X pixel size and Y by the Y pixel
size. For example, with `[1.5, 0.30, 0.20]` µm, four pixels represent
0.80 µm along X and 1.20 µm along Y. Unknown or inapplicable Z is `None`.
TIFF metadata retains its format-specific field names.


## Reopening calibrated results

Run `cellSegTrack(images, results)` followed by `cST.load()` to reopen
an experiment with its original calibration. Reuse the image input
settings that define the saved source association. Batch size, overlap
and display settings can change.

`metadata.json` stores the effective calibration and the manual choices used
to resolve it. For example, a manual X spacing and interval can produce
this record when the TIFF supplies Y spacing but lacks Z spacing.

```json
{
  "calibration": {
    "voxel_size_um": [null, 0.30, 0.20],
    "time_interval_s": 300,
    "elapsed_times_s": null
  },
  "manual_calibration": {
    "voxel_size_um": [null, null, 0.20],
    "time_interval_s": 300
  }
}
```

`manual_calibration` is empty for metadata-only calibration. It preserves
supplied axes, the chosen timing representation with elapsed times relative
to the first observation, and `override_metadata: true` when requested.
qlivecell uses those choices to resolve current TIFF declarations, checks
the result against the saved effective calibration, and restores the
saved values. Source declarations are read from the TIFF headers.

You can explicitly supply calibration when reopening as a compatibility
check. Omitted values and `None` axes leave the saved choices in place.
`override_metadata` cannot change either the restored override policy or
the effective calibration. Use a separate results directory to process
with different calibration. Equivalent normalized spatial values are
accepted within the TIFF comparison precision. Equivalent regular and
explicit timelines are accepted when there are at least two observations.
A single elapsed time of zero conveys no time interval. Unknown values
remain distinct from known physical quantities.

Changes in source declarations are detected when they affect the
calibration resolved with the original choices or conflict with those
choices. A change masked by an original override cannot be identified
from the saved calibration. No source declaration history is stored.
Malformed calibration, obsolete fields and older results without both
records are rejected before saved rasters are loaded.

The OME-TIFF splitter writes each known physical dimension independently
from the source header. Reopening resolves experiment calibration separately.
The OME-TIFF label exporter writes each known physical dimension from the
effective experiment calibration.

## Input dtype and intensity range

Supply these settings in `batch_args` when constructing a tracker. The same
keyword arguments apply to `read_split_times()` and
`separate_times_hyperstack()`. Reuse the same settings when reopening the
original TIFFs. Use the defaults to open TIFFs that were already converted.

```python
# Preserve original pixels and dtype (the default)
batch_args = {"dtype": None, "intensity_range": None}

# Map the full uint16 range (0–65535) to uint8
batch_args = {"dtype": "uint8"}

# Map a 12-bit acquisition stored as uint16 to uint8
batch_args = {"dtype": "uint8", "intensity_range": (0, 4095)}

# Map floating-point images with known bounds to uint16
batch_args = {"dtype": "uint16", "intensity_range": (-0.5, 1.5)}
```

Conversion targets are `uint8` and `uint16`. A target dtype alone uses the
full source dtype range, from zero to `np.iinfo(source_dtype).max`. This
works with `uint8`, `uint16` and `uint32` sources. If the source and target
dtypes match, this setting preserves the original pixels. Automatic scaling
uses the storage dtype even when the observed image occupies only a small
part of its range.

A finite, increasing `intensity_range` overrides the source range, including
when the source and target have the same dtype. Signed integers up to 32 bits
and `float32` and `float64` sources require explicit bounds. Unsigned integers
up to 32 bits also support explicit bounds. The transformation clips to the
specified interval, scales to the full target range using float64 arithmetic,
and rounds to the nearest integer with ties to even. Values extremely close
to a rounding boundary can be affected by float64 arithmetic. The same
transformation applies across channels, time points, batches and input layouts.

Clipping and rounding can lose information when the target range or resolution
cannot represent the source intensities. Increasing bit depth cannot recover
information already lost. Conversion can affect segmentation, tracking and
intensity-weighted centers. Display contrast changes only the rendered image.

A smaller target reduces resident hyperstack memory and uncompressed split
TIFF storage. A single movie TIFF still decodes in full at its original dtype.
Directory loading converts selected frames into the destination hyperstack,
and splitting reuses an output frame buffer.

The splitter writes one OME-TIFF per observation, for example `0.ome.tif`.
The default folder name removes the final TIFF suffix from the source
filename, so `movie.ome.tif` writes to `movie.ome/`. Output preserves
the source's known physical sizes and OME channel names.
Native output supports `uint8`, `uint16`, `uint32`, `int8`, `int16`,
`int32`, `float32` and `float64`. Other output dtypes are rejected
before decoding.

## Acquisition timing in split datasets

Use `separate_times_hyperstack()` to split a movie, then select the resulting
folder as the image input for `cellSegTrack`. Qlivecell reads the source timing
automatically. For example, a 300-second nominal interval is written as OME
`TimeIncrement` and recovered from the TIFF headers. Recorded plane times
use OME `DeltaT` on their original Z plane and channel. Each split file has
a local time index of zero.

A timezone-qualified acquisition date can anchor recorded times when the
first observation has `DeltaT=0` and the derived dates represent every
time exactly. When independent TIFFs cannot recover the timeline, the
splitter writes `qlivecell_dataset.json` alongside them. This can happen
for both regularly spaced and irregular recorded observations. This manifest
records three frames at 0, 300 and 610 seconds.

```json
{
  "image_files": ["0.ome.tif", "1.ome.tif", "2.ome.tif"],
  "elapsed_times_s": [0, 300, 610]
}
```

Keep the manifest with the TIFFs. To move the experiment to another
computer or folder, copy the complete split folder and keep the filenames.
The manifest uses relative names in numeric observation order. Qlivecell
checks those names and all times before decoding images. A damaged or
incompatible manifest raises an error. If the manifest is missing, the
folder can look like an ordinary TIFF directory and only its header timing
can be recovered.

Complete and partial reliable TIFF dates must agree with the manifest
where they overlap. Recorded times take precedence over a nominal cadence.
For a new experiment, an explicit manual timing override follows the usual
`override_metadata=True` rules once the source metadata is consistent.
Previously processed results still require compatible calibration. The
manifest describes input images. The separate results `metadata.json` records
the experiment's effective calibration.

## Split, batch and export

Use `tifffile.imwrite()` for general TIFF writing. qlivecell's splitter and
label exporter write OME-TIFF. Use the splitter when opening a single full
movie would exceed available memory. Storage remains based on TIFF inputs
and native NumPy label rasters.

`batch_args["batch_size"]` defaults to 5 and `batch_overlap` to 1. Set a
positive integer batch size and a nonnegative integer overlap smaller than
the batch size. A TIFF directory decodes the observations required by an
operation. A single movie TIFF can still require full acquisition decoding.
External inference tiling operates on prepared images and volumes and does
not change TIFF decoding.

## Exporting segmentation and tracking labels

Import the existing export function from `qlivecell.qlivecell`. Supply the
complete set of cells you want to rasterize, with times expressed as zero-based
global observation positions in the experiment. For a fully loaded experiment,
the call below saves `labels.ome.tif` in the output directory.

```python
from qlivecell.qlivecell import save_4Dstack_labels

save_4Dstack_labels(output_directory, "labels", cST.jitcells, cST.metadata)
```

The exporter places the supplied masks on the full experiment grid from
`cST.metadata`. Observations with no supplied cells remain background. In batch
mode, `cST.jitcells` holds the current batch and uses batch-local times.
Exporting that list with full-experiment metadata would place those cells
at the corresponding early positions. Use the example only when the loaded
cells cover the experiment, or provide cells already expressed in global
positions. Export does not load other batches. Source filename numbers are
separate from global observation positions.

The output has native TZYX dimensions and unsigned 16-bit labels. Zero is
background. Each cell's value is its tracking label plus one. The export
includes known effective physical sizes and observation timing, including any
approved manual calibration. Nominal intervals use OME `TimeIncrement`.
Recorded times use OME `DeltaT` on Z=0, C=0 of each observation.

Choose a new filename stem in an existing output directory. Existing files
are protected from overwrite. The export allocates one dense label raster
requiring `2 × T × Z × Y × X` bytes in addition to the cell objects already in
memory. The writer automatically selects BigTIFF for sufficiently large
uncompressed outputs. Multi-gigabyte interoperability remains to be verified.

Use qlivecell, tifffile or Bio-Formats for numeric data. In Fiji, use the
Bio-Formats Importer for OME axes and spacing. Read the OME metadata for exact
irregular times, since Fiji's display can show a single average interval.
TIFF export is for interchange. Qlivecell continues to use its NPY
rasters and `metadata.json` for reopening and editing experiments.

## Save and reopen

`segment()` writes the native observations' label rasters and metadata.
`track()` updates instance IDs on those masks. `run()` does both for a movie
and reopens it. Use a separate results directory when rerunning inference or
calibration, because segmentation can replace existing files at the expected
paths. `load()` validates native raster dimensions and can save the
loaded state or migrate its metadata. Keep a separate copy before manual
editing, and retain the original microscopy images alongside the results.
The [import guide](../examples/import_segmentation/README.md) explains the
fresh-destination requirement for previously computed labels.
