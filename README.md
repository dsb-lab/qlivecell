# qlivecell

**qlivecell** is an open-source Python package for **semi-automatic cell segmentation and tracking in multichannel 2D/3D time-lapse microscopy**, with a strong focus on **fast manual curation** and **annotation of cellular events** (e.g., mitosis and apoptosis).

It provides a modular pipeline that combines state-of-the-art segmentation methods with point-based tracking, efficient handling of large movies through batch processing, and an interactive user interface designed to quickly correct segmentation/tracking errors.

> Repository: https://github.com/dsb-lab/qlivecell

---

## Key features

- **2D and 3D segmentation workflows**
  - Integrates **StarDist** and **Cellpose** segmentation models.
  - Supports a **2D-to-3D concatenation** strategy for anisotropic stacks (segment in 2D, link masks across z).

- **3D mask building + automatic correction utilities**
  - Slice connection across z using a distance-based linking criterion.
  - Detection and correction of over-concatenated masks using combined intensity/overlap profiles.
  - Tools to remove **debris** (size filtering), and to split long/overlapping masks using length-based thresholds.

- **Cell tracking**
  - **Greedy tracking** (fast, distance-based).
  - **Hungarian tracking** (distance + volume + shape; configurable weights).

- **Interactive curation & annotation UI**
  - Matplotlib-based GUI with keyboard-driven actions for efficient curation.
  - Visualization of masks/outlines/centers over raw data and multichannel inspection.
  - Support for annotation of events in time and space.

- **Batch mode for large datasets**
  - Processes data in time batches to reduce memory usage.
  - Propagates label corrections forward in time via correspondence structures.

- **Interoperability**
  - Outputs stored in portable formats (e.g., NumPy `.npy` label masks), easy to use with external tools.
  - Optional integration with **napari** for visualization workflows.

---

## Installation

qlivecell 0.1.0 requires Python 3.11 or later. From a checkout, create and
activate a virtual environment, then install the features you use.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The base install supports tracking, saved results, and Matplotlib. Add `qt`
for PyQt6, `napari` for the 3D viewer, or `cellpose` for Cellpose. For
StarDist, select its extra and **one** TensorFlow extra per environment.

| StarDist environment | Install from the checkout |
| --- | --- |
| CPU | `python -m pip install -e '.[stardist,tensorflow,qt]'` |
| CUDA 12 (Linux) | `python -m pip install -e '.[stardist,cuda12,qt]'` |
| CUDA 13 (Linux, release candidate or newer) | `python -m pip install -e '.[stardist,cuda13,qt]'` |

Use separate environments when switching between CUDA 13 and the standard
TensorFlow distribution. pip combines requested extras, and both distributions
write the same `tensorflow` package files. qlivecell detects the overlapping
installs at import. StarDist also needs a model checkpoint, which
`StarDist2D.from_pretrained(...)` downloads on first use. [TensorFlow installation guide](https://www.tensorflow.org/install/pip) · [CUDA 13 wheels](https://pypi.org/project/tensorflow-cuda13/)

Cellpose `2.x` and `3.x` use their legacy channel configuration. With
Cellpose `4.x`, use `models.CellposeModel`. The model receives channels in
input order by default. To select channels explicitly, pass a legacy channel
pair in `segmentation_args`. qlivecell applies that selection before
inference because Cellpose 4 ignores the old `channels` parameter. Cellpose 4
uses different checkpoints and
model architectures, so upgrading the model can change masks. Use
`gpu=False` for CPU inference. For GPU inference, install the PyTorch
build for your driver and platform before adding qlivecell's `cellpose`
extra, then verify `torch.cuda.is_available()`. The TensorFlow extras
configure StarDist's runtime. [Cellpose settings](https://cellpose.readthedocs.io/en/latest/settings.html) · [PyTorch installation](https://pytorch.org/get-started/locally/)

### Linux display troubleshooting

When qlivecell launches its Matplotlib curation or napari viewer on a Wayland
session, it prefers Qt's native Wayland plugin and includes XCB as a fallback
if `DISPLAY` is set. On X11, Qt uses its default platform. qlivecell honors
`QT_QPA_PLATFORM` and the Matplotlib backend already selected by the caller.

- If you already have a Qt application, set its platform before that application
  starts. To diagnose plugin loading, launch the script with
  `QT_DEBUG_PLUGINS=1 QT_QPA_PLATFORM=wayland python your_script.py`.
- On X11 or XWayland, try `QT_QPA_PLATFORM=xcb` for a single launch. Qt 6's
  XCB plugin needs the system X11 libraries, including `libxcb-cursor0` on
  Ubuntu. If a runtime library is missing, use native Wayland where available
  or ask the system administrator to provide the library.
- Use `MPLBACKEND=Agg` for headless Matplotlib runs. For Qt tests without a
  display, use `QT_QPA_PLATFORM=offscreen MPLBACKEND=QtAgg`.

[Qt platform selection](https://doc.qt.io/qt-6/qpa.html#selecting-a-qpa-plugin) · [Qt Linux runtime requirements](https://doc.qt.io/qt-6/linux-requirements.html)

---

## Quickstart

The minimal workflow with **qlivecell** consists of:

1. Initializing a `cellSegTrack` object
2. Running or loading segmentation & tracking
3. Inspecting and curating results using the built-in GUI

```python
from qlivecell import cellSegTrack

cST = cellSegTrack(
    "path/to/image_data",
    "path/to/output",
    channels=[0], 
    segmentation_args={...},
    concatenation3D_args={...},
    tracking_args={...},
    error_correction_args={...},
    batch_args={...},
    plot_args={...}
)

# Run segmentation + tracking
cST.run()

# or load existing results
# cST.load()

# Launch interactive curation 
# cST.plot()

```

### TIFF filenames and time indices

`cellSegTrack` accepts a single TIFF containing the experiment or a directory
with one TIFF per time point. In a directory, the file sequence supplies the
movie's time axis. Each TIFF must represent a single time point.

The input path determines whether qlivecell opens a single file or discovers
files in a directory. Both `.tif` and `.tiff` are recognized regardless of case.
For a directory, set `batch_args["name_format"]` to identify one numerical
field in the filename stem. For example, `{}` matches numerical stems,
`t{:04d}` matches names such as `t0010.tif`, and `well7_t{}_ch2` identifies
the time field between fixed literals. The field matches digits, and qlivecell
opens the actual filenames with their original padding. Subdirectories and
filenames outside the pattern are skipped.

The original filename IDs must be unique and consecutive. They can start
at any nonnegative integer. qlivecell sorts the paths numerically, so
`t0010.tif` through `t0012.tif` correspond to global internal indices 0 through
2. At each position, `image_files[t]` holds the resolved path and
`source_indices[t]` its original filename ID. The filename ID alone gives no
physical acquisition time. Batch-local indices are positions within the loaded
batch. A single TIFF uses positions along its normalized T axis as source
indices.

Changing batch size or overlap reuses the same source order. The lower-level
reader selects positions in this order, including repeated or reordered
positions. Set `batch_args={"name_format": "t{:04d}"}` to read names such as
`t0010.tif`.

### Internal raster filenames

Choose the results directory when constructing `cellSegTrack`. qlivecell
writes one internal label raster per dense global time index, starting at
`0.npy`, alongside `info.json`. For example, `t0010.tif` through `t0012.tif`
map to `0.npy` through `2.npy`, respectively. Source naming, padding, batch
size and overlap have no effect on the internal filenames. `name_format`
selects input TIFFs. The former `name_format_save` batch argument has been
removed. Exported TIFFs, including TIFFs written by `separate_times_hyperstack()`,
retain their own filename controls.

Segmentation can start in an empty results directory. Tracking and reopening
read the expected rasters by global index and report the path of any missing
raster. Files outside the expected set are ignored. Older results already
using canonical filenames can be opened as before. Results saved with custom
raster names require the software version that wrote those names. Use a
separate results directory when generating a new canonical result set.

### TIFF input axes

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

### TIFF directory compatibility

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

### Input dtype and intensity range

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

The splitter uses ImageJ TIFF where the writer can preserve the pixels and
page dimensions, and shaped TIFF otherwise. The current reader defaults
Z spacing to 1 for shaped TIFF, including singleton-width splits from
calibrated ImageJ inputs. Calibration and metadata preservation are tracked
in M2.5 and M2.6.

## Examples

The scripts under [examples/artifitial_data](examples/artifitial_data) generate
synthetic 2D and 3D TIFF time series and run StarDist segmentation, tracking,
and manual curation. Run the generator for the desired dimensionality before
the matching tracking script.

---

## Documentation

A full, stable API reference is currently under active development.

In the meantime, users are encouraged to refer to the `examples/` folder, which contains
fully working and well-annotated scripts illustrating all major workflows
(segmentation, tracking, curation, and embryo segmentation).
These examples should be considered the primary usage guide for the current release.

### Future configuration

Python parameter dictionaries, JSON files and the napari interface will feed
one internal configuration dictionary with logical parameter groups,
centralized defaults and shared validation. The effective serializable
configuration will be saved alongside experiment results. Runtime objects
such as initialized segmentation models will be kept separate. Configuration
dataclasses are currently unnecessary.

`axes`, `dtype` (`None`, `"uint8"` or `"uint16"`) and `intensity_range`
(`None` or `(low, high)`) belong to input configuration and are exposed
through `batch_args` until the M10 public configuration redesign. Save the
effective conversion settings alongside results so reopening the original TIFFs
reproduces the same analysis input.

### Temporal input roadmap

- **M2.4** establishes ordered source paths and original observation mapping,
  validates source compatibility, decouples result filenames from input names,
  and verifies source association across saving and reopening.
- **M2.5** investigates actual acquisition times, separates elapsed time from
  internal frame positions, and prepares calibration for nonconsecutive
  observations.
- **M4** investigates tracking across missing acquisitions, including
  elapsed-time displacement constraints, permitted gap lengths, and uncertainty.
  Missing acquisitions differ from valid frames with missing detections.
  Segmentation masks and biological observations must come from real observations.
- **M5** preserves and validates the effective source mapping on reopening and
  considers how recovery fits the future workflow for explicitly excluding
  corrupted or unusable observations, including files with incompatible headers
  or unreadable pixel payloads.
- **M7** will review overlap-only terminal batches, observed in 7,110 of the
  13,950 configurations tested for M2.4.3.1. For nonempty experiments, evaluate
  `max(1, 1 + ceil((total_times - batch_size) / stride))`, where
  `stride = batch_size - batch_overlap`. Verify navigation, overlap handling,
  cache management, manual corrections, deferred propagation and persistence
  before changing established batch schedules.
- **M8 and M11** provide visualization of acquisition gaps and allow users to
  identify and explicitly exclude unusable observations.
- **M10** defines explicit temporal selection, subsampling, and exclusion in
  the public API and integrates temporal input settings into the universal
  configuration dictionary.

Dense internal indices cover processed observations only. For example, valid
acquisition indices 0, 1, 3, 4 and 6 could map to internal positions 0 through
4 while retaining the original association. Future options such as
`exclude_times` and `allow_missing_times` are illustrative.
