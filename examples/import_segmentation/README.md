# Import previously computed segmentations

Use `cellSegTrack.import_segmentation()` when another tool or a manual annotation has already assigned instance masks on the acquisition grid. Construct `cellSegTrack` from the original microscopy images and choose a fresh results directory. Import validates the supplied observations, compacts external IDs, and writes native label rasters and the usual qlivecell experiment metadata. It preserves the exact voxel ownership supplied by the researcher. Segmentation accuracy still depends on those input masks.

## Choose the operation

| Operation | Purpose |
| --- | --- |
| `cST.import_segmentation(...)` | Ingest existing masks and use the declared scope to interpret repeated external IDs. |
| `cST.segment()` | Compute masks from the microscope images using the configured segmentation method. The ordinary segmentation workflow can associate independently predicted planes across Z when configured for 3D concatenation. |
| `cST.track()` | Compute temporal associations with the configured tracker. Use this explicitly when importing independent detections and wanting qlivecell to establish tracks. |
| `cST.load()` | Reopen saved masks and identities for inspection. Use this directly after importing already tracked masks with `label_scope="track"`. |
| `cST.plot()` | Open the desktop correction interface for the loaded experiment when a graphical session is available. |

Import performs no inference, cross-Z association, or temporal tracking. Grouping by equal IDs within a selected scope simply preserves the relationships represented by the supplied values. A later `track()` call computes associations and can change those identities.

## Public interface

```python
cST.import_segmentation(
    segmentations,
    label_scope="stack",
    axes=None,
    background_label=0,
    *,
    name_format=None,
)
```

| Parameter | Type and default | Meaning |
| --- | --- | --- |
| `segmentations` | Required NumPy array, string or path object, or ordered iterable of arrays and paths | Supply exact native integer labels. One array or NPY/TIFF file can represent the complete experiment. An iterable or directory supplies one complete acquired observation per entry. String and `pathlib.Path` files are supported. |
| `label_scope` | String, default `"stack"` | `"plane"` interprets an ID within one XY plane and one time. `"stack"` interprets it within one ZYX observation. `"track"` interprets it across the whole experiment. |
| `axes` | String or `None`, default `None` | Layout of a complete array/file or of each observation in an iterable/directory. Array and NPY layouts can be inferred from the native shape if unambiguous. TIFF uses identified decoded axes and can require explicit axes for unidentified dimensions. |
| `background_label` | Python or NumPy integer, or `None`, default `0` | External value excluded from object allocation. A signed sentinel such as `-1` is supported. `None` treats every distinct value as an object, including zero. The declared background may be absent from an observation. |
| `name_format` | Keyword-only string or `None`, default `None` | Required for a directory. Describe a basename with one positional decimal field for the acquisition source index. Supplying a format for a file, array or iterable raises `ValueError`. |

Use signed or unsigned integer NumPy arrays. Negative values are accepted only as the declared background. Booleans, floats, object arrays and masked arrays are rejected as segmentation inputs. Boolean and noninteger background values are also rejected.

### Axes and acquisition alignment

| Layout | Complete-array or single-file input |
| --- | --- |
| `YX` | One XY plane and one acquired time. |
| `ZYX` | One acquired time with one or more Z planes. |
| `TYX` | All acquired times for an experiment with one Z plane. |
| `TZYX` | All acquired times and all native Z planes. |

The array dimensions must match the source acquisition. Each entry of an ordered iterable or segmentation directory is a complete `YX` observation for a single-plane acquisition or a complete `ZYX` observation for a volume. Directory filenames encode time, so separate XY files cannot represent the Z slices of one time. The importer accepts no segmentation channel axis. An array or NPY of shape `(1, Y, X)` can be ambiguous between `ZYX` and `TYX` for an experiment with one plane and one time. Use explicit `axes` in that case.

The importer validates dimensions and observation coverage. Supply masks already aligned to the native acquisition grid and orientation. Shapes and file names cannot independently establish spatial registration. The original source images provide image metadata and calibration. The supplied segmentation is not resized or reoriented.

### Background, identity and return values

| Scope | Where matching external IDs identify the same object | Example lookup for an initial stored value |
| --- | --- | --- |
| `plane` | One time and one XY plane | `mapping[t][z][external_id]` |
| `stack` | All Z planes at one acquired time | `mapping[t][external_id]` |
| `track` | All acquired times and Z planes, including reappearances after gaps | `mapping[external_id]` |

Stored raster zero is reserved for background. Positive values identify imported objects. If external ID `70000` receives stored value `1`, its initial logical cell label is `0`. External IDs are compared in their original integer representation and can exceed `uint16` before import. The compact lookup depends on the number of distinct IDs in the current stack or plane. Its length is independent of the largest external ID.

`mapping` describes the positive values written at import, and `t` is the dense zero-based acquisition position. Empty planes retain empty dictionaries for plane scope. An empty observation returns an empty dictionary for stack scope. An entirely empty track import returns an empty global dictionary. Mappings are returned in memory. Reopening or subsequent tracking or corrections can change numeric labels.

For example, `background_label=-1` lets external zero identify a cell. To preserve external zero with no background at all, use `None`. A valid empty observation is an array filled with its declared background value. A missing observation is an input error, and an array filled with zero under `background_label=None` contains one object in each relevant scope.

### Files and directory correspondence

A complete `.npy`, `.tif` or `.tiff` file can be passed directly. For ordered input, pass one array or file per acquired time in source order. The sequence can mix arrays, strings and `Path` objects. A direct `.npy` can use inferred axes or explicit axes. For TIFF, an explicit `axes` must agree with the identified decoded dimensions. Unknown plane-stack axes require explicit axes. The decoded shape can omit singleton dimensions in OME-TIFF.

A directory requires a distinct `name_format`, separate from `batch_args["name_format"]` for the microscopy acquisition files. The decimal field matches acquisition source indices. A single microscope TIFF uses `0, 1, …`, while a source-image directory uses its resolved filename numbers. For indices `10, 11, 12`, the label files must identify exactly those indices. A sequence of filenames numbered `0, 1, 2` can be used as an explicit ordered sequence to declare their correspondence instead.

With `name_format="t{:04d}.npy"`, the explicit `.npy` extension is matched case-insensitively. Numeric width is ignored during matching, so `t0010.npy` and `t10.npy` both identify 10 and are duplicates if both exist. A stem-only `name_format="t{:04d}"` accepts matching `.npy`, `.tif` and `.tiff` files, including `.ome.tif` and `.ome.tiff`. The scan ignores unrelated entries, and all missing, unexpected and duplicate matching indices are checked before label decoding. The existing acquisition-directory resolver still requires consecutive source indices.

## Examples

### Native array

```python
from qlivecell import cellSegTrack

cST = cellSegTrack("image.ome.tif", "imported-array-results")
mapping = cST.import_segmentation(labels_yx, axes="YX")
cST.load()
```

### Files with already tracked identities

```python
from pathlib import Path

cST = cellSegTrack("movie.ome.tif", "imported-file-results")
mapping = cST.import_segmentation(
    Path("external-labels.npy"), label_scope="track", axes="TZYX", background_label=-1,
)
cST.load()
```

### Directory with indices 10, 11 and 12

```python
cST = cellSegTrack("acquisition", "imported-directory-results",
                   batch_args={"name_format": "frame{:04d}"})
mapping = cST.import_segmentation("label-directory", axes="ZYX", name_format="t{:04d}")
cST.load()
```

For differently numbered exports, use an explicit sequence in acquisition order, such as `["export0.npy", "export1.tiff", "export2.npy"]` for the same three acquired times. Use a fresh results directory per import. Call `cST.plot()` in a desktop session when ready to correct or inspect the loaded results.

## Memory, validation and limits

- NPY inputs are memory-mapped read-only. Array input can be supplied as an iterable to keep one observation in memory at a time. Ordered file and directory inputs are read incrementally, one observation per file. A single TIFF movie requires full-series decoding into memory before frame-by-frame remapping.
- External TIFFs must be self-contained and have one series and one resolution. The decoded layout must be YX, ZYX, TYX or TZYX and match the supplied input form and source. Channel-bearing or differently ordered axes, multiple series, image pyramids, linked OME-TIFF files, and missing OME pages are rejected. Lossless compression depends on available decoder support.
- Plane scope uses one XY section's remapping workspace and a compact output stack. Stack and track scopes remap one complete ZYX observation at a time. Temporary results are staged on disk before publishing the complete experiment.
- The persistent raster is `uint16` and permits 65,535 object identities. Plane scope counts independent plane-local objects across the experiment. Stack scope counts independent objects per observation across the experiment. Track scope counts distinct global IDs, so a repeat appearance consumes no new identity. Exceeding capacity raises `OverflowError` before publication. Lateral dimensions must fit the current native XY coordinate representation.
- Each acquisition observation must be supplied, including empty ones, and the results directory must be fresh. The constructor's empty `backup/` is allowed. Existing results or unrelated contents raise `FileExistsError`. Missing input files raise `FileNotFoundError`. Invalid layouts, coverage, filename associations and negative object IDs raise `ValueError`. Invalid array or parameter types can raise `TypeError`. A failed ingest does not publish an incomplete result set.
- The importer preserves source image and segmentation inputs. External lineage and mitosis or apoptosis annotations are outside the importer interface.

## Executable notebooks

Open any notebook in a Python Jupyter kernel with the current qlivecell installed. Each creates its own synthetic input and output files with `TemporaryDirectory`. No working-directory assumptions, downloaded datasets, models or checkpoints are required. Run all cells in order. The temporary directory stays available while its `temporary` object remains alive in the kernel. A fresh execution creates a new directory. Static figures are shown inline and saved in that run directory. To keep generated results after the kernel ends, copy the files you want to retain while the run directory is still available.

| Notebook | Workflow |
| --- | --- |
| [01 Import arrays](01_import_arrays.ipynb) | Ingest a native YX label array and compare saved and reopened ownership. |
| [02 Label scopes](02_label_scopes.ipynb) | Compare plane, stack and track identity on the same TZYX movie. |
| [03 Background and mapping](03_background_and_mapping.ipynb) | Interpret background sentinels, wide external IDs and compact values. |
| [04 Import files](04_import_files.ipynb) | Compare arrays, NPY, TIFF and ordered mixed inputs. |
| [05 Import directories](05_import_directories.ipynb) | Match filenames to nonzero acquisition indices, then validate expected failures. |
