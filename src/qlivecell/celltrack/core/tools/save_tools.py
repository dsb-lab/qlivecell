import dataclasses
import json
import os

import numpy as np
from numba import njit

from ..dataclasses import LABEL_DTYPE, cellSegTrack_info
from .cell_tools import create_cell, outline_from_mask_nb
from .ct_tools import (_apply_label_changes, _as_label_changes, _as_label_raster,
                       _check_label_changes, _check_label_destination, _check_label_raster,
                       compute_labels_stack)
from .experiment_calibration import normalize_manual_calibration
from .input_tools import (_check_directory_frame, _check_dtype_args, _rescale_bounds,
                          _write_dtype_frame, resolve_image_files, _read_tiff_pixels,
                          validate_tiff_sequence)
from .tools import correct_path
from skimage.exposure import rescale_intensity


class EnhancedJSONEncoder(json.JSONEncoder):
    def default(self, o):
        if dataclasses.is_dataclass(o):
            return dataclasses.asdict(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.uint16):
            return int(o)

        return super().default(o)


class CellJSONDecoder(json.JSONDecoder):
    def __init__(self, *args, **kwargs):
        json.JSONDecoder.__init__(self, object_hook=self.object_hook, *args, **kwargs)

    def object_hook(self, d):
        if "label" in d:
            label = d["label"]
            zs = d["zs"]
            times = d["times"]
            masks = d["masks"]
            outlines = []
            for t, maskst in enumerate(masks):
                outlines.append([])
                for z, masksz in enumerate(maskst):
                    mask = np.asarray(masksz)
                    if mask.shape == (0,):
                        mask = mask.reshape(0, 2)
                    if mask.ndim != 2 or mask.shape[1] != 2:
                        raise ValueError("Mask coordinates must be XY pairs.")
                    outlines[-1].append(outline_from_mask_nb(mask))
                    masks[t][z] = mask.astype(np.int32, copy=False)

            return create_cell(label, zs, times, outlines, masks, stacks=None)
        else:
            return d


def save_cells_to_json(cells, CT_info, path=None):
    """save cell objects obtained with celltrack.py

    Saves cells as `path`/cells.json
    Saves cell tracking info as `path`/info.json

    Parameters
    ----------
    cells : list of Cell objects
    CT_info : CT_info object

    path : str
        path to save directory
    """

    pthsave = correct_path(path)

    file_to_store = pthsave + "cells.json"
    with open(file_to_store, "w", encoding="utf-8") as f:
        json.dump(cells, f, cls=EnhancedJSONEncoder)

    file_to_store = pthsave + "info.json"
    with open(file_to_store, "w", encoding="utf-8") as f:
        json.dump(CT_info, f, cls=EnhancedJSONEncoder)


def save_labels_stack(
    labels_stack, pthsave, source_indices, filename=None, split_times=False
):
    labels_stack = _as_label_raster(labels_stack)
    if split_times:
        if not os.path.isdir(pthsave):
            os.mkdir(pthsave)

        pthsave = correct_path(pthsave)
        for tid, source_index in enumerate(source_indices):
            np.save(
                pthsave + f"{source_index}.npy",
                labels_stack[tid],
                allow_pickle=False,
            )
    else:
        if filename is None:
            filename = "labels"
        if not isinstance(filename, str):
            filename = str(filename)

        if len(labels_stack.shape) == 4:
            if labels_stack.shape[0] == 1:
                np.save(pthsave + filename, labels_stack[0], allow_pickle=False)

            else:
                np.save(pthsave + filename, labels_stack, allow_pickle=False)
        else:
            np.save(pthsave + filename, labels_stack, allow_pickle=False)


def save_cells_to_labels_stack(
    cells,
    CT_info,
    source_indices,
    path=None,
    filename=None,
    split_times=False,
    save_info=False,
):
    """save cell objects obtained with celltrack.py

    Split rasters are named by source index in raster order.
    The optional cell tracking information is written as `path/info.json`.

    Parameters
    ----------
    cells : list of Cell objects
    CT_info : CT_info object

    path : str
        path to save directory
    """
    pthsave = correct_path(path)

    labels_stack = np.zeros(
        (len(source_indices), CT_info.slices, CT_info.stack_dims[0], CT_info.stack_dims[1]),
        dtype=LABEL_DTYPE,
    )
    labels_stack = compute_labels_stack(labels_stack, cells)
    save_labels_stack(
        labels_stack,
        pthsave,
        source_indices,
        filename=filename,
        split_times=split_times,
    )

    if save_info:
        file_to_store = pthsave + "info.json"
        with open(file_to_store, "w", encoding="utf-8") as f:
            json.dump(CT_info, f, cls=EnhancedJSONEncoder)


def save_CT_info(CT_info, path):
    pthsave = correct_path(path)
    file_to_store = pthsave + "info.json"
    with open(file_to_store, "w", encoding="utf-8") as f:
        json.dump(CT_info, f, cls=EnhancedJSONEncoder)


def load_CT_info(path):
    pthsave = correct_path(path)
    file_to_store = pthsave + "info.json"
    with open(file_to_store, "r", encoding="utf-8") as f:
        try:
            info = json.load(f)
        except ValueError as exc:
            raise ValueError(f"{file_to_store}: invalid JSON.") from exc

    if not isinstance(info, dict):
        raise ValueError(f"{file_to_store}: expected a results metadata object.")
    if {"voxel_size", "xyresolution", "zresolution", "time_step"} & info.keys():
        raise ValueError(f"{file_to_store}: obsolete calibration fields are unsupported.")
    calibration = info.get("calibration")
    manual = info.get("manual_calibration")
    if not isinstance(calibration, dict) or set(calibration) != {
        "voxel_size_um", "time_interval_s", "elapsed_times_s",
    } or not isinstance(manual, dict):
        raise ValueError(f"{file_to_store}: expected calibration and manual_calibration records.")

    try:
        times = info["times"]
        if type(times) is not int or times < 1:
            raise ValueError("times must be a positive integer.")
        voxel_size = calibration["voxel_size_um"]
        if not isinstance(voxel_size, list) or len(voxel_size) != 3:
            raise ValueError("voxel_size_um must contain three values in ZYX order.")
        if (voxel_size[1] is None) != (voxel_size[2] is None):
            raise ValueError("Effective voxel_size_um must have both lateral dimensions or neither.")
        normalize_manual_calibration(calibration, times, saved=True)
        info["manual_calibration"] = normalize_manual_calibration(manual, times, saved=True)
        return cellSegTrack_info(**info)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{file_to_store}: invalid saved metadata. {exc}") from exc


def load_cells_from_json(path=None):
    """load cell objects obtained with celltrack.py

    load cells from `path`/cells.json
    load cell tracking info from `path`/info.json

    Parameters
    ----------
    path : str
        path to save directory
    """

    pthsave = correct_path(path)

    cellinfo_dict = load_CT_info(pthsave)
    file_to_store = pthsave + "cells.json"
    with open(file_to_store, "r", encoding="utf-8") as f:
        cell_dict = json.load(f, cls=CellJSONDecoder)

    return cell_dict, cellinfo_dict


from numba.typed import List
from tifffile import imwrite
from .tiff_calibration import tiff_spatial_tags


def save_4Dstack_labels(path, filename, cells, CT_info, imagejformat="TZYX"):
    labels_stack = np.zeros(
        (CT_info.times, CT_info.slices, CT_info.stack_dims[0], CT_info.stack_dims[1]),
        dtype=LABEL_DTYPE,
    )
    labels_stack = compute_labels_stack(labels_stack, cells)

    tags, metadata = tiff_spatial_tags(CT_info.calibration["voxel_size_um"])
    metadata["axes"] = imagejformat
    interval = CT_info.calibration["time_interval_s"]
    if interval is not None:
        metadata.update(finterval=interval, tunit="s")
    imwrite(path + filename + ".tif", labels_stack, imagej=True, metadata=metadata, **tags)


def save_4Dstack(
    path,
    filename=None,
    stack_4D=None,
    voxel_size=None,
    imagejformat="TZCYX",
):
    sh = stack_4D.shape

    if "C" in imagejformat:
        new_masks = np.zeros((sh[0], sh[1], 3, sh[2], sh[3]), dtype="uint8")

        for t in range(sh[0]):
            for z in range(sh[1]):
                new_masks[t, z, 0] = stack_4D[t, z, :, :, 0]
                new_masks[t, z, 1] = stack_4D[t, z, :, :, 1]
                new_masks[t, z, 2] = stack_4D[t, z, :, :, 2]

    else:
        new_masks = stack_4D

    if ".tif" in path:
        fullfilename=path
    else:
        fullfilename = path + filename + ".tif"

    tags, metadata = tiff_spatial_tags(voxel_size)
    metadata["axes"] = imagejformat
    imwrite(fullfilename, new_masks, imagej=True, metadata=metadata, **tags)


def save_3Dstack(
    path,
    filename,
    stack_3D,
    voxel_size,
    channels=True,
    imagejformat="ZCYX",
):
    if channels:
        sh = stack_3D.shape

        new_masks = np.zeros((sh[0], 3, sh[1], sh[2]))

        for z in range(sh[1]):
            new_masks[z, 0] = stack_3D[z, :, :, 0] * 255
            new_masks[z, 1] = stack_3D[z, :, :, 1] * 255
            new_masks[z, 2] = stack_3D[z, :, :, 2] * 255

        new_masks = new_masks.astype("uint8")

    else:
        new_masks = stack_3D
    tags, metadata = tiff_spatial_tags(voxel_size)
    metadata["axes"] = imagejformat
    imwrite(path + filename, new_masks, imagej=True, metadata=metadata, **tags)


def save_2Dtiff(path, filename, image, voxel_size, imagejformat="CYX"):
    if len(image.shape) == 3:
        sh = image.shape

        new_masks = np.zeros((3, sh[1], sh[2]))

        new_masks[0] = image[:, :, 0] * 255
        new_masks[1] = image[:, :, 1] * 255
        new_masks[2] = image[:, :, 2] * 255

        new_masks = new_masks.astype("uint8")

    else:
        new_masks = image
    tags, metadata = tiff_spatial_tags((None, *voxel_size[1:]))
    metadata["axes"] = imagejformat
    imwrite(path + filename, new_masks, imagej=True, metadata=metadata, **tags)


def read_split_times(
    path_data, times, name_format="{}", extension=".tif", channels=None, axes=None,
    dtype=None, intensity_range=None, image_files=None,
):
    """Read selected times from one TIFF or a directory with one TIFF per time.

    axes describes each decoded TIFF. By default, use identified TIFF axes
    and preserve native pixels and dtype. Set dtype to rescale from the full
    unsigned source range or from explicit intensity_range.
    For a TIFF directory, times are positions in the numerically ordered
    image_files list. If omitted, resolve that list from path_data.
    Check selected frames before channel selection and stacking.
    For label rasters, times supplies the source indices used in the .npy filenames.
    """
    dtype, intensity_range = _check_dtype_args(dtype, intensity_range)
    if extension == ".npy":
        if dtype is not None:
            raise ValueError("Image dtype conversion is only available for TIFF inputs.")
        IMGS = []
        path_data = correct_path(path_data)
        for source_index in times:
            path_to_file = path_data + f"{source_index}.npy"
            IMG = np.load(path_to_file)
            IMGS.append(_as_label_raster(IMG))
        return np.array(IMGS)

    if image_files is None:
        image_files, _ = resolve_image_files(path_data, name_format)
        if image_files is not None and dtype is not None and intensity_range is None:
            validate_tiff_sequence(image_files, axes, dtype, intensity_range)
    if image_files is None:
        IMGS = _read_tiff_pixels(path_data, axes)
        if channels is None:
            channels = list(range(IMGS.shape[2]))
        times = list(times)
        bounds = _rescale_bounds(path_data, IMGS.dtype, dtype, intensity_range)
        if bounds is not None:
            # Resolve selections without gathering a native-dtype image array.
            times = np.arange(IMGS.shape[0])[times]
            channels = np.arange(IMGS.shape[2])[channels,]
            shape = (len(times), IMGS.shape[1], len(channels), *IMGS.shape[3:])
            converted = np.empty(shape, dtype=dtype)
            for i, t in enumerate(times):
                _write_dtype_frame(IMGS[t], converted[i], channels, bounds)
            return converted
        IMGS = IMGS[times]
        IMGS = IMGS[:, :, channels, :, :]
        return np.array(IMGS)

    IMGS = []
    reference = None
    if dtype is not None:
        times = list(times)
    for i, t in enumerate(times):
        if t < 0:
            raise IndexError("Directory time indices must be nonnegative positions.")
        path = image_files[t]
        IMG = _read_tiff_pixels(path, axes)
        reference, bounds = _check_directory_frame(
            path, IMG.shape, IMG.dtype, reference, dtype, intensity_range,
        )
        if channels is None:
            channels = list(range(IMG.shape[2]))
        if dtype is not None:
            if i == 0:
                channels = np.arange(IMG.shape[2])[channels,]
                shape = (len(times), IMG.shape[1], len(channels), *IMG.shape[3:])
                IMGS = np.empty(shape, dtype=dtype)
            _write_dtype_frame(IMG[0], IMGS[i], channels, bounds)
        else:
            IMG = IMG[:, :, channels, :, :]
            IMGS.append(IMG[0])
        del IMG
    return np.asarray(IMGS)


def read_split_vectors(
    path_data, times, mask=None, name_format="{}{}"
):
    
    path_to_file = correct_path(path_data) + name_format.format(times[0], times[1]) + ".npy"
    vecs = np.load(path_to_file)
    Vectors =[]

    idmax = 0
    for tid, t in enumerate(times[:-1]):
        path_to_file = correct_path(path_data) + name_format.format(times[tid], times[tid+1]) + ".npy"
        vecs = np.load(path_to_file)
        if mask is not None:        
            keep = mask[tid, vecs[:, 0, 0].astype(int), vecs[:, 0, 1].astype(int), vecs[:, 0, 2].astype(int)]
            vecs = vecs[keep,:,:]
        nvecs = vecs.shape[0]

        Vecs = np.zeros((nvecs*2, 5))

        #Ids
        Vecs[:nvecs,0] = range(idmax, idmax+nvecs)
        Vecs[nvecs:2*nvecs,0] = range(idmax, idmax+nvecs)
        #Time
        Vecs[:nvecs,1] = tid
        Vecs[nvecs:2*nvecs,1] = tid+1
        #Pos
        Vecs[:nvecs,2:] = vecs[:,0,:]
        Vecs[nvecs:2*nvecs,2:] = vecs[:,0,:]+vecs[:,1,:]

        idmax += nvecs
        Vectors.append(Vecs)
    return np.array(np.vstack(Vectors))


def substitute_labels(post_range_start, post_range_end, path_to_save, lcT, source_indices):
    # Validate the full range before rewriting any files. Native rasters need only a header read.
    substitutions = []
    for postt in range(post_range_start, post_range_end):
        if not len(lcT[postt]):
            continue
        changes = _as_label_changes(lcT[postt])
        source_index = source_indices[postt]
        path = path_to_save + f"{source_index}.npy"
        _check_label_raster(np.load(path, mmap_mode="r"))
        substitutions.append((source_index, path, changes))

    for source_index, path, changes in substitutions:
        labs_stack = np.load(path).astype(LABEL_DTYPE, copy=False)
        new_labs_stack = _apply_label_changes(labs_stack, labs_stack.copy(), changes)
        save_labels_stack(
            new_labs_stack,
            path_to_save,
            [source_index],
            filename=source_index,
            split_times=False,
        )


@njit(parallel=False)
def _sub_labs(labs_pre, labs_post, lct):
    _check_label_destination(labs_post)
    _check_label_changes(lct)
    _check_label_raster(labs_pre)
    if labs_post is labs_pre:
        labs_pre = labs_pre.copy()
    else:
        _check_label_raster(labs_post)
    return _apply_label_changes(labs_pre, labs_post, lct)
