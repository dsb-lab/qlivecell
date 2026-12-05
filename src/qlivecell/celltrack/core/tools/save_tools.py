import dataclasses
import json
import os
import re

import numpy as np
from numba import njit

from ..dataclasses import LABEL_DTYPE, cellSegTrack_info
from .cell_tools import create_cell, outline_from_mask_nb
from .ct_tools import (_apply_label_changes, _as_label_changes, _as_label_raster,
                       _check_label_changes, _check_label_destination, _check_label_raster,
                       compute_labels_stack)
from .input_tools import (_check_uint8_args, _uint8_input_range,
                          _write_uint8_frame, tif_reader_5D)
from .tools import correct_path
from skimage.exposure import rescale_intensity


def extract_integer_from_filename(file_name, file_format):
    """
    Extract an integer from a filename based on a given format string.

    The format string should use `{}` to denote the position where the integer
    appears in the filename. The function will replace `{}` with a regex pattern
    to capture an integer and match the filename.

    Args:
        file_name (str): The name of the file from which to extract the integer.
        file_format (str): The format string that specifies the position of the integer.
                           It should contain `{}` where the integer appears in the filename.

    Returns:
        int or None: The extracted integer if found, otherwise None.

    Examples:
        >>> extract_integer_from_filename("123_no_tracking", "{}_no_tracking")
        123

        >>> extract_integer_from_filename("file_456_data", "file_{}_data")
        456

        >>> extract_integer_from_filename("version_789_release", "version_{}_release")
        789

        >>> extract_integer_from_filename("data_abc.csv", "data_{}_abc.csv")
        None  # No integer to match

        >>> extract_integer_from_filename("no_tracking_123", "{}_no_tracking")
        None  # Format does not match the position of the integer
    """
    # Escape special regex characters in the format, except for {}
    escaped_format = re.escape(file_format).replace(r"\{\}", r"(\d+)")
    # Compile the regex
    pattern = re.compile(escaped_format)
    # Search for the pattern in the file name
    match = pattern.search(file_name)
    if match:
        return int(match.group(1))  # Extract the captured integer
    else:
        return None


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


class CTinfoJSONDecoder(json.JSONDecoder):
    def __init__(self, *args, **kwargs):
        json.JSONDecoder.__init__(self, object_hook=self.object_hook, *args, **kwargs)

    def object_hook(self, d):
        if "voxel_size" in d:
            voxel_size = d["voxel_size"]
            times = d["times"]
            slices = d["slices"]
            stack_dims = d["stack_dims"]
            time_step = d["time_step"]
            apo_cells = d["apo_cells"]
            mito_cells = d["mito_cells"]
            blocked_cells = d["blocked_cells"]
            nactions = d["nactions"]
            args = d["args"]

            return cellSegTrack_info(
                voxel_size,
                times,
                slices,
                stack_dims,
                time_step,
                apo_cells,
                mito_cells,
                blocked_cells,
                nactions,
                args,
            )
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
    labels_stack, pthsave, times, filename=None, split_times=False, name_format="{}"
):
    labels_stack = _as_label_raster(labels_stack)
    if split_times:
        if not os.path.isdir(pthsave):
            os.mkdir(pthsave)

        for tid, t in enumerate(times):
            np.save(
                correct_path(pthsave) + name_format.format(str(t)),
                labels_stack[tid],
                allow_pickle=False,
            )
    else:
        if filename is None:
            filename = "labels"
        if not isinstance(filename, str):
            filename = name_format.format(str(filename))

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
    times,
    path=None,
    filename=None,
    split_times=False,
    name_format="{}",
    save_info=False,
):
    """save cell objects obtained with celltrack.py

    Saves cells as `path`/cells.npy
    Saves cell tracking info as `path`/info.json

    Parameters
    ----------
    cells : list of Cell objects
    CT_info : CT_info object

    path : str
        path to save directory
    """
    pthsave = correct_path(path)

    labels_stack = np.zeros(
        (len(times), CT_info.slices, CT_info.stack_dims[0], CT_info.stack_dims[1]),
        dtype=LABEL_DTYPE,
    )
    labels_stack = compute_labels_stack(labels_stack, cells)
    save_labels_stack(
        labels_stack,
        pthsave,
        times,
        filename=filename,
        split_times=split_times,
        name_format=name_format,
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
        cellinfo_dict = json.load(f, cls=CTinfoJSONDecoder)

    return cellinfo_dict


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

    file_to_store = pthsave + "cells.json"
    with open(file_to_store, "r", encoding="utf-8") as f:
        cell_dict = json.load(f, cls=CellJSONDecoder)

    file_to_store = pthsave + "info.json"
    with open(file_to_store, "r", encoding="utf-8") as f:
        cellinfo_dict = json.load(f, cls=CTinfoJSONDecoder)

    return cell_dict, cellinfo_dict


from numba.typed import List
from tifffile import imwrite


def save_4Dstack_labels(path, filename, cells, CT_info, imagejformat="TZYX"):
    labels_stack = np.zeros(
        (CT_info.times, CT_info.slices, CT_info.stack_dims[0], CT_info.stack_dims[1]),
        dtype=LABEL_DTYPE,
    )
    labels_stack = compute_labels_stack(labels_stack, cells)

    imwrite(
        path + filename + ".tif",
        labels_stack,
        imagej=True,
        resolution=(1 / CT_info.voxel_size[1], 1 / CT_info.voxel_size[1]),
        metadata={
            "spacing": CT_info.zresolution,
            "unit": "um",
            "finterval": 300,
            "axes": imagejformat,
        },
    )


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

    imwrite(
        fullfilename,
        new_masks,
        imagej=True,
        resolution=(1 / voxel_size[1], 1 / voxel_size[1]),
        metadata={
            "spacing": voxel_size[0],
            "unit": "um",
            "finterval": 300,
            "axes": imagejformat,
        },
    )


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
    imwrite(
        path + filename,
        new_masks,
        imagej=True,
        resolution=(1 / voxel_size[1], 1 / voxel_size[1]),
        metadata={
            "spacing": voxel_size[0],
            "unit": "um",
            "axes": imagejformat,
        },
    )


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
    imwrite(
        path + filename,
        new_masks,
        imagej=True,
        resolution=(1 / voxel_size[1], 1 / voxel_size[1]),
        metadata={
            "unit": "um",
            "axes": imagejformat,
        },
    )


def read_split_times(
    path_data, times, name_format="{}", extension=".tif", channels=None, axes=None,
    convert_to_8bit=False, intensity_range=None,
):
    """Read selected times from one TIFF or a directory with one TIFF per time.

    axes describes each decoded TIFF. By default, use identified TIFF axes
    and preserve native pixels. Set convert_to_8bit=True to use a fixed
    intensity_range for the selected pixels. Non-uint8 input requires bounds.
    For a directory, the file sequence provides the time axis.
    """
    intensity_range = _check_uint8_args(convert_to_8bit, intensity_range)
    if convert_to_8bit and extension == ".npy":
        raise ValueError("uint8 conversion is only available for TIFF images.")

    IMGS = []
    if extension in path_data:
        IMGS, metadata = tif_reader_5D(path_data, axes=axes)
        if channels is None:
            channels = list(range(IMGS.shape[2]))
        times = list(times)
        if convert_to_8bit:
            # Resolve selections without gathering a native-dtype image array.
            times = np.arange(IMGS.shape[0])[times]
            channels = np.arange(IMGS.shape[2])[channels,]
            bounds = _uint8_input_range(IMGS.dtype, intensity_range)
            shape = (len(times), IMGS.shape[1], len(channels), *IMGS.shape[3:])
            converted = np.empty(shape, dtype=np.uint8)
            for i, t in enumerate(times):
                _write_uint8_frame(IMGS[t], converted[i], channels, bounds)
            return converted, metadata
        IMGS = IMGS[times]
        IMGS = IMGS[:, :, channels, :, :]
        return np.array(IMGS), metadata

    if convert_to_8bit:
        times = list(times)
    for i, t in enumerate(times):
        path_to_file = correct_path(path_data) + name_format.format(t) + extension
        if extension == ".tif":
            IMG, metadata = tif_reader_5D(path_to_file, axes=axes)
            if channels is None:
                channels = list(range(IMG.shape[2]))
            if convert_to_8bit:
                if i == 0:
                    channels = np.arange(IMG.shape[2])[channels,]
                shape = (IMG.shape[1], len(channels), *IMG.shape[3:])
                if i == 0:
                    IMGS = np.empty((len(times), *shape), dtype=np.uint8)
                if IMGS.shape[1:] != shape:
                    raise ValueError("TIFF frames must have the same spatial dimensions.")
                bounds = _uint8_input_range(IMG.dtype, intensity_range)
                _write_uint8_frame(IMG[0], IMGS[i], channels, bounds)
            else:
                IMG = IMG[:, :, channels, :, :]
                IMGS.append(IMG[0])
            del IMG
        elif extension == ".npy":
            IMG = np.load(path_to_file)
            IMGS.append(_as_label_raster(IMG))
    if extension == ".npy":
        return np.array(IMGS)
    if convert_to_8bit:
        return IMGS, metadata
    return np.array(IMGS), metadata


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


def substitute_labels(post_range_start, post_range_end, path_to_save, lcT, batch_args):
    name_format = batch_args["name_format_save"]
    # Validate the full range before rewriting any files. Native rasters need only a header read.
    substitutions = []
    for postt in range(post_range_start, post_range_end):
        if not len(lcT[postt]):
            continue
        changes = _as_label_changes(lcT[postt])
        path = path_to_save + name_format.format(postt) + ".npy"
        _check_label_raster(np.load(path, mmap_mode="r"))
        substitutions.append((postt, path, changes))

    for postt, path, changes in substitutions:
        labs_stack = np.load(path).astype(LABEL_DTYPE, copy=False)
        new_labs_stack = _apply_label_changes(labs_stack, labs_stack.copy(), changes)
        save_labels_stack(
            new_labs_stack,
            path_to_save,
            [postt],
            filename=postt,
            split_times=False,
            name_format=name_format,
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
