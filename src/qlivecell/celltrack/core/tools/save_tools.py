import dataclasses
import json
import os
import re

import numpy as np
from numba import njit
from scipy.spatial import ConvexHull

from ..dataclasses import LABEL_DTYPE, Cell, cellSegTrack_info
from .cell_tools import create_cell
from .ct_tools import (_apply_label_changes, _as_label_changes, _as_label_raster,
                       _check_label_changes, _check_label_destination, _check_label_raster,
                       compute_labels_stack)
from .input_tools import tif_reader_5D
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
            outlines = d["outlines"]
            for t, outlinest in enumerate(outlines):
                for z, outlinesz in enumerate(outlinest):
                    outlines[t][z] = np.array(outlinesz).astype("int32")
            masks = d["masks"]
            for t, maskst in enumerate(masks):
                for z, masksz in enumerate(maskst):
                    masks[t][z] = np.array(masksz).astype("int32")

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


def load_cells_from_labels_stack(path=None, times=None, split_times=False):
    """load cell objects obtained with celltrack.py from npy file

    load cells from `path`/labels.tif
    load cell tracking info from `path`/info.json

    Parameters
    ----------
    path : str
        path to save directory

    """

    pthload = correct_path(path)

    file_to_store = pthload + "_info.json"
    with open(file_to_store, "r", encoding="utf-8") as f:
        cellinfo_dict = json.load(f, cls=CTinfoJSONDecoder)

    # labels_stack, xyres_labs, zres_labs = read_img_with_resolution(pthload+"_labels.tif", stack=True, channel=None)
    if split_times:
        labels_stack = read_split_times(
            correct_path(pthload), range(times), name_format="_labels", extension=".npy"
        )
    else:
        labels_stack = _as_label_raster(np.load(pthload + ".npy"))

    cells = []
    unique_labels_T = [np.unique(labs) for labs in labels_stack]
    unique_labels = np.unique(np.concatenate(unique_labels_T))
    for lab in unique_labels:
        if lab == 0:
            continue
        cell_ts = []
        cell_zs = []
        cell_masks = []
        cell_outlines = []

        for t in range(labels_stack.shape[0]):
            if lab in unique_labels_T[t]:
                cell_ts.append(t)
                idxs = np.where(labels_stack[t] == lab)
                zs = idxs[0]
                idxxy = np.vstack((idxs[2], idxs[1]))
                masks = np.transpose(idxxy)

                cell_zs.append(list(np.unique(zs)))
                cell_masks.append([])
                cell_outlines.append([])

                for zid, z in enumerate(cell_zs[-1]):
                    zids = np.where(zs == z)[0]
                    z1 = zids[0]
                    z2 = zids[-1]
                    mask = masks[z1 : z2 + 1]
                    hull = ConvexHull(mask)
                    outline = mask[hull.vertices]

                    cell_masks[-1].append(np.ascontiguousarray(mask.astype("uint16")))
                    cell_outlines[-1].append(
                        np.ascontiguousarray(outline.astype("uint16"))
                    )

        cell = create_cell(
            lab - 1, cell_zs, cell_ts, cell_outlines, cell_masks, stacks=None
        )
        cells.append(cell)

    return cells, cellinfo_dict


load_cells = load_cells_from_labels_stack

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
    path_data, times, name_format="{}", extension=".tif", channels=None
):
    IMGS = []

    if extension in path_data:
        path_to_file = path_data
        IMGS, metadata = tif_reader_5D(path_to_file)
        IMGS = IMGS[list(times)]
        if channels is None:
            channels = [i for i in range(IMGS.shape[2])]
        IMGS = IMGS[:, :, channels, :, :]
        # times_ids = np.array(times)
        # IMGS = IMGS[times_ids].astype("uint8")
        # IMGS = rescale_intensity(IMGS[times_ids], out_range='uint8')
    else:
        for t in times:
            path_to_file = correct_path(path_data) + name_format.format(t) + extension
            if extension == ".tif":
                IMG, metadata = tif_reader_5D(path_to_file)
                if channels is None:
                    channels = [i for i in range(IMG.shape[2])]
                IMG = IMG[:, :, channels, :, :]
                IMGS.append(IMG[0])
                # IMGS.append(rescale_intensity(IMG[0], out_range='uint8'))
                del IMG
            elif extension == ".npy":
                IMG = np.load(path_to_file)
                IMGS.append(_as_label_raster(IMG))
    if extension == ".npy":
        return np.array(IMGS)
    else:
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
