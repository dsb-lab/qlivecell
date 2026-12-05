import os

import numpy as np
from numba import njit
from tifffile import TiffFile


def get_file_names(path_data):
    files = os.listdir(path_data)
    return files


def get_file_name(
    path_data, f, allow_file_fragment=False, return_files=False, return_name=False
):
    """
    Parameters
    ----------
    path_data : str
        The path to the directory containing `f`
    f : int, str or list(str)
        if int returns the `f` element in path_data
        if str returns path_data/emb

    Returns
    -------
    file, name
        full file path and file name.
    """
    files = os.listdir(path_data)
    fid = -1

    if isinstance(f, str):
        for i, file in enumerate(files):
            if allow_file_fragment:
                if f in file:
                    fid = i
            else:
                if f == file:
                    fid = i

        if fid == -1:
            if allow_file_fragment:
                raise Exception(
                    "given file name extract is not present in any file name of the given directory"
                )
            else:
                raise Exception("given file name is not present in the given directory")
    else:
        if hasattr(f, "__iter__"):
            if not allow_file_fragment:
                raise Exception(
                    "using a list as a file name or fragment is only allowed under allow_file_fragment=True"
                )
            possible_files = []
            for sub_f in f:
                possible_files.append([])
                for i, file in enumerate(files):
                    if sub_f in file:
                        possible_files[-1].append(i)

            final_files = set(possible_files[0])
            for l in possible_files[1:]:
                final_files &= set(l)

            # Converting to list
            final_files = list(final_files)

            if len(final_files) == 0:
                raise Exception(
                    "given combination of file name extracts is not present in any file name of the given directory"
                )
            elif len(final_files) > 1:
                raise Exception(
                    "given combination of file name extracts is present in more than 1 file"
                )
            else:
                fid = final_files[0]
        else:
            fid = f

    if fid > len(files):
        raise Exception("given file index is greater than number of files")

    file = files[fid]
    if return_files:
        if return_name:
            fname = file.split(".")[0]
            return file, files, fname
        else:
            return file, files

    if return_name:
        fname = file.split(".")[0]
        return file, fname
    else:
        return file


# Need a image reader that can automatically detect wheter the image has time, or channels and so on.
# Or should I leave it as it is and rely on the user to know it's data and know if it's a stack or 2D data. Same for channels
def read_img_with_resolution(path_to_file, channel=None, stack=True):
    """
    Parameters
    ----------
    path_to_file : str
        The path to the tif file.
    channel : int or None
        if None assumes the tif file contains only one channel
        if int selects that channel from the tif

    Returns
    -------
    IMGS, xyres, zres
        4D numpy array with shape (t, z, x, y), x and y resolution and z resolution
    """
    with TiffFile(path_to_file) as tif:
        preIMGS = tif.asarray()
        shapeimg = preIMGS.shape

        if stack:
            if channel == None:
                if len(shapeimg) < 4:
                    IMGS = np.array([tif.asarray()])
                else:
                    IMGS = np.array(tif.asarray())
            else:
                if len(shapeimg) == 4:
                    IMGS = np.array([tif.asarray()[:, channel, :, :]])
                else:
                    IMGS = np.array(tif.asarray()[:, :, channel, :, :])
            if len(IMGS.shape) == 3:
                IMGS = np.array([IMGS])
        else:
            if channel == None:
                if len(shapeimg) == 2:
                    IMGS = np.array([tif.asarray()])
                else:
                    IMGS = np.array(tif.asarray())
            else:
                if len(shapeimg) == 3:
                    IMGS = np.array([tif.asarray()[channel, :, :]])
                else:
                    IMGS = np.array(tif.asarray()[:, channel, :, :])

            if len(IMGS.shape) == 3:
                sh = IMGS.shape
                IMGS = IMGS.reshape(sh[0], 1, sh[1], sh[2])
        imagej_metadata = tif.imagej_metadata
        tags = tif.pages[0].tags
        # parse X, Y resolution
        try:
            npix, unit = tags["XResolution"].value
            xres = unit / npix
        except KeyError:
            xres = 1

        try:
            npix, unit = tags["YResolution"].value
            yres = unit / npix
        except KeyError:
            yres = 1

        try:
            zres = imagej_metadata["spacing"]
        except:
            zres = 1

        if xres == yres:
            xyres = xres
        else:
            xyres = (xres, yres)
    return IMGS, xyres, zres


def tif_reader_5D(path_to_file, axes=None):
    """
    Parameters
    ----------
    path_to_file : str
        The path to the tif file.
    axes : str or None
        Axes of this TIFF as decoded, such as "ZYX". Defaults to None,
        which uses identified axes and rejects ambiguous dimensions.
        Use unique letters from "TZCYX", including Y and X. An explicit
        declaration must agree with the axes already identified by the file.

    Returns
    -------
    hyperstack:
        5D numpy array with shape (t, z, c, y, x), with singleton axes inserted
        for missing dimensions. Normalization preserves pixel values and dtype.
    metadata:
        Dict containing imagej metadata and xy and z spacings (inverse of resolution)

    """
    internal_axes = "TZCYX"
    with TiffFile(path_to_file) as tif:
        if len(tif.series) != 1:
            raise ValueError(f"{path_to_file}: expected one TIFF image series.")
        series = tif.series[0]
        series_axes = series.axes
        imagej_metadata = tif.imagej_metadata
        tags = tif.pages[0].tags

        if series.kind in ("generic", "uniform") and (tif.is_imagej or tif.is_ome or tif.is_shaped):
            raise ValueError(f"{path_to_file}: could not decode TIFF axis metadata.")
        if series.kind == "shaped":
            declared_axes = tif.shaped_metadata[0].get("axes")
            if declared_axes is not None and declared_axes != series_axes:
                raise ValueError(f"{path_to_file}: declared axes do not match the TIFF series.")
        if series.kind == "imagej":
            order = imagej_metadata.get("order", "czt").lower()
            if order != "default" and sorted(order) != ["c", "t", "z"]:
                raise ValueError(f"{path_to_file}: unsupported ImageJ axis order {order!r}.")

        # Tifffile uses I and Q for dimensions without an identified axis.
        if any(axis not in internal_axes + "IQ" for axis in series_axes):
            raise ValueError(f"{path_to_file}: unsupported TIFF axes {series_axes!r}.")
        if axes is None:
            if "I" in series_axes or "Q" in series_axes:
                raise ValueError(
                    f"{path_to_file}: ambiguous TIFF axes {series_axes!r}. "
                    "Specify axes for the decoded series, such as 'ZYX' or 'TYX'."
                )
            axes = series_axes
        if (not isinstance(axes, str) or len(axes) != len(series.shape)
                or len(set(axes)) != len(axes) or "Y" not in axes or "X" not in axes
                or any(axis not in internal_axes for axis in axes)):
            raise ValueError(f"{path_to_file}: invalid axes {axes!r} for shape {series.shape}.")
        if any(old not in "IQ" and old != new for old, new in zip(series_axes, axes)):
            raise ValueError(f"{path_to_file}: axes {axes!r} conflict with TIFF axes {series_axes!r}.")

        hyperstack = tif.asarray(series=series)
        if hyperstack.shape != series.shape:
            raise ValueError(f"{path_to_file}: decoded pixels do not match the TIFF series shape.")
        order = [axes.index(axis) for axis in internal_axes if axis in axes]
        missing = tuple(i for i, axis in enumerate(internal_axes) if axis not in axes)
        hyperstack = np.expand_dims(hyperstack.transpose(order), axis=missing)

        # parse X, Y resolution
        try:
            npix, unit = tags["XResolution"].value
            xres = unit / npix
        except:
            xres = 1

        try:
            npix, unit = tags["YResolution"].value
            yres = unit / npix
        except:
            yres = 1

        try:
            res_unit = tags["ResolutionUnit"].value
        except:
            res_unit = 1

        try:
            zres = imagej_metadata["spacing"]
        except:
            zres = 1

        if xres == yres:
            xyres = xres
        else:
            xyres = np.mean([xres, yres])

    if imagej_metadata is None:
        imagej_metadata = {}
    imagej_metadata["voxel_size"] = [zres, xyres, xyres]
    imagej_metadata["ResolutionUnit"] = res_unit
    return hyperstack, imagej_metadata


import tifffile


def _check_uint8_args(convert_to_8bit, intensity_range):
    if not isinstance(convert_to_8bit, (bool, np.bool_)):
        raise ValueError("convert_to_8bit must be True or False.")
    if intensity_range is None:
        return None
    if not convert_to_8bit:
        raise ValueError("intensity_range requires convert_to_8bit=True.")
    try:
        if not isinstance(intensity_range, (tuple, list)):
            raise ValueError
        low, high = map(float, intensity_range)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("intensity_range must contain two finite increasing bounds.") from None
    if not low < high or not np.isfinite(high - low):
        raise ValueError("intensity_range must contain two finite increasing bounds.")
    return low, high


def _uint8_input_range(dtype, bounds):
    if dtype == np.uint8 and bounds in (None, (0, 255)):
        return None
    if bounds is None:
        raise ValueError("Set intensity_range to convert non-uint8 TIFF pixels to uint8.")
    if dtype not in (np.float32, np.float64) and (dtype.kind not in "ui" or dtype.itemsize > 4):
        raise ValueError(f"Cannot convert TIFF pixels of dtype {dtype} to uint8. "
                         "Use integers up to 32 bits, float32 or float64.")
    return bounds


@njit
def _rescale_to_uint8(image, output, low, high):
    width = high - low
    for index in np.ndindex(image.shape):
        value = np.float64(image[index])
        if not np.isfinite(value):
            raise ValueError("Cannot convert non-finite TIFF pixels to uint8.")
        if value <= low:
            output[index] = 0
        elif value >= high:
            output[index] = 255
        else:
            output[index] = np.rint(((value - low) / width) * 255)


def _write_uint8_frame(frame, output, channels, bounds):
    for i, channel in enumerate(channels):
        if bounds is None:
            output[:, i] = frame[:, channel]
        else:
            _rescale_to_uint8(frame[:, channel], output[:, i], *bounds)


def separate_times_hyperstack(
    path_data, file, name_format="{}", folder_name=None, axes=None,
    convert_to_8bit=False, intensity_range=None,
):
    """Write one TIFF per time point, preserving dtype and pixels by default.

    axes describes the decoded input TIFF, as in tif_reader_5D. Set
    convert_to_8bit=True to clip to intensity_range, scale to 0–255 and
    round to nearest with ties to even. Non-uint8 input requires bounds.
    """
    intensity_range = _check_uint8_args(convert_to_8bit, intensity_range)
    source = path_data + file
    hyperstack, metadata = tif_reader_5D(source, axes=axes)
    imagej = hyperstack.dtype in (np.uint8, np.uint16, np.int16, np.float32)
    bounds = None
    if convert_to_8bit:
        bounds = _uint8_input_range(hyperstack.dtype, intensity_range)
        if bounds is not None:
            # Reject non-finite float input before creating any split TIFFs.
            if hyperstack.dtype.kind == "f" and (
                not np.isfinite(hyperstack.min()) or not np.isfinite(hyperstack.max())
            ):
                raise ValueError("Cannot convert non-finite TIFF pixels to uint8.")
            converted = np.empty(hyperstack.shape[1:], dtype=np.uint8)
            channels = range(hyperstack.shape[2])
        imagej = True
    # The ImageJ writer can misinterpret a singleton X as a samples axis.
    if hyperstack.shape[-1] == 1 and hyperstack.shape[1:] != (1, 1, 1, 1):
        imagej = False

    if folder_name is None:
        folder_name = file.split(".")[0]

    path_data_file = "{}{}/".format(path_data, folder_name)
    if not os.path.isdir(path_data_file):
        os.mkdir(path_data_file)

    mdata = {"axes": "ZCYX", "spacing": metadata["voxel_size"][0], "unit": "um"}

    for t in range(hyperstack.shape[0]):
        destination = "{}{}.tif".format(path_data_file, name_format.format(t))
        if os.path.exists(destination) and os.path.samefile(destination, source):
            raise ValueError(f"{destination}: split output would overwrite the source TIFF.")
        stack = hyperstack[t]
        if bounds is not None:
            _write_uint8_frame(stack, converted, channels, bounds)
            stack = converted
        tifffile.imwrite(
            destination,
            stack,
            imagej=imagej,
            ome=False,
            photometric="minisblack",
            # Keep singleton-width grayscale pages in their native YX shape.
            planarconfig="contig",
            extrasamples=(),
            resolution=(1 / metadata["voxel_size"][1], 1 / metadata["voxel_size"][1]),
            metadata=mdata,
        )
