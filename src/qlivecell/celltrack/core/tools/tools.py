import numpy as np
from numba import njit
from skimage.measure import grid_points_in_poly
import qlivecell.config as cfg

LINE_UP = "\033[1A"
LINE_CLEAR = "\x1b[2K"


def printclear(n=1):
    if cfg.CLEARPRINTS:
        LINE_UP = "\033[1A"
        LINE_CLEAR = "\x1b[2K"
        for i in range(n):
            print(LINE_UP, end=LINE_CLEAR)
    else:
        return
    
def printfancy(string="", finallength=70, clear_prev=0):
    if string is None:
        new_str = ""
        while len(new_str) < finallength - 1:
            new_str += "#"
    else:
        new_str = "#   " + string
        while len(new_str) < finallength - 1:
            new_str += " "

        if len(new_str) < finallength:
            new_str += "#"

    printclear(clear_prev)
    print(new_str)

def fill_channels(channel=None, channel_name=None, channel_names=None):
    if channel is None:
        try:
            ch = channel_names.index(channel_name)
        except:
            raise Exception("wrong arguments fill channels, try again")
    elif isinstance(channel, (int, np.integer)):
        ch = channel
    else:
        raise Exception("wrong arguments fill channels, try again")
            
    chans = [ch]
    for _ch in range(len(channel_names)):
        if _ch not in chans:
            chans.append(_ch)
    return chans

def progressbar(step, total, width=46):
    if not cfg.PROGRESS: return
    
    percent = np.rint(step * 100 / total).astype("uint16")
    left = width * percent // 100
    right = width - left

    tags = "#" * left
    spaces = " " * right
    percents = f"{percent:.0f}%"
    printclear()
    if percent < 10:
        print("#   Progress: [", tags, spaces, "] ", percents, "    #", sep="")
    elif 9 < percent < 100:
        print("#   Progress: [", tags, spaces, "] ", percents, "   #", sep="")
    elif percent > 99:
        print("#   Progress: [", tags, spaces, "] ", percents, "  #", sep="")

import inspect

"""
    copied from https://stackoverflow.com/questions/12627118/get-a-function-arguments-default-value
"""


def get_default_args(func):
    signature = inspect.signature(func)
    return {
        k: v.default
        for k, v in signature.parameters.items()
        if v.default is not inspect.Parameter.empty
    }


def correct_path(path):
    if path[-1] != "/":
        path = path + "/"
    return path


def check_channel_indices(channels, channel_count, name):
    if not isinstance(channels, (list, tuple, range, np.ndarray)):
        raise ValueError(f"{name} must be a non-empty sequence of source channel indices.")
    if (isinstance(channels, np.ndarray) and channels.ndim != 1) or len(channels) == 0:
        raise ValueError(f"{name} must be a non-empty sequence of source channel indices.")
    for channel in channels:
        if (isinstance(channel, (bool, np.bool_))
                or not isinstance(channel, (int, np.integer))
                or not 0 <= channel < channel_count):
            raise ValueError(f"{name} must use integer source channel indices between 0 and {channel_count - 1}.")
    return [int(channel) for channel in channels]


def _check_option_aliases(options, aliases):
    """Keep the supplied spelling, preferring the canonical key when both agree."""
    resolved = options.copy()
    for canonical, historical in aliases.items():
        if canonical in resolved and historical in resolved:
            value = resolved[canonical]
            previous = resolved[historical]
            both_boolean = isinstance(value, (bool, np.bool_)) == isinstance(previous, (bool, np.bool_))
            if value is not previous and not (both_boolean and np.isscalar(value)
                                               and np.isscalar(previous) and value == previous):
                raise ValueError(f"Conflicting values for {canonical!r} and its alias {historical!r}.")
            del resolved[historical]
    return resolved


def check_and_fill_error_correction_args(error_correction_args):
    new_error_correction_args = {
        "backup_steps": 10,
        "line_builder_mode": "lasso",
    }

    for ecarg in error_correction_args.keys():
        try:
            new_error_correction_args[ecarg] = error_correction_args[ecarg]
        except KeyError:
            raise Exception(
                "key %s is not a correct argument for error correction" % ecarg
            )

    if new_error_correction_args["line_builder_mode"] not in ["points", "lasso"]:
        raise Exception("not supported line builder mode chose from: (points, lasso)")

    return new_error_correction_args


def mask_from_outline(outline, shape):
    """Fill ordered XY polygon vertices on the native pixel grid."""
    outline = np.asarray(outline)
    if outline.ndim != 2 or outline.shape[1] != 2:
        raise ValueError("Polygon vertices must be XY pairs.")
    if len(outline) < 3 or not np.isfinite(outline).all():
        raise ValueError("A polygon needs at least three finite vertices.")
    if (
        np.any(outline < 0)
        or np.any(outline >= shape[::-1])
        or np.any(outline > np.iinfo(np.uint16).max)
    ):
        raise ValueError("Polygon vertices are outside the image.")
    if np.any(outline != np.floor(outline)):
        raise ValueError("Polygon vertices must be on the native pixel grid.")

    vertices = outline[:, ::-1].astype(np.int64)
    offsets = vertices - vertices[0]
    first = offsets[np.argmax(np.any(offsets, axis=1))]
    if np.all(first[0] * offsets[:, 1] == first[1] * offsets[:, 0]):
        raise ValueError("Polygon vertices must enclose an area.")

    # The bounding box is in YX order, so nonzero emits row-major coordinates.
    origin = vertices.min(axis=0)
    vertices -= origin
    bounds = tuple(vertices.max(axis=0) + 1)
    region = grid_points_in_poly(bounds, vertices, binarize=False)
    rows, cols = region.nonzero()
    mask = np.empty((len(rows), 2), dtype="uint16")
    np.add(cols, origin[1], out=mask[:, 0], casting="unsafe")
    np.add(rows, origin[0], out=mask[:, 1], casting="unsafe")
    return mask


def compute_distance_xy(x1, x2, y1, y2):
    return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def compute_distance_xyz(x1, x2, y1, y2, z1, z2):
    return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2)


def compute_distance_xyz_points(p1, p2):
    x1, y1, z1 = p1
    x2, y2, z2 = p2
    return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2)

@njit
def compute_distance_xy_jit(p1, p2):
    x1, y1= p1
    x2, y2 = p2
    dist = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    return dist

@njit
def compute_distance_xyz_jit(p1, p2):
    x1, y1, z1 = p1
    x2, y2, z2 = p2
    dist = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2)
    return dist

@njit
def compute_dists_jit(points1, points2, compute_distances):
    dists = np.zeros((len(points1), len(points2)))
    for i, center in enumerate(points1):
        for j, cont in enumerate(points2):
            dists[i,j] = compute_distances(center, cont)
    return dists

@njit
def numbadiff(x):
    return x[1:] - x[:-1]

@njit
def checkConsecutive(l):
    n = len(l) - 1
    a = np.empty(len(l), dtype=l._dtype)
    for i, v in enumerate(l):
        a[i] = v
    sorted_dif = numbadiff(np.sort(a))
    return np.sum(sorted_dif == 1) >= n


@njit
def whereNotConsecutive(l):
    a = np.empty(len(l), dtype=l._dtype)
    for i, v in enumerate(l):
        a[i] = v
    return [id + 1 for id, val in enumerate(numbadiff(a)) if val > 1]


import os


import os

def check_or_create_dir(path):
    if os.path.isfile(path):
        return
    os.makedirs(path, exist_ok=True)

# adapted from https://stackoverflow.com/a/12514470/7546279
import os
import shutil


def copytree(src, dst, symlinks=False, ignore=None, copy_dirs=False):
    """
    Recursively copy a directory tree from `src` to `dst`.

    Parameters
    ----------
    src : str
        Source directory path.
    dst : str
        Destination directory path.
    symlinks : bool, optional
        If True, copy symbolic links as symbolic links. Default is False.
    ignore : callable, optional
        Function that will be called with the `src`, and `names` arguments, which should return a list of items to ignore. Default is None.
    copy_dirs : bool, optional
        If True, copy directories as well. Default is False.

    Returns
    -------
    None
        This function copies the directory tree from `src` to `dst`.
    """
    items = os.listdir(src)
    ignored = ignore(src, items) if ignore is not None else ()
    for item in items:
        if item in ignored:
            continue
        s = os.path.join(src, item)
        d = os.path.join(dst, item)
        if os.path.isdir(s):
            if copy_dirs:
                shutil.copytree(s, d, symlinks, ignore)
        else:
            shutil.copy2(s, d)
