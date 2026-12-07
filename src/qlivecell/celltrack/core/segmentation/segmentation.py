from importlib.metadata import version
from numbers import Real

import numpy as np
import skimage

from ..tools.cell_tools import extract_plane_masks, outline_from_mask_nb
from ..tools.tiff_calibration import _physical_value
from ..tools.tools import get_default_args, printclear, progressbar
from .segmentation_tools import check3Dmethod


def _cellpose_masks(model, image, method_args, *, volume=False, reference=None):
    if reference is None:
        reference = image
    args = method_args.copy()
    if volume:
        args["do_3D"] = True
        if args.get("z_axis") is None:
            args["z_axis"] = 0

    channel_axis = 1 if volume else 0  # ZCYX volume or CYX plane
    if args.get("channel_axis") is None and image.ndim == (4 if volume else 3):
        args["channel_axis"] = channel_axis

    channels = args.pop("channels", None)
    if channels is not None and int(version("cellpose").split(".")[0]) >= 4:
        # Cellpose-SAM ignores legacy channel numbers. Select them on the
        # qlivecell input before handing the channels to Cellpose.
        first, second = channels
        input_axis = args.get("channel_axis")
        if input_axis is None:
            if first not in (0, 1) or second:
                raise ValueError("Cellpose channel selection exceeds the input channels")
        elif first == 0:
            image = image.mean(axis=input_axis, keepdims=True)
        else:
            indices = [first - 1]
            if second:
                indices.append(second - 1)
            image = np.take(image, indices, axis=input_axis)
    elif channels is not None:
        args["channels"] = channels
        if not volume and channels[-1] == 0:
            # Preserve historical single-channel selection on v2/v3.
            image = image[channels[0] - 1]
            args["channel_axis"] = None

    # Cellpose can normalize shared float32 inputs in place.
    if np.shares_memory(image, reference):
        image = image.copy()

    # CellposeModel returns three values. The v2/v3 Cellpose wrapper also
    # returns its diameter estimate. Both put the label mask first.
    return model.eval(image, **args)[0]


def cell_segmentation2D_cellpose(img, segmentation_args, segmentation_method_args, *, reference=None):
    """Return the Cellpose YX label raster for this image."""
    return _cellpose_masks(
        segmentation_args["model"], img, segmentation_method_args, reference=reference
    )


def cell_segmentation2D_stardist(img, segmentation_args, segmentation_method_args):
    """Return the StarDist YX label raster for this image."""
    from csbdeep.utils import normalize

    model = segmentation_args["model"]
    labels, _ = model.predict_instances(normalize(img), **segmentation_method_args)
    printclear()
    return labels


def cell_segmentation3D_from2D(stack, segmentation_args, segmentation_method_args):
    """Return aligned per-plane outlines and masks for 2D segmentation."""
    Outlines = []
    Masks = []
    blur_args = segmentation_args["blur"]
    cellpose = "cellpose" in segmentation_args["method"]

    if cellpose:
        channels = segmentation_method_args.get("channels")
        main_ch = channels[0] - 1 if channels is not None else 0
    else:
        main_ch = 0

    slices = stack.shape[0]
    for z in range(slices):
        progressbar(z + 1, slices)
        plane = stack[z]
        signal = plane[main_ch]
        img = plane if cellpose else signal
        if blur_args is not None:
            img = skimage.filters.gaussian(
                img, sigma=blur_args[0], truncate=blur_args[1]
            )

        if cellpose:
            raster = cell_segmentation2D_cellpose(
                img, segmentation_args, segmentation_method_args, reference=plane
            )
        else:
            raster = cell_segmentation2D_stardist(img, segmentation_args, segmentation_method_args)
        del img
        raster = np.asarray(raster)
        if raster.shape != signal.shape:
            raise ValueError("2D segmentation must return a matching YX label raster.")

        masks, _ = extract_plane_masks(raster)
        min_signal = 0.05 * np.max(signal) if masks else 0
        retained_masks = []
        outlines = []
        for mask in masks:
            if np.sum(signal[mask[:, 1], mask[:, 0]]) < min_signal:
                continue
            retained_masks.append(mask)
            outlines.append(outline_from_mask_nb(mask))
        Masks.append(retained_masks)
        Outlines.append(outlines)

    return Outlines, Masks, None


def cell_segmentation3D_cellpose(stack, segmentation_args, segmentation_method_args, *, reference=None):
    """Return the Cellpose ZYX label raster for this stack."""
    return _cellpose_masks(
        segmentation_args["model"], stack, segmentation_method_args, volume=True, reference=reference
    )


def cell_segmentation3D_stardist(stack, segmentation_args, segmentation_method_args, *, reference=None):
    """Return the StarDist ZYX label raster for this stack."""
    model = segmentation_args["model"]
    if reference is None or np.shares_memory(stack, reference):
        stack = stack.copy()
    labels, _ = model.predict_instances(stack, **segmentation_method_args)
    printclear()
    return labels


def cell_segmentation3D_from3D(stack, segmentation_args, segmentation_method_args, *, reference=None):
    """Return aligned per-plane outlines, masks, and native 3D cell labels."""
    if "cellpose" in segmentation_args["method"]:
        segmentation_function = cell_segmentation3D_cellpose
    else:
        segmentation_function = cell_segmentation3D_stardist

    raster = np.asarray(
        segmentation_function(stack, segmentation_args, segmentation_method_args, reference=reference)
    )
    if raster.shape != (stack.shape[0], *stack.shape[-2:]):
        raise ValueError("3D segmentation must return a matching ZYX label raster.")

    Outlines = []
    Masks = []
    Labels = []
    for plane in raster:
        masks, labels = extract_plane_masks(plane, persistent=True)
        Outlines.append([outline_from_mask_nb(mask) for mask in masks])
        Masks.append(masks)
        Labels.append([label - 1 for label in labels])

    return Outlines, Masks, Labels


def cell_segmentation3D(stack, segmentation_args, segmentation_method_args, *, reference=None):
    """Segment an observation, treating stack as the reference when omitted."""
    method = segmentation_args["method"]
    if "stardist" in method and segmentation_method_args.get("overlap_label") is not None:
        raise ValueError("StarDist overlap labels are not supported by qlivecell.")

    if check3Dmethod(method):
        return cell_segmentation3D_from3D(
            stack, segmentation_args, segmentation_method_args, reference=reference
        )
    return cell_segmentation3D_from2D(stack, segmentation_args, segmentation_method_args)


def check_segmentation_args(
    segmentation_args,
    available_segmentation=["cellpose2D", "cellpose3D", "stardist2D", "stardist3D"],
):
    if "method" not in segmentation_args.keys() or segmentation_args["method"] is None:
        segmentation_args["method"] = None
    else:
        if "model" not in segmentation_args.keys():
            raise Exception("no model provided")

        if segmentation_args["method"] not in available_segmentation:
            raise Exception("invalid segmentation method")
    return


def fill_segmentation_args(segmentation_args):
    segmentation_method = segmentation_args["method"]

    new_segmentation_args = {
        "method": None,
        "model": None,
        "blur": None,
        "make_isotropic": [False, 1.0],
        "compute_center_method": "weighted_centroid",
    }
    if segmentation_method is None:
        return new_segmentation_args, dict()

    if "cellpose" in segmentation_method:
        new_segmentation_args = {
            "method": None,
            "model": None,
            "blur": None,
            "make_isotropic": [False, 1.0],
            "compute_center_method": "weighted_centroid",
        }
        model = segmentation_args["model"]
        if model is None:
            seg_method_args = {}
        else:
            seg_method_args = get_default_args(model.eval)

    elif "stardist" in segmentation_method:
        new_segmentation_args = {
            "method": None,
            "model": None,
            "blur": None,
            "make_isotropic": [False, 1.0],
            "compute_center_method": "weighted_centroid",
        }
        model = segmentation_args["model"]
        if model is None:
            seg_method_args = {}
        else:
            seg_method_args = get_default_args(model.predict_instances)

    if "cellpose" in segmentation_method:
        seg_method_args.setdefault("channels", None)

    for sarg in segmentation_args.keys():
        if sarg in new_segmentation_args.keys():
            new_segmentation_args[sarg] = segmentation_args[sarg]
        elif sarg in seg_method_args.keys():
            seg_method_args[sarg] = segmentation_args[sarg]
        else:
            raise Exception(
                "key %s is not a correct argument for the selected segmentation method"
                % sarg
            )

    assert new_segmentation_args["compute_center_method"] in [
        "centroid",
        "weighted_centroid",
    ], "compute_center_method selected not among the options [centroid, weighted_centroid]"

    if "3D" not in new_segmentation_args["method"]:
        new_segmentation_args["make_isotropic"][0] = False

    return new_segmentation_args, seg_method_args


def check_and_fill_concatenation3D_args(concatenation3D_args):
    new_concatenation3d_args = {
        "do_3Dconcatenation":True,
        "distance_th": 3.0,
        "distance_th_units": "um",
        "relative_overlap": False,
        "use_full_matrix_to_compute_overlap": True,
        "z_neighborhood": 2,
        "overlap_gradient_th": 0.3,
        "near_th_cellbarriers": 4,
        "min_cell_planes": 0,
    }

    for sarg in concatenation3D_args:
        if sarg not in new_concatenation3d_args:
            raise ValueError(f"Unknown 3D concatenation argument {sarg!r}.")
        new_concatenation3d_args[sarg] = concatenation3D_args[sarg]

    return new_concatenation3d_args


def resolve_concatenation_distance(args, voxel_size, slices):
    units = args["distance_th_units"]
    if not isinstance(units, str) or units not in ("um", "px"):
        raise ValueError(f'distance_th_units must be "um" or "px", got {units!r}.')
    threshold = args["distance_th"]
    if not isinstance(threshold, Real):
        raise ValueError("distance_th must be finite and positive.")

    lateral_scale = (1., 1.)
    if units == "um" and slices > 1:
        lateral_scale = tuple(voxel_size[1:])
        if None in lateral_scale:
            raise ValueError(
                'Concatenation in "um" requires X and Y pixel sizes. '
                'Supply calibration["voxel_size_um"] or set distance_th_units="px".'
            )
    return _physical_value(threshold, 1., "distance_th"), lateral_scale
