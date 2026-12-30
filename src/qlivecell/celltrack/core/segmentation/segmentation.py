from functools import partial
from importlib.metadata import PackageNotFoundError, version
from numbers import Integral, Real
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..dataclasses import _require_label_capacity
from ..tools.cell_tools import _native_source_raster, extract_plane_masks, outline_from_mask_nb
from ..tools.experiment_calibration import normalize_manual_calibration
from ..tools.tiff_calibration import _physical_value
from ..tools.tools import get_default_args, printclear, progressbar
from .external_tiling import _active_tiling_args, _tile_records
from .preprocessing import preprocess_image, preprocess_planes
from .segmentation_tools import (
    _barrier_lateral_scale, check3Dmethod, concatenate_to_3D, dont_concatenate_to_3D,
)
from .sobel import sobel2D
from .watershed import watershed2D, watershed3D
from .spatial_resampling import (SPATIAL_METHODS, _filter_small_labels, resample_image,
                                 restore_native_labels, warn_spatial_loss)
from .tile_stitching import _stitch_tile_instances


def _cellpose_masks(model, image, method_args, *, volume=False, reference=None):
    if reference is None:
        reference = image
    args = method_args.copy()
    channel_axis = 1 if volume else 0
    z_axis = 0 if volume else None
    if args.get("channel_axis") not in (None, channel_axis) or args.get("z_axis") not in (None, z_axis):
        raise ValueError("Cellpose axes must match the selected CYX plane or ZCYX volume.")
    args["channel_axis"] = channel_axis
    if volume:
        args["z_axis"] = z_axis
        args["do_3D"] = True
    elif args.get("do_3D"):
        raise ValueError("Use cellpose3D for direct 3D segmentation.")

    # Native boolean handling mutates Cellpose's shared defaults.
    normalize = args.get("normalize")
    if isinstance(normalize, bool):
        args["normalize"] = {"normalize": normalize}
    elif isinstance(normalize, dict):
        args["normalize"] = {"normalize": True, **normalize}

    # Cellpose can normalize shared float32 inputs in place.
    if np.shares_memory(image, reference):
        image = image.copy()
    return model.eval(image, **args)[0]


def _cellpose_args(model, channel_count, method_args):
    try:
        major = int(version("cellpose").split(".")[0])
    except PackageNotFoundError:
        # Keep the eval protocol usable with a model supplied without Cellpose.
        major = 4
    if major == 3:
        nchan = getattr(model, "nchan", 2)
        if not isinstance(nchan, int):
            nchan = 2
        if nchan != 2 and channel_count != nchan:
            raise ValueError(f"This Cellpose 3 model requires {nchan} input channels.")
        if nchan == 2 and not 1 <= channel_count <= 2:
            raise ValueError("Cellpose 3 models with two input slots require one or two selected channels.")
        return dict(method_args, channels=None)
    if major != 4:
        raise ValueError("Supported Cellpose generations are 3 and 4.")
    if not 1 <= channel_count <= 3:
        raise ValueError("Cellpose 4 requires one to three selected input channels.")
    return method_args


def _stardist_args(method_args, axes):
    if method_args.get("axes") not in (None, axes):
        raise ValueError(f"StarDist axes must match the selected input layout {axes}.")
    return dict(method_args, axes=axes)


def cell_segmentation2D_cellpose(img, segmentation_args, segmentation_method_args, *, reference=None):
    """Return the Cellpose YX label raster for this image."""
    return _cellpose_masks(
        segmentation_args["model"], img, segmentation_method_args, reference=reference
    )


def cell_segmentation2D_stardist(img, segmentation_args, segmentation_method_args, *, reference=None):
    """Return the StarDist YX label raster for this image."""
    model = segmentation_args["model"]
    axes = "YX" if img.ndim == 2 else "CYX"
    args = _stardist_args(segmentation_method_args, axes)
    if reference is None or np.shares_memory(img, reference):
        img = img.copy()
    labels, _ = model.predict_instances(img, **args)
    printclear()
    return labels


def _instanseg_masks(image, model, *, pixel_size, target, normalise, **inference_args):
    """Return one InstanSeg label raster on the prepared YX grid.

    Parameters
    ----------
    image : numpy.ndarray
        Selected CYX plane. InstanSeg 0.1.2 infers the channel axis
        from the smallest dimension.
    model : instanseg.InstanSeg
        Preloaded InstanSeg predictor.
    pixel_size : float
        Achieved square lateral pixel size in micrometres.
    target : {"nuclei", "cells"}
        Compartment to predict.
    normalise : bool
        Apply InstanSeg's internal intensity normalization.
    **inference_args
        Optional InstanSeg prediction settings. Unset values leave the
        checkpoint defaults in effect.

    Returns
    -------
    numpy.ndarray
        YX int32 instance IDs with zero as background. InstanSeg maps
        its labels to this input grid using nearest-neighbor sampling.
        Only the label tensor is transferred to the host.

    Raises
    ------
    ValueError
        If input axes cannot be inferred safely or the prediction has
        incompatible dimensions or label values.
    """
    if min(image.shape[-2:]) < max(2, image.shape[0]):
        raise ValueError("InstanSeg requires at least two pixels per spatial axis and CYX channel inference.")
    tensor = model.eval_small_image(
        image, pixel_size=pixel_size, target=target, normalise=normalise,
        return_image_tensor=False, rescale_output=True,
        **{name: value for name, value in inference_args.items() if value is not None},
    )
    result = tensor.detach().cpu().numpy()
    if result.shape != (1, 1, *image.shape[-2:]):
        raise ValueError("InstanSeg must return one instance channel on the prepared YX grid.")
    labels = result[0, 0]
    if (labels.dtype.kind not in "iuf" or not np.isfinite(labels).all()
            or np.any(labels < 0) or np.any(labels >= 2**31)
            or (labels.dtype.kind == "f" and np.any(labels != np.trunc(labels)))):
        raise ValueError("InstanSeg must return nonnegative integer instance IDs in the int32 range.")
    return labels.astype(np.int32, copy=False)


# These settings are exposed only for volumetric APG. Upstream AIS also uses n_iter and dt.
_MICROSAM3D_APG_ARGS = (
    "candidate_threshold", "score_threshold", "max_overlap", "n_objects_per_pass",
    "early_stop_patience", "propagation_waves", "n_iter", "dt", "min_candidate_size",
    "multimasking", "refinement", "refinement_kwargs", "max_size_factor",
)


def _microsam_masks(image, model, ndim=2, **generate_args):
    """Segment a prepared plane or volume with the initialized micro-SAM pair.

    Parameters
    ----------
    image : numpy.ndarray
        One prepared fluorescence channel in CYX or ZCYX order.
    model : tuple
        The predictor and segmenter returned by the micro-SAM v2 factory.
    ndim : int, optional
        Number of spatial dimensions. The default is 2. Volumes require
        an AIS or volumetric APG generator and at least two samples on
        each spatial axis.
    **generate_args
        Optional upstream mask generation and tiling settings. Unset
        values leave upstream defaults in effect. For volumetric APG,
        explicit None for early_stop_patience or refinement disables the
        corresponding step instead of selecting the upstream default.

    Returns
    -------
    numpy.ndarray
        YX or ZYX instance labels on the prepared grid, with zero as background.
    """
    if image.shape[-3] != 1:
        raise ValueError(f"microsam{ndim}D requires one prepared input channel.")
    if min(image.shape[-2:]) < 2:
        raise ValueError(f"microsam{ndim}D requires at least two pixels along Y and X.")
    if ndim == 3 and image.shape[0] < 2:
        raise ValueError("microsam3D requires at least two prepared Z planes.")

    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    predictor, segmenter = model
    apg = False
    if ndim == 3:
        from micro_sam.v2.instance_segmentation import (
            TiledUniSAM2InstanceSegmentation, UniSAM2InstanceSegmentation,
        )

        if type(segmenter) in (UniSAM2InstanceSegmentation, TiledUniSAM2InstanceSegmentation):
            if any(name in generate_args for name in _MICROSAM3D_APG_ARGS):
                raise ValueError("microsam3D APG parameters require a volumetric APG pair.")
        else:
            if not callable(getattr(predictor, "propagate_in_video", None)):
                raise TypeError("microsam3D requires segmentation_mode='ais' or a volumetric APG pair.")
            from micro_sam.v2.automatic_prompt_generation import AutomaticPromptGenerator, TiledAutomaticPromptGenerator

            if type(segmenter) not in (AutomaticPromptGenerator, TiledAutomaticPromptGenerator):
                raise TypeError("microsam3D requires segmentation_mode='ais' or a volumetric APG pair.")
            video_attribute = "_video_predictor" if type(segmenter) is AutomaticPromptGenerator else "_predictor"
            video_predictor = getattr(segmenter, video_attribute, None)
            if not callable(getattr(video_predictor, "propagate_in_video", None)):
                raise TypeError("microsam3D requires an APG pair initialized with ndim=3.")
            if generate_args.get("density_threshold") is not None:
                raise ValueError("Use candidate_threshold, not density_threshold, with volumetric APG.")
            apg = True
        image = image[:, 0]
    else:
        image = image[0]
    return automatic_instance_segmentation(
        predictor, segmenter, image, ndim=ndim, verbose=False,
        **{name: value for name, value in generate_args.items()
           if value is not None or (apg and name in ("early_stop_patience", "refinement"))},
    )


def _omnipose_masks(image, model, **eval_args):
    """Segment one prepared CYX plane with Omnipose.

    Parameters
    ----------
    image : numpy.ndarray
        Selected input channels in model order. Y and X must each have
        at least two pixels. Supply all model channels, or a single channel
        to let Omnipose fill any additional input slots with zeros.
    model : cellpose_omni.models.CellposeModel
        Initialized 2D model with a positive input channel count.
    **eval_args
        Options accepted by the Omnipose evaluator.

    Returns
    -------
    numpy.ndarray
        YX instance labels on the prepared grid, with zero as background.
        An empty boolean raster from Omnipose is returned as uint8 labels.

    Raises
    ------
    ValueError
        If either spatial dimension is too short or the prepared channel
        count is incompatible with the model.

    Notes
    -----
    An explicit channel axis and channels=None bypass the legacy selector.
    The input is converted to float32 as in the legacy path. Conversion
    allocates a plane only when the dtype differs. The caller protects
    prepared views that share memory with the native images.
    """
    if min(image.shape[-2:]) < 2:
        raise ValueError("omnipose2D requires at least two pixels along Y and X.")
    if image.shape[0] not in (1, model.nchan):
        raise ValueError(f"Omnipose requires one prepared input channel or all {model.nchan} model channels.")
    image = image.astype(np.float32, copy=False)
    raster = np.asarray(model.eval(
        image, channels=None, channel_axis=0, z_axis=None, do_3D=False,
        stitch_threshold=0., net_avg=False, resample=True, compute_masks=True, **eval_args,
    )[0])
    # Upstream returns a boolean foreground array when there is no foreground.
    if raster.dtype.kind == "b" and not raster.any():
        raster = raster.astype(np.uint8)
    return raster


def load_cytonucs_model(config_path, weights_path):
    """Load a local CytoNucs checkpoint and its calibrated inference settings.

    Return (predictor, config, calibration, thresholds) for cytonucs2D/3D.
    The pinned upstream source and its optional dependencies must be importable.
    Configure TensorFlow device visibility before calling this function.
    """
    try:
        from cytonucs_config import CytoNucsConfig, read_config
        from cytonucs_hierarchy import read_calibration
        from cytonucs_model import build_cytonucs_model
    except ImportError as exc:
        raise ImportError(
            "CytoNucs requires its upstream source on PYTHONPATH and compatible inference "
            "dependencies. See the qlivecell CytoNucs segmentation guide."
        ) from exc

    weights_path = str(Path(weights_path).resolve(strict=True))
    raw = read_config(str(Path(config_path).resolve(strict=True)), weights_path)
    raw["mode"] = "inference"
    raw["inference"]["checkpoint_path"] = weights_path
    with TemporaryDirectory(prefix="qlivecell-cytonucs-") as directory:
        raw["output"]["basedir"] = directory
        cfg = CytoNucsConfig.from_dict(raw, checkpoint_path=weights_path)
        predictor = build_cytonucs_model(cfg, name="predict", basedir=directory)
        predictor.load_weights(weights_path)
        calibration = read_calibration(weights_path)
    inference = raw["inference"]
    thresholds = {key: inference[key] for key in (
        "prob_thresh_nucleus", "prob_thresh_cytoplasm", "nms_thresh",
    )}
    return predictor, cfg, calibration, thresholds


def _check_cytonucs_packing(packing, expected, channel_count=None):
    if packing is None:
        if channel_count is not None and channel_count != expected:
            raise ValueError(f"This CytoNucs model requires {expected} input channels, got {channel_count}.")
        return
    if (not isinstance(packing, (list, tuple, range, np.ndarray))
            or (isinstance(packing, np.ndarray) and packing.ndim != 1)
            or len(packing) != expected):
        raise ValueError(f"CytoNucs channel_packing must contain {expected} model channel entries.")
    for index in packing:
        if index is None:
            continue
        if (isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
                or index < 0 or (channel_count is not None and index >= channel_count)):
            raise ValueError("CytoNucs channel_packing entries must be valid prepared channel indices or None.")


def _cytonucs_masks(image, model, *, target, channel_packing=None):
    predictor, cfg, calibration, thresholds = model
    if image.ndim != cfg.ndim + 1:
        raise ValueError("CytoNucs requires a prepared CYX plane or ZCYX volume matching its model dimensionality.")
    channel_axis = 0 if cfg.ndim == 2 else 1
    _check_cytonucs_packing(channel_packing, cfg.n_image_channels, image.shape[channel_axis])
    image = np.moveaxis(image, channel_axis, -1)
    if channel_packing is not None:
        packed = np.zeros((*image.shape[:-1], len(channel_packing)), dtype=image.dtype)
        for destination, source in enumerate(channel_packing):
            if source is not None:
                packed[..., destination] = image[..., source]
        image = packed
    try:
        from cytonucs_hierarchy import predict_hierarchy
    except ImportError as exc:
        raise ImportError(
            "CytoNucs requires its upstream source on PYTHONPATH and compatible inference "
            "dependencies. See the qlivecell CytoNucs segmentation guide."
        ) from exc
    result = predict_hierarchy(predictor, cfg, image, calibration=calibration, thresholds=thresholds)
    return result["levels"][target]


def _predict_2D_plane(img, segmentation_args, segmentation_method_args, stack, reference, z):
    """Call the existing adapter for one prepared plane or a private tile crop."""
    method = segmentation_args["method"]
    if method in ("custom2D", "instanseg2D", "microsam2D", "omnipose2D", "cytonucs2D"):
        if np.shares_memory(img, stack) or np.shares_memory(img, reference):
            img = img.copy()
        if method == "instanseg2D":
            raster = _instanseg_masks(img, segmentation_args["model"], **segmentation_method_args)
        elif method == "omnipose2D":
            raster = _omnipose_masks(img, segmentation_args["model"], **segmentation_method_args)
        elif method == "cytonucs2D":
            raster = _cytonucs_masks(img, segmentation_args["model"], **segmentation_method_args)
        elif method == "microsam2D":
            raster = _microsam_masks(img, segmentation_args["model"], **segmentation_method_args)
        else:
            raster = segmentation_args["model"](img, **segmentation_method_args)
    elif method == "sobel2D":
        raster = sobel2D(img, **segmentation_method_args)
    elif method == "watershed2D":
        raster = watershed2D(img, **segmentation_method_args)
    elif method == "cellpose2D":
        raster = cell_segmentation2D_cellpose(
            img, segmentation_args, segmentation_method_args, reference=reference[z]
        )
    elif method == "stardist2D":
        raster = cell_segmentation2D_stardist(
            img, segmentation_args, segmentation_method_args, reference=reference[z]
        )
    else:
        raise ValueError(f"Unhandled 2D segmentation method: {method!r}.")
    return raster


def _predict_stitched(image, predict, shape, tiling_args, *, cellpose3d=False):
    """Predict and reconcile external reads using the same YX and ZYX contract."""
    regions, predictions = _tile_records(image, predict, tiling_args["core_shape"], tiling_args["halo"],
                                         cellpose3d=cellpose3d)
    return _stitch_tile_instances(
        shape, predictions, overlap_threshold=tiling_args["overlap_threshold"],
        min_intersection=tiling_args["min_intersection"], ambiguity_margin=tiling_args["ambiguity_margin"],
        regions=regions,
    )


def cell_segmentation3D_from2D(
    stack, segmentation_args, segmentation_method_args, *, reference, channel_selection,
    preprocessing_args, time_index=None, spatial_shape=None, min_size=0, tiling_args=None,
):
    """Return aligned per-plane outlines and masks for 2D segmentation."""
    Outlines = []
    Masks = []
    method = segmentation_args["method"]

    lost = 0
    slices = stack.shape[0]
    native_shape = reference.shape[-2:]
    planes = preprocess_planes(stack, channel_selection, preprocessing_args, time_index=time_index,
                               native_reference=reference)
    for z, plane in enumerate(planes):
        progressbar(z + 1, slices)
        if spatial_shape is not None:
            plane = resample_image(plane, spatial_shape)
        img = plane[0] if method == "stardist2D" and plane.shape[0] == 1 else plane
        if tiling_args is None:
            raster = _predict_2D_plane(
                img, segmentation_args, segmentation_method_args, stack, reference, z,
            )
        else:
            predict = partial(
                _predict_2D_plane, segmentation_args=segmentation_args,
                segmentation_method_args=segmentation_method_args,
                stack=stack, reference=reference, z=z,
            )
            raster = _predict_stitched(img, predict, img.shape[-2:], tiling_args)
            del predict
        del img, plane
        raster = np.asarray(raster)
        if raster.shape != (native_shape if spatial_shape is None else spatial_shape):
            raise ValueError("2D segmentation must return a matching YX label raster.")
        if method in ("custom2D", "microsam2D", "omnipose2D", "cytonucs2D") and raster.dtype.kind not in "iu":
            raise ValueError(f"{method} must return an integer YX label raster.")
        if spatial_shape is not None:
            raster, plane_lost = restore_native_labels(raster, native_shape, min_size=min_size)
            lost += plane_lost
        elif min_size > 0:
            labels, counts = np.unique(raster, return_counts=True)
            _filter_small_labels(raster, labels, counts, min_size)

        masks, _ = extract_plane_masks(raster)
        Masks.append(masks)
        Outlines.append([outline_from_mask_nb(mask) for mask in masks])

    warn_spatial_loss(lost, time_index, "2D")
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
    args = _stardist_args(segmentation_method_args, "ZCYX")
    labels, _ = model.predict_instances(stack, **args)
    printclear()
    return labels


def _cellseg3d_masks(
    image, model, roi_size=(64, 64, 64), overlap=.25, sigma_scale=.01,
    normalise=True, thres_objects=.3, thres_seeding=.9, thres_small=10, rem_seed_thres=3,
    output_channel=None,
):
    """Reconstruct one instance raster from CellSeg3D foreground scores.

    Parameters
    ----------
    image : numpy.ndarray
        Prepared ZCYX image with one fluorescence channel and at least two
        samples along Z, Y and X. Input intensities are converted to float32.
    model : torch.nn.Module
        User-initialized single-input foreground model. The model parameter
        device determines where tiles are evaluated.
    roi_size : tuple of int, optional
        ZYX tile lengths in working-grid voxels. Default is (64, 64, 64).
        Supported tile lengths depend on the architecture.
    overlap : float, optional
        Fractional tile overlap passed to MONAI. Default is 0.25.
    sigma_scale : float, optional
        Gaussian blend standard deviation relative to the tile length along
        each axis. Default is 0.01. This weights overlapping scores.
    normalise : bool, optional
        Apply CellSeg3D's per-tile quantile clipping. Default is True.
    thres_objects, thres_seeding : float, optional
        Strict foreground and seed thresholds on the remapped scores. The
        defaults are 0.3 and 0.9 respectively.
    thres_small, rem_seed_thres : int, optional
        Object and seed size cutoffs in working-grid voxels, respectively.
        The defaults are 10 and 3. Boundary behavior follows upstream.

    output_channel : int or None, optional
        Zero-based semantic output index. None requires one output score channel.

    Returns
    -------
    numpy.ndarray
        Integer ZYX labels on the working grid, with zero as background.

    Notes
    -----
    MONAI pads tiles as needed and blends their scores on CPU. The upstream
    score watershed runs once over the merged volume. Padding and blending
    operate in index units and do not resample the image. No physical spacing
    enters inference. Quantile clipping and score remapping create tile-sized
    temporaries. The merged scores and watershed temporaries occupy CPU RAM.

    Raises
    ------
    ValueError
        If the input axes, model output shape or finite score requirement
        is violated.
    """
    if image.shape[1] != 1 or min(image.shape[0], *image.shape[-2:]) < 2:
        raise ValueError("cellseg3D requires one prepared channel and at least two samples per spatial axis.")

    import torch
    from monai.inferers import sliding_window_inference
    from napari_cellseg3d.code_models.instance_segmentation import binary_watershed
    from napari_cellseg3d.code_models.workers_utils import QuantileNormalization, RemapTensor

    volume = torch.from_numpy(np.ascontiguousarray(image[:, 0], dtype=np.float32))[None, None]
    normalize = QuantileNormalization()
    remap = RemapTensor(new_min=0., new_max=1.)
    model.eval()

    def predict(tile):
        scores = model(normalize(tile) if normalise else tile)
        if output_channel is not None:
            if (not isinstance(scores, torch.Tensor) or scores.ndim != tile.ndim
                    or scores.shape[0] != tile.shape[0] or scores.shape[2:] != tile.shape[2:]
                    or output_channel >= scores.shape[1]):
                raise ValueError("cellseg3D output_channel requires a valid semantic channel on the tile grid.")
            # Match the upstream worker by remapping all channels before selecting one.
            return remap(scores)[:, output_channel:output_channel + 1]
        if not isinstance(scores, torch.Tensor) or scores.shape != tile.shape:
            raise ValueError("cellseg3D requires one foreground score per tile voxel.")
        return remap(scores)

    with torch.inference_mode():
        scores = sliding_window_inference(
            volume, roi_size=roi_size, sw_batch_size=1, predictor=predict,
            sw_device=next(model.parameters()).device, device="cpu",
            overlap=overlap, mode="gaussian", sigma_scale=sigma_scale,
        )[0, 0].numpy()
    if not np.isfinite(scores).all():
        raise ValueError("cellseg3D produced nonfinite foreground scores.")
    return binary_watershed(
        scores, thres_objects=thres_objects, thres_seeding=thres_seeding,
        thres_small=thres_small, rem_seed_thres=rem_seed_thres,
    )


def _panseg_masks(image, model, patch=None, patch_halo=None, device="cpu", amp="off",
                  threshold=.5, sigma_seeds=1., sigma_weights=2., min_size=100,
                  beta=.5, post_minsize=50, pixel_pitch=None, alpha=1.,
                  apply_nonmax_suppression=False):
    """Reconstruct 3D compartments from PanSeg membrane-boundary scores.

    Parameters
    ----------
    image : numpy.ndarray
        Prepared ZCYX intensities for one time point, with one channel and
        at least two samples per spatial axis. PanSeg converts the channel
        to float32 and standardizes it using statistics from the full volume.
    model : str
        PanSeg model zoo name. The model must predict one boundary field.
        PanSeg initializes the model and loads its weights for each call.
    patch : tuple of int or None, optional
        ZYX core patch dimensions in working-grid voxels. By default PanSeg
        chooses feasible patch dimensions and halo for the model and device.
    patch_halo : tuple of int or None, optional
        ZYX context in working-grid voxels per side. PanSeg derives it from
        the model if omitted and mirrors the input at volume borders.
    device : str, optional
        PyTorch inference device, by default ``"cpu"``. Watershed and graph
        reconstruction run on the CPU.
    amp : {"off", "auto"} or bool, optional
        PanSeg inference precision. The default ``"off"`` uses float32;
        ``"auto"`` permits bfloat16 on supported CUDA devices. Booleans
        correspond to ``"auto"`` for true and ``"off"`` for false.
    threshold : float, optional
        Membrane score cutoff, by default 0.5. Higher scores form the
        zero-distance set for the Euclidean distance transform.
    sigma_seeds, sigma_weights : float, optional
        Gaussian widths in working-grid voxels for the seed-distance map
        and boundary scores, respectively. Defaults are 1 and 2.
    min_size : int, optional
        Watershed size cleanup in working-grid voxels, by default 100.
        Small regions are cleared and reflooded by the upstream watershed.
    beta : float, optional
        Multicut bias between 0 and 1, by default 0.5. Higher values favour
        splitting adjacent regions.
    post_minsize : int, optional
        Apply upstream size cleanup after partitioning, by default 50
        working-grid voxels. Zero disables cleanup. If every region is
        removed, ELF seeds again from local minima. This can create new
        regions and does not guarantee a final minimum size.
    pixel_pitch : tuple of float or None, optional
        Spacing in micrometres on the working ZYX grid for the distance
        transform only. The default uses unit spacing on all axes.
    alpha : float, optional
        Weight of the smoothed boundary scores in the watershed height
        map, between 0 and 1. The default 1 uses only boundary scores for
        flooding. Distance peaks still provide the initial seeds.
    apply_nonmax_suppression : bool, optional
        Apply PanSeg's distance-based marker suppression before watershed.
        Disabled by default.

    Returns
    -------
    numpy.ndarray
        Integer ZYX labels on the working grid. A valid empty watershed
        returns all zeros. Otherwise each voxel has a positive instance ID;
        the adapter reserves zero for qlivecell background.

    Raises
    ------
    ValueError
        If the input spatial dimensions or channel count are unsupported,
        or if the scores or partitions do not have the required shape and
        valid values. A watershed with mixed background and regions is
        unsupported because this adapter uses a complete partition.
    OverflowError
        If reserving zero would exceed the persistent label capacity.

    Notes
    -----
    PanSeg and ELF allocate a full working-grid score field and labels on
    the host even when the network runs in patches. The prepared input is
    not modified by the adapter. Native-grid reconstruction follows this
    function. See PanSeg's ``unet_prediction``, ``dt_watershed`` and
    ``multicut``, and ELF's ``apply_size_filter``.
    """
    if image.shape[1] != 1 or min(image.shape[0], *image.shape[-2:]) < 2:
        raise ValueError("panseg3D requires one prepared channel and at least two samples per spatial axis.")

    from panseg.functionals.prediction.prediction import unet_prediction
    from panseg.functionals.segmentation.segmentation import dt_watershed, multicut

    shape = (image.shape[0], *image.shape[-2:])
    boundary = np.asarray(unet_prediction(
        image[:, 0], input_layout="ZYX", model_name=model, model_id=None, patch=patch,
        patch_halo=patch_halo, device=device, amp=amp, disable_tqdm=True,
    ))
    if boundary.shape == (1, *shape):
        boundary = boundary[0]
    if boundary.shape != shape or not np.isfinite(boundary).all():
        raise ValueError("panseg3D requires one finite ZYX boundary score per voxel.")
    superpixels = np.asarray(dt_watershed(
        boundary, threshold=threshold, sigma_seeds=sigma_seeds, sigma_weights=sigma_weights,
        min_size=min_size, pixel_pitch=pixel_pitch, alpha=alpha,
        apply_nonmax_suppression=apply_nonmax_suppression,
    ))
    if superpixels.shape != shape or superpixels.dtype.kind not in "iu":
        raise ValueError("panseg3D watershed must return a matching nonnegative integer ZYX raster.")
    first_label = superpixels.min()
    if first_label < 0:
        raise ValueError("panseg3D watershed must return a matching nonnegative integer ZYX raster.")
    last_label = superpixels.max()
    if last_label == 0:
        return superpixels
    if first_label == 0:
        raise ValueError("panseg3D requires a complete watershed partition before multicut.")
    if first_label == last_label:
        # A one-region graph has no edges. Cleanup is needed only if that region is removed.
        if superpixels.size >= post_minsize:
            return superpixels
        from elf.segmentation.watershed import apply_size_filter

        raster, _ = apply_size_filter(np.ones(shape, dtype=np.uint32), boundary, post_minsize)
    else:
        raster = np.asarray(multicut(boundary, superpixels, beta=beta, post_minsize=post_minsize))
    if raster.shape != shape or raster.dtype.kind not in "iu" or raster.min() < 0:
        raise ValueError("panseg3D multicut must return a matching nonnegative integer ZYX raster.")
    if raster.min() == 0:
        # Multicut labels all graph nodes, so zero here is an assigned region.
        if raster.max() >= np.iinfo(np.uint16).max:
            raise OverflowError("panseg3D instance labels exceed persistent label capacity after reserving zero.")
        raster = raster.astype(np.uint32)
        raster += 1
    return raster


def _predict_3D_volume(stack, segmentation_args, segmentation_method_args, *, reference=None):
    """Call the existing adapter for one prepared volume or private tile."""
    method = segmentation_args["method"]
    if method == "watershed3D":
        raster = watershed3D(stack, **segmentation_method_args)
    elif method == "panseg3D":
        raster = _panseg_masks(stack, segmentation_args["model"], **segmentation_method_args)
    elif method == "cellseg3D":
        raster = np.asarray(_cellseg3d_masks(stack, segmentation_args["model"], **segmentation_method_args))
    elif method == "microsam3D":
        raster = np.asarray(_microsam_masks(stack, segmentation_args["model"], ndim=3,
                                           **segmentation_method_args))
    elif method == "cytonucs3D":
        raster = np.asarray(_cytonucs_masks(stack, segmentation_args["model"], **segmentation_method_args))
    elif method == "custom3D":
        raster = segmentation_args["model"](stack, **segmentation_method_args)
    elif method == "cellpose3D":
        raster = cell_segmentation3D_cellpose(
            stack, segmentation_args, segmentation_method_args, reference=reference,
        )
    elif method == "stardist3D":
        raster = np.asarray(cell_segmentation3D_stardist(
            stack, segmentation_args, segmentation_method_args, reference=reference,
        ))
    else:
        raise ValueError(f"Unhandled 3D segmentation method: {method!r}.")
    return raster


def cell_segmentation3D_from3D(
    stack, segmentation_args, segmentation_method_args, *, reference=None, native_shape=None,
    min_size=0, time_index=None, tiling_args=None,
):
    """Return aligned per-plane outlines, masks, and native 3D cell labels."""
    method = segmentation_args["method"]
    shape = (stack.shape[0], *stack.shape[-2:])
    if tiling_args is None:
        raster = _predict_3D_volume(stack, segmentation_args, segmentation_method_args, reference=reference)
        if method in ("custom3D", "cellpose3D"):
            raster = np.asarray(raster)
    else:
        predict = partial(_predict_3D_volume, segmentation_args=segmentation_args,
                          segmentation_method_args=segmentation_method_args, reference=reference)
        raster = _predict_stitched(stack, predict, shape, tiling_args, cellpose3d=method == "cellpose3D")
    if raster.shape != shape:
        raise ValueError("3D segmentation must return a matching ZYX label raster.")
    if method in ("custom3D", "microsam3D", "cellseg3D", "cytonucs3D") and raster.dtype.kind not in "iu":
        raise ValueError(f"{method} must return an integer ZYX label raster.")
    if native_shape is not None:
        raster, lost = restore_native_labels(raster, native_shape, min_size=min_size)
        warn_spatial_loss(lost, time_index, "3D")
    elif min_size > 0:
        labels, counts = np.unique(raster, return_counts=True)
        _filter_small_labels(raster, labels, counts, min_size)

    Outlines = []
    Masks = []
    Labels = []
    for plane in raster:
        masks, labels = extract_plane_masks(plane, persistent=True)
        Outlines.append([outline_from_mask_nb(mask) for mask in masks])
        Masks.append(masks)
        Labels.append([label - 1 for label in labels])

    return Outlines, Masks, Labels


def cell_segmentation3D(
    stack, segmentation_args, segmentation_method_args, *, reference=None, analysis_channel=0, channel_selection=None,
    preprocessing_args=(), time_index=None, voxel_size=(None, None, None), tiling_args=None,
):
    """Segment selected ZCYX channels and return native-grid geometry.

    The analysis_channel keyword is retained for existing callers.
    """
    if reference is None:
        reference = stack
    source = stack
    method = segmentation_args["method"]
    model = segmentation_args["model"]
    volume = check3Dmethod(method)
    spatial_shape = None
    native_shape = (stack.shape[0], *stack.shape[-2:]) if volume else stack.shape[-2:]
    tiling_args = _active_tiling_args(tiling_args, native_shape, preprocessing_args)
    if preprocessing_args and preprocessing_args[-1]["method"] in SPATIAL_METHODS:
        spatial = preprocessing_args[-1]
        preprocessing_args = preprocessing_args[:-1]
        if spatial["scope"] == "volume" and not volume:
            raise ValueError("Volume spatial preprocessing requires direct 3D segmentation.")
        shape = spatial["shape"]
        if native_shape[-len(shape):] != spatial["native_shape"]:
            raise ValueError("Spatial preprocessing requires the configured native grid.")
        if volume and spatial["scope"] == "plane":
            shape = (stack.shape[0], *shape)
        if shape != native_shape:
            spatial_shape = shape
    if method == "instanseg2D":
        y, x = voxel_size[-2:] if spatial_shape is None else spatial["voxel_size_um"]
        if any(value is None or not np.isfinite(value) or value <= 0 for value in (y, x)):
            raise ValueError("instanseg2D requires known positive Y and X pixel sizes in micrometres.")
        # Approximate nearly square working pixels by their mean spacing.
        if abs(y - x) > 0.01 * max(y, x):
            raise ValueError(
                "instanseg2D requires approximately square pixels on the prepared grid."
            )
        segmentation_method_args = dict(
            segmentation_method_args,
            pixel_size=float((y + x) / 2),
        )
    if volume:
        if method in ("custom3D", "watershed3D", "microsam3D", "cellseg3D", "panseg3D", "cytonucs3D") and channel_selection is not None:
            stack = stack[:, channel_selection]
            channel_selection = None
        stack = preprocess_image(stack, preprocessing_args, time_index=time_index, native_reference=reference)
    channel_count = stack.shape[1] if channel_selection is None else len(channel_selection)
    if not volume and any(args["method"] == "channel_combination" for args in preprocessing_args):
        # The streamed transform emits one channel per plane before model evaluation.
        channel_count = 1
    if "stardist" in method:
        if segmentation_method_args.get("overlap_label") is not None:
            raise ValueError("StarDist overlap labels are not supported by qlivecell.")
        expected = getattr(getattr(model, "config", None), "n_channel_in", None)
        if isinstance(expected, (int, np.integer)) and channel_count != expected:
            raise ValueError(f"This StarDist model requires {expected} input channels, got {channel_count}.")
    elif "cellpose" in method:
        segmentation_method_args = _cellpose_args(model, channel_count, segmentation_method_args)

    min_size = 0
    if (spatial_shape is not None or tiling_args is not None) and "cellpose" in method:
        if "min_size" in segmentation_method_args:
            min_size = segmentation_method_args["min_size"]
        else:
            min_size = get_default_args(model.eval).get("min_size", 0)
        if min_size > 0:
            # Count complete native instances after stitching or reconstruction.
            segmentation_method_args = dict(segmentation_method_args, min_size=-1)
    if volume:
        if spatial_shape is not None:
            stack = resample_image(stack, spatial_shape)
        use_spacing = method == "watershed3D"
        if method == "microsam3D":
            segmentation_method_args = segmentation_method_args.copy()
            use_spacing = segmentation_method_args.pop("sigma_units", "px") == "um"
        if method == "panseg3D":
            segmentation_method_args = segmentation_method_args.copy()
            use_spacing = segmentation_method_args.pop("distance_units", "px") == "um"
        if use_spacing:
            spacing = voxel_size
            if spatial_shape is not None:
                spacing = spatial["voxel_size_um"]
                if spatial["scope"] == "plane":
                    spacing = (voxel_size[0], *spacing)
            if method == "microsam3D" and (
                len(spacing) != 3
                or any(value is None or not np.isfinite(value) or value <= 0 for value in spacing)
            ):
                raise ValueError("microsam3D sigma_units='um' requires finite positive working-grid ZYX voxel sizes.")
            if method == "panseg3D" and (
                len(spacing) != 3
                or any(value is None or not np.isfinite(value) or value <= 0 for value in spacing)
            ):
                raise ValueError("panseg3D distance_units='um' requires finite positive working-grid ZYX voxel sizes.")
            if None in spacing:
                spacing = None
            if method == "panseg3D":
                segmentation_method_args["pixel_pitch"] = spacing
            else:
                segmentation_method_args = dict(segmentation_method_args, spacing=spacing)
        if tiling_args is None and method in ("custom3D", "microsam3D", "cellseg3D", "panseg3D", "cytonucs3D") and (
            np.shares_memory(stack, source) or np.shares_memory(stack, reference)
        ):
            stack = stack.copy()
        return cell_segmentation3D_from3D(
            stack, segmentation_args, segmentation_method_args, reference=reference,
            native_shape=native_shape if spatial_shape is not None else None,
            min_size=min_size, time_index=time_index, tiling_args=tiling_args,
        )
    return cell_segmentation3D_from2D(
        stack, segmentation_args, segmentation_method_args,
        reference=reference, channel_selection=channel_selection,
        preprocessing_args=preprocessing_args, time_index=time_index, spatial_shape=spatial_shape,
        min_size=min_size, tiling_args=tiling_args,
    )


def check_segmentation_args(
    segmentation_args,
    available_segmentation=["cellpose2D", "cellpose3D", "stardist2D", "stardist3D", "instanseg2D", "microsam2D", "microsam3D", "custom2D", "custom3D", "watershed2D", "watershed3D", "sobel2D", "cellseg3D", "omnipose2D", "panseg3D", "cytonucs2D", "cytonucs3D"],
):
    if "method" not in segmentation_args.keys() or segmentation_args["method"] is None:
        segmentation_args["method"] = None
    else:
        if segmentation_args["method"] not in ("watershed2D", "watershed3D", "sobel2D") and "model" not in segmentation_args:
            raise Exception("no model provided")

        if segmentation_args["method"] not in available_segmentation:
            raise Exception("invalid segmentation method")
        if segmentation_args["method"] in ("watershed2D", "watershed3D") and "threshold" not in segmentation_args:
            raise ValueError(f'{segmentation_args["method"]} requires a foreground threshold.')
        if segmentation_args["method"] in ("custom2D", "custom3D") and not callable(segmentation_args["model"]):
            raise TypeError(f'{segmentation_args["method"]} requires a callable model.')
    return


def fill_segmentation_args(segmentation_args):
    segmentation_method = segmentation_args["method"]

    center_method = segmentation_args.get("compute_center_method", "weighted_centroid")
    if not isinstance(center_method, str) or center_method not in ("centroid", "weighted_centroid"):
        raise ValueError("compute_center_method must be 'centroid' or 'weighted_centroid'.")

    new_segmentation_args = {
        "method": None,
        "model": None,
        "input_channels": None,
        "compute_center_method": center_method,
    }
    if segmentation_method is None:
        new_segmentation_args["input_channels"] = segmentation_args.get("input_channels")
        return new_segmentation_args, dict()

    if segmentation_method == "sobel2D":
        seg_method_args = get_default_args(sobel2D)
    elif segmentation_method == "watershed3D":
        seg_method_args = dict(get_default_args(watershed3D), threshold=None)
        seg_method_args.pop("spacing")
    elif segmentation_method == "watershed2D":
        seg_method_args = dict(get_default_args(watershed2D), threshold=None)
    elif segmentation_method == "panseg3D":
        model = segmentation_args["model"]
        if not isinstance(model, str) or not model:
            raise TypeError("panseg3D requires a PanSeg model zoo name.")
        units = segmentation_args.get("distance_units", "px")
        if not isinstance(units, str) or units not in ("px", "um"):
            raise ValueError("panseg3D distance_units must be 'px' or 'um'.")
        seg_method_args = dict(get_default_args(_panseg_masks), distance_units=units)
        seg_method_args.pop("pixel_pitch")
    elif segmentation_method == "omnipose2D":
        model = segmentation_args["model"]
        nchan = getattr(model, "nchan", None)
        if (not callable(getattr(model, "eval", None)) or getattr(model, "dim", None) != 2
                or isinstance(nchan, bool) or not isinstance(nchan, (int, np.integer)) or nchan < 1):
            raise TypeError("omnipose2D requires an initialized 2D Omnipose model with a positive input channel count.")
        checkpoints = getattr(model, "pretrained_model", None)
        if isinstance(checkpoints, tuple) and len(checkpoints) > 1:
            raise TypeError("omnipose2D requires a list for multiple checkpoint paths.")
        seg_method_args = get_default_args(model.eval)
        for name in (
            "channels", "channel_axis", "z_axis", "do_3D", "anisotropy", "stitch_threshold",
            "net_avg", "resample", "compute_masks", "loop_run", "model_loaded",
            "indices", "num_workers", "loader_batch_size", "progress", "show_progress",
            "calc_trace", "transparency", "hdbscan", "flow_factor", "hysteresis",
            "cellprob_threshold", "dist_threshold",
        ):
            seg_method_args.pop(name, None)
        seg_method_args["omni"] = True
        if (segmentation_args.get("omni", True) and segmentation_args.get("boundary_seg")
                and segmentation_args.get("affinity_seg")):
            raise ValueError("Omnipose boundary_seg and affinity_seg cannot be combined.")
    elif segmentation_method == "instanseg2D":
        target = segmentation_args.get("target")
        if target not in ("nuclei", "cells"):
            raise ValueError("instanseg2D requires target='nuclei' or target='cells'.")
        model = segmentation_args["model"]
        if not callable(getattr(model, "eval_small_image", None)):
            raise TypeError("instanseg2D requires a preloaded InstanSeg predictor.")
        if not isinstance(segmentation_args.get("normalise", True), bool):
            raise TypeError("instanseg2D normalise must be True or False.")
        seg_method_args = {
            "target": target,
            "normalise": True,
            "mask_threshold": None,
            "seed_threshold": None,
            "fg_threshold": None,
            "peak_distance": None,
            "overlap_threshold": None,
            "window_size": None,
            "cleanup_fragments": None,
        }
    elif segmentation_method == "cellseg3D":
        model = segmentation_args["model"]
        if not callable(model) or not callable(getattr(model, "parameters", None)) or not callable(getattr(model, "eval", None)):
            raise TypeError("cellseg3D requires a preloaded PyTorch foreground model.")
        if not isinstance(segmentation_args.get("normalise", True), bool):
            raise TypeError("cellseg3D normalise must be True or False.")
        seg_method_args = get_default_args(_cellseg3d_masks)
        if "output_channel" in segmentation_args:
            channel = segmentation_args["output_channel"]
            if channel is not None and (isinstance(channel, (bool, np.bool_))
                    or not isinstance(channel, (int, np.integer)) or channel < 0):
                raise ValueError("cellseg3D output_channel must be a nonnegative integer or None.")
        else:
            seg_method_args.pop("output_channel")
    elif segmentation_method in ("microsam2D", "microsam3D"):
        model = segmentation_args["model"]
        if not isinstance(model, tuple) or len(model) != 2 or model[0] is None:
            raise TypeError(f"{segmentation_method} requires a preloaded (predictor, segmenter) pair.")
        if not (callable(getattr(model[1], "initialize", None))
                and callable(getattr(model[1], "generate", None))):
            raise TypeError(f"{segmentation_method} requires a preloaded (predictor, segmenter) pair.")
        seg_method_args = {
            "foreground_threshold": None,
            "density_threshold": None,
            "min_size": None,
        }
        if segmentation_method == "microsam2D":
            seg_method_args.update(
                min_object_size=None,
                max_object_size=None,
                with_background=None,
                candidate_threshold=None,
                score_threshold=None,
                max_overlap=None,
            )
        else:
            units = segmentation_args.get("sigma_units", "px")
            if not isinstance(units, str) or units not in ("px", "um"):
                raise ValueError("microsam3D sigma_units must be 'px' or 'um'.")
            seg_method_args.update(sigma=None, sigma_units=units, tile_shape=None, halo=None)
            for name in _MICROSAM3D_APG_ARGS:
                if name in segmentation_args:
                    seg_method_args[name] = segmentation_args[name]
    elif segmentation_method in ("cytonucs2D", "cytonucs3D"):
        model = segmentation_args["model"]
        if not isinstance(model, tuple) or len(model) != 4:
            raise TypeError("CytoNucs requires a model tuple from load_cytonucs_model.")
        predictor, cfg, calibration, thresholds = model
        if (getattr(predictor, "keras_model", None) is None or cfg is None
                or getattr(predictor, "config", None) is not cfg
                or not isinstance(calibration, dict) or not isinstance(thresholds, dict)):
            raise TypeError("CytoNucs requires a model tuple from load_cytonucs_model.")
        ndim = getattr(cfg, "ndim", None)
        if (isinstance(ndim, (bool, np.bool_)) or not isinstance(ndim, (int, np.integer))
                or ndim != (2 if segmentation_method == "cytonucs2D" else 3)):
            raise ValueError(f"{segmentation_method} requires a matching dimensionality CytoNucs model.")
        expected = getattr(cfg, "n_image_channels", None)
        if (isinstance(expected, (bool, np.bool_)) or not isinstance(expected, (int, np.integer))
                or expected < 1):
            raise ValueError("CytoNucs configuration must specify a positive image channel count.")
        levels = getattr(cfg, "levels", None)
        target = segmentation_args.get("target")
        if (not isinstance(levels, (list, tuple)) or not isinstance(target, str)
                or target not in levels):
            raise ValueError(f"CytoNucs target must name an available biological layer: {levels!r}.")
        packing = segmentation_args.get("channel_packing")
        _check_cytonucs_packing(packing, expected)
        seg_method_args = {"target": target, "channel_packing": None}
    elif segmentation_method in ("custom2D", "custom3D"):
        seg_method_args = {}
    elif "cellpose" in segmentation_method:
        if "channels" in segmentation_args:
            raise ValueError("Use segmentation_args['input_channels'] for source channel selection.")
        model = segmentation_args["model"]
        if model is None:
            seg_method_args = {}
        else:
            seg_method_args = get_default_args(model.eval)

    elif "stardist" in segmentation_method:
        model = segmentation_args["model"]
        if model is None:
            seg_method_args = {}
        else:
            seg_method_args = get_default_args(model.predict_instances)

    if "cellpose" in segmentation_method:
        seg_method_args.pop("channels", None)

    for sarg in segmentation_args.keys():
        if sarg in new_segmentation_args.keys():
            new_segmentation_args[sarg] = segmentation_args[sarg]
        elif segmentation_method in ("custom2D", "custom3D") or sarg in seg_method_args.keys():
            seg_method_args[sarg] = segmentation_args[sarg]
        else:
            raise Exception(
                "key %s is not a correct argument for the selected segmentation method"
                % sarg
            )

    if segmentation_method == "cellseg3D" and seg_method_args.get("output_channel") is not None:
        seg_method_args["output_channel"] = int(seg_method_args["output_channel"])

    return new_segmentation_args, seg_method_args


def check_and_fill_concatenation3D_args(concatenation3D_args):
    """Fill defaults and validate settings used by cross-Z association."""
    new_concatenation3d_args = {
        "do_3Dconcatenation": True,
        "distance_th": 3.0,
        "distance_th_units": "um",
        "association_method": "centroid",
        "centroid_method": "weighted",
        "correction_method": "valley",
        "correction_passes": 2,
        "relative_overlap": False,
        "use_full_matrix_to_compute_overlap": True,
        "z_neighborhood": 2,
        "overlap_gradient_th": 0.3,
        "near_th_cellbarriers": 4,
        "min_cell_planes": 0,
    }

    optional_args = ("overlap_metric", "overlap_threshold", "hybrid_distance_weight", "hybrid_score_threshold",
                     "barrier_section_policy")
    for sarg in concatenation3D_args:
        if sarg not in new_concatenation3d_args and sarg not in optional_args:
            raise ValueError(f"Unknown 3D concatenation argument {sarg!r}.")
        new_concatenation3d_args[sarg] = concatenation3D_args[sarg]

    policy = new_concatenation3d_args.get("barrier_section_policy", "remove")
    if isinstance(policy, str) and policy == "remove":
        # The default and explicit removal share the original metadata representation.
        new_concatenation3d_args.pop("barrier_section_policy", None)

    enabled = new_concatenation3d_args["do_3Dconcatenation"]
    if not isinstance(enabled, (bool, np.bool_)):
        raise ValueError("do_3Dconcatenation must be Boolean.")
    if not enabled:
        return new_concatenation3d_args

    association_method = new_concatenation3d_args["association_method"]
    methods = ("centroid", "reciprocal_overlap", "hybrid_hungarian")
    if not isinstance(association_method, str) or association_method not in methods:
        raise ValueError('association_method must be "centroid", "reciprocal_overlap" or "hybrid_hungarian".')
    if association_method == "hybrid_hungarian":
        new_concatenation3d_args["centroid_method"] = concatenation3D_args.get("centroid_method", "geometric")
        new_concatenation3d_args["distance_th"] = concatenation3D_args.get("distance_th", 5.0)
        for key, default in (("hybrid_distance_weight", .5), ("hybrid_score_threshold", .25)):
            value = new_concatenation3d_args.get(key, default)
            if (isinstance(value, (bool, np.bool_, np.timedelta64))
                    or not isinstance(value, Real) or not 0 <= value <= 1):
                raise ValueError(f"{key} must be a real number in [0, 1].")
            new_concatenation3d_args[key] = float(value)
    if association_method != "reciprocal_overlap":
        centroid_method = new_concatenation3d_args["centroid_method"]
        if not isinstance(centroid_method, str) or centroid_method not in ("weighted", "geometric"):
            raise ValueError('centroid_method must be "weighted" or "geometric".')
    else:
        metric = new_concatenation3d_args.get("overlap_metric", "iou")
        if not isinstance(metric, str) or metric not in ("iou", "relative"):
            raise ValueError('overlap_metric must be "iou" or "relative".')
        threshold = new_concatenation3d_args.get("overlap_threshold")
        if (isinstance(threshold, (bool, np.bool_, np.timedelta64))
                or not isinstance(threshold, Real) or not 0 <= threshold <= 1):
            raise ValueError("overlap_threshold must be explicitly supplied as a real number in [0, 1].")
        new_concatenation3d_args["overlap_metric"] = metric
        new_concatenation3d_args["overlap_threshold"] = float(threshold)

    correction_method = new_concatenation3d_args["correction_method"]
    if correction_method is not None and (
        not isinstance(correction_method, str) or correction_method != "valley"
    ):
        raise ValueError('correction_method must be "valley" or None.')

    if association_method != "reciprocal_overlap":
        _check_concatenation_distance(new_concatenation3d_args)
    counts = ("min_cell_planes",)
    if correction_method == "valley":
        if not isinstance(policy, str) or policy not in ("remove", "closest"):
            raise ValueError('barrier_section_policy must be "remove" or "closest".')
        passes = new_concatenation3d_args["correction_passes"]
        if (isinstance(passes, (bool, np.bool_, np.timedelta64))
                or not isinstance(passes, Integral) or passes <= 0):
            raise ValueError("correction_passes must be a positive integer.")
        new_concatenation3d_args["correction_passes"] = int(passes)
        for key in ("relative_overlap", "use_full_matrix_to_compute_overlap"):
            if not isinstance(new_concatenation3d_args[key], (bool, np.bool_)):
                raise ValueError(f"{key} must be Boolean.")
        counts = ("z_neighborhood", "near_th_cellbarriers", *counts)
    for key in counts:
        value = new_concatenation3d_args[key]
        if (isinstance(value, (bool, np.bool_, np.timedelta64))
                or not isinstance(value, Integral) or value < 0):
            raise ValueError(f"{key} must be a nonnegative integer.")
        # Plane indices use Python integers. Keep subtraction signed for NumPy counts.
        new_concatenation3d_args[key] = int(value)
    if correction_method is None:
        return new_concatenation3d_args

    gradient = new_concatenation3d_args["overlap_gradient_th"]
    if (isinstance(gradient, (bool, np.bool_, np.timedelta64))
            or not isinstance(gradient, Real) or not -np.inf < gradient < np.inf):
        raise ValueError("overlap_gradient_th must be a finite real number.")
    return new_concatenation3d_args


def _check_concatenation_distance(args):
    units = args["distance_th_units"]
    if not isinstance(units, str) or units not in ("um", "px"):
        raise ValueError(f'distance_th_units must be "um" or "px", got {units!r}.')
    threshold = args["distance_th"]
    if isinstance(threshold, (bool, np.bool_, np.timedelta64)) or not isinstance(threshold, Real):
        raise ValueError("distance_th must be finite and positive.")
    return _physical_value(threshold, 1., "distance_th"), units


def resolve_concatenation_distance(args, voxel_size, slices):
    _barrier_lateral_scale(args, voxel_size)
    if args.get("association_method") == "reciprocal_overlap":
        return None, None
    threshold, units = _check_concatenation_distance(args)
    lateral_scale = (1., 1.)
    if units == "um" and slices > 1:
        lateral_scale = tuple(voxel_size[1:])
        if None in lateral_scale:
            raise ValueError(
                'Concatenation in "um" requires X and Y pixel sizes. '
                'Supply calibration["voxel_size_um"] or set distance_th_units="px".'
            )
    return threshold, lateral_scale


def associate_z_sections(
    section_labels,
    analysis_image=None,
    *,
    voxel_size_um=None,
    concatenation3D_args=None,
    return_report=False,
):
    """Associate plane-local instance labels on a native ZYX grid.

    Zero denotes background. Positive input IDs are interpreted within each
    plane. Supply aligned native fluorescence for weighted centroids or valley
    correction. Optional native voxel sizes are in ZYX order and micrometers.
    Association settings match cellSegTrack's concatenation3D_args.

    Return a new uint16 raster. With return_report=True, also return input,
    retained and removed section counts and a list of per-plane mappings from
    external IDs to final stored IDs. Removed sections map to zero.
    """
    if not isinstance(section_labels, np.ndarray) or np.ma.isMaskedArray(section_labels):
        raise ValueError("section_labels must be a NumPy integer ZYX raster.")
    section_labels = np.asarray(section_labels)
    if section_labels.ndim != 3 or 0 in section_labels.shape or section_labels.dtype.kind not in "iu":
        raise ValueError("section_labels must be a nonempty integer ZYX raster with zero background.")
    if not isinstance(return_report, (bool, np.bool_)):
        raise ValueError("return_report must be Boolean.")
    if concatenation3D_args is None:
        concatenation3D_args = {}
    if not isinstance(concatenation3D_args, dict):
        raise ValueError("concatenation3D_args must be a dictionary or None.")
    args = check_and_fill_concatenation3D_args(concatenation3D_args)
    enabled = args["do_3Dconcatenation"]
    calibration = normalize_manual_calibration({"voxel_size_um": voxel_size_um}, 1)
    spacing = calibration.get("voxel_size_um", (None, None, None))

    if analysis_image is not None:
        if not isinstance(analysis_image, np.ndarray) or np.ma.isMaskedArray(analysis_image):
            raise ValueError("analysis_image must be a real-valued NumPy raster aligned to section_labels.")
        analysis_image = np.asarray(analysis_image)
        if analysis_image.shape != section_labels.shape or analysis_image.dtype.kind not in "biuf":
            raise ValueError("analysis_image must be real and have the same ZYX shape as section_labels.")
    if enabled:
        weighted = args["association_method"] != "reciprocal_overlap" and args["centroid_method"] == "weighted"
        if analysis_image is None and (weighted or args["correction_method"] == "valley"):
            raise ValueError("analysis_image is required for weighted centroids or valley correction.")
        distance, scale = resolve_concatenation_distance(args, spacing, section_labels.shape[0])
        if analysis_image is None:
            # Geometry-only routines use the stack's shape, but no intensity values.
            analysis_image = np.broadcast_to(np.uint8(0), section_labels.shape)

    outlines, masks, section_map = [], [], []
    for plane in section_labels:
        pixels, ids = extract_plane_masks(plane)
        masks.append(pixels)
        if enabled:
            outlines.append([outline_from_mask_nb(mask) for mask in pixels])
        if return_report:
            section_map.append(dict.fromkeys(ids, 0))

    if enabled:
        labels = concatenate_to_3D(analysis_image, outlines, masks, args, distance, scale, voxel_size=spacing)
    else:
        # The disabled path derives the number of independent IDs from list lengths.
        labels = dont_concatenate_to_3D(masks)
    max_label = max(max(plane, default=-1) for plane in labels)
    _require_label_capacity(max_label, 0)
    native = _native_source_raster(section_labels.shape, masks, labels)
    if not return_report:
        return native

    for z, (plane_masks, plane_labels) in enumerate(zip(masks, labels)):
        for mask, label in zip(plane_masks, plane_labels):
            x, y = mask[0]
            section_map[z][int(section_labels[z, y, x])] = int(label) + 1
    input_sections = sum(len(plane) for plane in section_map)
    retained_sections = sum(len(plane) for plane in labels)
    report = {
        "input_sections": input_sections,
        "retained_sections": retained_sections,
        "removed_sections": input_sections - retained_sections,
        "section_to_output": section_map,
    }
    return native, report
