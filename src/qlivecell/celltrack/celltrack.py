import os
import time
import warnings
from collections import deque
from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from errno import EEXIST, ENOTEMPTY
from inspect import signature
from numbers import Integral, Real
from shutil import copy2, rmtree
from stat import S_IMODE, S_IWUSR
from tempfile import TemporaryDirectory, mkdtemp

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.lines import Line2D, lineStyles
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import Button, RangeSlider

from numba import njit, prange, typed
from numba.typed import List
from tifffile import imwrite

from .core.analysis.debris_removal import plot_cell_sizes, remove_small_cells
from .core.analysis.quantification import (correct_drift, extract_fluoro,
                                           get_intenity_profile,
                                           plot_channel_quantification_bar,
                                           plot_channel_quantification_hist,
                                           quantify_channels)
from .core.dataclasses import (LABEL_DTYPE, MAX_CELL_LABEL, _require_label_capacity,
                               backup_CellTrack, cellSegTrack_metadata,
                               construct_Cell_from_jitCell,
                               construct_jitCell_from_Cell, jitCell)
from .core.multiprocessing import (multiprocess_add_tasks, multiprocess_end,
                                   multiprocess_get_results,
                                   multiprocess_start, worker)
from .core.artifitial_data_utils.toy_data_utils import add_ellipsoid_safe, reflect_in_box, add_circle_safe
from .core.artifitial_data_utils.AGM_data_utils import agentsim3D, agentsim2D, scale_cell_centers3D, scale_cell_centers2D, create_volume, create_sheet

from .core.plot.napari_tools import arboretum_napari
from .core.plot.PA import PlotActionCellPicker, PlotActionCT
from .core.plot.GUI.pickers import LineBuilder_lasso, LineBuilder_points
from .core.plot.plot_extraclasses import Slider_t, Slider_t_batch
from .core.plot.qt_platform import qt_platform
from .core.plot.plotting import (check_and_fill_plot_args,
                                 check_stacks_for_plotting, norm_stack_per_z, pixel_index)
from .core.segmentation.combination import combine_segmentations
from .core.segmentation.external_tiling import _active_tiling_args, _check_tiling_args
from .core.segmentation.postprocessing import (
    _STACK_MEASUREMENTS, check_postprocessing_args, postprocess_labels,
)
from .core.segmentation.preprocessing import check_preprocessing_args
from .core.segmentation.refinement import (_volume_contraction_parameters,
                                          refine_segmentation_to_reference)
from .core.segmentation.spatial_resampling import SPATIAL_METHODS
from .core.segmentation.temporal_background import prepare_temporal_backgrounds
from .core.segmentation.segmentation import (
    _cellpose_args, _check_cytonucs_packing, _stardist_args, cell_segmentation3D,
    check_and_fill_concatenation3D_args, check_segmentation_args, fill_segmentation_args,
    resolve_concatenation_distance, sobel2D, watershed2D, watershed3D)
from .core.segmentation.segmentation_tools import (assign_labels,
                                                   check3Dmethod,
                                                   concatenate_to_3D,
                                                   dont_concatenate_to_3D,
                                                   label_per_z,
                                                   remove_short_cells,
                                                   separate_concatenated_cells)
from .core.segmentation.segmentation_training import (
    check_and_fill_train_segmentation_args, get_training_set,
    train_CellposeModel, train_StardistModel)
from .core.tools.batch_tools import (_future_label_changes, _init_hints,
                                     _max_label_outside_batch, _update_mito_apo_events,
                                     add_lab_change, check_and_fill_batch_args,
                                     check_and_remove_if_cell_apoptotic,
                                     check_and_remove_if_cell_mitotic,
                                     combine_lists, compute_batch_times,
                                     extract_unique_labels_T,
                                     fill_label_correspondance_T,
                                     fill_label_correspondance_T_subs,
                                     get_apo_info, get_hints, get_mito_info,
                                     get_unique_lab_changes, nb_add_row,
                                     nb_get_max_nest_list, nb_list_where,
                                     remove_static_labels_label_correspondance,
                                     reorder_list, update_apo_cells,
                                     update_blocked_cells,
                                     update_label_correspondance_subs,
                                     update_mito_cells,
                                     update_new_label_correspondance,
                                     update_unique_labels_T)
from .core.tools.cell_tools import (_native_source_raster, _predefine_jitcell_inputs,
                                    compute_movement_cell, create_cell,
                                    extract_jitcells_from_label_stack,
                                    extract_plane_masks,
                                    find_t_discontinuities_jit,
                                    find_z_discontinuities_jit,
                                    outline_from_mask_nb, update_cell,
                                    update_jitcell, update_jitcells)
from .core.tools.ct_tools import (_as_label_changes, _validate_spatial_merge,
                                  check_and_override_args,
                                  compute_labels_stack, compute_point_stack)
from .core.tools.experiment_calibration import (
    check_calibration_matches, normalize_manual_calibration, read_dataset_elapsed_times,
    resolve_experiment_calibration,
)
from .core.tools.input_tools import (_read_segmentation_file, _rescale_bounds, _resolve_segmentation_files,
                                     get_file_name, get_file_names,
                                     inspect_tiff_source, resolve_image_files,
                                     separate_times_hyperstack, tif_reader_5D,
                                     validate_tiff_sequence)
from .core.tools.save_tools import (METADATA_FILENAME, _check_label_raster_shapes,
                                    _resolve_metadata_path, backup_results, load_metadata, read_split_times,
                                    save_4Dstack_labels,read_split_vectors,
                                    save_cells_to_labels_stack, save_metadata, save_labels_stack,
                                    substitute_labels)
from .core.tools.stack_tools import construct_RGB
from .core.tools.tools import (check_and_fill_error_correction_args, check_channel_indices,
                               check_or_create_dir, correct_path,
                               get_default_args, mask_from_outline,
                               printclear, printfancy, progressbar, fill_channels,
                               compute_distance_xyz_jit, compute_dists_jit,
                               compute_distance_xy_jit)

from .core.tracking.greedy import greedy_tracking, track_greedy
from .core.tracking.hungarian import _hungarian_cost_weights, hungarian_tracking, track_hungarian
from .core.tracking.lap import assignment_correspondence, assignment_distances, lap_distances, track_lap
from .core.tracking.trackastra import (
    _check_trackastra_dimensions,
    plan_trackastra_graph,
    trackastra_solution_graph,
)
from .core.tracking.tracking import (
    _TRACKING_CENTER_KEYS, _tracking_center_options, check_tracking_args,
    fill_tracking_args, tracking_distances,
)
from .core.tracking.tracking_tools import (
    _extract_unique_labels_and_max_label_batch,
    _extract_unique_labels_per_time, _init_cell, _init_CT_cell_attributes,
    _order_labels_t, _reinit_update_CT_cell_attributes,
    _tracking_observation_features, _update_CT_cell_attributes, get_labels_centers,
    prepare_labels_stack_for_tracking, replace_labels_t,
    replace_labels_t)


warnings.filterwarnings("ignore", category=np.exceptions.VisibleDeprecationWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.simplefilter("ignore", UserWarning)

plt.rcParams["keymap.save"].remove("s")
plt.rcParams["keymap.yscale"].remove("l")
plt.rcParams["keymap.pan"].remove("p")
plt.rcParams["keymap.zoom"][0] = ","
plt.rcParams["keymap.back"].remove("c")
plt.rcParams["keymap.forward"].remove("v")
plt.rcParams["keymap.xscale"].remove("L")

PLTLINESTYLES = list(lineStyles.keys())
PLTMARKERS = ["", ".", "o", "d", "s", "P", "*", "X", "p", "^"]

LINE_UP = "\033[1A"
LINE_CLEAR = "\x1b[2K"


def _resolve_combination_operations(source_names, operations):
    """Resolve ordered raster inputs and count their remaining consumers."""
    uses = dict.fromkeys(source_names, 0)
    plan = []
    for operation in operations:
        if not isinstance(operation, dict):
            raise TypeError("Each combination operation must be a dictionary.")
        arguments = dict(operation)
        method = arguments.pop("method", None)
        if not isinstance(method, str) or method not in ("complementary", "consensus", "refinement"):
            raise ValueError(f"Unknown combination method {method!r}.")
        output = arguments.pop("output", None)
        if not isinstance(output, str) or not output.strip() or output in uses:
            raise ValueError("A combination output requires a new nonempty name.")
        if method == "refinement":
            inputs = (arguments.pop("target", None), arguments.pop("reference", None))
        else:
            inputs = arguments.pop("inputs", None)
            if not isinstance(inputs, (tuple, list)) or len(inputs) < 2:
                raise ValueError(f"{method} requires at least two named inputs.")
        if any(not isinstance(name, str) or name not in uses for name in inputs):
            raise ValueError("Combination inputs must name sources or outputs of earlier operations.")
        if method == "consensus" and len(inputs) != len(set(inputs)):
            raise ValueError("A consensus operation requires distinct input names.")
        for name in inputs:
            uses[name] += 1
        uses[output] = 0
        plan.append((method, tuple(inputs), output, arguments))

    if len(source_names) < 2:
        raise ValueError("A combination operation requires multiple named segmentation sources.")
    if any(uses[name] == 0 for name in source_names):
        raise ValueError("Every named segmentation source must be used by the combination sequence.")
    # With earlier-only references, any disconnected branch has an unused output.
    for method, inputs, output, arguments in plan[:-1]:
        if uses[output] == 0:
            raise ValueError(f"Unused intermediate combination output {output!r}.")

    empty = np.empty((0, 0), dtype=LABEL_DTYPE)
    for method, inputs, output, arguments in plan:
        if method == "refinement":
            if "pairs" in arguments:
                raise ValueError("Workflow refinement uses automatic matching and does not accept pairs.")
            if "voxel_spacing_um" in arguments:
                raise ValueError("Workflow refinement obtains voxel_spacing_um from experiment calibration.")
            if arguments.get("overlap_threshold") is None:
                raise ValueError("Automatic matching requires overlap_threshold.")
        else:
            # Reuse the standalone argument checks before opening the acquisition.
            combine_segmentations([empty] * len(inputs), method=method, **arguments)
    return plan, uses


def _timestamped_result_directory(base):
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = f"{base}-{timestamp}"
    suffix = 1
    while True:
        path = stem if suffix == 1 else f"{stem}-{suffix}"
        try:
            os.mkdir(path)
        except FileExistsError:
            suffix += 1
        else:
            return path


def _result_directory_is_empty(path, staging=None):
    if not os.path.lexists(path):
        return True
    if os.path.islink(path):
        return False
    with os.scandir(path) as entries:
        for entry in entries:
            if staging is not None and entry.name == os.path.basename(staging):
                continue
            if entry.name == "backup" and entry.is_dir(follow_symlinks=False) and not os.listdir(entry.path):
                continue
            return False
    return True


class cellSegTrack(object):
    def __init__(
        self,
        pthtodata,
        pthtosave=None,
        segmentation_args=None,
        concatenation3D_args=None,
        tracking_args=None,
        error_correction_args=None,
        plot_args=None,
        batch_args=None,
        *,
        save_cells=True,
        calibration=None,
        analysis_channel=None,
        preprocessing_args=None,
        combined_segmentation_args=None,
        tiling_args=None,
        postprocessing_args=None,
    ):
        if isinstance(combined_segmentation_args, dict):
            combined_segmentation_args = [combined_segmentation_args]
        if combined_segmentation_args is not None and not isinstance(combined_segmentation_args, list):
            raise TypeError("combined_segmentation_args must be an operation dictionary, a list or None.")
        combined_sources = None
        if isinstance(segmentation_args, list):
            if not segmentation_args:
                raise ValueError("segmentation_args must contain at least one named source.")
            if tiling_args is not None:
                raise ValueError("Set tiling_args inside each named source.")
            if preprocessing_args or concatenation3D_args:
                raise ValueError("Set preprocessing_args and concatenation3D_args inside each named source.")
            source_names = set()
            for source in segmentation_args:
                if not isinstance(source, dict):
                    raise TypeError("Each named segmentation source must be a dictionary.")
                name = source.get("name")
                if not isinstance(name, str) or not name.strip() or name in source_names:
                    raise ValueError("Segmentation source names must be distinct nonempty strings.")
                source_names.add(name)

            if combined_segmentation_args:
                plan, uses = _resolve_combination_operations(source_names, combined_segmentation_args)
                centers = [source.get("compute_center_method", "weighted_centroid") for source in segmentation_args]
                if any(not isinstance(value, str) or value not in ("centroid", "weighted_centroid")
                       for value in centers):
                    raise ValueError("compute_center_method must be 'centroid' or 'weighted_centroid'.")
                if any(value != centers[0] for value in centers):
                    raise ValueError("All named sources must use the same compute_center_method.")
                combined_sources = segmentation_args
                segmentation_args = {"compute_center_method": centers[0]}
            else:
                if len(segmentation_args) != 1:
                    raise ValueError("Multiple named segmentation sources require a combination operation.")
                # A shallow copy keeps the model and backend argument objects owned by the caller.
                segmentation_args = dict(segmentation_args[0])
                segmentation_args.pop("name")
                tiling_args = segmentation_args.pop("tiling_args", None)
                preprocessing_args = segmentation_args.pop("preprocessing_args", None)
                concatenation3D_args = segmentation_args.pop("concatenation3D_args", None)
        elif combined_segmentation_args:
            raise ValueError("combined_segmentation_args requires a list of named segmentation sources.")

        segmentation_args = segmentation_args or {}
        source_postprocessing = None
        if isinstance(segmentation_args, dict) and "postprocessing_args" in segmentation_args:
            segmentation_args = segmentation_args.copy()
            source_postprocessing = segmentation_args.pop("postprocessing_args")
        concatenation3D_args = concatenation3D_args or {}
        tracking_args = tracking_args or {}
        error_correction_args = error_correction_args or {}
        plot_args = plot_args or {}
        batch_args = batch_args or {}
        
        print()
        print("###############           INIT ON BATCH MODE          ################")
        printfancy("")
        # Basic arguments

        self.save_cells = True
        self._editable_batch_loaded = False
        self._tracking_from_run = False
        self._result_draft_active = False
        self.path_to_data = os.path.abspath(pthtodata)

        if pthtosave is None:
            acquisition = self.path_to_data
            if os.path.isfile(acquisition):
                acquisition = os.path.splitext(acquisition)[0]
            self._result_base = f"{acquisition}-results"
            pthtosave = _timestamped_result_directory(self._result_base)
        else:
            self._result_base = os.path.abspath(pthtosave)
        self.path_to_save = correct_path(os.path.abspath(pthtosave))
        self.path_to_backup = self.path_to_save + "backup"

        printfancy("path to data = {}".format(self.path_to_data))
        printfancy("path to save = {}".format(self.path_to_save))

        printfancy("")
        # in batch mode times has to be always split
        self.split_times = True

        self._labels = []
        self._labels_selected = []

        self.init_from_args(
            segmentation_args,
            concatenation3D_args,
            tracking_args,
            error_correction_args,
            plot_args,
            batch_args,
            calibration,
            analysis_channel,
            preprocessing_args,
            tiling_args=tiling_args,
        )
        self._postprocessing_steps = self._check_postprocessing_steps(
            source_postprocessing, postprocessing_args,
        )
        if combined_sources is not None:
            self._combined_operations = []
            for method, inputs, output, arguments in plan:
                if method == "refinement":
                    shape = (self.slices, *self.stack_dims)
                    empty = np.empty((0, 0) if self.slices == 1 else (0, 0, 0), dtype=LABEL_DTYPE)
                    if self.slices > 1:
                        spacing = self.calibration["voxel_size_um"]
                        if None in spacing:
                            raise ValueError("Volumetric refinement requires known native ZYX voxel sizes in micrometres.")
                        arguments["voxel_spacing_um"] = spacing
                    # Check dimension-specific settings and nested recovery criteria with no instances.
                    _, validation = refine_segmentation_to_reference(empty, empty, **arguments)
                    if self.slices > 1:
                        _volume_contraction_parameters(
                            shape, spacing, arguments["max_erosion_um"], arguments["boundary_tolerance_um"],
                        )
                        if arguments.get("border_margin_um") is not None:
                            arguments["border_margin_um"] = validation["qc_criteria"]["border_margin_um"]
                    if "protrusion_recovery_args" in validation:
                        arguments["protrusion_recovery_args"] = validation["protrusion_recovery_args"]
                self._combined_operations.append((method, inputs, output, arguments))
            self._combined_sources = self._resolve_combined_sources(combined_sources)
            self._combined_uses = uses
            self._combined_output = plan[-1][2]
        check_or_create_dir(self.path_to_save)
        if _result_directory_is_empty(os.path.normpath(self.path_to_save)):
            check_or_create_dir(self.path_to_backup)

        # list of cells used by the pickers
        self.list_of_cells = []
        self.mito_cells = []

    def init_from_args(
        self,
        segmentation_args,
        concatenation3D_args,
        tracking_args,
        error_correction_args,
        plot_args,
        batch_args,
        calibration,
        analysis_channel,
        preprocessing_args=None,
        *,
        tiling_args=None,
    ):
        # check and fill segmentation arguments
        self._center_method_explicit = "compute_center_method" in segmentation_args
        check_segmentation_args(segmentation_args)
        self._seg_args, self._seg_method_args = fill_segmentation_args(
            segmentation_args
        )
        tiling_args = _check_tiling_args(tiling_args, self._seg_args["method"])
        # check and fill tracking arguments
        check_tracking_args(tracking_args)
        self._track_args = fill_tracking_args(tracking_args)
        if self._track_args["method"] == "trackastra":
            self._trackastra_model = tracking_args.get("model")
            self.trackastra_division_proposals = ()

        # check and fill error correction arguments
        self._err_corr_args = check_and_fill_error_correction_args(
            error_correction_args
        )

        self._batch_args = check_and_fill_batch_args(batch_args)

        self.image_files, self.source_indices = resolve_image_files(
            self.path_to_data, self._batch_args["name_format"],
        )
        axes = self._batch_args["axes"]
        dtype = self._batch_args["dtype"]
        intensity_range = self._batch_args["intensity_range"]
        manifest_elapsed = None
        if self.image_files is None:
            shape, source_dtype, layout, source_calibration = inspect_tiff_source(
                self.path_to_data, axes,
            )
            source_calibrations = [source_calibration]
            paths = [self.path_to_data]
            self.total_times = shape[0]
            self.source_indices = range(self.total_times)
            filenames = [os.path.basename(self.path_to_data)]
            source_indices = None
            layouts, dtypes = [layout], [source_dtype]
        else:
            paths = self.image_files
            filenames = [os.path.basename(path) for path in paths]
            manifest_elapsed = read_dataset_elapsed_times(self.path_to_data, filenames)
            shape, layouts, dtypes, source_calibrations = validate_tiff_sequence(
                paths, axes, dtype, intensity_range,
            )
            self.total_times = len(self.image_files)
            source_indices = self.source_indices

        bounds = _rescale_bounds(self.path_to_data, dtypes[0], dtype, intensity_range)
        rescale = None
        if bounds is not None:
            # A full-range transform within the same unsigned dtype preserves every value.
            if bounds != (0, np.iinfo(dtype).max) or any(native != dtype for native in dtypes):
                rescale = {"dtype": dtype.name, "bounds": list(bounds)}
        self._source = {
            "files": filenames,
            "source_indices": source_indices,
            "channels": shape[2],
            "axes": layouts[:1] if all(layout == layouts[0] for layout in layouts) else layouts,
            "native_dtypes": [dtypes[0].name] if all(native == dtypes[0] for native in dtypes)
                             else [native.name for native in dtypes],
            "rescale": rescale,
        }
        self.slices = shape[1]
        self.stack_dims = shape[3:]
        self.batch = self.image_files is not None or self.total_times > self._batch_args["batch_size"]

        manual = normalize_manual_calibration(calibration, self.total_times)
        saved_metadata = load_metadata(self.path_to_save, missing_ok=True)
        if saved_metadata is not None:
            if analysis_channel is None:
                if not isinstance(saved_metadata.source, dict):
                    raise ValueError("Saved results have no source association in saved metadata.")
                analysis_channel = saved_metadata.source.get("analysis_channel")
                if analysis_channel is None:
                    raise ValueError("Source association mismatch for analysis_channel in saved metadata.")

        channel_count = shape[2]
        if analysis_channel is None:
            if channel_count > 1:
                raise ValueError("Specify analysis_channel for a new multichannel experiment.")
            analysis_channel = 0
        self.analysis_channel = check_channel_indices([analysis_channel], channel_count, "analysis_channel")[0]
        self._source["analysis_channel"] = self.analysis_channel

        input_channels = self._seg_args["input_channels"]
        if input_channels is None and channel_count == 1:
            input_channels = [0]
        if input_channels is not None:
            self._seg_args["input_channels"] = check_channel_indices(input_channels, channel_count, "input_channels")

        if saved_metadata is not None:
            self._check_saved_source(saved_metadata)
            # Re-entering the saved single timestamp adds no interval constraint.
            if (self.total_times == 1 and saved_metadata.calibration["time_interval_s"] is not None
                    and manual.get("elapsed_times_s") == [0.]
                    and saved_metadata.manual_calibration.get("elapsed_times_s") == [0.]):
                manual.pop("elapsed_times_s")
            check_calibration_matches(manual, saved_metadata.calibration, partial=True)
            manual = saved_metadata.manual_calibration
        self._manual_calibration = manual
        self.calibration = resolve_experiment_calibration(
            paths, source_calibrations, manual, manifest_elapsed=manifest_elapsed,
        )
        if saved_metadata is not None:
            try:
                check_calibration_matches(self.calibration, saved_metadata.calibration)
            except ValueError as exc:
                raise ValueError(f"{self.path_to_data}: {exc}") from exc
            self.calibration = saved_metadata.calibration

        self._preprocessing_args = check_preprocessing_args(
            preprocessing_args, voxel_size=self.calibration["voxel_size_um"],
            spatial_shape=(self.slices, *self.stack_dims),
            total_times=self.total_times, input_channels=self._seg_args["input_channels"], channel_count=channel_count,
            segment3D=check3Dmethod(self._seg_args["method"]) if self._seg_args["method"] is not None else None,
        )

        self._tiling_args = _active_tiling_args(
            tiling_args, (self.slices, *self.stack_dims), self._preprocessing_args,
        )

        if rescale is not None and any(op.get("source_channels") is not None for op in self._preprocessing_args):
            raise ValueError("Native-channel background subtraction requires TIFF counts without rescaling.")

        # Read the stacks
        self.hyperstack = read_split_times(
            self.path_to_data,
            range(0, 1),
            axes=self._batch_args["axes"],
            dtype=self._batch_args["dtype"],
            intensity_range=self._batch_args["intensity_range"],
            image_files=self.image_files,
        )

        # check if the segmentation is directly in 3D or it needs concatenation
        if self._seg_args["method"] is not None:
            self.segment3D = check3Dmethod(self._seg_args["method"])
            if not self.segment3D:
                # check and fill 3D concatenation arguments
                self._conc3D_args = check_and_fill_concatenation3D_args(
                    concatenation3D_args
                )
            else:
                self._conc3D_args = {}
        else:
            self.segment3D = None
            self._conc3D_args = {}

        # check and fill plot arguments
        self._plot_args = check_and_fill_plot_args(
            plot_args, channel_count
        )
        
        # check and fill batch arguments
        self._batch_args = check_and_fill_batch_args(batch_args)

        # pre-define max label
        self.max_label = -1

        ##  Mito and Apo events
        self.apoptotic_events = List([List([0, 0])])
        _ = self.apoptotic_events.pop(0)

        self.mitotic_events = List([List([List([0, 0]), List([0, 0]), List([0, 0])])])
        _ = self.mitotic_events.pop(0)

        self.blocked_cells = List([0])
        _ = self.blocked_cells.pop(0)

        # count number of actions done during manual curation
        # this is not reset after training
        self.nactions = 0

        self.metadata = self.init_metadata()

        # create list to store lists of [t,z] actions performed
        # This list is reseted after training
        self._tz_actions = []

    def init_metadata(self):
        segargs = self._seg_args.copy()
        segargs["model"] = None
        segargs = deepcopy(segargs)
        concat_args = self._conc3D_args.copy()
        for key, value in concat_args.items():
            if isinstance(value, np.bool_):
                concat_args[key] = bool(value)
            elif isinstance(value, np.integer) and not isinstance(value, np.timedelta64):
                concat_args[key] = int(value)
            elif isinstance(value, Real) and not isinstance(value, (int, float)):
                # Store a JSON number without narrowing the value used for association.
                concat_args[key] = float(value)
        args = {
            "seg_args": segargs,
            "track_args": self._track_args,
            "conc3D_args": concat_args,
            "segment3D": self.segment3D,
        }
        if self._tiling_args is not None:
            args["tiling_args"] = self._tiling_args.copy()
        if hasattr(self, "_combined_sources"):
            source_tiling = {}
            for name, config in self._combined_sources.items():
                if config["tiling_args"] is not None:
                    source_tiling[name] = config["tiling_args"].copy()
            if source_tiling:
                args["source_tiling_args"] = source_tiling

        mito_evs = [
            [list(mitocell) for mitocell in mitoev] for mitoev in self.mitotic_events
        ]
        apo_evs = [list(apoev) for apoev in self.apoptotic_events]
        metadata = cellSegTrack_metadata(
            deepcopy(self.calibration),
            deepcopy(self._manual_calibration),
            self.total_times,
            self.slices,
            self.stack_dims,
            apo_evs,
            mito_evs,
            list(self.blocked_cells),
            self.nactions,
            args,
            self._source,
        )
        return metadata

    def store_metadata(self):
        seg_args = self.metadata.args.setdefault("seg_args", {})
        seg_args["compute_center_method"] = self._seg_args["compute_center_method"]
        self.metadata.times = self.total_times
        self.metadata.slices = self.slices
        self.metadata.stack_dims = self.stack_dims
        mito_evs = [
            [list(mitocell) for mitocell in mitoev] for mitoev in self.mitotic_events
        ]
        apo_evs = [list(apoev) for apoev in self.apoptotic_events]
        self.metadata.apo_cells = apo_evs
        self.metadata.mito_cells = mito_evs
        self.metadata.blocked_cells = list(self.blocked_cells)
        self.metadata.nactions = self.nactions

    def init_batch(self):
        self.batch_size = self._batch_args["batch_size"]
        self.batch_overlap = self._batch_args["batch_overlap"]

        self.batch_rounds = np.int32(
            np.ceil((self.total_times) / (self.batch_size - self.batch_overlap))
        )
        # Skip the last round only if the previous round already covers it.
        if (
            self.batch_size - self.batch_overlap == 1
            and self.batch_overlap > 0
            and self.batch_rounds > 1
        ):
            self.batch_rounds -= 1
        self.batch_max = self.batch_rounds - 1

        self.max_label = -1

        times_used = List([0])
        times_used.clear()

        self.batch_number = -1
        self.batch_all_rounds_times = []

        # This attribute should store any label changes that should be propagated to further times
        self.label_correspondance_T = List(
            [np.empty((0, 2), dtype="uint16") for t in range(self.total_times)]
        )
        self.label_correspondance_T_subs = List(
            [np.empty((0, 2), dtype="uint16") for t in range(self.total_times)]
        )
        import time

        printfancy()
        for r in range(self.batch_rounds):
            start_init = time.time()
            printfancy("batch {} of {}".format(r + 1, self.batch_rounds))

            # Set batch to extract batch times and unique labels
            self.set_batch(
                batch_number=r, plotting=False, init_cells=False, sub_labels=False
            )

            # Save batch times
            self.batch_all_rounds_times.append(self.batch_times_list_global)

            # Load label array to extract unique labels
            labels = read_split_times(
                self.path_to_save,
                (self.source_indices[t] for t in self.batch_times_list_global),
                extension=".npy",
                expected_shape=(self.slices, *self.stack_dims),
            )

            # If first round, keep the unique labels for all times,
            # else, remove the first elements depending on the batch overlap to avoid duplidicity
            if r == 0:
                printclear()
                start_id = 0
            else:
                start_id = self.batch_overlap

            # Extract unique labels, this already removes the 0 and substract 1 to each value
            unique_labels_T_step, order = extract_unique_labels_T(
                labels, start_id, labels.shape[0]
            )

            # Since the above function is runned in parallel, times have to be reordered
            new_order = np.argsort(order)
            unique_labels_T_step = reorder_list(unique_labels_T_step, new_order)

            # Combine values for current batch to the previus ones
            if r == 0:
                unique_labels_T = unique_labels_T_step
            else:
                combine_lists(unique_labels_T, unique_labels_T_step)

            printclear()

        printclear()

        # Make sure unique_labels_T is a numba List (Should revisit this to make it a matrix)
        self.unique_labels_T = List(unique_labels_T)

        # Compute max label
        maxlabs = []
        for sublist in self.unique_labels_T:
            if len(sublist) == 0:
                maxlabs.append(-1)
            else:
                maxlabs.append(np.max(sublist))
        self.max_label = np.max(maxlabs)

        # Set initial batch as 0
        self.set_batch(batch_number=0, plotting=False, force=True)
        self.init_masks_outlines_stacks()

    def set_batch(
        self,
        batch_change=0,
        batch_number=None,
        update_labels=False,
        plotting=True,
        init_cells=True,
        force=False,
        sub_labels=True,
    ):
        expected_shape = (self.slices, *self.stack_dims)
        if update_labels:
            _check_label_raster_shapes(
                self.path_to_save,
                (self.source_indices[t] for t in self.batch_times_list_global),
                expected_shape,
            )
        if batch_number is None:
            batch_number = max(self.batch_number + batch_change, 0)
            batch_number = min(batch_number, self.batch_rounds - 1)
        elif self.batch_number == batch_number and not force:
            if update_labels:
                self.update_labels()
            return

        first = (self.batch_size * batch_number) - (
            self.batch_overlap * batch_number
        )
        last = first + self.batch_size
        last = min(last, self.total_times)

        times = [t for t in range(first, last)]
        if update_labels or (sub_labels and init_cells):
            # A raster with no pending substitution can still prevent opening the batch.
            _check_label_raster_shapes(
                self.path_to_save,
                (self.source_indices[t] for t in times
                 if not update_labels or t not in self.batch_times_list_global),
                expected_shape,
            )
        if update_labels:
            self.update_labels()

        self.batch_number = batch_number
        printfancy()
        printfancy("setting batch to batch number {}".format(self.batch_number + 1))

        self.batch_times_list = range(len(times))
        self.batch_times_list_global = times
        self.times = len(times)

        # Update labels on new batch
        if sub_labels:
            substitute_labels(
                self.batch_times_list_global[0],
                self.batch_times_list_global[-1] + 1,
                self.path_to_save,
                self.label_correspondance_T_subs,
                self.source_indices,
                expected_shape=expected_shape,
            )

        # Reset label substitution for current batch
        for t in range(
            self.batch_times_list_global[0], self.batch_times_list_global[-1] + 1
        ):
            self.label_correspondance_T_subs[t] = np.empty((0, 2), dtype="uint16")

        self.hyperstack = read_split_times(
            self.path_to_data,
            self.batch_times_list_global,
            channels=None,
            axes=self._batch_args["axes"],
            dtype=self._batch_args["dtype"],
            intensity_range=self._batch_args["intensity_range"],
            image_files=self.image_files,
        )

        # If the stack is RGB, pick the channel to segment
        if plotting:
            self.init_masks_outlines_stacks()

        if init_cells:
            self.init_batch_cells()

        if update_labels:
            self.update_labels()

        if hasattr(self, "PACP"):
            self.PACP.reinit(self)
            if self.PACP._3d_on:
                self.PACP.update_3Dviewer3D(update_plot_stacks=True)

        printfancy("batch number {} set".format(self.batch_number + 1), clear_prev=1)
        printclear(2)
        printfancy()
        printclear()
        return

    def init_masks_outlines_stacks(self):
        self.plot_stacks = check_stacks_for_plotting(
            None,
            self.hyperstack,
            self._plot_args,
            self.times,
            self.slices,
        )

        t, z, dy, dx = self.plot_stacks.shape[:4]
        self._masks_stack = np.zeros((t, z, dy, dx, 4), dtype="uint8")
        self._outlines_stack = np.zeros((t, z, dy, dx, 4), dtype="uint8")

    def init_batch_cells(self):
        labels = read_split_times(
            self.path_to_save,
            (self.source_indices[t] for t in self.batch_times_list_global),
            extension=".npy",
            expected_shape=(self.slices, *self.stack_dims),
        )

        self.jitcells = extract_jitcells_from_label_stack(labels)

        stack = self.hyperstack[
            :,
            :,
            self.analysis_channel,
            :,
            :,
        ]
        update_jitcells(
            self.jitcells,
            stack,
            self._seg_args["compute_center_method"],
        )
        self.jitcells_selected = self.jitcells
        self._editable_batch_loaded = True

    @contextmanager
    def _new_result(self, *, reuse_empty=False):
        previous_attributes = vars(self).copy()
        destination = os.path.normpath(self.path_to_save)
        reuse_empty = reuse_empty and _result_directory_is_empty(destination)
        with TemporaryDirectory(dir=os.path.dirname(self._result_base), prefix=".qlivecell-result-") as work:
            draft = os.path.join(work, "result")
            os.makedirs(os.path.join(draft, "backup"))
            self.path_to_save = correct_path(draft)
            self.path_to_backup = self.path_to_save + "backup"
            self._result_draft_active = True
            try:
                yield
                if reuse_empty and _result_directory_is_empty(destination):
                    try:
                        os.rmdir(os.path.join(destination, "backup"))
                    except FileNotFoundError:
                        pass
                    except OSError as error:
                        if error.errno != ENOTEMPTY:
                            raise
                    try:
                        os.rename(draft, destination)
                    except OSError as error:
                        if error.errno not in (EEXIST, ENOTEMPTY):
                            raise
                    else:
                        return
                destination = _timestamped_result_directory(self._result_base)
                try:
                    os.rename(draft, destination)
                except OSError:
                    os.rmdir(destination)
                    raise
            except BaseException:
                destination = os.path.normpath(previous_attributes["path_to_save"])
                # Restore the previous batch attributes replaced by this workflow.
                vars(self).clear()
                vars(self).update(previous_attributes)
                raise
            finally:
                self.path_to_save = correct_path(destination)
                self.path_to_backup = self.path_to_save + "backup"
                self._result_draft_active = False

    def _check_segmentation_destination(self):
        if self._editable_batch_loaded and (
            self.nactions or self.mitotic_events or self.apoptotic_events or self.blocked_cells
            or any(len(changes) for changes in self.label_correspondance_T)
            or any(len(changes) for changes in self.label_correspondance_T_subs)
        ):
            raise ValueError("Finish editing and use a fresh cellSegTrack object for a new run.")
        saved_metadata = load_metadata(self.path_to_save, missing_ok=True)
        if saved_metadata is not None:
            self._check_saved_calibration(saved_metadata)

    def run(self):
        self._check_segmentation_destination()
        if self.total_times > 1 and self._track_args["method"] == "trackastra":
            self._check_trackastra_ready(None)

        with self._new_result(reuse_empty=True):
            self.metadata = self.init_metadata()
            self.segment()

            if self.total_times > 1:
                self._tracking_from_run = True
                try:
                    self.track()
                finally:
                    self._tracking_from_run = False
                printclear(3)
                print("###############           TRACKING FINISHED           ################")
                printfancy()

            self.metadata = self.init_metadata()
            self.load(restore_metadata=False)

    def load(self, restore_metadata=True, batch_args=None):
        if batch_args is not None:
            for key in ("name_format", "axes", "dtype", "intensity_range"):
                if key in batch_args and not np.array_equal(batch_args[key], self._batch_args[key]):
                    raise ValueError(f"Set TIFF {key} when constructing cellSegTrack.")
            batch_args = dict(self._batch_args, **batch_args)
        print("###############        LOADING AND INITIALIZING       ################")
        printfancy()

        saved_metadata = load_metadata(self.path_to_save)
        self._check_saved_calibration(saved_metadata)

        if restore_metadata:
            if not self._center_method_explicit:
                saved_seg_args = saved_metadata.args.get("seg_args", {})
                center_args = {"method": None}
                if "compute_center_method" in saved_seg_args:
                    center_args["compute_center_method"] = saved_seg_args["compute_center_method"]
                resolved, _ = fill_segmentation_args(center_args)
                self._seg_args["compute_center_method"] = resolved["compute_center_method"]
            self.metadata = saved_metadata
            if len(self.metadata.mito_cells) == 0:
                mito_evs = List([List([List([0, 0]), List([0, 0]), List([0, 0])])])
                _ = mito_evs.pop(0)
            else:
                mito_evs = List(
                    [
                        List([List(mitocell) for mitocell in mitoev])
                        for mitoev in self.metadata.mito_cells
                    ]
                )
            if len(self.metadata.apo_cells) == 0:
                apo_evs = List([List([0, 0])])
                apo_evs.pop(0)
            else:
                apo_evs = List([List(apoev) for apoev in self.metadata.apo_cells])

            self.apoptotic_events = apo_evs
            self.mitotic_events = mito_evs
            if len(self.metadata.blocked_cells) == 0:
                self.blocked_cells = List([0])
                _ = self.blocked_cells.pop(0)
            else:
                self.blocked_cells = List(self.metadata.blocked_cells)

        if batch_args is None:
            batch_args = self._batch_args
        self._batch_args = check_and_fill_batch_args(batch_args)

        printfancy("Initializing batches and cells...")
        printfancy("")
        self.init_batch()

        printfancy("cells initialised. updating labels...", clear_prev=1)
        
        self.ctattr = _init_CT_cell_attributes(self.jitcells)

        self.hints = _init_hints()

        self.update_labels(backup=False)

        printfancy("labels updated", clear_prev=1)

        printfancy("", clear_prev=2)
        print("###############   LABELS UPDATED & CELLS INITIALISED  ################")


    def _check_saved_source(self, saved_metadata):
        if not isinstance(saved_metadata.source, dict):
            raise ValueError("Saved results have no source association in saved metadata.")
        if (saved_metadata.times != self.total_times or saved_metadata.slices != self.slices
                or tuple(saved_metadata.stack_dims) != self.stack_dims):
            raise ValueError("Source image dimensions do not match the saved results.")
        for key, value in self._source.items():
            if key not in saved_metadata.source or saved_metadata.source[key] != value:
                raise ValueError(f"Source association mismatch for {key} in saved metadata.")


    def _check_saved_calibration(self, saved_metadata):
        self._check_saved_source(saved_metadata)
        if saved_metadata.calibration != self.calibration:
            raise ValueError("Saved calibration in saved metadata changed after initialization. "
                             "Reopen the experiment before accessing results.")
        if saved_metadata.manual_calibration != self._manual_calibration:
            raise ValueError("Saved manual_calibration in saved metadata changed after initialization. "
                             "Reopen the experiment before accessing results.")

    def _resolve_combined_sources(self, sources):
        """Resolve model arguments, preprocessing and native association before inference."""
        resolved = {}
        shape = (self.slices, *self.stack_dims)
        if max(self.stack_dims) > np.iinfo(np.uint16).max + 1:
            raise ValueError("Label plane dimensions exceed uint16 coordinate capacity.")
        voxel_size = self.calibration["voxel_size_um"]
        channel_count = self._source["channels"]
        for source in sources:
            args = dict(source)
            name = args.pop("name")
            pipeline = args.pop("preprocessing_args", None)
            concatenation = args.pop("concatenation3D_args", None)
            tiling = args.pop("tiling_args", None)
            postprocessing_steps = self._check_postprocessing_steps(args.pop("postprocessing_args", None))
            check_segmentation_args(args)
            seg_args, method_args = fill_segmentation_args(args)
            method = seg_args["method"]
            tiling = _check_tiling_args(tiling, method)
            if method is None:
                raise ValueError(f"Segmentation source {name!r} requires a method.")
            if method in ("sobel2D", "watershed2D", "watershed3D"):
                if seg_args["model"] is not None:
                    raise ValueError(f"{method} is model-free.")
            elif seg_args["model"] is None:
                raise ValueError(f"Segmentation source {name!r} requires a model.")
            segment3D = check3Dmethod(method)
            channels = seg_args["input_channels"]
            if channels is None and channel_count == 1:
                channels = [0]
            seg_args["input_channels"] = check_channel_indices(channels, channel_count, f"{name} input_channels")
            operations = check_preprocessing_args(
                pipeline, voxel_size=voxel_size, spatial_shape=shape, total_times=self.total_times,
                input_channels=seg_args["input_channels"], channel_count=channel_count, segment3D=segment3D,
            )
            if self._source["rescale"] is not None and any(op.get("source_channels") is not None for op in operations):
                raise ValueError("Native-channel background subtraction requires TIFF counts without rescaling.")
            self._check_combined_source_input(seg_args, method_args, operations, shape, voxel_size, segment3D)
            tiling = _active_tiling_args(tiling, shape, operations)
            concat_args, concat_distance = {}, None
            if concatenation is not None and not isinstance(concatenation, dict):
                raise TypeError("concatenation3D_args must be a dictionary or None.")
            if segment3D:
                if concatenation:
                    raise ValueError("Direct volumetric predictions already have Z identities.")
            else:
                concat_args = check_and_fill_concatenation3D_args(concatenation or {})
                if concat_args["do_3Dconcatenation"]:
                    concat_distance = resolve_concatenation_distance(concat_args, voxel_size, self.slices)
            resolved[name] = dict(seg_args=seg_args, method_args=method_args, operations=operations,
                                  segment3D=segment3D, concat_args=concat_args, concat_distance=concat_distance,
                                  tiling_args=tiling, postprocessing_steps=postprocessing_steps)
        return resolved

    def _check_combined_source_input(self, seg_args, method_args, operations, shape, voxel_size, volume):
        """Check static adapter contracts on the final prepared channel count and grid."""
        method, model = seg_args["method"], seg_args["model"]
        channels = len(seg_args["input_channels"])
        for operation in operations:
            if operation["method"] == "channel_combination":
                if operation["weights"].size != channels:
                    raise ValueError("channel_combination requires one weight per prepared channel.")
                channels = 1
            elif operation["method"] == "spectral_unmixing" and operation["inverse"].shape[1] != channels:
                raise ValueError("spectral_unmixing requires a mixing matrix matching the prepared channels.")
        if operations and operations[-1]["method"] in SPATIAL_METHODS:
            spatial = operations[-1]
            if spatial["scope"] == "volume":
                shape, voxel_size = spatial["shape"], spatial["voxel_size_um"]
            else:
                shape = (shape[0], *spatial["shape"])
                voxel_size = (voxel_size[0], *spatial["voxel_size_um"])
        if method in ("custom2D", "custom3D"):
            try:
                model_signature = signature(model)
            except (TypeError, ValueError):
                return
            model_signature.bind(None, **method_args)
        elif method in ("sobel2D", "watershed2D", "watershed3D"):
            # A tiny empty foreground exercises the ordinary model-free argument checks.
            if channels != 1:
                raise ValueError(f"{method} requires one prepared input channel.")
            if method == "sobel2D":
                sobel2D(np.zeros((1, 2, 2), dtype=np.float32), **method_args)
            elif volume:
                watershed3D(np.full((1, 1, 1, 1), -np.inf), **method_args)
            else:
                watershed2D(np.full((1, 1, 1), -np.inf), **method_args)
        elif "cellpose" in method:
            _cellpose_args(model, channels, method_args)
            if (method_args.get("channel_axis") not in (None, 1 if volume else 0)
                    or method_args.get("z_axis") not in (None, 0 if volume else None)
                    or (not volume and method_args.get("do_3D"))):
                raise ValueError("Cellpose axes must match the selected CYX plane or ZCYX volume.")
            diameter = method_args.get("diameter")
            if hasattr(diameter, "__iter__"):
                sequence = np.asarray(diameter)
                if sequence.ndim != 1 or not sequence.size or sequence.dtype.kind not in "iuf":
                    raise ValueError("Cellpose diameter sequence must contain finite real values.")
                if not np.isfinite(sequence).all():
                    raise ValueError("Cellpose diameter sequence must contain finite real values.")
        elif "stardist" in method:
            _stardist_args(method_args, "ZCYX" if volume else ("YX" if channels == 1 else "CYX"))
            required = getattr(getattr(model, "config", None), "n_channel_in", None)
            if isinstance(required, Integral) and channels != required:
                raise ValueError(f"This StarDist model requires {required} input channels, got {channels}.")
            if method_args.get("overlap_label") is not None:
                raise ValueError("StarDist overlap labels are not supported by qlivecell.")
        elif method in ("microsam2D", "microsam3D", "cellseg3D", "panseg3D"):
            if channels != 1 or min(shape if volume else shape[-2:]) < 2:
                raise ValueError(f"{method} requires one channel and at least two samples per spatial axis.")
            if (method_args.get("sigma_units") == "um" or method_args.get("distance_units") == "um") and None in voxel_size:
                raise ValueError(f"{method} requires known working-grid ZYX voxel sizes in micrometres.")
        elif method == "instanseg2D":
            y, x = voxel_size[-2:]
            if min(shape[-2:]) < 2:
                raise ValueError("InstanSeg requires at least two pixels per spatial axis.")
            if y is None or x is None or abs(y - x) > .01 * max(y, x):
                raise ValueError("instanseg2D requires known approximately square working-grid pixels.")
        elif method == "omnipose2D":
            if min(shape[-2:]) < 2 or channels not in (1, model.nchan):
                raise ValueError("Omnipose requires valid YX dimensions and one channel or all model channels.")
        elif method in ("cytonucs2D", "cytonucs3D"):
            _check_cytonucs_packing(method_args.get("channel_packing"), model[1].n_image_channels, channels)

    def _check_combined_destination(self, staging=None):
        """Require an empty results directory apart from its ordinary empty backup folder."""
        if not _result_directory_is_empty(os.path.normpath(self.path_to_save), staging):
            raise FileExistsError("Combined segmentation requires a fresh results directory.")

    def _segment_combined(self):
        """Combine native predictions one observation at a time and publish final rasters only."""
        self._check_combined_destination()
        shape = (self.slices, *self.stack_dims)
        operations = [op for config in self._combined_sources.values() for op in config["operations"]]
        if any(args.get("percentile") is not None for args in operations):
            operations = prepare_temporal_backgrounds(
                operations, self.path_to_data, self._batch_args["axes"], self.image_files,
            )
        sources = {}
        offset = 0
        for name, config in self._combined_sources.items():
            stop = offset + len(config["operations"])
            source_config = dict(config, operations=operations[offset:stop])
            source_steps = source_config.pop("postprocessing_steps")
            sources[name] = source_config, source_steps
            offset = stop

        with TemporaryDirectory(dir=self.path_to_save, prefix=".combined-") as staging:
            for t, source_index in enumerate(self.source_indices):
                printfancy(f"Combining {self._combined_output} at observation {source_index}")
                reference = read_split_times(
                    self.path_to_data, range(t, t + 1), axes=self._batch_args["axes"],
                    dtype=self._batch_args["dtype"], intensity_range=self._batch_args["intensity_range"],
                    image_files=self.image_files,
                )[0]
                rasters = {}
                for name, (config, source_steps) in sources.items():
                    try:
                        outlines, masks, labels = self._segment_observation(reference, t, **config)
                    except Exception as exc:
                        raise RuntimeError(f"Segmentation source {name!r} failed at observation {source_index}.") from exc
                    rasters[name] = _native_source_raster(shape, masks, labels)
                    del masks, labels, outlines
                    if source_steps:
                        rasters[name] = self._apply_postprocessing(rasters[name], source_steps)
                del reference
                uses = self._combined_uses.copy()
                for method, inputs, output, arguments in self._combined_operations:
                    if method == "refinement":
                        target, reference = (rasters[name] for name in inputs)
                        if self.slices == 1:
                            result, report = refine_segmentation_to_reference(target[0], reference[0], **arguments)
                            result = result[None]
                        else:
                            result, report = refine_segmentation_to_reference(target, reference, **arguments)
                        del target, reference
                    else:
                        result, report = combine_segmentations(
                            [rasters[name] for name in inputs], method=method, **arguments,
                        )
                    rasters[output] = result
                    del result, report
                    for name in inputs:
                        uses[name] -= 1
                        if uses[name] == 0:
                            del rasters[name]
                combined = rasters.pop(self._combined_output)
                if (not isinstance(combined, np.ndarray) or np.ma.isMaskedArray(combined)
                        or combined.shape != shape or combined.dtype.kind not in "iu"):
                    raise ValueError("Combined segmentation must be an integer raster on the native ZYX grid.")
                if self._postprocessing_steps:
                    combined = self._apply_postprocessing(combined, self._postprocessing_steps)
                # The existing writer checks capacity before narrowing the combined IDs.
                save_labels_stack(combined[None], staging, [source_index], split_times=True)
                del combined

            metadata = self.init_metadata()
            save_metadata(metadata, staging)
            self._check_combined_destination(staging)
            published = []
            try:
                for name in [*(f"{index}.npy" for index in self.source_indices), METADATA_FILENAME]:
                    destination = os.path.join(self.path_to_save, name)
                    with open(destination, "xb"):
                        published.append(destination)
                    os.replace(os.path.join(staging, name), destination)
            except BaseException:
                for destination in reversed(published):
                    os.unlink(destination)
                raise
        self.metadata = metadata

    def _segment_observation(self, reference, t, seg_args, method_args, operations,
                             segment3D, concat_args, concat_distance, tiling_args=None):
        """Predict one source on an acquired observation and return native XY masks and Z-linked IDs."""
        input_channels = seg_args["input_channels"]
        first_channel = input_channels[0]
        contiguous = input_channels == list(range(first_channel, first_channel + len(input_channels)))
        channel_selection = None
        if contiguous:
            stack_seg = reference[:, first_channel:first_channel + len(input_channels)]
        elif segment3D:
            stack_seg = reference[:, input_channels]
        else:
            stack_seg = reference
            channel_selection = input_channels

        seg_m_args = method_args

        # In long movies, cells decrease significantly in size and the diameter argument
        # needs to be adjusted accordingly. This allows for a range of values to be used
        # without a major setback on the performance.
        if "cellpose" in seg_args["method"] and hasattr(method_args.get("diameter"), "__iter__"):
            seg_m_args = deepcopy(method_args)
            if len(method_args['diameter']) == self.total_times:
                diam_range = method_args['diameter']
                seg_m_args['diameter'] = diam_range[t]
            else:
                diam_range = np.linspace(method_args['diameter'][0], method_args['diameter'][-1], self.total_times)
                seg_m_args['diameter'] = np.rint(diam_range[t]).astype("int64")

        outlines, masks, labels = cell_segmentation3D(
            stack_seg, seg_args, seg_m_args, reference=reference,
            channel_selection=channel_selection,
            preprocessing_args=operations, time_index=t,
            voxel_size=self.calibration["voxel_size_um"], tiling_args=tiling_args,
        )
        del stack_seg

        if not segment3D:
            stack = reference[:, self.analysis_channel]
            # outlines and masks are modified in place
            if concat_distance is not None:
                restoration = {}
                if (concat_args.get("correction_method") == "valley"
                        and concat_args.get("barrier_section_policy") == "closest"):
                    restoration["voxel_size"] = self.calibration["voxel_size_um"]
                labels = concatenate_to_3D(
                    stack,
                    outlines,
                    masks,
                    concat_args,
                    *concat_distance,
                    **restoration,
                )
            else:
                labels = dont_concatenate_to_3D(outlines)
            max_label = max((max(plane, default=-1) for plane in labels), default=-1)
            _require_label_capacity(max_label, 0)

        return outlines, masks, labels

    def _check_postprocessing_steps(self, *settings_lists):
        native_shape = (self.slices, *self.stack_dims)
        spacing = self.calibration["voxel_size_um"]
        steps = []
        for settings in settings_lists:
            if self.slices != 1 or not isinstance(settings, list):
                operations = check_postprocessing_args(
                    settings, spatial_shape=native_shape, voxel_size_um=spacing,
                )
                if operations:
                    steps.append((False, operations))
                continue

            for config in settings:
                use_plane = True
                if isinstance(config, dict):
                    criteria = config.get("criteria")
                    border_axes = config.get("border_axes")
                    explicit_stack_measurement = isinstance(criteria, Mapping) and bool(
                        criteria.keys() & _STACK_MEASUREMENTS
                    )
                    selects_z_border = isinstance(border_axes, str) and "z" in border_axes
                    volume_scope = config.get("scope")
                    use_plane = not (explicit_stack_measurement or selects_z_border
                                     or (isinstance(volume_scope, str) and volume_scope == "volume"))
                shape = self.stack_dims if use_plane else native_shape
                operations = check_postprocessing_args(
                    [config], spatial_shape=shape, voxel_size_um=spacing,
                )
                steps.append((use_plane, operations))
        return steps

    def _apply_postprocessing(self, raster, steps):
        for use_plane, operations in steps:
            if use_plane:
                raster = postprocess_labels(raster[0], operations)[None]
            else:
                raster = postprocess_labels(raster, operations)
        return raster

    def _postprocess_observation(self, masks, labels):
        raster = _native_source_raster((self.slices, *self.stack_dims), masks, labels)
        raster = self._apply_postprocessing(raster, self._postprocessing_steps)

        outlines, masks, labels = [], [], []
        for plane in raster:
            plane_masks, stored_labels = extract_plane_masks(plane, persistent=True)
            masks.append(plane_masks)
            outlines.append([outline_from_mask_nb(mask) for mask in plane_masks])
            labels.append([label - 1 for label in stored_labels])
        return outlines, masks, labels

    def _publish_postprocessed_segmentation(self, staging):
        # Keep links to existing results until all final rasters and metadata are installed.
        active_metadata = _resolve_metadata_path(self.path_to_save)
        names = [f"{index}.npy" for index in self.source_indices]
        names.append(METADATA_FILENAME)
        backup = mkdtemp(dir=os.path.abspath(self.path_to_save), prefix=".postprocessing-recovery-")
        keep_backup = False
        try:
            previous = set()
            for name in names:
                destination = os.path.join(self.path_to_save, name)
                if os.path.lexists(destination):
                    original = os.path.join(backup, name)
                    try:
                        os.link(destination, original, follow_symlinks=False)
                    except OSError:
                        copy2(destination, original, follow_symlinks=False)
                    previous.add(name)
            if active_metadata is not None:
                copy2(active_metadata, os.path.join(staging, os.path.basename(active_metadata)))
            save_metadata(self.metadata, staging)

            published = []
            try:
                for name in names:
                    destination = os.path.join(self.path_to_save, name)
                    os.replace(os.path.join(staging, name), destination)
                    published.append(name)
                if active_metadata is not None and os.path.basename(active_metadata) != METADATA_FILENAME:
                    os.unlink(active_metadata)
            except BaseException:
                failures = []
                for name in reversed(published):
                    destination = os.path.join(self.path_to_save, name)
                    try:
                        if name in previous:
                            # Restore from a copy so the originals remain available if another restore fails.
                            restored = os.path.join(staging, f"restore-{name}")
                            copy2(os.path.join(backup, name), restored, follow_symlinks=False)
                            os.replace(restored, destination)
                        else:
                            os.unlink(destination)
                    except BaseException as error:
                        failures.append(f"{name}: {error}")
                if failures:
                    keep_backup = True
                    details = "; ".join(failures)
                    raise RuntimeError(
                        f"Segmentation publication and rollback failed. Recovery directory: {backup}. "
                        f"Results may be inconsistent. Restoration failures: {details}"
                    )
                raise
        finally:
            if not keep_backup:
                rmtree(backup)

    def segment(self):
        if self._result_draft_active:
            self._segment_current_result()
            return

        if self._editable_batch_loaded:
            raise ValueError(
                "This object has a loaded editable batch. "
                "Use a fresh cellSegTrack object for standalone segmentation."
            )

        self._check_segmentation_destination()
        with self._new_result(reuse_empty=True):
            self.metadata = self.init_metadata()
            self._segment_current_result()

    def _segment_current_result(self):
        if hasattr(self, "_combined_sources"):
            self._segment_combined()
            return
        if self._seg_args["method"] is None:
            raise Exception("no segmentation method provided")

        input_channels = self._seg_args["input_channels"]
        if input_channels is None:
            raise ValueError("Specify segmentation_args['input_channels'] for multichannel segmentation.")

        operations = self._preprocessing_args
        if any(args.get("percentile") is not None for args in operations):
            operations = prepare_temporal_backgrounds(operations, self.path_to_data,
                                                      self._batch_args["axes"], self.image_files)

        concat_distance = None
        if not self.segment3D and self._conc3D_args["do_3Dconcatenation"]:
            concat_distance = resolve_concatenation_distance(
                self._conc3D_args, self.calibration["voxel_size_um"], self.slices,
            )

        print("###############          BEGIN SEGMENTATIONS          ################")
        printfancy("")
        printfancy("")
        if self._postprocessing_steps:
            with TemporaryDirectory(dir=self.path_to_save, prefix=".postprocessing-") as staging:
                self._segment_single_observations(staging, operations, concat_distance)
                self._publish_postprocessed_segmentation(staging)
        else:
            self._segment_single_observations(self.path_to_save, operations, concat_distance)
            save_metadata(self.metadata, self.path_to_save)
        print("###############      ALL SEGMENTATIONS COMPLEATED     ################")
        printfancy("")

    def _segment_single_observations(self, path, operations, concat_distance):
        for t in range(self.total_times):
            printfancy(
                "######   CURRENT TIME = %d/%d   ######" % (t + 1, self.total_times)
            )
            printfancy("")
            printfancy("")

            Outlines = []
            Masks = []
            Labels = []
            label_correspondance = []

            # Read the stacks
            self.hyperstack = read_split_times(
                self.path_to_data,
                range(t, t + 1),
                axes=self._batch_args["axes"],
                dtype=self._batch_args["dtype"],
                intensity_range=self._batch_args["intensity_range"],
                image_files=self.image_files,
            )

            outlines, masks, labels = self._segment_observation(
                self.hyperstack[0], t, self._seg_args, self._seg_method_args, operations,
                self.segment3D, self._conc3D_args, concat_distance, self._tiling_args,
            )
            if self._postprocessing_steps:
                outlines, masks, labels = self._postprocess_observation(masks, labels)

            Outlines.append(outlines)
            Masks.append(masks)
            Labels.append(labels)

            TLabels, TOutlines, TMasks, TCenters = get_labels_centers(
                self.hyperstack[
                    :,
                    :,
                    self.analysis_channel,
                    :,
                    :,
                ],
                Labels,
                Outlines,
                Masks,
            )

            lc = [[lab, lab] for lab in TLabels[0]]
            label_correspondance.append(lc)

            printfancy("Segmentation and corrections completed.", clear_prev=1)
            printfancy("Creating cells and saving results...", clear_prev=1)
            printfancy("")

            self.init_cells_segmentation(
                TLabels, Labels, Outlines, Masks, label_correspondance
            )

            source_index = self.source_indices[t]
            save_cells_to_labels_stack(
                self.jitcells,
                self.metadata,
                [source_index],
                path=path,
                filename=source_index,
                split_times=False,
                write_metadata=False,
            )

            # Initialize cells with this
            if not self.segment3D:
                printclear(n=4)

        if not self.segment3D:
            printclear(n=1)

    def import_segmentation(self, segmentations, label_scope="stack", axes=None,
                            background_label=0, *, name_format=None):
        """Save independently computed instance labels on the native image grid.

        Parameters
        ----------
        segmentations : numpy.ndarray, file or directory path, or ordered iterable
            Complete native labels as YX, ZYX, TYX or TZYX, or one YX or ZYX
            array or file per observation in experiment order. NPY, TIF and
            TIFF paths are accepted. A directory supplies one file per
            acquired observation. Object labels must be nonnegative integers.
            Masked arrays are unsupported.
        label_scope : str, optional
            With "stack" (default), equal IDs within one ZYX observation
            are one object. With "plane", equal IDs are one object only
            within an XY plane. With "track", equal IDs are one object
            throughout the experiment, including across empty observations.
        axes : str or None, optional
            Layout of the array, or of each observation for an iterable or directory.
            Infer the layout from the native shape when unambiguous.
            For a single-plane, single-time experiment, specify ZYX or
            TYX for an array or NPY input with three dimensions. For TIFF,
            use its identified axes or specify axes for unidentified dimensions.
            Explicit axes must agree with any identified TIFF axes.
        background_label : int or None, optional
            External background value, default 0. An integer may be negative.
            With None, every distinct value is an object ID, including zero.
            A declared background value may be absent from an observation.
        name_format : str or None, optional
            Required for directory inputs only. Use one positional decimal
            field for the acquisition source index, for example "t{:04d}.npy".
            Numeric width does not constrain matching. Omit the extension
            to match NPY, TIF and TIFF files, including OME-TIFF.

        Returns
        -------
        dict, list of dict or list of list of dict
            For "stack", one dictionary per observation. For "plane", a list
            of dictionaries in Z order per observation, including empty planes.
            For "track", one dictionary for the complete experiment.
            Each dictionary maps external object IDs to the positive values
            initially stored in the result raster. Background is stored as zero
            and omitted. The logical cell label is one less than the stored
            object value. Later tracking or reopening can renumber the labels.

        Notes
        -----
        The inputs must already be aligned with the native acquisition grid.
        A fresh results directory is required. Geometry is saved without
        inference, tracking or opening the results. The input arrays are
        unchanged. Labels are remapped one observation at a time.
        """
        if not isinstance(label_scope, str) or label_scope not in ("stack", "plane", "track"):
            raise ValueError('import_segmentation only supports label_scope="stack", "plane" or "track".')
        plane_scope = label_scope == "plane"
        track_scope = label_scope == "track"
        if axes is not None and (not isinstance(axes, str) or axes not in ("YX", "ZYX", "TYX", "TZYX")):
            raise ValueError("Segmentation axes must be YX, ZYX, TYX or TZYX.")
        if background_label is not None:
            if isinstance(background_label, (bool, np.bool_)) or not isinstance(background_label, (int, np.integer)):
                raise TypeError("background_label must be an integer or None.")
            background_label = int(background_label)
        if max(self.stack_dims) > np.iinfo(np.uint16).max + 1:
            raise ValueError("Label plane dimensions exceed uint16 coordinate capacity.")

        is_path = isinstance(segmentations, (str, bytes, os.PathLike))
        if is_path and os.path.isdir(segmentations):
            segmentations = _resolve_segmentation_files(segmentations, name_format, self.source_indices)
        elif name_format is not None:
            raise ValueError("name_format is only supported for segmentation directories.")
        elif is_path:
            segmentations, axes = _read_segmentation_file(segmentations, axes)
        shape = (self.slices, *self.stack_dims)
        if isinstance(segmentations, np.ndarray):
            layouts = {"TZYX": (self.total_times, *shape)}
            if self.total_times == 1:
                layouts["ZYX"] = shape
            if self.slices == 1:
                layouts["TYX"] = (self.total_times, *self.stack_dims)
                if self.total_times == 1:
                    layouts["YX"] = self.stack_dims
            if axes is None:
                matches = [layout for layout, dims in layouts.items() if segmentations.shape == dims]
                if len(matches) > 1:
                    raise ValueError("Ambiguous segmentation shape. Specify axes explicitly.")
                if not matches:
                    raise ValueError("Segmentation array shape does not match the native experiment.")
                axes = matches[0]
            elif segmentations.shape != layouts.get(axes):
                raise ValueError(f"Segmentation array with axes {axes} does not match the native experiment.")
            if axes.startswith("T"):
                axes = axes[1:]
            else:
                segmentations = (segmentations,)
        else:
            if axes not in (None, "YX", "ZYX"):
                raise ValueError("Axes for an iterable describe each observation and must be YX or ZYX.")
        try:
            observations = iter(segmentations)
        except TypeError as exc:
            raise TypeError("Pass a NumPy array, a segmentation file or an ordered iterable of arrays or files.") from exc

        _resolve_metadata_path(self.path_to_save)
        with os.scandir(self.path_to_save) as entries:
            for entry in entries:
                if entry.name != "backup" or not entry.is_dir(follow_symlinks=False) or os.listdir(entry.path):
                    raise FileExistsError("Import requires a fresh results directory with at most an empty backup folder.")

        mapping = {} if track_scope else []
        max_label = -1
        with TemporaryDirectory(dir=self.path_to_save) as staging:
            for t, source_index in enumerate(self.source_indices):
                try:
                    raster = next(observations)
                except StopIteration:
                    raise ValueError(f"Missing segmentation for observation {t}.") from None
                raster_axes = axes
                if isinstance(raster, (str, bytes, os.PathLike)):
                    raster, raster_axes = _read_segmentation_file(raster, axes)
                    if raster_axes not in (None, "YX", "ZYX"):
                        raise ValueError(f"Segmentation file for observation {t} must have YX or ZYX axes.")
                if (not isinstance(raster, np.ndarray) or raster.dtype.kind not in "iu"
                        or np.ma.isMaskedArray(raster)):
                    raise TypeError(f"Segmentation for observation {t} must be an integer NumPy array.")
                if raster_axes in (None, "YX") and self.slices == 1 and raster.shape == self.stack_dims:
                    raster = raster[None, ...]
                elif raster_axes == "YX" or raster.shape != shape:
                    raise ValueError(f"Segmentation for observation {t} does not match native shape {shape}.")

                if plane_scope:
                    labels = np.empty(shape, dtype=LABEL_DTYPE)
                    sections = raster
                else:
                    sections = (raster,)
                section_maps = []
                for z, section in enumerate(sections):
                    # Invert the unique values before narrowing external IDs to the storage dtype.
                    values, inverse = np.unique(section, return_inverse=True)
                    bounds = np.iinfo(values.dtype)
                    # Compare in the input dtype without narrowing an out-of-range sentinel.
                    if background_label is not None and bounds.min <= background_label <= bounds.max:
                        is_object = values != values.dtype.type(background_label)
                    else:
                        is_object = np.ones(len(values), dtype=bool)
                    object_values = values[is_object]
                    if len(object_values) and object_values[0] < 0:
                        raise ValueError(f"Segmentation for observation {t} contains negative labels.")
                    if track_scope:
                        object_labels = np.empty(len(object_values), dtype=LABEL_DTYPE)
                        for i, value in enumerate(object_values):
                            external_id = int(value)
                            if external_id not in mapping:
                                max_label = _require_label_capacity(max_label, 1)
                                mapping[external_id] = max_label + 1
                            object_labels[i] = mapping[external_id]
                    else:
                        last_label = _require_label_capacity(max_label, len(object_values))
                        object_labels = np.arange(max_label + 2, last_label + 2, dtype=LABEL_DTYPE)
                        section_maps.append({int(label): int(value) for label, value in zip(object_values, object_labels)})
                        max_label = last_label
                    stored = np.zeros(len(values), dtype=LABEL_DTYPE)
                    stored[is_object] = object_labels
                    compact = stored[inverse.reshape(section.shape)]
                    if plane_scope:
                        labels[z] = compact
                    else:
                        labels = compact
                    del section, values, inverse, is_object, object_values, compact, stored, object_labels

                if not track_scope:
                    mapping.append(section_maps if plane_scope else section_maps[0])
                save_labels_stack(labels[None, ...], staging, [source_index], split_times=True)
                del raster, sections, labels

            end = object()
            if next(observations, end) is not end:
                raise ValueError("More segmentation observations than source observations.")

            metadata = self.init_metadata()
            metadata.args["seg_args"].update(method=None, input_channels=None)
            metadata.args["conc3D_args"] = {}
            metadata.args["segment3D"] = None
            save_metadata(metadata, staging)

            # Reserve names exclusively and publish metadata after all rasters.
            filenames = [f"{index}.npy" for index in self.source_indices]
            if _resolve_metadata_path(self.path_to_save) is not None:
                raise FileExistsError("Import requires a fresh results directory.")
            published = []
            try:
                for name in [*filenames, METADATA_FILENAME]:
                    destination = os.path.join(self.path_to_save, name)
                    with open(destination, "xb"):
                        published.append(destination)
                    os.replace(os.path.join(staging, name), destination)
            except BaseException:
                for destination in reversed(published):
                    os.unlink(destination)
                raise

        self.metadata = metadata
        return mapping

    def track(self):
        if self._editable_batch_loaded and not self._tracking_from_run:
            raise ValueError(
                "This object has a loaded editable batch. To retrack, use a fresh "
                "cellSegTrack object and a separate results folder containing a copy "
                "of the uncurated segmentation."
            )

        saved_metadata = load_metadata(self.path_to_save, missing_ok=True)
        if saved_metadata is not None:
            self._check_saved_calibration(saved_metadata)
        if self._tracking_from_run:
            self._track_current_result(saved_metadata)
            return
        if self._track_args["method"] == "trackastra":
            self._check_trackastra_ready(None)
        parent = self.path_to_save
        _check_label_raster_shapes(parent, self.source_indices, (self.slices, *self.stack_dims))
        with self._new_result():
            for index in self.source_indices:
                filename = f"{index}.npy"
                child_raster = os.path.join(self.path_to_save, filename)
                copy2(os.path.join(parent, filename), child_raster)
                os.chmod(child_raster, S_IMODE(os.stat(child_raster).st_mode) | S_IWUSR)
            metadata = self.init_metadata() if saved_metadata is None else saved_metadata
            metadata.mito_cells = []
            metadata.apo_cells = []
            metadata.blocked_cells = []
            metadata.nactions = 0
            save_metadata(metadata, self.path_to_save)
            self._track_current_result(metadata)

    def _track_current_result(self, saved_metadata):
        if self._track_args["method"] == "trackastra":
            self._track_trackastra(saved_metadata)
            return
        self._track_sequence(*self._resolve_tracking_distances())
        if saved_metadata is not None and not self._tracking_from_run:
            saved_metadata.args["track_args"] = self._track_args.copy()
            save_metadata(saved_metadata, self.path_to_save)
            self.metadata = saved_metadata

    def _check_trackastra_ready(self, saved_metadata):
        if self._trackastra_model is None:
            raise ValueError("Supply a model from load_trackastra_model to run Trackastra.")
        if (self.mitotic_events or self.apoptotic_events or self.blocked_cells
                or saved_metadata is not None and
                (saved_metadata.mito_cells or saved_metadata.apo_cells or saved_metadata.blocked_cells)):
            raise ValueError("Trackastra requires detections without saved or active curator annotations.")
        spatial_shape = self.stack_dims if self.slices == 1 else (self.slices, *self.stack_dims)
        _check_trackastra_dimensions(self._trackastra_model, spatial_shape)

    def _track_trackastra(self, saved_metadata):
        self._check_trackastra_ready(saved_metadata)
        expected_shape = (self.slices, *self.stack_dims)
        masks = read_split_times(self.path_to_save, self.source_indices, extension=".npy",
                                 expected_shape=expected_shape)
        images = read_split_times(
            self.path_to_data, range(self.total_times), channels=[self.analysis_channel],
            axes=self._batch_args["axes"], image_files=self.image_files,
        )[:, :, 0]
        if self.slices == 1:
            images, masks = images[:, 0], masks[:, 0]
        graph = trackastra_solution_graph(
            images, masks, self._trackastra_model, mode=self._track_args["mode"],
            batch_size=self._track_args["batch_size"], delta_t=self._track_args["delta_t"],
        )
        plan = plan_trackastra_graph(masks, graph)
        changes = plan.logical_label_changes()
        substitute_labels(0, len(changes), self.path_to_save, changes,
                          self.source_indices, expected_shape=expected_shape)
        metadata = self.init_metadata() if saved_metadata is None else saved_metadata
        metadata.args["track_args"] = self._track_args.copy()
        save_metadata(metadata, self.path_to_save)
        self.metadata = metadata
        self.trackastra_division_proposals = plan.division_proposals

    def _resolve_tracking_distances(self):
        if self._track_args["method"] == "lap":
            return lap_distances(self.calibration["voxel_size_um"], self._track_args, self.slices)
        return tracking_distances(self.calibration["voxel_size_um"], self._track_args, self.slices)

    def _get_tracking_features(self, labels, times):
        observation_indices = times
        axes = self._batch_args["axes"]
        dtype = self._batch_args["dtype"]
        intensity_range = self._batch_args["intensity_range"]
        if not any(key in self._track_args for key in _TRACKING_CENTER_KEYS):
            images = read_split_times(
                self.path_to_data, observation_indices, axes=axes, dtype=dtype,
                intensity_range=intensity_range, image_files=self.image_files,
            )
            Labels, Outlines, Masks = prepare_labels_stack_for_tracking(labels)
            return get_labels_centers(images[:, :, self.analysis_channel, :, :], Labels, Outlines, Masks)

        center_options = _tracking_center_options(self._track_args)
        use_volume = use_shape = False
        if self._track_args["method"] == "hungarian":
            weights = _hungarian_cost_weights(self._track_args)
            use_volume = weights.get("volume", 0.) != 0
            use_shape = weights.get("shape", 0.) != 0
        center_method, _, plane_selection = center_options
        images = None
        if center_method == "weighted" or plane_selection == "maximum_fluorescence":
            images = read_split_times(
                self.path_to_data, observation_indices, channels=[self.analysis_channel],
                axes=axes, image_files=self.image_files,
            )[:, :, 0]
        legacy_images = images
        if (use_volume or use_shape) and (legacy_images is None or dtype is not None):
            legacy_images = read_split_times(
                self.path_to_data, observation_indices, channels=[self.analysis_channel], axes=axes,
                dtype=dtype, intensity_range=intensity_range, image_files=self.image_files,
            )[:, :, 0]

        labels_by_observation, outlines_by_observation, masks_by_observation, centers_by_observation = [], [], [], []
        for t, raster in enumerate(labels):
            image = None if images is None else images[t]
            legacy_image = None if legacy_images is None else legacy_images[t]
            ids, outlines, masks, centers = _tracking_observation_features(
                raster, image, legacy_image, center_options, use_volume=use_volume, use_shape=use_shape,
            )
            labels_by_observation.append(ids)
            outlines_by_observation.append(outlines)
            masks_by_observation.append(masks)
            centers_by_observation.append(centers)
        return labels_by_observation, outlines_by_observation, masks_by_observation, centers_by_observation

    def _lap_observations(self, expected_shape):
        elapsed_times_s = self.calibration.get("elapsed_times_s")
        time_interval_s = self.calibration.get("time_interval_s")
        for observation_index, source_index in enumerate(self.source_indices):
            labels = read_split_times(self.path_to_save, [source_index], extension=".npy", expected_shape=expected_shape)
            ids, _, _, centers = self._get_tracking_features(labels, range(observation_index, observation_index + 1))
            if elapsed_times_s is not None:
                elapsed_time_s = elapsed_times_s[observation_index]
            elif time_interval_s is not None:
                elapsed_time_s = observation_index * time_interval_s
            else:
                elapsed_time_s = None
            yield ids[0], centers[0], labels[0], elapsed_time_s

    _assignment_observations = _lap_observations

    def _track_sequence(self, lateral_scale, dist_th, z_th, z_scale):
        printfancy("computing tracking...")
        expected_shape = (self.slices, *self.stack_dims)
        if self._track_args["method"] == "lap":
            distance_calibration = (lateral_scale, dist_th, z_th, z_scale)
            label_changes = track_lap(
                self._lap_observations(expected_shape), self._track_args,
                distance_calibration, n_z_planes=self.slices,
            )
            substitute_labels(
                0, len(label_changes), self.path_to_save,
                [_as_label_changes(change) for change in label_changes],
                self.source_indices, expected_shape=expected_shape,
            )
            return
        total_observations = self.total_times
        window_size = 2
        window_overlap = 1
        windows = np.int32(np.ceil((total_observations) / (window_size - window_overlap)))
        max_label = 0
        label_changes_by_observation = []
        printfancy("")
        for window_index in range(windows):
            first = (window_size * window_index) - (window_overlap * window_index)
            last = first + window_size
            last = min(last, total_observations)

            printfancy(
                "######   CURRENT TIME = (%d - %d)/%d   ######"
                % (first + 1, last, self.total_times)
            )
            observation_indices = range(first, last)
            if len(observation_indices) <= window_overlap:
                continue

            if window_index == 0:
                labels = read_split_times(
                    self.path_to_save,
                    (self.source_indices[index] for index in observation_indices),
                    extension=".npy",
                    expected_shape=expected_shape,
                )
                label_changes_by_observation.append(_as_label_changes([]))
            else:
                # Carry the tracked overlap forward while leaving the saved rasters intact.
                labels[0] = labels[1]
                labels[1] = read_split_times(
                    self.path_to_save,
                    [self.source_indices[observation_indices[-1]]],
                    extension=".npy",
                    expected_shape=expected_shape,
                )[0]

            (
                labels_by_observation, outlines_by_observation, masks_by_observation, centers_by_observation,
            ) = self._get_tracking_features(labels, observation_indices)

            if self._track_args["method"] == "greedy":
                tracked_labels, label_correspondence = track_greedy(
                    labels_by_observation,
                    centers_by_observation,
                    lateral_scale,
                    dist_th,
                    z_th,
                    max_label=max_label,
                    axial_scale=z_scale,
                )
            elif self._track_args["method"] == "hungarian":
                tracked_labels, label_correspondence = track_hungarian(
                    labels_by_observation,
                    centers_by_observation,
                    outlines_by_observation,
                    masks_by_observation,
                    lateral_scale,
                    z_th,
                    self._track_args,
                    max_label=max_label,
                    axial_scale=z_scale,
                )

            label_changes = _as_label_changes([
                [source, target] for source, target in label_correspondence[1]
                if source != target
            ])
            if len(label_changes):
                labels[1] = replace_labels_t(labels[1], label_changes)
            label_changes_by_observation.append(label_changes)
            for observation_labels in tracked_labels:
                max_label = max(max_label, max(observation_labels, default=0))
            printclear(1)

        substitute_labels(
            0, len(label_changes_by_observation), self.path_to_save, label_changes_by_observation,
            self.source_indices, expected_shape=expected_shape,
        )

    def init_cells_segmentation(
        self, FinalLabels, Labels_tz, Outlines_tz, Masks_tz, label_correspondance
    ):
        self.unique_labels = np.unique(np.hstack(FinalLabels))

        if len(self.unique_labels) == 0:
            self.max_label = -1
        else:
            self.max_label = int(max(self.unique_labels))

        jitcellinputs = _predefine_jitcell_inputs()
        jitcell = jitCell(*jitcellinputs)
        self.jitcells = typed.List([jitcell])
        self.jitcells.pop(0)

        for l, lab in enumerate(self.unique_labels):
            progressbar(l + 1, len(self.unique_labels))
            cell = _init_cell(
                lab,
                1,
                self.slices,
                FinalLabels,
                label_correspondance,
                Labels_tz,
                Outlines_tz,
                Masks_tz,
            )

            jitcell = construct_jitCell_from_Cell(cell)
            self.jitcells.append(jitcell)
            
        stack = self.hyperstack[
                        :,
                        :,
                        self.analysis_channel,
                        :,
                        :,
                    ]
        
        update_jitcells(
                        self.jitcells,
                        stack,
                        self._seg_args["compute_center_method"],
                    )
        self.jitcells_selected = self.jitcells

    def _get_hints(self):
        # get hints of conflicts in current batch
        del self.hints[:]

        (
            mito_mothers_labs,
            mito_mothers_ts,
            mito_daughters_labs,
            mito_daughters_ts,
        ) = get_mito_info(self.mitotic_events)
        apo_labs, apo_ts = get_apo_info(self.apoptotic_events)

        self.hints.append([])
        self.hints[0].append(np.array([]))
        for tg in range(self.total_times - 1):
            self.hints.append([])

            # Get cells that disappear
            disappeared = np.setdiff1d(
                self.unique_labels_T[tg], self.unique_labels_T[tg + 1]
            )

            # Get labels of mother cells in current time
            labs_mito = [
                mito_mothers_labs[i] for i, t in enumerate(mito_mothers_ts) if t == tg
            ]

            # Get labels of apoptotic cells in current time
            labs_apo = [apo_labs[i] for i, t in enumerate(apo_ts) if t == tg]

            # Merge both lists
            labs = labs_mito + labs_apo

            # Create a boolean mask for elements of disappeared that are in labs
            mask = np.isin(disappeared, labs)

            # Get indices of True values in the mask
            indices = np.where(mask)[0]

            # Delete disappeared cells that are marked as mothers
            disappeared = np.delete(disappeared, indices)

            self.hints[tg].append(disappeared)

            # Get cells that appeared
            appeared = np.setdiff1d(
                self.unique_labels_T[tg + 1], self.unique_labels_T[tg]
            )

            # Get labels of daughter cells in current time
            labs = [
                mito_daughters_labs[i]
                for i, t in enumerate(mito_daughters_ts)
                if t == tg + 1
            ]

            # Create a boolean mask for elements of appeared that are in labs
            mask = np.isin(appeared, labs)

            # Get indices of True values in the mask
            indices = np.where(mask)[0]

            # Delete disappeared cells that are marked as mothers
            appeared = np.delete(appeared, indices)

            self.hints[tg + 1].append(appeared)
        self.hints[-1].append(np.array([]))

    def _get_number_of_conflicts(self):
        # compute conflicts per time in current batch
        self.conflicts_t = []
        for t in range(self.times):
            # compute base conflicts based on cell appearance and disappearance
            conflits = len(self.hints[t][0]) + len(self.hints[t][1])

            # add conflicts to current time
            self.conflicts_t.append(conflits)

        # compute total conflicts in whole dataset
        total_hints = np.sum([len(h) for hh in self.hints for h in hh], dtype="int32")
        self.total_conflicts = total_hints

    def update_label_attributes(self):
        """
        Update label attributes based on current state.

        This method updates label attributes based on the current state of the class instance.

        Notes
        -----
        This method performs various operations to update label attributes:
        1. Reinitialize and update CT cell attributes.
        2. Extract unique labels and maximum label for the batch.
        3. Extract unique labels per time.
        4. Update `unique_labels_T` attribute based on the batch times list.
        5. Update other attributes related to unique labels and hints.

        """
        # reinit
        _reinit_update_CT_cell_attributes(
            self.jitcells, self.slices, self.times, self.ctattr
        )
        if len(self.jitcells) != 0:
            _update_CT_cell_attributes(self.jitcells, self.ctattr)
        (
            self.unique_labels_batch,
            self.max_label_batch,
        ) = _extract_unique_labels_and_max_label_batch(self.ctattr.Labels)

        self.unique_labels_T_batch = _extract_unique_labels_per_time(
            self.ctattr.Labels, self.times
        )
        for tid, t in enumerate(self.batch_times_list_global):
            if len(self.unique_labels_T_batch[tid]) == 0:
                del self.unique_labels_T[t][:]
            else:
                self.unique_labels_T[t] = self.unique_labels_T_batch[tid]

        self.unique_labels = self.unique_labels_batch

        self._get_max_label()

        get_hints(
            self.hints, self.mitotic_events, self.apoptotic_events, self.unique_labels_T
        )
        self._get_number_of_conflicts()
        self._get_cell_labels()
        if hasattr(self, "PACP"):
            self.PACP._napari_masks_dirty = True

    def update_labels(self, backup=True):
        if backup:
            check_or_create_dir(self.path_to_backup)
            backup_results(self.path_to_save, self.path_to_backup)
        else:
            _resolve_metadata_path(self.path_to_save)

        self.update_label_pre()

        self.store_metadata()
        save_metadata(self.metadata, self.path_to_save)

        if hasattr(self, "PACP"):
            self.PACP.reinit(self)

    def update_label_pre(self):
        self.jitcells_selected = self.jitcells

        self.update_label_attributes()

        update_unique_labels_T(
            self.batch_times_list_global[-1] + 1,
            self.total_times,
            self.label_correspondance_T,
            self.unique_labels_T,
        )

        # Pending edits must reach future batches even after deleting the last live cell.
        if self.jitcells or any(len(changes) for changes in self.label_correspondance_T):
            # Reorder labels on time
            old_labels, new_labels, correspondance = _order_labels_t(
                self.unique_labels_T, self.max_label
            )

            self.unique_labels_T = new_labels

            self.unique_labels_T_batch = [
                self.unique_labels_T[t] for t in self.batch_times_list_global
            ]

            ### UPDATE LABELS BASED ON LABEL ORDERING ###
            for cell in self.jitcells:
                cell.label = correspondance[cell.label]

            for bid, blabel in enumerate(self.blocked_cells):
                self.blocked_cells[bid] = correspondance[blabel]

            # Create new label correspondance that is going to take into account the manual changes
            # and the changes derived from the ordering
            self.new_label_correspondance_T = List(
                [
                    np.empty((0, 2), dtype="uint16")
                    for t in range(len(self.unique_labels_T))
                ]
            )

            # Fill with the results from the ordering
            fill_label_correspondance_T(
                self.new_label_correspondance_T, self.unique_labels_T, correspondance
            )

            # Manual edits already put annotations in the logical label space.
            _update_mito_apo_events(
                self.apoptotic_events,
                self.mitotic_events,
                self.new_label_correspondance_T,
            )

            # Update the previous values with the manual changes
            update_new_label_correspondance(
                self.batch_times_list_global[0],
                self.total_times,
                self.label_correspondance_T,
                self.new_label_correspondance_T,
            )
            # Update subs labels label correspondance T

            # Remove labels that does not change
            self.new_label_correspondance_T = remove_static_labels_label_correspondance(
                0, self.total_times, self.new_label_correspondance_T
            )

            ### UPDATE LABEL CORRESPONDANCE T SUBS FOR THE FUTURE TIMES ###
            self.label_correspondance_T_subs = update_label_correspondance_subs(
                self.batch_times_list_global[-1] + 1,
                self.total_times,
                self.label_correspondance_T_subs,
                self.new_label_correspondance_T,
            )

            self.label_correspondance_T = List(
                [np.empty((0, 2), dtype="uint16") for t in range(self.total_times)]
            )

            # Reset label substitution for current batch
            for t in range(
                self.batch_times_list_global[0], self.batch_times_list_global[-1] + 1
            ):
                self.label_correspondance_T_subs[t] = np.empty((0, 2), dtype="uint16")

        if self.save_cells:
            save_cells_to_labels_stack(
                self.jitcells,
                self.metadata,
                [self.source_indices[t] for t in self.batch_times_list_global],
                path=self.path_to_save,
                filename=None,
                split_times=True,
                write_metadata=False,
            )

        self.jitcells_selected = self.jitcells

        self.update_label_attributes()

        compute_point_stack(
            self._masks_stack,
            self.jitcells_selected,
            List(range(self.times)),
            self.unique_labels_batch,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=1,
            mode="masks",
        )
        self._plot_args["plot_masks"] = True

        compute_point_stack(
            self._outlines_stack,
            self.jitcells_selected,
            List(range(self.times)),
            self.unique_labels_batch,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=1,
            mode="outlines",
        )

    def _get_max_label(self):
        """
        Update the maximum label value.

        This method updates the maximum label value for the whole dataset.
        It uses the unique labels for each time and the post-labels from label correspondance.
        """
        self.max_label_T = [
            np.max(sublist) if len(sublist) != 0 else -1
            for sublist in self.unique_labels_T
        ]

        self.max_label = np.max(self.max_label_T)

        max_lab = nb_get_max_nest_list(self.label_correspondance_T)
        self.max_label = np.maximum(self.max_label, max_lab)

    def _get_cell_labels(self):
        self._labels[:] = [cell.label for cell in self.jitcells]
        self._labels_selected[:] = [cell.label for cell in self.jitcells_selected]

    def _manual_max_label(self, removed=()):
        # The live batch can contain edits that have not reached unique_labels_T yet.
        first, last = self.batch_times_list_global[0], self.batch_times_list_global[-1]
        return max(
            max((cell.label for cell in self.jitcells
                 if cell.label not in removed and any(len(zs) for zs in cell.zs)), default=-1),
            _max_label_outside_batch(self.unique_labels_T, first, last),
            nb_get_max_nest_list(self.label_correspondance_T),
        )

    def _max_label_after_removals(self, removed, max_label):
        # Recomputing the maximum releases reservations that did not reach future frames.
        remaining_max = self._manual_max_label(set(removed))
        first_future_time = self.batch_times_list_global[-1] + 1
        for offset, label in enumerate(removed, 1):
            changes = _future_label_changes(
                first_future_time, label, self.label_correspondance_T, self.unique_labels_T
            )
            if next(changes, None) is not None:
                remaining_max = max(remaining_max, max_label + offset)
        return remaining_max

    def block_cells(self, list_of_cells):
        unblocked_cells = []
        for cell in list_of_cells:
            lab = cell[0]
            if lab in self.blocked_cells:
                self.blocked_cells.remove(lab)
                unblocked_cells.append(lab)
            else:
                self.blocked_cells.append(lab)

        _labs = [*self.blocked_cells, *unblocked_cells]
        labs = [lab for lab in _labs if lab in self.unique_labels_batch]
        compute_point_stack(
            self._masks_stack,
            self.jitcells_selected,
            List(range(self.times)),
            self.unique_labels_batch,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            labels=labs,
            alpha=0,
            mode="masks",
        )
        compute_point_stack(
            self._outlines_stack,
            self.jitcells_selected,
            List(range(self.times)),
            self.unique_labels_batch,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            labels=labs,
            alpha=1,
            mode="outlines",
        )

        self.nactions += 1
        if hasattr(self, "PACP"):
            self.PACP._napari_masks_dirty = True

    def unblock_cells(self):
        del self.blocked_cells[:]
        if hasattr(self, "PACP"):
            self.PACP._napari_masks_dirty = True

    def _find_mask_overlap(self, pixels, t, z, excluded=()):
        """Find an owner of a shared pixel in a sorted array of flat indices."""
        for cell in self.jitcells:
            if cell.label in excluded:
                continue
            for tid, time in enumerate(cell.times):
                if time != t:
                    continue
                for zid, plane in enumerate(cell.zs[tid]):
                    if plane != z:
                        continue
                    mask = cell.masks[tid][zid]
                    other_pixels = np.ravel_multi_index(
                        (mask[:, 1], mask[:, 0]), self.stack_dims
                    )
                    indices = np.searchsorted(pixels, other_pixels)
                    np.minimum(indices, len(pixels) - 1, out=indices)
                    shared = pixels[indices] == other_pixels
                    if np.any(shared):
                        return cell.label, other_pixels[shared.argmax()]
        return None

    def _check_new_masks(self, masks, zs, ts):
        for tid, t in enumerate(ts):
            for zid, z in enumerate(zs[tid]):
                mask = masks[tid][zid]
                if len(mask) == 0:
                    continue
                pixels = np.ravel_multi_index((mask[:, 1], mask[:, 0]), self.stack_dims)
                if np.any(pixels[1:] < pixels[:-1]):
                    pixels.sort()
                overlap = self._find_mask_overlap(pixels, t, z)
                if overlap is not None:
                    label, pixel = overlap
                    y, x = np.unravel_index(pixel, self.stack_dims)
                    time = self.batch_times_list_global[t]
                    raise ValueError(
                        f"New mask overlaps cell {label} at time {time}, z {z}, XY ({x}, {y})."
                    )

    def append_cell_from_outlines_t(self, outlines, zs, t):
        """
        Append a new cell from polygons drawn on slices at a specific time.

        Parameters
        ----------
        outlines : List
            List of ordered polygon vertices at different slices.
        zs : List
            List of slices.
        t : int
            Time index.

        Returns
        -------
        None
            The function appends a new cell to the list of cells in place.
        """

        masks = [mask_from_outline(outline, self.stack_dims) for outline in outlines]
        self._check_new_masks([masks], [zs], [t])
        final_outlines = [outline_from_mask_nb(mask) for mask in masks]

        new_label = _require_label_capacity(self._manual_max_label(), 1)
        self.update_label_attributes()

        # create cell
        new_cell = create_cell(
            new_label,
            [zs],
            [t],
            [final_outlines],
            [masks],
        )
        # update max label to new value
        self.max_label = new_label
        new_jitcell = construct_jitCell_from_Cell(new_cell)
        stack = self.hyperstack[
            :,
            :,
            self.analysis_channel,
            :,
            :,
        ]

        # update cell to compute attributes
        update_jitcell(new_jitcell, stack, self._seg_args["compute_center_method"])

        # append cell to jitcells
        jitcellslen = len(self.jitcells_selected)
        self.jitcells.append(new_jitcell)

        # If len is still the same, add the cell because jitcells is not a copy of the selection
        if jitcellslen == len(self.jitcells_selected):
            self.jitcells_selected.append(self.jitcells[-1])

    def append_cell_from_outlines(self, outlines, zs, ts):
        """
        Append a new cell from polygons drawn across times and slices.

        Parameters
        ----------
        outlines : List
            List of lists of ordered polygon vertices.
        zs : List
            List of Lists of slices.
        ts : List
            List of times.

        Returns
        -------
        None
            The function appends a new cell to the list of cells in place.
        """

        masks = [
            [mask_from_outline(outline, self.stack_dims) for outline in frame]
            for frame in outlines
        ]
        self._check_new_masks(masks, zs, ts)
        final_outlines = [[outline_from_mask_nb(mask) for mask in frame] for frame in masks]

        new_label = _require_label_capacity(self._manual_max_label(), 1)
        self._get_max_label()

        # create cell
        new_cell = create_cell(
            new_label,
            zs,
            ts,
            final_outlines,
            masks,
        )

        # update max label to new value
        self.max_label = new_label
        new_jitcell = construct_jitCell_from_Cell(new_cell)
        stack = self.hyperstack[
            :,
            :,
            self.analysis_channel,
            :,
            :,
        ]

        # update cell to compute attributes
        update_jitcell(new_jitcell, stack, self._seg_args["compute_center_method"])

        # append cell to jitcells
        jitcellslen = len(self.jitcells_selected)
        self.jitcells.append(new_jitcell)

        # If len is still the same, add the cell because jitcells is not a copy of the selection
        if jitcellslen == len(self.jitcells_selected):
            self.jitcells_selected.append(self.jitcells[-1])

    def append_cell_from_cell(self, cell):
        """
        Append a new cell based on an existing cell.

        Parameters
        ----------
        cell : jitCell
            The cell object to append.

        Returns
        -------
        None
            The function appends a new cell to the list of cells in place.
        """
        self._check_new_masks(cell.masks, cell.zs, cell.times)
        self._append_cell_from_cell(cell)

    def _append_cell_from_cell(self, cell):
        new_label = _require_label_capacity(self._manual_max_label(), 1)
        self.update_label_attributes()
        cell.label = new_label
        self.max_label = new_label

        jitcellslen = len(self.jitcells_selected)
        self.jitcells.append(cell)

        # If len is still the same, add the cell because jitcells is not a copy of the selection
        if jitcellslen == len(self.jitcells_selected):
            self.jitcells_selected.append(self.jitcells[-1])

    def add_cell(self, PACP):
        if self._err_corr_args["line_builder_mode"] == "points":
            PACP.linebuilder = LineBuilder_points(PACP.ax, PACP.z, PACP.t, self.slices, self.times)
        else:
            PACP.linebuilder = LineBuilder_lasso(PACP.ax, PACP.z, PACP.t, self.slices, self.times)

    def complete_add_cell(self, PACP):
        polygons = []

        if self._err_corr_args["line_builder_mode"] == "points":
            zs = []
            for t in range(self.times):
                outlines_length = [len(out) for out in PACP.linebuilder.xss[t]]
                _zs = [z for z in range(self.slices) if outlines_length[z] != 0]

                zs.append(_zs)

                # Check if drawn points are in consecutive planes
                if len(_zs) > 1:
                    if not (np.diff(_zs) == 1).all():
                        printfancy(
                            "ERROR: drawn outlines are not in consecutive planes"
                        )
                        return

            ts = [t for t in range(self.times) if len(zs[t]) != 0]
            # check if drawn points are in consecutive times
            if len(ts) > 1:
                if not (np.diff(ts) == 1).all():
                    printfancy("ERROR: drawn outlines are not in consecutive times")
                    return

            if len(ts) == 0:
                printfancy("ERROR: no outlines drawn")
                return

            for tid, t in enumerate(ts):
                polygons.append([])
                for zid, z in enumerate(zs[t]):
                    if len(PACP.linebuilder.xss[t][z]) < 3:
                        printfancy(
                            "ERROR: some of the drawn outlines have too few points (< 3)"
                        )
                        return
                    vertices = np.dstack(
                        (PACP.linebuilder.xss[t][z], PACP.linebuilder.yss[t][z])
                    )[0]
                    polygons[-1].append(vertices)

                if len(polygons[-1]) == 0:
                    polygons.pop(-1)

        elif self._err_corr_args["line_builder_mode"] == "lasso":
            zs = []
            for t in range(self.times):
                outlines_length = [len(out) for out in PACP.linebuilder.vertices[t]]
                _zs = [z for z in range(self.slices) if outlines_length[z] != 0]
                zs.append(_zs)

                # Check if drawn points are in consecutive planes
                if len(_zs) > 1:
                    if not (np.diff(_zs) == 1).all():
                        printfancy(
                            "ERROR: drawn outlines are not in consecutive planes"
                        )
                        return

            ts = [t for t in range(self.times) if len(zs[t]) != 0]
            # check if drawn points are in consecutive times
            if len(ts) > 1:
                if not (np.diff(ts) == 1).all():
                    printfancy("ERROR: drawn outlines are not in consecutive times")
                    return

            if len(ts) == 0:
                printfancy("ERROR: no outlines drawn")
                return

            for tid, t in enumerate(ts):
                polygons.append([])
                for zid, z in enumerate(zs[t]):
                    if len(PACP.linebuilder.vertices[t][z]) < 3:
                        printfancy(
                            "ERROR: some of the drawn outlines have too few points (< 3)"
                        )
                        return
                    polygons[-1].append(PACP.linebuilder.vertices[t][z])

                if len(polygons[-1]) == 0:
                    polygons.pop(-1)

        zs = [_zs for _zs in zs if len(_zs) != 0]
        try:
            ny, nx = self.stack_dims
            dy, dx = self.plot_stacks.shape[2:4]
            for frame in polygons:
                for i, vertices in enumerate(frame):
                    if (not np.isfinite(vertices).all() or np.any(vertices < -0.5)
                            or np.any(vertices >= (dx - 0.5, dy - 0.5))):
                        raise ValueError("Polygon vertices are outside the displayed image or are nonfinite.")
                    frame[i] = np.asarray([
                        (pixel_index(float(x), nx, dx), pixel_index(float(y), ny, dy))
                        for x, y in vertices
                    ])
            self.append_cell_from_outlines(polygons, zs, ts)
        except ValueError as error:
            printfancy(f"ERROR: {error}")
            return False
        self.update_label_attributes()

        compute_point_stack(
            self._masks_stack,
            self.jitcells_selected,
            List(ts),
            self.unique_labels,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=0,
            labels=[self.jitcells_selected[-1].label],
            mode="masks",
        )
        compute_point_stack(
            self._outlines_stack,
            self.jitcells_selected,
            List(ts),
            self.unique_labels,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=1,
            labels=[self.jitcells_selected[-1].label],
            mode="outlines",
        )

        self.nactions += 1
        self._tz_actions.append([PACP.t, PACP.z])

    def _plan_temporal_fragments(self, cell, remaining_times):
        first_time = self.batch_times_list_global[0]
        first_future_time = self.batch_times_list_global[-1] + 1
        # A continuous track can only extend outside the batch through its edges.
        leading = (
            first_time > 0 and cell.times[0] == 0 and remaining_times[0] > 0
            and LABEL_DTYPE(cell.label) in self.unique_labels_T[first_time - 1]
        )
        trailing = False
        if (
            first_future_time < self.total_times and cell.times[-1] == self.times - 1
            and remaining_times[-1] < self.times - 1
        ):
            changes = _future_label_changes(
                first_future_time, cell.label, self.label_correspondance_T,
                self.unique_labels_T, end_time=first_future_time + 1,
            )
            trailing = next(changes, None) is not None
        interior = sum(b - a > 1 for a, b in zip(remaining_times, remaining_times[1:]))
        return interior + leading + trailing, leading, trailing

    def _fragment_cell_t(self, cell, stack, leading, trailing):
        original_label = cell.label
        boundaries = []
        if leading:
            self.max_label = _require_label_capacity(self.max_label, 1)
            cell.label = self.max_label
            boundaries.append((self.batch_times_list_global[cell.times[0]], cell.label))

        center_method = self._seg_args["compute_center_method"]
        new_maxlabel, new_cells = find_t_discontinuities_jit(
            cell, stack, self.max_label, center_method,
        )
        if new_maxlabel is not None:
            self.max_label = new_maxlabel
            update_jitcell(cell, stack, center_method)
            for fragment in new_cells:
                boundaries.append((self.batch_times_list_global[fragment.times[0]], fragment.label))
                jitcellslen = len(self.jitcells_selected)
                self.jitcells.append(fragment)
                if jitcellslen == len(self.jitcells_selected):
                    self.jitcells_selected.append(fragment)

        first_future_time = self.batch_times_list_global[-1] + 1
        if trailing:
            self.max_label = _require_label_capacity(self.max_label, 1)
            boundaries.append((first_future_time, self.max_label))

        if boundaries:
            # Apply successive time boundaries so events follow their fragment.
            previous_label = original_label
            for start_time, label in boundaries:
                lab_change = _as_label_changes([[previous_label, label]])
                update_apo_cells(self.apoptotic_events, start_time, lab_change)
                update_mito_cells(self.mitotic_events, start_time, lab_change)
                previous_label = label

            # The last fragment can exist exclusively in future batches.
            lab_change = _as_label_changes([[original_label, previous_label]])
            update_blocked_cells(self.blocked_cells, lab_change)
            add_lab_change(
                first_future_time,
                lab_change,
                self.label_correspondance_T,
                self.unique_labels_T,
            )
        return new_cells or ()

    def delete_cell(self, PACP, count_action=True, joining=False):
        cells = [x[0] for x in PACP.list_of_cells]
        cell_times = {}
        Zs = [x[1] for x in PACP.list_of_cells]
        Ts = [x[2] for x in PACP.list_of_cells]

        if len(cells) == 0:
            return

        for lab, z, t in PACP.list_of_cells:
            cell_times.setdefault(lab, {}).setdefault(t, []).append(z)

        # Project the remaining indices. Spatial splitting keeps one run at each
        # surviving time, so temporal splits are counted on those same times.
        fragments = 0
        removed = []
        boundary_fragments = {}
        for cell in self.jitcells:
            lab = cell.label
            if lab not in cell_times:
                continue
            remaining_times = []
            for t, zs in zip(cell.times, cell.zs):
                if t in cell_times[lab]:
                    zs = list(zs)
                    for z in cell_times[lab][t]:
                        zs.remove(z)
                    zs.sort()
                    fragments += sum(b - a > 1 for a, b in zip(zs, zs[1:]))
                if len(zs):
                    remaining_times.append(t)
            if not remaining_times:
                removed.append(lab)
                continue

            remaining_times.sort()
            count, leading, trailing = self._plan_temporal_fragments(cell, remaining_times)
            fragments += count
            if leading or trailing:
                boundary_fragments[lab] = leading, trailing

        max_label = self._manual_max_label()
        last_label = _require_label_capacity(max_label, len(removed) + fragments)
        if joining and last_label == MAX_CELL_LABEL:
            if not fragments:
                # Reservations follow the order in which cells lose their last plane.
                last_edit = {lab: i for i, lab in enumerate(cells)}
                removed.sort(key=last_edit.get)
                last_label = self._max_label_after_removals(removed, max_label)
            _require_label_capacity(last_label, 1)

        if count_action:
            self.nactions += 1
            for cid, z in enumerate(Zs):
                self._tz_actions.append([Ts[cid], z])

        stack = self.hyperstack[
            :,
            :,
            self.analysis_channel,
            :,
            :,
        ]

        compute_point_stack(
            self._masks_stack,
            self.jitcells_selected,
            List(np.unique(Ts).astype("int64")),
            self.unique_labels_batch,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            labels=cells,
            mode="masks",
            rem=True,
        )

        compute_point_stack(
            self._outlines_stack,
            self.jitcells_selected,
            List(np.unique(Ts).astype("int64")),
            self.unique_labels_batch,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            labels=cells,
            mode="outlines",
            rem=True,
        )

        self.update_label_attributes()
        for i, lab in enumerate(cells):
            z = Zs[i]
            t = Ts[i]
            cell = self._get_cell(lab)
            tid = cell.times.index(t)

            idrem = cell.zs[tid].index(z)
            cell.zs[tid].pop(idrem)
            cell.outlines[tid].pop(idrem)
            cell.masks[tid].pop(idrem)

            update_jitcell(cell, stack, self._seg_args["compute_center_method"])

            # If the current time has been completely removed from the cell,
            # check if it was mitotic or apoptosis at this time
            if t not in cell.times:
                check_and_remove_if_cell_mitotic(
                    lab, self.batch_times_list_global[t], self.mitotic_events
                )
            if t not in cell.times:
                check_and_remove_if_cell_apoptotic(
                    lab, self.batch_times_list_global[t], self.apoptotic_events
                )

            if cell._rem:
                del cell_times[lab]
                self._del_cell(lab, t=t)

        new_labs = []
        for lab in sorted(cell_times):
            cell = self._get_cell(lab)

            for t in cell_times[lab]:
                new_maxlabel, new_cells = find_z_discontinuities_jit(
                    cell,
                    stack,
                    self.max_label,
                    t,
                )

                update_jitcell(cell, stack, self._seg_args["compute_center_method"])

                if new_maxlabel is not None:
                    self.max_label = new_maxlabel
                    for new_cell in new_cells:
                        new_jitcell = construct_jitCell_from_Cell(new_cell)
                        new_labs.append(new_jitcell.label)

                        update_jitcell(
                            new_jitcell, stack, self._seg_args["compute_center_method"]
                        )

                        jitcellslen = len(self.jitcells_selected)
                        self.jitcells.append(new_jitcell)
                        if jitcellslen == len(self.jitcells_selected):
                            self.jitcells_selected.append(self.jitcells[-1])

            leading, trailing = boundary_fragments.get(lab, (False, False))
            fragments = self._fragment_cell_t(cell, stack, leading, trailing)
            new_labs.append(cell.label)
            new_labs.extend(fragment.label for fragment in fragments)

        self.update_label_attributes()
        compute_point_stack(
            self._masks_stack,
            self.jitcells_selected,
            List(range(min(Ts), self.times)),
            self.unique_labels_batch,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            labels=new_labs,
            alpha=0,
            mode="masks",
        )
        compute_point_stack(
            self._outlines_stack,
            self.jitcells_selected,
            List(range(min(Ts), self.times)),
            self.unique_labels_batch,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            labels=new_labs,
            alpha=1,
            mode="outlines",
        )

    def delete_cell_in_batch(self, PACP, count_action=True):
        cells = [x[0] for x in PACP.list_of_cells]
        Zs = [x[1] for x in PACP.list_of_cells]
        Ts = [x[2] for x in PACP.list_of_cells]

        if len(cells) == 0:
            return

        _require_label_capacity(self._manual_max_label(), len(cells))

        if count_action:
            self.nactions += 1
            for cid, z in enumerate(Zs):
                self._tz_actions.append([Ts[cid], z])

        compute_point_stack(
            self._masks_stack,
            self.jitcells_selected,
            List(range(self.times)),
            self.unique_labels_batch,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            labels=cells,
            mode="masks",
            rem=True,
        )

        compute_point_stack(
            self._outlines_stack,
            self.jitcells_selected,
            List(range(self.times)),
            self.unique_labels_batch,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            labels=cells,
            mode="outlines",
            rem=True,
        )

        # Pre compute max label in the whole time-series
        self.update_label_attributes()

        for lab in cells:
            cell = self._get_cell(lab)
            for t in cell.times:
                tg = self.batch_times_list_global[t]
                check_and_remove_if_cell_mitotic(lab, tg, self.mitotic_events)
                check_and_remove_if_cell_apoptotic(lab, tg, self.apoptotic_events)
            self._del_cell(lab)

        self.update_label_attributes()

    def join_cells(self, PACP):
        """Join selected masks on one plane at one time.

        If selected cells appear in more planes and/or times, they are separated.
        Cell sections prior to selected time maintain the label.
        Cell sections subsequent to the selected time or z are assigned a new label

        Parameters
        ----------
        PACP : PlotActionCT
            selected cells are stored in PACP.list_of_cells
        """

        if len(PACP.list_of_cells) < 2:
            raise ValueError("Select at least two cells to join.")
        labels, Zs, Ts = list(zip(*PACP.list_of_cells))
        if len(set(Ts)) != 1 or len(set(Zs)) != 1:
            return

        t = Ts[0]
        z = Zs[0]
        labels = set(labels)
        masks = []
        for label in labels:
            cell = self._get_cell(label)
            tid = cell.times.index(t)
            zid = cell.zs[tid].index(z)
            masks.append(cell.masks[tid][zid])

        mask = np.concatenate(masks)
        if len(mask) == 0:
            raise ValueError("The joined mask is empty.")
        # Flat pixel indices validate the bounds and sort the union in raster order.
        pixels = np.unique(np.ravel_multi_index((mask[:, 1], mask[:, 0]), self.stack_dims))
        if self._find_mask_overlap(pixels, t, z, excluded=labels) is not None:
            raise ValueError("Selected masks overlap an unselected cell.")

        mask = np.empty((len(pixels), 2), dtype="uint16")
        mask[:, 1], mask[:, 0] = np.unravel_index(pixels, self.stack_dims)
        outline = outline_from_mask_nb(mask)
        joined = construct_jitCell_from_Cell(
            create_cell(0, [[z]], [t], [[outline]], [[mask]])
        )
        stack = self.hyperstack[:, :, self.analysis_channel, :, :]
        update_jitcell(joined, stack, self._seg_args["compute_center_method"])

        # Preflight deletion, fragmentation and the joined label before editing.
        self.delete_cell(PACP, count_action=False, joining=True)
        self._append_cell_from_cell(joined)

        self.nactions += 1
        self._tz_actions.append([t, z])

        # update attributes
        self.update_label_attributes()

        # replot every cell but only on time t
        compute_point_stack(
            self._masks_stack,
            self.jitcells_selected,
            List([t]),
            self.unique_labels,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=0,
            mode="masks",
        )
        compute_point_stack(
            self._outlines_stack,
            self.jitcells_selected,
            List([t]),
            self.unique_labels,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=1,
            mode="outlines",
        )

    def combine_cells_z(self, PACP):
        """Combine cells over z

        At the selected time, the smallest label receives all occupied planes.
        The combined planes must be consecutive and each plane must occur once.

        Parameters
        ----------
        PACP : PlotActionCT
            selected cells are stored in PACP.list_of_cells
        """

        selection = PACP.list_of_cells
        if len(selection) < 2:
            printfancy("ERROR: select at least two cells")
            return False

        cells, error = _validate_spatial_merge(selection, self._get_cell)
        if error is not None:
            printfancy(error)
            return False
        t = selection[0][2]
        cells.sort(key=lambda pair: pair[0].label)
        cell1, tid_cell1 = cells[0]
        donors = cells[1:]
        new_labels = 0
        donor_fragments = []
        for cell, _ in donors:
            remaining_times = [time for time, zs in zip(cell.times, cell.zs) if time != t and len(zs)]
            if not remaining_times:
                new_labels += 1
                continue
            count, leading, trailing = self._plan_temporal_fragments(cell, remaining_times)
            new_labels += count
            if count:
                donor_fragments.append((cell, leading, trailing))
        if new_labels:
            max_label = max(int(self.max_label), self._manual_max_label())
            _require_label_capacity(max_label, new_labels)
            self.max_label = max_label

        self.nactions += 1
        stack = self.hyperstack[:, :, self.analysis_channel, :, :]

        for cell2, tid_cell2 in donors:
            zs_cell2 = cell2.zs[tid_cell2]

            outlines_cell2 = cell2.outlines[tid_cell2]
            masks_cell2 = cell2.masks[tid_cell2]
            for zid, z in enumerate(zs_cell2):
                cell1.zs[tid_cell1].append(z)
                cell1.outlines[tid_cell1].append(outlines_cell2[zid])
                cell1.masks[tid_cell1].append(masks_cell2[zid])

            update_jitcell(cell1, stack, self._seg_args["compute_center_method"])

            t_rem = cell2.times.pop(tid_cell2)
            # If the current time has been completely removed from the cell,
            # check if it was mitotic or apoptosis at this time
            if t not in cell2.times:
                check_and_remove_if_cell_mitotic(
                    cell2.label,
                    self.batch_times_list_global[t_rem],
                    self.mitotic_events,
                )
            if t not in cell2.times:
                check_and_remove_if_cell_apoptotic(
                    cell2.label,
                    self.batch_times_list_global[t_rem],
                    self.apoptotic_events,
                )
            cell2.zs.pop(tid_cell2)
            cell2.outlines.pop(tid_cell2)
            cell2.masks.pop(tid_cell2)
            update_jitcell(cell2, stack, self._seg_args["compute_center_method"])
            if cell2._rem:
                self._del_cell(cell2.label, t=t_rem)

        redraw_times = {t}
        # Whole-donor retirements above retain their allocation order.
        for donor, leading, trailing in donor_fragments:
            original_label = donor.label
            was_blocked = original_label in self.blocked_cells
            fragments = self._fragment_cell_t(donor, stack, leading, trailing)
            if donor.label != original_label or was_blocked:
                redraw_times.update(donor.times)
            for fragment in fragments:
                redraw_times.update(fragment.times)

        self.update_label_attributes()
        redraw_times = List(sorted(redraw_times))

        compute_point_stack(
            self._masks_stack,
            self.jitcells_selected,
            redraw_times,
            self.unique_labels,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=0,
            mode="masks",
        )
        compute_point_stack(
            self._outlines_stack,
            self.jitcells_selected,
            redraw_times,
            self.unique_labels,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=1,
            mode="outlines",
        )

    def combine_cells_t(self):
        if len(self.list_of_cells) < 2:
            return False
        selection = sorted(self.list_of_cells, key=lambda x: x[2])
        Ts = [x[2] for x in selection]

        # check if each cell is selected on a different time
        if len(set(Ts)) != len(Ts):
            return False

        # Validate each association against the times the merged cell would occupy.
        cell1 = self._get_cell(selection[0][0])
        times = set(cell1.times)
        first, last = cell1.times[0], cell1.times[-1]
        merges = []
        for label, _, _ in selection[1:]:
            cell2 = self._get_cell(label)
            if not times.isdisjoint(cell2.times):
                printfancy("ERROR: cells overlap in time")
                return False

            times.update(cell2.times)
            if cell2.times[0] == last + 1:
                last = cell2.times[-1]
            elif cell2.times[-1] == first - 1:
                first = cell2.times[0]
                cell1, cell2 = cell2, cell1
            else:
                printfancy("ERROR: cells not in consecutive times")
                return False
            merges.append((cell1, cell2))

        for cell1, cell2 in merges:
            for tid, t in enumerate(cell2.times):
                cell1.times.append(t)
                cell1.zs.append(cell2.zs[tid])
                cell1.outlines.append(cell2.outlines[tid])
                cell1.masks.append(cell2.masks[tid])

            stack = self.hyperstack[
                :,
                :,
                self.analysis_channel,
                :,
                :,
            ]
            update_jitcell(cell1, stack, self._seg_args["compute_center_method"])

            lab_change = _as_label_changes([[cell2.label, cell1.label]])
            for t in self.batch_times_list:
                # If the current time has been completely removed from the cell,
                # check if it was mitotic or apoptosis at this time
                if t not in cell2.times:
                    check_and_remove_if_cell_mitotic(
                        cell2.label,
                        self.batch_times_list_global[t],
                        self.mitotic_events,
                    )
                if t not in cell2.times:
                    check_and_remove_if_cell_apoptotic(
                        cell2.label,
                        self.batch_times_list_global[t],
                        self.apoptotic_events,
                    )
            self._del_cell(cell2.label, lab_change=lab_change, t=cell2.times[0])

        self.update_label_attributes()
        # self.jitcells_selected = self.jitcells
        compute_point_stack(
            self._masks_stack,
            self.jitcells_selected,
            List(range(min(Ts), self.times)),
            self.unique_labels_batch,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=0,
            mode="masks",
        )
        compute_point_stack(
            self._outlines_stack,
            self.jitcells_selected,
            List(range(min(Ts), self.times)),
            self.unique_labels_batch,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=1,
            mode="outlines",
        )

        self.nactions += 1

    def separate_cells_t(self, return_new_label=False, list_of_cells=None):
        if list_of_cells is None:
            list_of_cells = self.list_of_cells
        # 2 cells selected
        if len(list_of_cells) != 2:
            return
        cells = [x[0] for x in list_of_cells]
        Ts = [x[2] for x in list_of_cells]

        # 2 different times
        if len(np.unique(Ts)) != 2:
            return

        cell = self._get_cell(cells[0])
        border = cell.times.index(max(Ts))
        removed = () if any(len(cell.zs[tid]) for tid in range(border)) else (cell.label,)
        new_label = _require_label_capacity(self._manual_max_label(removed), 1)
        new_cell = cell.copy()

        cell.zs = cell.zs[:border]
        cell.times = cell.times[:border]
        cell.outlines = cell.outlines[:border]
        cell.masks = cell.masks[:border]
        stack = self.hyperstack[
            :,
            :,
            self.analysis_channel,
            :,
            :,
        ]
        update_jitcell(cell, stack, self._seg_args["compute_center_method"])

        new_cell.zs = new_cell.zs[border:]
        new_cell.times = new_cell.times[border:]
        new_cell.outlines = new_cell.outlines[border:]
        new_cell.masks = new_cell.masks[border:]

        self.update_label_attributes()

        new_cell.label = new_label
        self.max_label = new_label
        update_jitcell(new_cell, stack, self._seg_args["compute_center_method"])
        self.jitcells.append(new_cell)
        jitcellslen = len(self.jitcells_selected)
        if jitcellslen < len(self.jitcells_selected):
            self.jitcells_selected.append(self.jitcells[-1])

        # check which times maxlab appears in future batches
        lab_change = _as_label_changes([[cell.label, new_cell.label]])
        update_apo_cells(
            self.apoptotic_events, self.batch_times_list_global[max(Ts)], lab_change
        )
        update_mito_cells(
            self.mitotic_events, self.batch_times_list_global[max(Ts)], lab_change
        )
        update_blocked_cells(self.blocked_cells, lab_change)
        first_future_time = self.batch_times_list_global[-1] + 1
        add_lab_change(
            first_future_time,
            lab_change,
            self.label_correspondance_T,
            self.unique_labels_T,
        )

        self.update_label_attributes()

        compute_point_stack(
            self._masks_stack,
            self.jitcells_selected,
            List(range(min(Ts), self.times)),
            self.unique_labels_batch,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=0,
            mode="masks",
        )
        compute_point_stack(
            self._outlines_stack,
            self.jitcells_selected,
            List(range(min(Ts), self.times)),
            self.unique_labels_batch,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=1,
            mode="outlines",
        )

        self.nactions += 1
        if return_new_label:
            return new_cell.label
        else:
            return None

    def apoptosis(self, list_of_cells):
        for cell_att in list_of_cells:
            lab, z, t = cell_att
            attributes = List([lab, t])
            if attributes not in self.apoptotic_events:
                self.apoptotic_events.append(attributes)
            else:
                self.apoptotic_events.remove(attributes)

        self.nactions += 1

    def mitosis(self):
        # If less than 3 cells have been selected, check if first cell selected is in
        # any event, if so remove event
        if len(self.mito_cells) != 3:
            cell = self._get_cell(label=self.mito_cells[0][0])
            mito = List([cell.label, self.mito_cells[0][2]])
            for mito_ev in self.mitotic_events:
                if mito in mito_ev:
                    self.mitotic_events.remove(mito_ev)

            return

        # Extract cells from self.mito_cells
        cell = self._get_cell(label=self.mito_cells[0][0])
        mito0 = List([cell.label, self.mito_cells[0][2]])
        cell = self._get_cell(label=self.mito_cells[1][0])
        mito1 = List([cell.label, self.mito_cells[1][2]])
        cell = self._get_cell(label=self.mito_cells[2][0])
        mito2 = List([cell.label, self.mito_cells[2][2]])

        # Times of the two daughters must be equal
        if self.mito_cells[1][2] != self.mito_cells[2][2]:
            return

        # Keep temporary split selections separate from the user's selection.
        for daughter in (mito1, mito2):
            if mito0[0] == daughter[0]:
                first = self.batch_times_list_global[0]
                selection = [[lab, 0, t - first] for lab, t in (mito0, daughter)]
                daughter[0] = self.separate_cells_t(return_new_label=True, list_of_cells=selection)
                del self.list_of_cells[:]
                break

        # Create mitotic event and add or remove
        mito_ev = List([mito0, mito1, mito2])
        if mito_ev in self.mitotic_events:
            self.mitotic_events.remove(mito_ev)
        else:
            self.mitotic_events.append(mito_ev)

        # Count as 1 action
        self.nactions += 1

    def select_jitcells(self, list_of_cells):
        cells = [x[0] for x in list_of_cells]

        if len(cells) == 0:
            return

        self.jitcells = typed.List([jitcell.copy() for jitcell in self.jitcells])

        del self.jitcells_selected[:]

        for lab in cells:
            cell = self._get_cell(lab)
            self.jitcells_selected.append(cell)

        self.update_label_attributes()

        compute_point_stack(
            self._masks_stack,
            self.jitcells_selected,
            List(range(self.times)),
            self.unique_labels,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=1,
            mode="masks",
        )
        compute_point_stack(
            self._outlines_stack,
            self.jitcells_selected,
            List(range(self.times)),
            self.unique_labels,
            self.stack_dims,
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=1,
            mode="outlines",
        )

    def _get_cell(self, label):
        if label not in self._labels:
            return None
        return self.jitcells[self._labels.index(label)]

    def _del_cell(self, label, lab_change=None, t=None):
        len_selected_jitcells = len(self.jitcells_selected)
        idx1 = self._labels.index(label)
        idx2 = self._labels_selected.index(label)

        if lab_change is None:
            new_label = _require_label_capacity(self.max_label, 1)
            lab_change = _as_label_changes([[label, new_label]])
            self.max_label = new_label
        else:
            lab_change = _as_label_changes(lab_change)

        self.jitcells.pop(idx1)

        update_apo_cells(
            self.apoptotic_events, self.batch_times_list_global[0], lab_change
        )
        update_mito_cells(
            self.mitotic_events, self.batch_times_list_global[0], lab_change
        )
        update_blocked_cells(self.blocked_cells, lab_change)

        first_future_time = self.batch_times_list_global[-1] + 1
        add_lab_change(
            first_future_time,
            lab_change,
            self.label_correspondance_T,
            self.unique_labels_T,
        )

        if len_selected_jitcells == len(self.jitcells_selected):
            self.jitcells_selected.pop(idx2)
        else:
            pass  # selected jitcells is a copy of jitcells so it was deleted already
        self._get_cell_labels()

    def print_actions(self, event):
        actions = [
            "- ESC : visualization",
            "while on visualization:",
            "    * right click to select cell plane",
            "    * double right click to select all cell planes",
            "    * right click to select cell plane",
            "    * ctrl + right click to select cell on all times",
            "    * ctrl + double right click to select all cells on a lineage",
            "",
            "- a : add cell",
            "- d : delete cell",
            "- D : delete cell in batch",
            "- j : join cells",
            "- c : connect cells - z",
            "- C : connect cells - t",
            "- S : separate cells - t",
            "- A : apoptotic event",
            "- M : mitotic events",
            "- b : block cells",
            "- B : unblock all cells",
            "- l : show/hide cell centers",
            "- L : show/hide cell label",
            "- o : show/hide outlines",
            "- m : show/hide masks",
            "- v : show conflicting cells",
            "- u : update labels and save cells",
            "- U : update labels and save cells (all batches)",
            "- 3 : show 3D napari rendering",
            "- q : quit plot",
            "- scroll : change z-plane",
            "- ctrl + scroll : change time",
            "- shift + ctrl + scroll : change batch",
        ]

        printfancy("")
        printfancy("List of possible actions and their key")
        printfancy("")
        for action in actions:
            printfancy(action)
        printfancy("")
        printfancy(None)

    def print_hints(self, _event):
        marked_apo = []
        for event in self.apoptotic_events:
            if event[1] == self.PACP.tg:
                cell = self._get_cell(label=event[0])
                if cell is None:
                    printfancy("ERROR: apo cell not found")
                else:
                    marked_apo.append(cell.label)

        marked_mito = []
        for event in self.mitotic_events:
            for mitocell in event:
                if mitocell[1] == self.PACP.tg:
                    cell = self._get_cell(label=mitocell[0])
                    if cell is None:
                        printfancy("ERROR: mito cell not found")
                    else:
                        marked_mito.append(cell.label)

        disappeared_cells = []
        for item_id, item in enumerate(self.hints[self.PACP.tg][1]):
            disappeared_cells.append(item)

        appeared_cells = []
        for item_id, item in enumerate(self.hints[self.PACP.tg][0]):
            appeared_cells.append(item)

        printfancy("")
        printfancy(
            "HINTS for TIME {:d}: posible apo/mito cells".format(self.PACP.tg + 1)
        )
        printfancy("")
        printfancy("disappeared cells: ")
        for lab in disappeared_cells:
            printfancy("{:d}".format(lab))
        printfancy("")

        printfancy("appeared cells: ")
        for lab in appeared_cells:
            printfancy("{:d}".format(lab))
        printfancy("")

        printfancy("APO cells: ")
        for lab in marked_apo:
            printfancy("{:d}".format(lab))
        printfancy("")

        printfancy("MITO cells: ")
        for lab in marked_mito:
            printfancy("{:d}".format(lab))
        printfancy("")

        printfancy(
            "CONFLICTS at current time = {:d}".format(self.conflicts_t[self.PACP.t])
        )
        printfancy("total CONFLICTS = {:d}".format(self.total_conflicts))

        printfancy("")
        printfancy(None)

    def print_selection(self, _event):
        printfancy("")
        printfancy("SELECTED CELLS:")
        for c in self.PACP._cell_selection:
            printfancy(c)
        printfancy("")

    def plot(
        self,
        plot_args=None,
        cell_picker=False,
        mode=None,
        update_labels=True,
        block_plot=True,
    ):
        printfancy()
        if plot_args is None:
            plot_args = self._plot_args

        #  Plotting Attributes
        self._plot_args = check_and_fill_plot_args(plot_args, self.hyperstack.shape[2])
        self._plot_args["plot_masks"] = True

        self.plot_stacks = check_stacks_for_plotting(
            None,
            self.hyperstack,
            self._plot_args,
            self.times,
            self.slices,
        )

        t, z, dy, dx = self.plot_stacks.shape[:4]
        self._masks_stack = np.zeros((t, z, dy, dx, 4), dtype="uint8")
        self._outlines_stack = np.zeros((t, z, dy, dx, 4), dtype="uint8")

        if update_labels:
            self.update_labels()

        self._pos_scatters = []
        self._annotations = []

        with qt_platform():
            fig, ax = plt.subplots(figsize=(10, 10))
        fig.canvas.mpl_connect("close_event", self.on_close_plot)

        self._image_artist = ax.imshow(self.plot_stacks[0, 0], vmin=0, vmax=255)
        self._mask_artist = ax.imshow(self._masks_stack[0, 0])
        self._outline_artist = ax.imshow(self._outlines_stack[0, 0])
        self._z_title = ax.set_title("z = 1")
        ax.axis(False)

        # Make a horizontal slider to control the time.
        axslide = fig.add_axes([0.10, 0.01, 0.75, 0.03])

        sliderstr1 = "/%d" % (self.total_times)
        sliderstr2 = "/%d)" % (self.times)
        valfmt = "%d" + sliderstr1 + " ; (%d" + sliderstr2

        time_slider = Slider_t_batch(
            ax=axslide,
            label="time",
            initcolor="r",
            valmin=1,
            valmax=self.total_times,
            valinit=(self.batch_times_list_global[0] + 1, 1),
            valstep=1,
            valfmt=valfmt,
            track_color=[0.8, 0.8, 0, 0.5],
            facecolor=[0.8, 0.8, 0, 1.0],
        )
        self._time_slider = time_slider

        axslide = fig.add_axes([0.10, 0.04, 0.75, 0.03])
        self._z_slider = Slider_t(
            ax=axslide,
            label="z slice",
            initcolor="r",
            valmin=1,
            valmax=self.slices,
            valinit=1,
            valstep=1,
            valfmt=f"%d/{self.slices}",
            track_color=[0.8, 0.7, 0, 0.5],
            facecolor=[0.8, 0.7, 0, 0.5],
        )

        axbutt_actions = fig.add_axes([0.0075, 0.8, 0.0825, 0.06])
        self._actions_button = Button(
            axbutt_actions,
            "ACTIONS",
            color="grey",
            hovercolor="black",
            useblit=True,
        )
        self._actions_button.on_clicked(self.print_actions)

        axbutt_hints = fig.add_axes([0.0075, 0.7, 0.0825, 0.06])
        self._actions_hints = Button(
            axbutt_hints,
            "HINTS",
            color="brown",
            hovercolor="black",
            useblit=True,
        )
        self._actions_hints.on_clicked(self.print_hints)
        
        axbutt_selection = fig.add_axes([0.0075, 0.6, 0.0825, 0.06])
        self._actions_selection = Button(
            axbutt_selection,
            "SELECTION",
            color="olive",
            hovercolor="black",
            useblit=True,
        )
        self._actions_selection.on_clicked(self.print_selection)
        
        if cell_picker:
            self.PACP = PlotActionCellPicker(fig, ax, self, mode)
        else:
            self.PACP = PlotActionCT(fig, ax, self, None)
        self.replot(self.PACP)

        vmin, vmax = self._image_artist.get_array().min(), self._image_artist.get_array().max()

        # Create slider in the top-right corner
        ax_contrast = fig.add_axes([0.935, 0.105, 0.03, 0.8]) # (left, bottom, width, height)
        self._contrast_slider = RangeSlider(
            ax_contrast,
            "Contrast",
            valmin=vmin,
            valmax=vmax,
            valinit=(vmin, vmax),
            valfmt="%.0f",
            orientation="vertical"
        )

        # Update displayed contrast
        def update_contrast(values):
            self._image_artist.set_clim(*values)
            fig.canvas.draw_idle()

        self._contrast_slider.on_changed(update_contrast)

        fig.subplots_adjust(bottom=0.075)
        plt.show(block=block_plot)

    def replot(self, PACP, plot_outlines=True):
        t, z = PACP.t, PACP.z
        self._image_artist.set_array(self.plot_stacks[t, z])
        self._mask_artist.set_array(self._masks_stack[t, z])
        self._outline_artist.set_array(self._outlines_stack[t, z])
        self._outline_artist.set_visible(plot_outlines)
        self._z_title.set_text(f"z = {z + 1}")
        labs = self.ctattr.Labels[t][z]
        sy, sx = self._plot_args["mask_scale_yx"]

        for artist in self._pos_scatters + self._annotations:
            artist.remove()
        self._pos_scatters.clear()
        self._annotations.clear()

        show_centers, show_labels = self._plot_args["plot_centers"]
        if show_centers or show_labels:
            for lab in labs:
                cell = self._get_cell(lab)
                tid = cell.times.index(t)
                zz, x, y = cell.centers[tid]
                x = (x + 0.5) * sx - 0.5
                y = (y + 0.5) * sy - 0.5

                lab_to_display = lab
                if zz == z:
                    if show_centers:
                        sc = PACP.ax.scatter([x], [y], s=1.0, c="white")
                        self._pos_scatters.append(sc)
                    if show_labels:
                        # Check if cell is an immeadiate dauther and plot the corresponding label
                        for mitoev in self.mitotic_events:
                            for icell, mitocell in enumerate(mitoev[1:]):
                                if cell.label == mitocell[0]:
                                    if PACP.tg == mitoev[1]:
                                        mother = self._get_cell(
                                            label=mitoev[0][0]
                                        )
                                        lab_to_display = (
                                            mother.label + 0.1 + icell / 10
                                        )
                        anno = PACP.ax.annotate(
                            str(lab_to_display), xy=(x, y), c="white"
                        )
                        self._annotations.append(anno)

        for mitoev in self.mitotic_events:
            for ev in mitoev:
                if ev[0] in labs:
                    cell = self._get_cell(ev[0])
                    tid = cell.times.index(t)
                    zz, x, y = cell.centers[tid]
                    if zz == z:
                        x = (x + 0.5) * sx - 0.5
                        y = (y + 0.5) * sy - 0.5
                        if PACP.tg == ev[1]:
                            sc = PACP.ax.scatter([x], [y], s=5.0, c="red")
                            self._pos_scatters.append(sc)

        for apoev in self.apoptotic_events:
            if apoev[0] in labs:
                cell = self._get_cell(apoev[0])
                tid = cell.times.index(t)
                zz, x, y = cell.centers[tid]
                if zz == z:
                    x = (x + 0.5) * sx - 0.5
                    y = (y + 0.5) * sy - 0.5
                    sc = PACP.ax.scatter([x], [y], s=5.0, c="k")
                    self._pos_scatters.append(sc)

    def update_labels_batches(self):
        printfancy("substituting labels on non-loaded batches")
        if self.save_cells:
            expected_shape = (self.slices, *self.stack_dims)
            # Saving this batch can create substitutions for any later observation.
            _check_label_raster_shapes(
                self.path_to_save,
                (self.source_indices[t] for t in range(self.total_times)
                 if t >= self.batch_times_list_global[0] or len(self.label_correspondance_T_subs[t])),
                expected_shape,
            )
            self.update_labels()
            substitute_labels(
                0,
                self.total_times,
                self.path_to_save,
                self.label_correspondance_T_subs,
                self.source_indices,
                expected_shape=expected_shape,
            )
            self.label_correspondance_T_subs = List(
                [np.empty((0, 2), dtype="uint16") for t in range(self.total_times)]
            )
            printfancy("")
            printfancy("Error correction finished", clear_prev=2)

    def on_close_plot(self, event):
        self.update_labels_batches()
