import time
import warnings
from collections import deque
from copy import copy, deepcopy
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.lines import Line2D, lineStyles
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import Button, RangeSlider

from numba import njit, prange, typed
from numba.typed import List
from scipy.ndimage import zoom
from scipy.spatial import ConvexHull
from tifffile import imwrite

from .core.analysis.debris_removal import plot_cell_sizes, remove_small_cells
from .core.analysis.quantification import (correct_drift, extract_fluoro,
                                           get_intenity_profile,
                                           plot_channel_quantification_bar,
                                           plot_channel_quantification_hist,
                                           quantify_channels)
from .core.dataclasses import (MAX_CELL_LABEL, _require_label_capacity,
                               backup_CellTrack, cellSegTrack_info,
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
from .core.plot.plot_extraclasses import Slider_t_batch, Slider_z
from .core.plot.qt_platform import qt_platform
from .core.plot.plot_iters import plotRound
from .core.plot.plotting import (check_and_fill_plot_args,
                                 check_stacks_for_plotting, norm_stack_per_z)
from .core.segmentation.segmentation import (
    cell_segmentation2D_cellpose, cell_segmentation2D_stardist,
    cell_segmentation3D, check_and_fill_concatenation3D_args,
    check_segmentation_args, fill_segmentation_args)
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
                                     extract_total_times_from_files,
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
from .core.tools.cell_tools import (_predefine_jitcell_inputs,
                                    compute_movement_cell, create_cell,
                                    extract_jitcells_from_label_stack,
                                    find_t_discontinuities_jit,
                                    find_z_discontinuities_jit, update_cell,
                                    update_jitcell, update_jitcells)
from .core.tools.ct_tools import (_as_label_changes, check_and_override_args,
                                  compute_labels_stack, compute_point_stack,
                                  find_discontinuities_unique_labels_T)
from .core.tools.input_tools import (get_file_name, get_file_names,
                                     separate_times_hyperstack, tif_reader_5D)
from .core.tools.save_tools import (extract_integer_from_filename,
                                    load_CT_info, read_split_times,
                                    save_3Dstack, save_4Dstack,
                                    save_4Dstack_labels,read_split_vectors,
                                    save_cells_to_labels_stack, save_CT_info,
                                    substitute_labels)
from .core.tools.stack_tools import (construct_RGB, isotropize_hyperstack,
                                     isotropize_stack, isotropize_stackRGB)
from .core.tools.tools import (check_and_fill_error_correction_args,
                               check_or_create_dir, copytree, correct_path,
                               get_default_args, increase_outline_width,
                               increase_point_resolution, mask_from_outline,
                               printclear, printfancy, progressbar,
                               sort_point_sequence, fill_channels,
                               compute_distance_xyz_jit, compute_dists_jit,
                               compute_distance_xy_jit)

from .core.tracking.tracking import (check_tracking_args, fill_tracking_args,
                                     greedy_tracking, hungarian_tracking)
from .core.tracking.tracking_tools import (
    _extract_unique_labels_and_max_label_batch,
    _extract_unique_labels_per_time, _init_cell, _init_CT_cell_attributes,
    _order_labels_t, _reinit_update_CT_cell_attributes,
    _update_CT_cell_attributes, get_labels_centers,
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


class cellSegTrack(object):
    def __init__(
        self,
        pthtodata,
        pthtosave,
        segmentation_args=None,
        concatenation3D_args=None,
        tracking_args=None,
        error_correction_args=None,
        plot_args=None,
        batch_args=None,
        channels=None,
        save_cells=True,
    ):
        segmentation_args = segmentation_args or {}
        concatenation3D_args = concatenation3D_args or {}
        tracking_args = tracking_args or {}
        error_correction_args = error_correction_args or {}
        plot_args = plot_args or {}
        batch_args = batch_args or {}
        channels = channels or [0]
        
        print()
        print("###############           INIT ON BATCH MODE          ################")
        printfancy("")
        # Basic arguments

        self.save_cells = True
        self.channels = np.sort(channels)
        self.channels_order = np.array(channels)
        # Directory containing stakcs
        self.path_to_data = pthtodata

        # Directory in which to save results. If folder does not exist, it will be created on pthtosave
        self.path_to_save = pthtosave

        check_or_create_dir(self.path_to_data)
        check_or_create_dir(self.path_to_save)

        self.path_to_save = correct_path(self.path_to_save)
        self.path_to_backup = self.path_to_save + "backup"
        check_or_create_dir(self.path_to_backup)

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
        )
        
        # list of cells used by the pickers
        self.list_of_cells = []
        self.mito_cells = []

        # extra attributes
        self._min_outline_length = 50
        self._nearest_neighs = self._min_outline_length

    def init_from_args(
        self,
        segmentation_args,
        concatenation3D_args,
        tracking_args,
        error_correction_args,
        plot_args,
        batch_args,
    ):
        # check and fill segmentation arguments
        check_segmentation_args(
            segmentation_args,
            available_segmentation=[
                "cellpose2D",
                "cellpose3D",
                "stardist2D",
                "stardist3D",
            ],
        )
        self._seg_args, self._seg_method_args = fill_segmentation_args(
            segmentation_args
        )

        # check and fill tracking arguments
        check_tracking_args(tracking_args, available_tracking=["greedy", "hungarian"])
        self._track_args = fill_tracking_args(tracking_args)

        # check and fill error correction arguments
        self._err_corr_args = check_and_fill_error_correction_args(
            error_correction_args
        )

        self._batch_args = check_and_fill_batch_args(batch_args)

        # In batch mode, stacks are read during initialization
        # First and last time of the first batch
        self.total_times = extract_total_times_from_files(self.path_to_data, self._batch_args["name_format"], self._batch_args["extension"])
        
        if self._batch_args["extension"] in self.path_to_data:
            if self.total_times <= self._batch_args["batch_size"]:
                self.batch = False
            else:
                self.batch = True
        else:
            self.batch = True

        # Read the stacks
        self.hyperstack, self.metadata = read_split_times(
            self.path_to_data,
            range(0, 1),
            name_format=self._batch_args["name_format"],
            extension=self._batch_args["extension"],
            channels=self.channels,
        )
        
        self.slices = self.hyperstack.shape[1]
        self.stack_dims = np.shape(self.hyperstack)[3:]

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
            plot_args, (self.stack_dims[0], self.stack_dims[1]), self.channels_order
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

        self.CT_info = self.init_CT_info()

        # create list to store lists of [t,z] actions performed
        # This list is reseted after training
        self._tz_actions = []

    def init_CT_info(self):
        segargs = deepcopy(self._seg_args)
        segargs["model"] = None
        args = {
            "seg_args": segargs,
            "track_args": self._track_args,
            "conc3D_args": self._conc3D_args,
            "segment3D": self.segment3D,
        }

        mito_evs = [
            [list(mitocell) for mitocell in mitoev] for mitoev in self.mitotic_events
        ]
        apo_evs = [list(apoev) for apoev in self.apoptotic_events]
        CT_info = cellSegTrack_info(
            self.metadata["voxel_size"],
            self.total_times,
            self.slices,
            self.stack_dims,
            self._track_args["time_step"],
            apo_evs,
            mito_evs,
            list(self.blocked_cells),
            self.nactions,
            args,
        )
        return CT_info

    def store_CT_info(self):
        self.CT_info.voxel_size = self.metadata["voxel_size"]
        self.CT_info.times = self.total_times
        self.CT_info.slices = self.slices
        self.CT_info.stack_dims = self.stack_dims
        self.CT_info.time_step = self._track_args["time_step"]
        mito_evs = [
            [list(mitocell) for mitocell in mitoev] for mitoev in self.mitotic_events
        ]
        apo_evs = [list(apoev) for apoev in self.apoptotic_events]
        self.CT_info.apo_cells = apo_evs
        self.CT_info.mito_cells = mito_evs
        self.CT_info.blocked_cells = list(self.blocked_cells)
        self.CT_info.nactions = self.nactions

    def init_batch(self):
        files = get_file_names(self.path_to_save)
        files_to_remove = []
        for file in files:
            if ".npy" not in file:
                files_to_remove.append(file)
            else:
                if self._batch_args["name_format_save"].format("") not in file:
                    if file in files:
                        files_to_remove.append(file)

        for file in files_to_remove:
            files.remove(file)

        file_sort_idxs = []
        for file in files:
            file_code = file.split(".")[0]
            number_code = extract_integer_from_filename(
                file_code, self._batch_args["name_format_save"]
            )
            file_sort_idxs.append(int(number_code))
        file_sort_idxs = np.argsort(file_sort_idxs)
        files = [files[i] for i in file_sort_idxs]

        self.batch_files = files
        self.batch_size = self._batch_args["batch_size"]
        self.batch_overlap = self._batch_args["batch_overlap"]

        self.batch_rounds = np.int32(
            np.ceil((self.total_times) / (self.batch_size - self.batch_overlap))
        )
        if self.batch_size - self.batch_overlap == 1:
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
                self.batch_times_list_global,
                name_format=self._batch_args["name_format_save"],
                extension=".npy",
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
        if update_labels:
            self.update_labels()

        if batch_number is not None:
            if self.batch_number == batch_number:
                if not force:
                    return
            self.batch_number = batch_number

        else:
            self.batch_number = max(self.batch_number + batch_change, 0)
            self.batch_number = min(self.batch_number, self.batch_rounds - 1)

        printfancy()
        printfancy("setting batch to batch number {}".format(self.batch_number + 1))
        first = (self.batch_size * self.batch_number) - (
            self.batch_overlap * self.batch_number
        )
        last = first + self.batch_size
        last = min(last, self.total_times)

        times = [t for t in range(first, last)]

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
                self._batch_args,
            )

        # Reset label substitution for current batch
        for t in range(
            self.batch_times_list_global[0], self.batch_times_list_global[-1] + 1
        ):
            self.label_correspondance_T_subs[t] = np.empty((0, 2), dtype="uint16")

        self.hyperstack, self.metadata = read_split_times(
            self.path_to_data,
            self.batch_times_list_global,
            name_format=self._batch_args["name_format"],
            extension=self._batch_args["extension"],
            # channels=self.channels,
            channels=None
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
            self.metadata["voxel_size"],
        )

        t = self.times
        z = self.slices
        x, y = self._plot_args["plot_stack_dims"][0:2]

        self._masks_stack = np.zeros((t, z, x, y, 4), dtype="uint8")
        self._outlines_stack = np.zeros((t, z, x, y, 4), dtype="uint8")

    def init_batch_cells(self):
        labels = read_split_times(
            self.path_to_save,
            self.batch_times_list_global,
            name_format=self._batch_args["name_format_save"],
            extension=".npy",
        )

        self.jitcells = extract_jitcells_from_label_stack(labels)

        stack = self.hyperstack[
            :,
            :,
            self.channels_order[0],
            :,
            :,
        ]
        update_jitcells(
            self.jitcells,
            stack,
            self._seg_args["compute_center_method"],
        )
        self.jitcells_selected = self.jitcells

    def run(self):
        self.cell_segmentation()

        if self.total_times > 2:
            self.cell_tracking()
            
        printclear(3)
        print("###############           TRACKING FINISHED           ################")
        printfancy()

        self.CT_info = self.init_CT_info()

        self.load(load_ct_info=False)

    def load(self, load_ct_info=True, batch_args=None):
        print("###############        LOADING AND INITIALIZING       ################")
        printfancy()

        if load_ct_info:
            self.CT_info = load_CT_info(self.path_to_save)
            if len(self.CT_info.mito_cells) == 0:
                mito_evs = List([List([List([0, 0]), List([0, 0]), List([0, 0])])])
                _ = mito_evs.pop(0)
            else:
                mito_evs = List(
                    [
                        List([List(mitocell) for mitocell in mitoev])
                        for mitoev in self.CT_info.mito_cells
                    ]
                )
            if len(self.CT_info.apo_cells) == 0:
                apo_evs = List([List([0, 0])])
                apo_evs.pop(0)
            else:
                apo_evs = List([List(apoev) for apoev in self.CT_info.apo_cells])

            self.apoptotic_events = apo_evs
            self.mitotic_events = mito_evs
            if len(self.CT_info.blocked_cells) == 0:
                self.blocked_cells = List([0])
                _ = self.blocked_cells.pop(0)
            else:
                self.blocked_cells = List(self.CT_info.blocked_cells)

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


    def cell_segmentation(self):
        if self._seg_args["method"] is None:
            raise Exception("no segmentation method provided")

        print("###############          BEGIN SEGMENTATIONS          ################")
        printfancy("")
        printfancy("")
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
            self.hyperstack, self.metadata = read_split_times(
                self.path_to_data,
                range(t, t + 1),
                name_format=self._batch_args["name_format"],
                extension=self._batch_args["extension"],
                # channels=self.channels,
                channels=None,
            )

            pre_stack_seg = self.hyperstack[0]

            if self._seg_args["make_isotropic"][0]:
                iso_frac = self._seg_args["make_isotropic"][1]
                stack_seg, ori_idxs = isotropize_stackRGB(
                    pre_stack_seg,
                    self.metadata["voxel_size"],
                    isotropic_fraction=iso_frac,
                    return_original_idxs=True,
                )
            else:
                stack_seg = pre_stack_seg

            if "stardist" in self._seg_args["method"]:
                stack_seg = stack_seg[
                    :, self.channels_order[0] : self.channels_order[0] + 1, :, :
                ]
                seg_m_args = self._seg_method_args
            
            # In long movies, cells decrease significantly in size and the diameter argument
            # needs to be adjusted accordingly. This allows for a range of values to be used
            # without a major setback on the performance.
            if "cellpose" in self._seg_args["method"]:
                if hasattr(self._seg_method_args.get("diameter"), "__iter__"):
                    seg_m_args = deepcopy(self._seg_method_args)
                    if len(self._seg_method_args['diameter'])==self.total_times:
                        diam_range = self._seg_method_args['diameter']
                        seg_m_args['diameter'] = diam_range[t]
                    else:
                        diam_range = np.linspace(self._seg_method_args['diameter'][0], self._seg_method_args['diameter'][-1], self.total_times)
                        seg_m_args['diameter'] = np.rint(diam_range[t]).astype("int64")
                else:
                    seg_m_args = self._seg_method_args
                    
            outlines, masks, labels = cell_segmentation3D(
                stack_seg, self._seg_args, seg_m_args
            )

            if self._seg_args["make_isotropic"][0]:
                outlines = [outlines[i] for i in ori_idxs]
                masks = [masks[i] for i in ori_idxs]
                labels = [labels[i] for i in ori_idxs]

            if not self.segment3D:
                stack = self.hyperstack[0, :, self.channels_order[0], :, :]
                # outlines and masks are modified in place
                if self._conc3D_args["do_3Dconcatenation"]:
                    labels = concatenate_to_3D(
                        stack,
                        outlines,
                        masks,
                        self._conc3D_args,
                        self.metadata["voxel_size"],
                    )
                else:
                    labels = dont_concatenate_to_3D(outlines)

            Outlines.append(outlines)
            Masks.append(masks)
            Labels.append(labels)

            TLabels, TOutlines, TMasks, TCenters = get_labels_centers(
                self.hyperstack[
                    :,
                    :,
                    self.channels_order[0],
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

            save_cells_to_labels_stack(
                self.jitcells,
                self.CT_info,
                List([t]),
                path=self.path_to_save,
                filename=t,
                name_format=self._batch_args["name_format_save"],
                split_times=False,
                save_info=False,
            )

            # Initialize cells with this
            if not self.segment3D:
                printclear(n=4)

        if not self.segment3D:
            printclear(n=1)
        
        print("###############      ALL SEGMENTATIONS COMPLEATED     ################")
        printfancy("")

    def cell_tracking(self):
        printfancy("computing tracking...")
        files = get_file_names(self.path_to_save)
        files_to_remove = []
        for file in files:
            if ".npy" not in file:
                files_to_remove.append(file)
            else:
                if self._batch_args["name_format_save"].format("") not in file:
                    if file in files:
                        files_to_remove.append(file)

        for file in files_to_remove:
            files.remove(file)

        file_sort_idxs = []
        for file in files:
            file_code = file.split(".")[0]
            number_code = extract_integer_from_filename(
                file_code, self._batch_args["name_format_save"]
            )
            file_sort_idxs.append(int(number_code))
        file_sort_idxs = np.argsort(file_sort_idxs)
        files = [files[i] for i in file_sort_idxs]

        totalsize = len(files)
        bsize = 2
        boverlap = 1
        rounds = np.int32(np.ceil((totalsize) / (bsize - boverlap)))
        maxlab = 0
        label_correspondance_T = []
        printfancy("")
        for bnumber in range(rounds):
            first = (bsize * bnumber) - (boverlap * bnumber)
            last = first + bsize
            last = min(last, totalsize)

            printfancy(
                "######   CURRENT TIME = (%d - %d)/%d   ######"
                % (first + 1, last, self.total_times)
            )
            times = range(first, last)
            if len(times) <= boverlap:
                continue

            if bnumber == 0:
                labels = read_split_times(
                    self.path_to_save,
                    times,
                    name_format=self._batch_args["name_format_save"],
                    extension=".npy",
                )
                label_correspondance_T.append(_as_label_changes([]))
            else:
                # Carry the tracked overlap forward while leaving the saved rasters intact.
                labels[0] = labels[1]
                labels[1] = read_split_times(
                    self.path_to_save,
                    times[-1:],
                    name_format=self._batch_args["name_format_save"],
                    extension=".npy",
                )[0]

            IMGS, metadata = read_split_times(
                self.path_to_data,
                times,
                name_format=self._batch_args["name_format"],
                extension=self._batch_args["extension"],
            )

            Labels, Outlines, Masks = prepare_labels_stack_for_tracking(labels)
            TLabels, TOutlines, TMasks, TCenters = get_labels_centers(
                IMGS[:, :, self.channels_order[0], :, :], Labels, Outlines, Masks
            )

            if self._track_args["method"] == "greedy":
                FinalLabels, _label_correspondance = greedy_tracking(
                    TLabels,
                    TCenters,
                    metadata["voxel_size"],
                    self._track_args,
                    lab_max=maxlab,
                )
            elif self._track_args["method"] == "hungarian":
                FinalLabels, _label_correspondance = hungarian_tracking(
                    TLabels,
                    TCenters,
                    TOutlines,
                    TMasks,
                    metadata["voxel_size"],
                    self._track_args,
                    lab_max=maxlab,
                )

            label_changes = _as_label_changes([
                [source, target] for source, target in _label_correspondance[1]
                if source != target
            ])
            if len(label_changes):
                labels[1] = replace_labels_t(labels[1], label_changes)
            label_correspondance_T.append(label_changes)
            for labels_t in FinalLabels:
                maxlab = max(maxlab, max(labels_t, default=0))
            printclear(1)

        substitute_labels(
            0, len(label_correspondance_T), self.path_to_save, label_correspondance_T,
            self._batch_args,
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
            stack = self.hyperstack[
                :,
                :,
                self.channels_order[0],
                :,
                :,
            ]
            update_jitcells(
                self.jitcells,
                stack,
                self._seg_args["compute_center_method"],
            )
            self.jitcells.append(jitcell)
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

        ### TO BE RMEOVED ###
        discs = find_discontinuities_unique_labels_T(
            self.unique_labels_T, self.max_label
        )

    def update_labels(self, backup=True):
        if backup:
            copytree(self.path_to_save, self.path_to_backup, copy_dirs=False)

        self.update_label_pre()

        self.store_CT_info()
        save_CT_info(self.CT_info, self.path_to_save)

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

        ### TO BE REMOVED ###
        discs = find_discontinuities_unique_labels_T(
            self.unique_labels_T, self.max_label
        )
        #####################

        # Once unique labels are updated, we can safely run label ordering
        # if there are cells, continue
        if self.jitcells:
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

            ### UPDATE MITOTIC AND APOPTOTIC EVENTS ###
            _update_mito_apo_events(
                self.apoptotic_events,
                self.mitotic_events,
                self.new_label_correspondance_T,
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
                self.CT_info,
                self.batch_times_list_global,
                path=self.path_to_save,
                filename=None,
                split_times=True,
                name_format=self._batch_args["name_format_save"],
                save_info=False,
            )

        self.jitcells_selected = self.jitcells

        self.update_label_attributes()

        compute_point_stack(
            self._masks_stack,
            self.jitcells_selected,
            List(range(self.times)),
            self.unique_labels_batch,
            self._plot_args["dim_change"],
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
            self._plot_args["dim_change"],
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=1,
            mode="outlines",
            min_length=self._plot_args["min_outline_length"],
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
            self._plot_args["dim_change"],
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
            self._plot_args["dim_change"],
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            labels=labs,
            alpha=1,
            mode="outlines",
            min_length=self._plot_args["min_outline_length"],
        )

        self.nactions += 1

    def unblock_cells(self):
        del self.blocked_cells[:]

    def append_cell_from_outlines_t(self, outlines, zs, t, sort=False):
        """
        Append a new cell to self.jitcells based on outlines at a specific time and and a reange of slices.

        Parameters
        ----------
        outlines : List
            List of outlines representing the cell contours at different slices.
        zs : int
            List of slices.
        t : int
            Time index.
        sort : bool, optional
            Whether to sort the points in the outlines, by default True.

        Returns
        -------
        None
            The function appends a new cell to the list of cells in place.
        """

        # sort if necessary the outlines
        if sort:
            new_outlines = []
            for outline in outlines:
                if hasattr(self, "PACP"):
                    new_outline_sorted, _ = sort_point_sequence(
                        outline, self._nearest_neighs, self.PACP.visualization
                    )
                else:
                    new_outline_sorted, _ = sort_point_sequence(
                        outline, self._nearest_neighs
                    )
                if new_outline_sorted is None:
                    return
                else:
                    new_outlines.append(new_outline_sorted)
        else:
            new_outlines = outlines

        # increase resolution and create masks
        final_outlines = []
        masks = []
        for new_outline_sorted in new_outlines:
            new_outline_sorted_highres = increase_point_resolution(
                new_outline_sorted, self._min_outline_length
            )
            final_outlines.append(new_outline_sorted_highres)
            masks.append(mask_from_outline(new_outline_sorted_highres))

        new_label = _require_label_capacity(self._manual_max_label(), 1)
        self.update_label_attributes()

        # create cell
        new_cell = create_cell(
            new_label,
            [zs],
            [t],
            [final_outlines],
            [masks],
            self.hyperstack[
                :,
                :,
                self.channels_order[0],
                :,
                :,
            ],
        )
        # update max label to new value
        self.max_label = new_label
        new_jitcell = construct_jitCell_from_Cell(new_cell)
        stack = self.hyperstack[
            :,
            :,
            self.channels_order[0],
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

    def append_cell_from_outlines(self, outlines, zs, ts, sort=False):
        """
        Append a new cell to self.jitcells based on outlines at a range of times and slices.

        Parameters
        ----------
        outlines : List
            List of Lists of outlines representing the cell contours.
        zs : List
            List of Lists of slices.
        t : List
            List of times.
        sort : bool, optional
            Whether to sort the points in the outlines, by default True.

        Returns
        -------
        None
            The function appends a new cell to the list of cells in place.
        """

        # sort if necessary the outlines
        if sort:
            new_outlines = []
            for t in range(len(outlines)):
                new_outlines.append([])
                for outline in outlines[t]:
                    new_outline_sorted, _ = sort_point_sequence(
                        outline, self._nearest_neighs, self.PACP.visualization
                    )
                    if new_outline_sorted is None:
                        return
                    else:
                        new_outlines[-1].append(new_outline_sorted)
        else:
            new_outlines = outlines

        # increase resolution and create masks
        final_outlines = []
        masks = []
        for t in range(len(new_outlines)):
            final_outlines.append([])
            masks.append([])
            for new_outline_sorted in new_outlines[t]:
                new_outline_sorted_highres = increase_point_resolution(
                    new_outline_sorted, self._min_outline_length
                )
                final_outlines[-1].append(new_outline_sorted_highres)
                masks[-1].append(mask_from_outline(new_outline_sorted_highres))

        new_label = _require_label_capacity(self._manual_max_label(), 1)
        self._get_max_label()

        # create cell
        new_cell = create_cell(
            new_label,
            zs,
            ts,
            final_outlines,
            masks,
            self.hyperstack[
                :,
                :,
                self.channels_order[0],
                :,
                :,
            ],
        )

        # update max label to new value
        self.max_label = new_label
        new_jitcell = construct_jitCell_from_Cell(new_cell)
        stack = self.hyperstack[
            :,
            :,
            self.channels_order[0],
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
        new_label = _require_label_capacity(self._manual_max_label(), 1)
        self.update_label_attributes()
        cell.label = new_label
        self.max_label = new_label

        jitcellslen = len(self.jitcells_selected)
        self.jitcells.append(cell)

        # If len is still the same, add the cell because jitcells is not a copy of the selection
        if jitcellslen == len(self.jitcells_selected):
            self.jitcells_selected.append(self.jitcells[-1])

    def cut_cell_in_midz(self, lab, tid=0):
        cell = self._get_cell(lab)
        zplanes_ids = [i for i in range(len(cell.zs[tid]))]
        mid_plane = np.rint(len(zplanes_ids) / 2).astype("int64")
        ids1 = [i for i in range(mid_plane)]
        ids2 = [i for i in range(mid_plane, len(zplanes_ids))]
        zs1 = [cell.zs[tid][i] for i in ids1]
        zs2 = [cell.zs[tid][i] for i in ids2]
        outlines1 = [cell.outlines[tid][i] for i in ids1]
        outlines2 = [cell.outlines[tid][i] for i in ids2]

        max_label = max(int(self.max_label), self._manual_max_label())
        reserved = _require_label_capacity(max_label, 1)
        # An empty first half does not contribute to the maximum before the second append.
        count = 1 + bool(zs1)
        if reserved + count > MAX_CELL_LABEL:
            remaining_max = self._max_label_after_removals([lab], max_label)
            _require_label_capacity(remaining_max, count)

        self.max_label = max_label
        self._del_cell(cell.label)
        self.update_label_attributes()
        self.append_cell_from_outlines_t(outlines1, zs1, cell.times[tid])
        self.append_cell_from_outlines_t(outlines2, zs2, cell.times[tid])
        self.update_label_attributes()

    def add_cell(self, PACP):
        if self._err_corr_args["line_builder_mode"] == "points":
            lines = []
            for t in range(self.times):
                lines.append([])
                for z in range(self.slices):
                    (line,) = self.PACP.ax_sel.plot(
                        [], [], linestyle="none", marker="o", color="r", markersize=2
                    )
                    lines[-1].append(line)

            PACP.linebuilder = LineBuilder_points(lines, PACP.z, PACP.t)
        else:
            PACP.linebuilder = LineBuilder_lasso(
                self.PACP.ax_sel, PACP.z, PACP.t, self.slices, self.times
            )

    def complete_add_cell(self, PACP):
        new_outlines = []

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
                new_outlines.append([])
                for zid, z in enumerate(zs[t]):
                    if len(PACP.linebuilder.xss[t][z]) < 3:
                        printfancy(
                            "ERROR: some of the drawn outlines have too few points (< 3)"
                        )
                        return
                    new_outline = np.dstack(
                        (PACP.linebuilder.xss[t][z], PACP.linebuilder.yss[t][z])
                    )[0]
                    new_outline = np.rint(
                        new_outline / self._plot_args["dim_change"]
                    ).astype("uint16")
                    if np.max(new_outline) > self.stack_dims[0]:
                        printfancy("ERROR: drawing out of image")
                        return

                    new_outlines[-1].append(new_outline)

                if len(new_outlines[-1]) == 0:
                    new_outlines.pop(-1)

        elif self._err_corr_args["line_builder_mode"] == "lasso":
            zs = []
            for t in range(self.times):
                outlines_length = [len(out) for out in PACP.linebuilder.outlines[t]]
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
                new_outlines.append([])
                for zid, z in enumerate(zs[t]):
                    if len(PACP.linebuilder.outlines[t][z]) < 3:
                        printfancy(
                            "ERROR: some of the drawn outlines have too few points (< 3)"
                        )
                        return
                    new_outline = np.floor(
                        PACP.linebuilder.outlines[t][z] / self._plot_args["dim_change"]
                    )
                    new_outline = new_outline.astype("uint16")

                    new_outlines[-1].append(new_outline)

                if len(new_outlines[-1]) == 0:
                    new_outlines.pop(-1)

        zs = [_zs for _zs in zs if len(_zs) != 0]
        self.append_cell_from_outlines(new_outlines, zs, ts)
        self.update_label_attributes()

        compute_point_stack(
            self._masks_stack,
            self.jitcells_selected,
            List(ts),
            self.unique_labels,
            self._plot_args["dim_change"],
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
            self._plot_args["dim_change"],
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=1,
            labels=[self.jitcells_selected[-1].label],
            mode="outlines",
            min_length=self._plot_args["min_outline_length"],
        )

        self.nactions += 1
        self._tz_actions.append([PACP.t, PACP.z])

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
            if remaining_times:
                remaining_times.sort()
                fragments += sum(b - a > 1 for a, b in zip(remaining_times, remaining_times[1:]))
            else:
                removed.append(lab)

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
            self.channels_order[0],
            :,
            :,
        ]

        compute_point_stack(
            self._masks_stack,
            self.jitcells_selected,
            List(np.unique(Ts).astype("int64")),
            self.unique_labels_batch,
            self._plot_args["dim_change"],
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
            self._plot_args["dim_change"],
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            labels=cells,
            mode="outlines",
            rem=True,
            min_length=self._plot_args["min_outline_length"],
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
            new_labs.append(lab)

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

            new_maxlabel, new_cells = find_t_discontinuities_jit(
                cell,
                stack,
                self.max_label,
                self._seg_args["compute_center_method"],
            )

            update_jitcell(cell, stack, self._seg_args["compute_center_method"])
            if new_maxlabel is not None:
                self.max_label = new_maxlabel
                previous_label = cell.label
                for new_jitcell in new_cells:
                    new_labs.append(new_jitcell.label)
                    # Apply successive time boundaries so events follow their fragment.
                    lab_change = _as_label_changes([[previous_label, new_jitcell.label]])
                    first_time = self.batch_times_list_global[new_jitcell.times[0]]
                    update_apo_cells(
                        self.apoptotic_events, first_time, lab_change
                    )
                    update_mito_cells(
                        self.mitotic_events, first_time, lab_change
                    )
                    previous_label = new_jitcell.label

                    jitcellslen = len(self.jitcells_selected)
                    self.jitcells.append(new_jitcell)
                    if jitcellslen == len(self.jitcells_selected):
                        self.jitcells_selected.append(self.jitcells[-1])

                # As with a single split, future batches and blocking follow the tail.
                lab_change = _as_label_changes([[cell.label, new_cells[-1].label]])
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
            self._plot_args["dim_change"],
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
            self._plot_args["dim_change"],
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            labels=new_labs,
            alpha=1,
            mode="outlines",
            min_length=self._plot_args["min_outline_length"],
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
            self._plot_args["dim_change"],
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
            self._plot_args["dim_change"],
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            labels=cells,
            mode="outlines",
            rem=True,
            min_length=self._plot_args["min_outline_length"],
        )

        # Pre compute max label in the whole time-series
        self.update_label_attributes()

        for lab in cells:
            cell = self._get_cell(lab)
            for t in self.batch_times_list:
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
            self._del_cell(lab)

        self.update_label_attributes()

    def join_cells(self, PACP):
        """Join selected cells. Only works for cells (> 1) on 1 plane and time

        If selected cells appear in more planes and/or times, they are separated.
        Cell sections prior to selected time maintain the label.
        Cell sections subsequent to the selected time or z are assigned a new label

        Parameters
        ----------
        PACP : PlotActionCT
            selected cells are stored in PACP.list_of_cells
        """

        # get labels, planes and times.
        # times and zs should be equal for both cells
        labels, Zs, Ts = list(zip(*PACP.list_of_cells))

        # sort by label
        sortids = np.argsort(np.asarray(labels))
        labels = np.array(labels)[sortids]
        Zs = np.array(Zs)[sortids]

        # check whether all selected cells are on same z and t
        if len(np.unique(Ts)) != 1:
            return
        if len(np.unique(Zs)) != 1:
            return

        t = Ts[0]
        z = Zs[1]

        # extract labels from cells to be sure we can access the cells selected
        cells = [self._get_cell(label=lab) for lab in labels]

        # select the first cell as the base cell
        cell = cells[0]
        tid = cell.times.index(t)
        zid = cell.zs[tid].index(z)
        pre_outline = copy(cells[0].outlines[tid][zid])

        # for each of the other cells, concatenate the outlines
        for i, cell in enumerate(cells[1:]):
            j = i + 1
            tid = cell.times.index(t)
            zid = cell.zs[tid].index(z)
            pre_outline = np.concatenate((pre_outline, cell.outlines[tid][zid]), axis=0)

        # delete all selected cells at z and t
        self.delete_cell(PACP, count_action=False, joining=True)

        self.nactions += 1
        self._tz_actions.append([t, z])

        # create the combined outline using the concatenation of outlines
        hull = ConvexHull(pre_outline)
        outline = pre_outline[hull.vertices]

        # create a new cell from the outline
        self.append_cell_from_outlines_t([outline], [z], t, sort=False)

        # update attributes
        self.update_label_attributes()

        # replot every cell but only on time t
        compute_point_stack(
            self._masks_stack,
            self.jitcells_selected,
            List([t]),
            self.unique_labels,
            self._plot_args["dim_change"],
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
            self._plot_args["dim_change"],
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=1,
            mode="outlines",
            min_length=self._plot_args["min_outline_length"],
        )

    def combine_cells_z(self, PACP):
        """Combine cells over z

        Cells are combined to the cell with the lower label.
        Cells must be consecutive in z but not overlap neither in z nor time

        Parameters
        ----------
        PACP : PlotActionCT
            selected cells are stored in PACP.list_of_cells
        """

        # check if there are 2 or more cells selected
        if len(PACP.list_of_cells) < 2:
            return

        # extract selected labels and sort them
        cells = [x[0] for x in PACP.list_of_cells]
        cells.sort()

        # time of action of the current time on the GUI
        t = PACP.t

        donors = [self._get_cell(lab) for lab in cells[1:]]
        removed = sum(not any(time != t and len(zs) for time, zs in zip(cell.times, cell.zs))
                      for cell in donors)
        if removed:
            max_label = max(int(self.max_label), self._manual_max_label())
            _require_label_capacity(max_label, removed)
            self.max_label = max_label

        self.nactions += 1

        # cell with the smallest label is used
        cell1 = self._get_cell(cells[0])
        tid_cell1 = cell1.times.index(t)
        for cell2 in donors:
            tid_cell2 = cell2.times.index(t)
            zs_cell2 = cell2.zs[tid_cell2]

            outlines_cell2 = cell2.outlines[tid_cell2]
            masks_cell2 = cell2.masks[tid_cell2]
            stack = self.hyperstack[
                :,
                :,
                self.channels_order[0],
                :,
                :,
            ]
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

        self.update_label_attributes()

        compute_point_stack(
            self._masks_stack,
            self.jitcells_selected,
            List([PACP.t]),
            self.unique_labels,
            self._plot_args["dim_change"],
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=0,
            mode="masks",
        )
        compute_point_stack(
            self._outlines_stack,
            self.jitcells_selected,
            List([PACP.t]),
            self.unique_labels,
            self._plot_args["dim_change"],
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=1,
            mode="outlines",
            min_length=self._plot_args["min_outline_length"],
        )

    def combine_cells_t(self):
        # 2 cells selected
        if len(self.list_of_cells) < 2:
            return
        cells = [x[0] for x in self.list_of_cells]
        Ts = [x[2] for x in self.list_of_cells]

        # check if each cell is selected on a different time
        if len(np.unique(Ts)) != len(Ts):
            return

        # sort cells according to time
        t_idxs = np.argsort(Ts)
        cells = np.array(cells)[t_idxs]
        Ts = np.array(Ts)[t_idxs]

        while len(cells) > 1:
            cell_pair = cells[0:2]
            maxlab = max(cell_pair)
            minlab = min(cell_pair)

            cellmax = self._get_cell(maxlab)
            cellmin = self._get_cell(minlab)

            # check time overlap
            if any(i in cellmax.times for i in cellmin.times):
                printfancy("ERROR: cells overlap in time")

                self.update_label_attributes()
                compute_point_stack(
                    self._masks_stack,
                    self.jitcells_selected,
                    List(Ts),
                    self.unique_labels_batch,
                    self._plot_args["dim_change"],
                    self._plot_args["labels_colors"],
                    blocked_cells=self.blocked_cells,
                    alpha=0,
                    mode="masks",
                )
                compute_point_stack(
                    self._outlines_stack,
                    self.jitcells_selected,
                    List(Ts),
                    self.unique_labels_batch,
                    self._plot_args["dim_change"],
                    self._plot_args["labels_colors"],
                    blocked_cells=self.blocked_cells,
                    alpha=1,
                    mode="outlines",
                    min_length=self._plot_args["min_outline_length"],
                )

                return

            if cellmax.times[0] > cellmin.times[-1]:
                cell1 = cellmin
                cell2 = cellmax
            else:
                cell2 = cellmin
                cell1 = cellmax

            if cell2.times[0] - cell1.times[-1] != 1:
                printfancy("ERROR: cells not in consecutive times")
                self.update_label_attributes()
                compute_point_stack(
                    self._masks_stack,
                    self.jitcells_selected,
                    List(Ts),
                    self.unique_labels_batch,
                    self._plot_args["dim_change"],
                    self._plot_args["labels_colors"],
                    blocked_cells=self.blocked_cells,
                    alpha=0,
                    mode="masks",
                )
                compute_point_stack(
                    self._outlines_stack,
                    self.jitcells_selected,
                    List(Ts),
                    self.unique_labels_batch,
                    self._plot_args["dim_change"],
                    self._plot_args["labels_colors"],
                    blocked_cells=self.blocked_cells,
                    alpha=1,
                    mode="outlines",
                    min_length=self._plot_args["min_outline_length"],
                )

                return

            for tid, t in enumerate(cell2.times):
                cell1.times.append(t)
                cell1.zs.append(cell2.zs[tid])
                cell1.outlines.append(cell2.outlines[tid])
                cell1.masks.append(cell2.masks[tid])

            stack = self.hyperstack[
                :,
                :,
                self.channels_order[0],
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

            cells = [cell for cell in cells if cell != cell2.label]

        self.update_label_attributes()
        # self.jitcells_selected = self.jitcells
        compute_point_stack(
            self._masks_stack,
            self.jitcells_selected,
            List(range(min(Ts), self.times)),
            self.unique_labels_batch,
            self._plot_args["dim_change"],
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
            self._plot_args["dim_change"],
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=1,
            mode="outlines",
            min_length=self._plot_args["min_outline_length"],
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
            self.channels_order[0],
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
            self._plot_args["dim_change"],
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
            self._plot_args["dim_change"],
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=1,
            mode="outlines",
            min_length=self._plot_args["min_outline_length"],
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
            self._plot_args["dim_change"],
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
            self._plot_args["dim_change"],
            self._plot_args["labels_colors"],
            blocked_cells=self.blocked_cells,
            alpha=1,
            mode="outlines",
            min_length=self._plot_args["min_outline_length"],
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

    def plot_axis(self, _ax, img, z, t):
        im = _ax.imshow(img, vmin=0, vmax=255)
        im_masks = _ax.imshow(self._masks_stack[t][z])
        im_outlines = _ax.imshow(self._outlines_stack[t][z])
        self._imshows.append(im)
        self._imshows_masks.append(im_masks)
        self._imshows_outlines.append(im_outlines)

        title = _ax.set_title("z = %d" % (z + 1))
        self._titles.append(title)
        _ = _ax.axis(False)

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
        self._plot_args = check_and_fill_plot_args(plot_args, self.hyperstack.shape[3:], self.channels_order)
        self._plot_args["plot_masks"] = True

        self.plot_stacks = check_stacks_for_plotting(
            None,
            self.hyperstack,
            self._plot_args,
            self.times,
            self.slices,
            self.metadata["voxel_size"],
        )

        t = self.times
        z = self.slices
        x, y = self._plot_args["plot_stack_dims"][0:2]

        self._masks_stack = np.zeros((t, z, x, y, 4), dtype="uint8")
        self._outlines_stack = np.zeros((t, z, x, y, 4), dtype="uint8")

        if update_labels:
            self.update_labels()

        self._imshows = []
        self._imshows_masks = []
        self._imshows_outlines = []
        self._titles = []
        self._pos_scatters = []
        self._annotations = []
        self.list_of_cellsm = []

        counter = plotRound(
            layout=self._plot_args["plot_layout"],
            totalsize=self.slices,
            overlap=self._plot_args["plot_overlap"],
            round=0,
        )
        with qt_platform():
            fig, ax = plt.subplots(counter.layout[0], counter.layout[1], figsize=(10, 10))
        fig.canvas.mpl_connect("close_event", self.on_close_plot)

        if not hasattr(ax, "__iter__"):
            ax = np.array([ax])
        ax = ax.flatten()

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
            valinit=(1, 1),
            valstep=1,
            valfmt=valfmt,
            track_color=[0.8, 0.8, 0, 0.5],
            facecolor=[0.8, 0.8, 0, 1.0],
        )
        self._time_slider = time_slider

        # Make a horizontal slider to control the zs.
        axslide = fig.add_axes([0.10, 0.04, 0.75, 0.03])
        sliderstr = "/%d" % (self.slices)

        groupsize = len(ax)
        max_round = max(
            0, int(np.ceil((self.slices - groupsize) / (groupsize - counter.overlap)))
        )
        if len(ax) > 1:
            zslide_val_fmt = "(%d-%d)" + sliderstr
        else:
            zslide_val_fmt = "%d" + sliderstr
        z_slider = Slider_z(
            ax=axslide,
            label="z slice",
            initcolor="r",
            valmin=0,
            valmax=max_round,
            valinit=0,
            valstep=1,
            valfmt=zslide_val_fmt,
            counter=counter,
            track_color=[0, 0.7, 0, 0.5],
            facecolor=[0, 0.7, 0, 1.0],
        )
        self._z_slider = z_slider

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
        self.PACP.zs = np.zeros_like(ax)
        zidxs = np.unravel_index(range(counter.groupsize), counter.layout)
        t = 0

        imgs = self.plot_stacks[t]

        # Plot all our Zs in the corresponding round
        for z, id, _round in counter:
            # select current z plane
            ax[id].axis(False)
            _ = ax[id].set_xticks([])
            _ = ax[id].set_yticks([])
            if z == None:
                pass
            else:
                img = imgs[z, :, :]
                self.PACP.zs[id] = z
                self.plot_axis(ax[id], img, z, t)
                labs = self.ctattr.Labels[t][z]

                for lab in labs:
                    cell = self._get_cell(lab)
                    tid = cell.times.index(t)
                    zz, ys, xs = cell.centers[tid]
                    xs = round(xs * self._plot_args["dim_change"])
                    ys = round(ys * self._plot_args["dim_change"])
                    if zz == z:
                        if self._plot_args["plot_centers"][0]:
                            pos = ax[id].scatter([ys], [xs], s=1.0, c="white")
                            self._pos_scatters.append(pos)
                        if self._plot_args["plot_centers"][1]:
                            ano = ax[id].annotate(str(lab), xy=(ys, xs), c="white")
                            self._annotations.append(ano)

        # --- Contrast slider ---

        # Get the background image artists
        images = [a.images[0] for a in ax if a.images]

        # Determine intensity range
        vmin = min(np.nanmin(im.get_array()) for im in images)
        vmax = max(np.nanmax(im.get_array()) for im in images)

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
            for im in images:
                im.set_clim(*values)
            fig.canvas.draw_idle()

        self._contrast_slider.on_changed(update_contrast)

        plt.subplots_adjust(bottom=0.075)
        plt.show(block=block_plot)

    def replot_axis(self, img, z, t, imid, plot_outlines=True):
        self._imshows[imid].set_array(img)
        self._imshows_masks[imid].set_array(self._masks_stack[t][z])
        if plot_outlines:
            self._imshows_outlines[imid].set_array(self._outlines_stack[t][z])
        else:
            self._imshows_outlines[imid].set_array(
                np.zeros_like(self._outlines_stack[t][z])
            )
        self._titles[imid].set_text("z = %d" % (z + 1))

    def replot(self, PACP, plot_outlines=True):
        t = PACP.t
        counter = plotRound(
            layout=self._plot_args["plot_layout"],
            totalsize=self.slices,
            overlap=self._plot_args["plot_overlap"],
            round=PACP.cr,
        )
        zidxs = np.unravel_index(range(counter.groupsize), counter.layout)
        imgs = self.plot_stacks[t]
        # Plot all our Zs in the corresponding round
        for sc in self._pos_scatters:
            sc.remove()
        for ano in self._annotations:
            ano.remove()
        del self._pos_scatters[:]
        del self._annotations[:]
        for z, id, r in counter:
            # select current z plane
            if z == None:
                img = np.zeros(self._plot_args["plot_stack_dims"])
                self._imshows[id].set_array(img)
                self._imshows_masks[id].set_array(img)
                self._imshows_outlines[id].set_array(img)
                self._titles[id].set_text("")
            else:
                img = imgs[z]
                PACP.zs[id] = z
                labs = self.ctattr.Labels[t][z]
                self.replot_axis(img, z, t, id, plot_outlines=plot_outlines)

                if self._plot_args["plot_centers"][0]:
                    for lab in labs:
                        cell = self._get_cell(lab)
                        tid = cell.times.index(t)
                        zz, ys, xs = cell.centers[tid]
                        xs = round(xs * self._plot_args["dim_change"])
                        ys = round(ys * self._plot_args["dim_change"])

                        lab_to_display = lab
                        if zz == z:
                            sc = PACP.ax[id].scatter([ys], [xs], s=1.0, c="white")
                            self._pos_scatters.append(sc)

                            if self._plot_args["plot_centers"][1]:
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
                                anno = PACP.ax[id].annotate(
                                    str(lab_to_display), xy=(ys, xs), c="white"
                                )
                                self._annotations.append(anno)

                for mitoev in self.mitotic_events:
                    for ev in mitoev:
                        if ev[0] in labs:
                            cell = self._get_cell(ev[0])
                            tid = cell.times.index(t)
                            zz, ys, xs = cell.centers[tid]
                            if zz == z:
                                xs = round(xs * self._plot_args["dim_change"])
                                ys = round(ys * self._plot_args["dim_change"])
                                if PACP.tg == ev[1]:
                                    sc = PACP.ax[id].scatter([ys], [xs], s=5.0, c="red")
                                    self._pos_scatters.append(sc)

                for apoev in self.apoptotic_events:
                    if apoev[0] in labs:
                        cell = self._get_cell(apoev[0])
                        tid = cell.times.index(t)
                        zz, ys, xs = cell.centers[tid]
                        if zz == z:
                            xs = round(xs * self._plot_args["dim_change"])
                            ys = round(ys * self._plot_args["dim_change"])
                            sc = PACP.ax[id].scatter([ys], [xs], s=5.0, c="k")
                            self._pos_scatters.append(sc)

        plt.subplots_adjust(bottom=0.075)

    def update_labels_batches(self):
        printfancy("substituting labels on non-loaded batches")
        if self.save_cells:
            self.update_labels()
            substitute_labels(
                0,
                self.total_times,
                self.path_to_save,
                self.label_correspondance_T_subs,
                self._batch_args,
            )
            self.label_correspondance_T_subs = List(
                [np.empty((0, 2), dtype="uint16") for t in range(self.total_times)]
            )
            printfancy("")
            printfancy("Error correction finished", clear_prev=2)

    def on_close_plot(self, event):
        self.update_labels_batches()
