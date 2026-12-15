import gc
import time
from copy import copy

import matplotlib as mtp
import numpy as np
from numba import typeof
from numba.typed import List

from ..dataclasses import construct_Cell_from_jitCell
from ..tools.ct_tools import (_SPATIAL_MERGE_GAP, _validate_spatial_merge,
                              get_cell_color, set_cell_color)
from ..tools.save_tools import save_cells_to_labels_stack
from ..tools.tools import printfancy
from .napari_tools import get_whole_lineage
from .qt_platform import qt_platform
from .GUI.pickers import (CellPicker, CellPicker_CM, CellPicker_CP,
                      SubplotPicker_add)
from .GUI.scroll_handling import SmoothWheelMotor, RegularWheelMotor
from .plotting import get_dif_nested_list, pixel_index


def get_axis_PACP(PACP, event):
    for id, ax in enumerate(PACP.ax):
        if event.inaxes == ax:
            PACP.current_subplot = id
            PACP.ax_sel = ax
            PACP.z = PACP.zs[id]
            return True
        else:
            return False


def get_point_PACP(native_yx, display_yx, event):
    x, y = event.xdata, event.ydata
    if x is None or y is None or not np.isfinite(x) or not np.isfinite(y):
        return None

    dy, dx = display_yx
    if not (-0.5 <= x < dx - 0.5 and -0.5 <= y < dy - 0.5):
        return None

    # Pick the same discrete display sample that the overlay paints.
    col = pixel_index(float(x), 1, 1)
    row = pixel_index(float(y), 1, 1)
    ny, nx = native_yx
    return pixel_index(col, nx, dx), pixel_index(row, ny, dy)


def get_cell_PACP(PACP, event, block=True):
    picked_point = get_point_PACP(PACP._native_yx, PACP._plot_stack.shape[2:4], event)
    if picked_point is None:
        return None, None
    for i, mask in enumerate(PACP.CTMasks[PACP.t][PACP.z]):
        for point in mask:
            if (picked_point == point).all():
                z = PACP.z
                lab = PACP.CTLabels[PACP.t][z][i]
                if block and lab in PACP.CTblocked_cells:
                    printfancy(
                        "ERROR: cell {} is blocked. Unblock it to do any other action on it"
                    )
                    return None, None
                return lab, z
    return None, None


def _get_cell(jitcells, label):
    for cell in jitcells:
        if cell.label == label:
            return cell
    print("ERROR: label {} not found".format(label))
    return None


class PlotAction:
    def __init__(self, fig, ax, CT, mode):
        self.fig = fig
        self.ax = ax

        self.list_of_cells = []
        self.act = fig.canvas.mpl_connect("key_press_event", self)
        self.ctrl_press = self.fig.canvas.mpl_connect(
            "key_press_event", self.on_key_press
        )
        self.ctrl_release = self.fig.canvas.mpl_connect(
            "key_release_event", self.on_key_release
        )
        self.ctrl_is_held = False
        self.shift_is_held = False
        self.tab_is_held = False
        self._control_shift_combs = ["shift+ctrl", "ctrl+shift", "control+shift", "shift+control"]

        self.current_state = None
        self.past_state = None
        self.current_subplot = None
        self.bn = 0
        self.cr = 0
        self.t = 0
        self.tg = 0  # t global
        self.zs = []
        self.z = None

        # Point to CT variables
        self.path_to_save = CT.path_to_save
        self.jitcells = CT.jitcells
        self.jitcells_selected = CT.jitcells_selected


        self._masks_stack = CT._masks_stack
        self._plot_stack = CT.plot_stacks

        self._3d_on = False
        self._native_yx = CT.stack_dims
        self._napari_masks_dirty = True
        
        if CT._plot_args["wheel_motor"] == "regular":
            
            # Profiles: precise vs fast
            self.profile_precise = dict(
                scroll_scale = 1.0,
            )
            self.profile_fast = dict(
                scroll_scale = 4.0,
            )
            
            self.motor_z = RegularWheelMotor(self.cr_scroll_regular, **self.profile_precise)
            self.motor_t = RegularWheelMotor(self.time_scroll_regular, **self.profile_precise)

        elif CT._plot_args["wheel_motor"] == "smooth":
            # If your Logitech sends ~3 events per notch, start here and tune:

            # Profiles: precise vs fast
            self.profile_precise = dict(
                gain=10.0,
                decay=0.5,
                base_threshold=1.0,
                threshold_increment=2.0,
                threshold_decay=0.85,
                scroll_scale = 1.0 / 4.0,
            )
            self.profile_fast = dict(
                gain=9.0,
                decay=0.85,
                base_threshold=0.6,
                threshold_increment=0.2,
                threshold_decay=0.95,
                scroll_scale = 1.0 / 4.0,
            )

            # Two motors: one for z, one for t
            self.motor_z = SmoothWheelMotor(fig, self.cr_scroll_smooth, fps=60, **self.profile_precise)
            self.motor_t = SmoothWheelMotor(fig, self.time_scroll_smooth, fps=60, **self.profile_precise)

        else: 
            raise Exception("wheel motor not supported make sure to use one of the following: [regular, smooth]")
        
        
        # optional: throttle for batch (because it's heavy)
        self._batch_last = 0.0
        self._batch_min_interval = 0.08  # seconds

        self.scl = fig.canvas.mpl_connect("scroll_event", self.onscroll_fancy)

        self.batch = CT.batch
        if self.batch:
            self.times = CT.times
            self.set_batch = CT.set_batch
            self.batch_rounds = CT.batch_rounds
            self.global_times_list = CT.batch_times_list_global
            self.bn = CT.batch_number
            self.tg = self.global_times_list[self.t]
            self.batch_all_rounds_times = CT.batch_all_rounds_times
            self.total_times = CT.total_times
        else:
            self.times = CT.times
            self.total_times = CT.times
            self.global_times_list = range(self.times)

        self.calibration = CT.calibration

        self.CTlist_of_cells = CT.list_of_cells
        self.CTmito_cells = CT.mito_cells
        self.CTblocked_cells = CT.blocked_cells
        self.CTapoptotic_events = CT.apoptotic_events
        self.CTmitotic_events = CT.mitotic_events
        self.CThints = CT.hints
        self.CTconflicts = CT.total_conflicts
        self.CTplot_args = CT._plot_args
        self.CTplot_masks = self.CTplot_args["plot_masks"]
        self.CTunique_labels = CT.unique_labels
        self.CTMasks = CT.ctattr.Masks
        self.CTLabels = CT.ctattr.Labels
        self.CTblock_cells = CT.block_cells
        self.CTunblock_cells = CT.unblock_cells

        self.CThints = CT.hints

        # Point to sliders
        self._time_slider = CT._time_slider
        self._time_slider.on_changed(self.update_slider_t)
        self.set_val_t_slider = CT._time_slider.set_val

        CT._z_slider.on_changed(self.update_slider_z)
        self.set_val_z_slider = CT._z_slider.set_val

        self.max_round = CT._z_slider.valmax
        self.get_size()
        self.mode = mode
        self.plot_outlines = True

        # Point to CT functions
        # self.CTone_step_copy = CT.one_step_copy
        # self.CTundo_corrections = CT.undo_corrections
        self.CTreplot = CT.replot

        self.CTadd_cell = CT.add_cell
        self.CTcomplete_add_cell = CT.complete_add_cell
        self.CTdelete_cell = CT.delete_cell
        self.CTdelete_cell_in_batch = CT.delete_cell_in_batch
        self.CTcombine_cells_t = CT.combine_cells_t
        self.CTcombine_cells_z = CT.combine_cells_z
        self.CTjoin_cells = CT.join_cells
        self.CTseparate_cells_t = CT.separate_cells_t
        self.CTmitosis = CT.mitosis
        self.CTapoptosis = CT.apoptosis
        self.CTselect_jitcells = CT.select_jitcells
        self.CTupdate_labels = CT.update_labels
        self.CTupdate_labels_batches = CT.update_labels_batches
        self._CTget_cell = CT._get_cell
        self.CTprint_hints = CT.print_hints

        
    def reinit(self, CT):
        # Point to CT variables
        self.jitcells = CT.jitcells
        self.jitcells_selected = CT.jitcells_selected
        self._masks_stack = CT._masks_stack
        self._plot_stack = CT.plot_stacks

        self.CTlist_of_cells = CT.list_of_cells
        self.CTmito_cells = CT.mito_cells
        self.CTblocked_cells = CT.blocked_cells

        self.CTapoptotic_events = CT.apoptotic_events
        self.CTmitotic_events = CT.mitotic_events

        self.CThints = CT.hints
        self.CTconflicts = CT.total_conflicts
        self.CTplot_args = CT._plot_args
        self.CTplot_masks = self.CTplot_args["plot_masks"]
        self.CTunique_labels = CT.unique_labels
        self.CTMasks = CT.ctattr.Masks
        self.CTLabels = CT.ctattr.Labels

        self.CThints = CT.hints

        self.times = CT.times
        if self.batch:
            self.global_times_list = CT.batch_times_list_global
        
    def __call__(self, event):
        # To be defined
        pass

    def on_key_press(self, event):
        if event.key == "control":
            self.ctrl_is_held = True

        elif event.key =="shift":
            self.shift_is_held = True
            
        elif event.key in self._control_shift_combs:
            self.ctrl_is_held = True
            self.shift_is_held = True

        elif event.key =="tab":
            self.tab_is_held = True

    def on_key_release(self, event):

        if event.key == "control":
            self.ctrl_is_held = False

        elif event.key == "shift":
            self.shift_is_held = False

        elif event.key in self._control_shift_combs:
            self.ctrl_is_held = False
            self.shift_is_held = False
            
        elif event.key =="tab":
            self.tab_is_held = False
            
    def update_slider_t(self, t):
        if t - 1 not in self.global_times_list:
            for bn in range(len(self.batch_all_rounds_times)):
                if t - 1 in self.batch_all_rounds_times[bn]:
                    self.bn = bn
                    break
            self.reset_state()

            del self.list_of_cells[:]
            self.set_batch(batch_number=self.bn, update_labels=True)
            self.t = 0
            self.tg = self.global_times_list[self.t]
            if self.batch:
                self.set_val_t_slider(self.tg + 1, self.t + 1)
            else:
                self.set_val_t_slider(self.tg + 1)

            self.CTreplot(self, plot_outlines=self.plot_outlines)

            self.update()
            
            # This should be all removed (need to check)
            # previously on this same function, reset is called.
            if self.current_state == "SCL":
                self.current_state = None
                self.ctrl_is_held = False
                self.shift_is_held = False
                self.tab_is_held = False

        else:
            self.t = t - self.global_times_list[0] - 1
            self.tg = self.global_times_list[self.t]
            self._time_slider.set_batch_value(self.t + 1 if self.batch else 1)
            self.CTreplot(self, plot_outlines=self.plot_outlines)
            self.update()

    # The function to be called anytime a z-slider's value changes
    def update_slider_z(self, cr):
        self.cr = cr
        self.CTreplot(self, plot_outlines=self.plot_outlines)
        self.update()

    def reset_state(self):
        if self.current_state != None:
            del self.list_of_cells[:]
            del self.CTlist_of_cells[:]
            del self.CTmito_cells[:]

            self._reset_CP()

            self.current_subplot = None
            self.ctrl_is_held = False
            self.shift_is_held = False
            self.tab_is_held = False
            self.past_state = self.current_state
            self.current_state = None
            self.ax_sel = None
            self.z = None
            self.visualization()

    def time_scroll_regular(self, delta: int):
        self.t = self.t + delta
        self.t = max(self.t, 0)
        self.t = min(self.t, self.times - 1)
        self.tg = self.global_times_list[self.t]
        self.tg = max(self.tg, 0)
        self.tg = min(self.tg, self.total_times - 1)
        if self.batch:
            self.set_val_t_slider(self.tg + 1, self.t + 1)
        else:
            self.set_val_t_slider(self.tg + 1)

        if self.current_state == "SCL":
            self.current_state = None

    def cr_scroll_regular(self, delta: int):
        self.cr = self.cr - delta
        
        self.cr = max(self.cr, 0)
        self.cr = min(self.cr, self.max_round)
        self.set_val_z_slider(self.cr)

        if self.current_state == "SCL":
            self.current_state = None

    def time_scroll_smooth(self, delta: int):
        self.t = max(0, min(self.times - 1, self.t + delta))
        self.tg = self.global_times_list[self.t]
        self.tg = max(0, min(self.total_times - 1, self.tg))

        if self.batch:
            self.set_val_t_slider(self.tg + 1, self.t + 1)
        else:
            self.set_val_t_slider(self.tg + 1)

        # If slider callbacks redraw the view, you may not need this.
        # But draw_idle is usually safe and makes it smooth.
        self.fig.canvas.draw_idle()

    def cr_scroll_smooth(self, delta: int):
        # keep your sign convention: you had up => cr-1, down => cr+1
        self.cr = self.cr - delta
        self.cr = max(0, min(self.max_round, self.cr))
        self.set_val_z_slider(self.cr)
        self.fig.canvas.draw_idle()

    def batch_scroll(self, delta: int):
        if self.current_state == "SCL":
            return

        self.reset_state()

        self.current_state = "SCL"

        self.bn = self.bn + delta
        self.bn = max(self.bn, 0)
        self.bn = min(self.bn, self.batch_rounds - 1)

        self.set_batch(batch_number=self.bn, update_labels=True)
        self.t = 0
        self.tg = self.global_times_list[self.t]
        if self.batch:
            self.set_val_t_slider(self.tg + 1, self.t + 1)
        else:
            self.set_val_t_slider(self.tg + 1)

        self.CTreplot(self, plot_outlines=self.plot_outlines)

        self.update()

        if self.current_state == "SCL":
            self.current_state = None
            self.ctrl_is_held = False
            self.shift_is_held = False
            
    def batch_scroll_throttled(self, step: int):
        now = time.monotonic()
        if now - self._batch_last < self._batch_min_interval:
            return
        self._batch_last = now

        delta = 1 if step > 0 else -1
        self.batch_scroll(delta)

    def _event_to_step(self, event) -> int:
        b = getattr(event, "button", None)
        if b == "up":
            return +1
        if b == "down":
            return -1
        s = getattr(event, "step", 0)
        try:
            return int(s)
        except Exception:
            return 0
        
    def onscroll_fancy(self, event):
        step = self._event_to_step(event)
        if step == 0:
            return

        # TAB + scroll => batches (always discrete)
        if self.tab_is_held:
            self.batch_scroll_throttled(step)
            return

        # Decide axis (ctrl => time, otherwise z)
        motor = self.motor_t if self.ctrl_is_held or self.max_round == 0 else self.motor_z

        # Decide speed profile (shift => fast)
        if self.shift_is_held:
            motor.configure(**self.profile_fast)
        else:
            motor.configure(**self.profile_precise)

        motor.impulse(step)
        
    def get_size(self):
        bboxfig = self.fig.get_window_extent().transformed(
            self.fig.dpi_scale_trans.inverted()
        )
        widthfig, heightfig = (
            bboxfig.width * self.fig.dpi,
            bboxfig.height * self.fig.dpi,
        )
        self.figwidth = widthfig
        self.figheight = heightfig

    def reploting(self):
        self.CTreplot(self, plot_outlines=self.plot_outlines)
        self.fig.canvas.draw_idle()
        # self.fig.canvas.draw()

    def update(self):
        pass

    def visualization(self):
        pass


class PlotActionCT(PlotAction):
    def __init__(self, *args, **kwargs):
        # Call Parent init function
        super(PlotActionCT, self).__init__(*args, **kwargs)

        ## Extend Parent init function
        # Define text boxes to plot
        self.current_state = "START"

        self.title = self.fig.text(0.02, 0.96, "", ha="left", va="top", fontsize=1)
        self.timetxt = self.fig.text(
            0.02, 0.92, self._time_label(), fontsize=1, ha="left", va="top",
        )
        self.instructions = self.fig.suptitle(
            "PRESS ENTER TO START",
            y=0.98,
            fontsize=1,
            ha="center",
            va="top",
            bbox=dict(facecolor="black", alpha=0.4, edgecolor="black", pad=2),
        )
        # DEPRECATED self.selected_cells = self.fig.text(
        # DEPRECATED     0.98, 0.89, "Selection", fontsize=1, ha="right", va="top"
        # DEPRECATED )

        # Predefine some variables
        self.plot_outlines = True
        self._pre_labs_z_to_plot = List([List([0, 0, 0])])
        del self._pre_labs_z_to_plot[:]
        # Update plot after initialization
        self.update()

    def __call__(self, event):
        if self.current_state in ["con-app", "con-dis"]:
            self.reset_state()

        if self.current_state == None:
            if event.key == "d":
                # self.CTone_step_copy(self.t)
                self._reset_CP()
                self.current_state = "del"
                self.switch_masks(masks=False)
                self.delete_cells()
            elif event.key == "D":
                # self.CTone_step_copy(self.t)
                self._reset_CP()
                self.current_state = "Del"
                self.switch_masks(masks=False)
                self.delete_cells_in_batch()
            elif event.key == "C":
                # self.CTone_step_copy(self.t)
                self._reset_CP()
                self.current_state = "Com"
                self.switch_masks(masks=False)
                self.combine_cells_t()
            elif event.key == "c":
                # self.CTone_step_copy(self.t)
                self._reset_CP()
                self.current_state = "com"
                self.switch_masks(masks=False)
                self.combine_cells_z()
            elif event.key == "j":
                # self.CTone_step_copy(self.t)
                self._reset_CP()
                self.current_state = "joi"
                self.switch_masks(masks=False)
                self.join_cells()
            elif event.key == "M":
                # self.CTone_step_copy(self.t)
                self._reset_CP()
                self.current_state = "mit"
                self.switch_masks(masks=False)
                self.mitosis()
            elif event.key == "a":
                # self.CTone_step_copy()
                self._reset_CP()
                self.current_state = "add"
                self.switch_masks(masks=False)
                self.add_cells()
            elif event.key == "A":
                # self.CTone_step_copy(self.t)
                self._reset_CP()
                self.current_state = "apo"
                self.switch_masks(masks=False)
                self.apoptosis()
            elif event.key == "escape":
                self.visualization()
            elif event.key == "o":
                self.plot_outlines = not self.plot_outlines
                self.visualization()
            elif event.key == "m":
                self._reset_CP()
                self.switch_masks(masks=None)
            elif event.key == "v":
                self.switch_masks(masks=False)
                self.current_state = "con-app"
                self.show_conflict_cells(appeared=True)
            elif event.key == "V":
                self.switch_masks(masks=False)
                self.current_state = "con-dis"
                self.show_conflict_cells(disappeared=True)
            elif event.key == "l":
                self.switch_centers(point=True)
            elif event.key == "L":
                self.switch_centers(number=True)
            elif event.key == "b":
                self.current_state = "blo"
                self.switch_masks(masks=False)
                self.block_cells()
            elif event.key == "B":
                self.current_state = "ubl"
                self.switch_masks(masks=False)
                self.unblock_cells()
                self.switch_masks(masks=True)
            elif event.key == "S":
                # self.CTone_step_copy(self.t)
                self._reset_CP()
                self.current_state = "Sep"
                self.switch_masks(masks=False)
                self.separate_cells_t()
            elif event.key == "u":
                self._reset_CP()
                import time

                start = time.time()
                self.CTupdate_labels()
                end = time.time()
                self.visualization()
                self.update()
            elif event.key == "U":
                self._reset_CP()
                self.CTupdate_labels_batches()
                self.visualization()
                self.update()
            elif event.key == "3":
                self._reset_CP()
                self.viewer3D()
                self.visualization()
                self.update()
            elif event.key == "z":
                # self.CTundo_corrections(all=False)
                self._reset_CP()
                self.visualization()
                self.update()
            elif event.key == "Z":
                # self.CTundo_corrections(all=True)
                self._reset_CP()
                self.visualization()
                self.update()
            self.update()

        else:
            if event.key == "escape":
                if self.current_state == "add":
                    self._stop_drawing()

                self._reset_CP()

                del self.list_of_cells[:]
                del self.CTlist_of_cells[:]
                del self.CTmito_cells[:]

                self.current_subplot = None
                self.past_state = self.current_state
                self.current_state = None
                self.ax_sel = None
                self.z = None
                self.CTreplot(self, plot_outlines=self.plot_outlines)
                self.visualization()

            elif event.key == "espace":
                if self.current_state == "pic":
                    if len(self.list_of_cells) == 0:
                        self.list_of_cells = [
                            [lab, 0, 0] for lab in self.CTunique_labels
                        ]
                    else:
                        del self.list_of_cells[:]

            elif event.key == "enter":
                if self.current_state == "Com" and self.CTcombine_cells_t() is False:
                    return
                if self.current_state == "com" and self.CTcombine_cells_z(self) is False:
                    return
                self.past_state = self.current_state
                if self.current_state == "add":
                    if self.current_subplot != None:
                        if self.CTcomplete_add_cell(self) is False:
                            return
                    try:
                        self.CP.stopit()
                        delattr(self, "CP")
                    except AttributeError:
                        pass
                    self._stop_drawing()

                    del self.list_of_cells[:]
                    self.current_subplot = None
                    self.current_state = None
                    self.ax_sel = None
                    self.z = None
                    self.CTreplot(self, plot_outlines=self.plot_outlines)
                    self.visualization()

                elif self.current_state == "del":
                    self.CTdelete_cell(self)
                    self.CP.stopit()

                    delattr(self, "CP")

                    del self.list_of_cells[:]
                    self.current_subplot = None
                    self.current_state = None
                    self.ax_sel = None
                    self.z = None

                    self.CTreplot(self, plot_outlines=self.plot_outlines)

                    self.visualization()

                elif self.current_state == "Del":
                    self.CTdelete_cell_in_batch(self)
                    self.CP.stopit()

                    delattr(self, "CP")

                    del self.list_of_cells[:]
                    self.current_subplot = None
                    self.current_state = None
                    self.ax_sel = None
                    self.z = None

                    self.CTreplot(self, plot_outlines=self.plot_outlines)

                    self.visualization()

                elif self.current_state == "Com":
                    self.CP.stopit()
                    delattr(self, "CP")
                    self.current_subplot = None
                    self.current_state = None
                    self.ax_sel = None
                    self.z = None
                    del self.CTlist_of_cells[:]
                    self.CTreplot(self, plot_outlines=self.plot_outlines)
                    self.visualization()

                elif self.current_state == "com":
                    self.CP.stopit()
                    delattr(self, "CP")
                    del self.list_of_cells[:]
                    self.current_subplot = None
                    self.current_state = None
                    self.ax_sel = None
                    self.z = None
                    self.CTreplot(self, plot_outlines=self.plot_outlines)
                    self.visualization()

                elif self.current_state == "joi":
                    self.CTjoin_cells(self)
                    self.CP.stopit()
                    delattr(self, "CP")
                    del self.list_of_cells[:]
                    self.current_subplot = None
                    self.current_state = None
                    self.ax_sel = None
                    self.z = None
                    self.CTreplot(self, plot_outlines=self.plot_outlines)
                    self.visualization()

                elif self.current_state == "Sep":
                    self.CTseparate_cells_t()
                    self.CP.stopit()
                    delattr(self, "CP")
                    self.current_subplot = None
                    self.current_state = None
                    self.ax_sel = None
                    self.z = None
                    del self.CTlist_of_cells[:]
                    self.CTreplot(self, plot_outlines=self.plot_outlines)
                    self.visualization()

                elif self.current_state == "apo":
                    self.CP.stopit()
                    delattr(self, "CP")
                    self.CTapoptosis(self.list_of_cells)
                    del self.list_of_cells[:]
                    self.CTreplot(self, plot_outlines=self.plot_outlines)
                    self.visualization()

                elif self.current_state == "blo":
                    self.CP.stopit()
                    delattr(self, "CP")
                    self.CTblock_cells(self.list_of_cells)
                    del self.list_of_cells[:]
                    self.CTreplot(self, plot_outlines=self.plot_outlines)
                    self.visualization()

                elif self.current_state == "mit":
                    self.CTmitosis()
                    self.CP.stopit()
                    delattr(self, "CP")
                    self.current_subplot = None
                    self.current_state = None
                    self.ax_sel = None
                    self.z = None
                    del self.CTmito_cells[:]
                    self.CTreplot(self, plot_outlines=self.plot_outlines)
                    self.visualization()

                elif self.current_state == "pic":
                    self.CP.stopit()
                    delattr(self, "CP")
                    self.CTselect_jitcells(self.list_of_cells)
                    self.current_subplot = None
                    self.current_state = None
                    self.ax_sel = None
                    self.z = None
                    del self.list_of_cells[:]
                    self.CTreplot(self, plot_outlines=self.plot_outlines)
                    self.visualization()
                    self.switch_masks(True)

                elif "con-" in self.current_state:
                    self.reset_state

                else:
                    self.visualization()

                self.current_subplot = None
                self.current_state = None
                self.ax_sel = None
                self.z = None

    def _stop_drawing(self):
        if hasattr(self, "patch"):
            self.fig.patches.remove(self.patch)
            del self.patch
        if hasattr(self, "linebuilder"):
            self.linebuilder.stopit()
            del self.linebuilder

    def reset_state(self):
        if self.current_state == "add":
            self._stop_drawing()
        super().reset_state()

    def update(self):
        start = time.time()
        if self.current_state == "add" and hasattr(self, "linebuilder"):
            self.z = self.zs[self.current_subplot]
            if (self.linebuilder.t, self.linebuilder.z) != (self.t, self.z):
                self.linebuilder.reset(self.z, self.t)
        if self.current_state in ["apo", "Com", "mit", "Sep"]:
            if self.current_state in ["Com", "Sep"]:
                cells_to_plot = self.CTlist_of_cells
            if self.current_state == "mit":
                cells_to_plot = self.CTmito_cells
            elif self.current_state in ["apo"]:
                cells_to_plot = self.list_of_cells

            cells_string = [
                "cell=" + str(x[0]) + " t=" + str(x[2]) for x in cells_to_plot
            ]
            zs = [-1 for _ in cells_to_plot]
            ts = [x[2] for x in cells_to_plot]
        elif self.current_state in ["Del", "blo", "Com"]:
            cells_to_plot = self.sort_list_of_cells()
            labs = [x[0] for x in cells_to_plot]
            labs = np.unique(labs)
            cells_string = ["cell=" + str(l) for l in labs]
            zs = [0 for x in cells_to_plot]
            ts = [0 for x in cells_to_plot]
        elif self.current_state in ["pic", None]:
            cells_to_plot = self.sort_list_of_cells()
            labs = [x[0] for x in cells_to_plot]
            labs = np.unique(labs)
            cells_string = ["cell=" + str(l) for l in labs]
            zs = [x[1] for x in cells_to_plot]
            ts = [x[2] for x in cells_to_plot]
        elif self.current_state in ["con-dis", "con-app"]:
            cells_to_plot = self.sort_list_of_cells()
            labs = [x[0] for x in cells_to_plot]
            labs = np.unique(labs)
            cells_string = [""]
            zs = [x[1] for x in cells_to_plot]
            ts = [x[2] for x in cells_to_plot]
        else:
            cells_to_plot = self.sort_list_of_cells()
            for i, x in enumerate(cells_to_plot):
                cells_to_plot[i][0] = x[0]
            cells_string = [
                "cell=" + str(x[0]) + " z=" + str(x[1]) + " t=" + str(x[2])
                for x in cells_to_plot
            ]
            zs = [x[1] for x in cells_to_plot]
            ts = [x[2] for x in cells_to_plot]

        # DEPRECATED s = "\n".join(cells_string)
        self._cell_selection = cells_string

        self.get_size()
        if self.figheight < self.figwidth:
            width_or_height = self.figheight
            scale1 = 115
            scale2 = 90
        else:
            scale1 = 115
            scale2 = 90
            width_or_height = self.figwidth

        labs_z_to_plot = List(
            [List([x[0], zs[xid], ts[xid]]) for xid, x in enumerate(cells_to_plot)]
        )
        if len(labs_z_to_plot) == 0:
            labs_z_to_plot = List([List([0, 0, 0])])
            del labs_z_to_plot[:]

        new_labs_z_to_plot = get_dif_nested_list(
            labs_z_to_plot, self._pre_labs_z_to_plot
        )
        for i, lab_z_t in enumerate(new_labs_z_to_plot):
            jitcell = self._CTget_cell(label=lab_z_t[0])

            try:
                color = get_cell_color(
                    jitcell, self.CTplot_args["labels_colors"], 1, self.CTblocked_cells
                )
            except AttributeError:
                print("ERROR: Attr error get color label {}".format(lab_z_t[0]))

            color = np.rint(color * 255).astype("uint8")
            if self.current_state in ["Del", "blo", "Com"]:
                times_to_plot = List([i for i in range(self.times)])
                zs_to_plot = -1
            else:
                if self.current_state in ["mit", "apo"]:
                    tt = lab_z_t[2] - self.global_times_list[0]
                else:
                    tt = lab_z_t[2]

                times_to_plot = List([tt])
                zs_to_plot = lab_z_t[1]

            set_cell_color(
                self._masks_stack,
                jitcell.masks,
                jitcell.times,
                jitcell.zs,
                color,
                self._native_yx,
                times_to_plot,
                zs_to_plot,
            )

        labs_z_to_remove = get_dif_nested_list(self._pre_labs_z_to_plot, labs_z_to_plot)

        for i, lab_z_t in enumerate(labs_z_to_remove):
            jitcell = self._CTget_cell(label=lab_z_t[0])
            if jitcell is None:
                continue

            color = get_cell_color(
                jitcell, self.CTplot_args["labels_colors"], 0, self.CTblocked_cells
            )
            color = np.rint(color * 255).astype("uint8")
            if self.past_state in ["Del", "blo", "Com"] or self.current_state in [
                "Del",
                "blo",
                "Com",
            ]:
                times_to_plot = List([i for i in range(self.times)])
                zs_to_plot = -1
            else:
                if self.past_state in ["mit", "apo"] or self.current_state in [
                    "mit",
                    "apo",
                ]:
                    tt = lab_z_t[2] - self.global_times_list[0]
                else:
                    tt = lab_z_t[2]

                times_to_plot = List([tt])
                zs_to_plot = lab_z_t[1]

            set_cell_color(
                self._masks_stack,
                jitcell.masks,
                jitcell.times,
                jitcell.zs,
                color,
                self._native_yx,
                times_to_plot,
                zs_to_plot,
            )

        if len(new_labs_z_to_plot) or len(labs_z_to_remove):
            self._napari_masks_dirty = True
        self._pre_labs_z_to_plot = labs_z_to_plot

        # DEPRECATED self.selected_cells.set(fontsize=width_or_height / scale1)
        # DEPRECATED self.selected_cells.set(text="Selection\n\n" + s)
        self.instructions.set(fontsize=width_or_height / scale2)
        self.timetxt.set(text=self._time_label(), fontsize=width_or_height / scale2)

        if self._3d_on:
            self.update_3Dviewer3D()
        self.past_state = None
        self.title.set(fontsize=width_or_height / scale2)
        self.fig.subplots_adjust(top=0.9, left=0.1)
        self.fig.canvas.draw_idle()

    def _time_label(self):
        elapsed_times = self.calibration["elapsed_times_s"]
        time_interval = self.calibration["time_interval_s"]
        frame = self.tg + 1
        if elapsed_times is not None:
            label = f"TIME = {elapsed_times[self.tg]:.12g} s  ({frame}/{self.total_times})"
        elif time_interval is not None:
            label = f"TIME = {self.tg * time_interval:.12g} s  ({frame}/{self.total_times})"
        else:
            label = f"FRAME {frame}/{self.total_times}"
        if self.batch:
            label += f"  BATCH = {self.bn + 1}/{self.batch_rounds}"
        return label

    def sort_list_of_cells(self):
        if len(self.list_of_cells) == 0:
            return self.list_of_cells
        else:
            cells = [x[0] for x in self.list_of_cells]
            Zs = [x[1] for x in self.list_of_cells]
            Ts = [x[2] for x in self.list_of_cells]
            cidxs = np.argsort(cells)
            cells = np.array(cells)[cidxs]
            Zs = np.array(Zs)[cidxs]
            Ts = np.array(Ts)[cidxs]
            ucells = np.unique(cells)
            final_cells = []
            for c in ucells:
                ids = np.where(cells == c)
                _cells = cells[ids]
                _Zs = Zs[ids]
                _Ts = Ts[ids]

                # If all in the same time, order by slice
                if len(np.unique(_Ts)) == 1:
                    zidxs = np.argsort(_Zs)
                    for id in zidxs:
                        final_cells.append([_cells[id], _Zs[id], _Ts[id]])

                # Otherwise order by time
                else:
                    tidxs = np.argsort(_Ts)
                    for id in tidxs:
                        final_cells.append([_cells[id], _Zs[id], _Ts[id]])

            return final_cells

    def cell_picking(self):
        self.CP = CellPicker(self.fig.canvas, self.cell_picking_callback)

    def cell_picking_callback(self, event):
        inaxis = get_axis_PACP(self, event)
        if not inaxis:
            return
        lab, z = get_cell_PACP(self, event)

        if lab is None:
            return
        cell = [lab, z, self.t]

        lcells = np.array(self.list_of_cells)
        if self.ctrl_is_held:
            if len(lcells) > 0:
                if lab in lcells[:, 0]:
                    idxtopop = []
                    for jj, _cell in enumerate(self.list_of_cells):
                        if _cell[0] == lab:
                            idxtopop.append(jj)
                    idxtopop.sort(reverse=True)
                    for jj in idxtopop:
                        self.list_of_cells.pop(jj)
                else:
                    jitcell = _get_cell(self.jitcells_selected, label=lab)
                    for tid, t in enumerate(jitcell.times):
                        for zid, z in enumerate(jitcell.zs[tid]):
                            self.list_of_cells.append([lab, z, t])
            else:
                jitcell = _get_cell(self.jitcells_selected, label=lab)
                for tid, t in enumerate(jitcell.times):
                    for zid, z in enumerate(jitcell.zs[tid]):
                        self.list_of_cells.append([lab, z, t])

            if event.dblclick == True:
                labels = get_whole_lineage(self.CTmitotic_events, lab)
                for _lab in labels:
                    jitcell = _get_cell(self.jitcells_selected, label=_lab)
                    if jitcell is None:
                        continue
                    for tid, t in enumerate(jitcell.times):
                        for zid, z in enumerate(jitcell.zs[tid]):
                            self.list_of_cells.append([_lab, z, t])

        else:
            if cell not in self.list_of_cells:
                self.list_of_cells.append(cell)
            else:
                self.list_of_cells.remove(cell)

            if event.dblclick == True:
                self.update()
                self.reploting()
                for id_cell, CT_cell in enumerate(self.jitcells_selected):
                    if lab == CT_cell.label:
                        idx_lab = id_cell
                tcell = self.jitcells_selected[idx_lab].times.index(self.t)
                zs = self.jitcells_selected[idx_lab].zs[tcell]
                add_all = True
                idxtopop = []
                for jj, _cell in enumerate(self.list_of_cells):
                    _lab = _cell[0]
                    _z = _cell[1]
                    _t = _cell[2]
                    if _lab == lab:
                        if _z in zs:
                            if _t == self.t:
                                add_all = False
                                idxtopop.append(jj)

                idxtopop.sort(reverse=True)
                for jj in idxtopop:
                    self.list_of_cells.pop(jj)
                if add_all:
                    for zz in zs:
                        self.list_of_cells.append([lab, zz, self.t])

        self.update()
        self.reploting()

    def switch_masks(self, masks=None):
        self._napari_masks_dirty = True
        if masks is None:
            if self.CTplot_masks is None:
                self.CTplot_masks = True
            else:
                self.CTplot_masks = not self.CTplot_masks
        else:
            self.CTplot_masks = masks
        for jitcell in self.jitcells_selected:
            if self.CTplot_masks:
                alpha = 1
            else:
                alpha = 0
            color = get_cell_color(
                jitcell, self.CTplot_args["labels_colors"], alpha, self.CTblocked_cells
            )
            color = np.rint(color * 255).astype("uint8")
            set_cell_color(
                self._masks_stack,
                jitcell.masks,
                jitcell.times,
                jitcell.zs,
                color,
                self._native_yx,
                jitcell.times,
                -1,
            )
        self.visualization()

    def switch_centers(self, point=False, number=False):
        if point:
            self.CTplot_args["plot_centers"][0] = not self.CTplot_args["plot_centers"][
                0
            ]
        if number:
            self.CTplot_args["plot_centers"][1] = not self.CTplot_args["plot_centers"][
                1
            ]
        self.visualization()

    def show_conflict_cells(self, appeared=False, disappeared=False):
        self._reset_CP()
        self.title.set(text="CONFLICTING CELLS", ha="left", x=0.01)
        if appeared:
            self.instructions.set(text="showing cells that APPEARED")
        if disappeared:
            self.instructions.set(text="showing cells that DISAPPEARED")

        self.instructions.set_backgroundcolor((0.26, 0.16, 0.055, 0.4))
        self.fig.patch.set_facecolor((0.26, 0.16, 0.055, 0.1))
        self.show_conflict_cells_callback(appeared, disappeared)

    def show_conflict_cells_callback(self, appeared, disappeared):
        # Compute hints
        self.CTprint_hints(0)

        # Add conflicting cells to list_of_cells
        hints = [
            hints_t
            for t, hints_t in enumerate(self.CThints)
            if t in self.global_times_list
        ]
        for t, hints_t in enumerate(hints):
            if appeared:
                # Appeared cells
                for lab in hints_t[0]:
                    jitcell = _get_cell(self.jitcells_selected, label=lab)
                    tid = jitcell.times.index(t)
                    for zid, z in enumerate(jitcell.zs[tid]):
                        self.list_of_cells.append([lab, z, t])

            if disappeared:
                # Dissapeared cells
                for lab in hints_t[1]:
                    jitcell = _get_cell(self.jitcells_selected, label=lab)
                    tid = jitcell.times.index(t)
                    for zid, z in enumerate(jitcell.zs[tid]):
                        self.list_of_cells.append([lab, z, t])

        self.update()
        self.reploting()

    def block_cells(self):
        self._reset_CP()
        self.title.set(text="BLOCK CELLS", ha="left", x=0.01)
        self.instructions.set(text="Right-click to select cells to block")
        self.instructions.set_backgroundcolor((0.26, 0.16, 0.055, 0.4))
        self.fig.patch.set_facecolor((0.26, 0.16, 0.055, 0.1))
        self.CP = CellPicker(self.fig.canvas, self.block_cells_callback)

    def unblock_cells(self):
        self.CTunblock_cells()
        self.reploting()

    def block_cells_callback(self, event):
        inaxis = get_axis_PACP(self, event)
        if not inaxis:
            return
        lab, z = get_cell_PACP(self, event, block=False)
        if lab is None:
            return
        CT_cell = _get_cell(self.jitcells_selected, label=lab)
        cell = [lab, z, self.tg]
        idxtopop = []
        pop_cell = False
        for jj, _cell in enumerate(self.list_of_cells):
            _lab = _cell[0]
            _t = _cell[2]
            if _lab == lab:
                pop_cell = True
                idxtopop.append(jj)
        if pop_cell:
            idxtopop.sort(reverse=True)
            for jj in idxtopop:
                self.list_of_cells.pop(jj)
        else:
            self.list_of_cells.append(cell)

        self.update()
        self.reploting()

    def add_cells(self):
        self.title.set(text="ADD CELL MODE", ha="left", x=0.01)
        if isinstance(getattr(self, "CP", None), SubplotPicker_add):
            self.current_subplot = self.CP.current_subplot
        else:
            self._reset_CP()
        if len(self.ax) == 1:
            self.current_subplot = 0
        if self.current_subplot == None:
            self.instructions.set(text="Double left-click to select Z-PLANE")
            self.instructions.set_backgroundcolor((0.0, 1.0, 0.0, 0.4))
            self.fig.patch.set_facecolor((0.0, 1.0, 0.0, 0.1))
            self.CP = SubplotPicker_add(
                self.ax, self.fig.canvas, self.zs, self.add_cells
            )
        else:
            self.ax_sel = self.ax[self.current_subplot]
            bbox = self.ax_sel.get_window_extent()
            self.patch = mtp.patches.Rectangle(
                (bbox.x0 - bbox.width * 0.1, bbox.y0 - bbox.height * 0.1),
                bbox.width * 1.2,
                bbox.height * 1.2,
                fill=True,
                color=(0.0, 1.0, 0.0),
                alpha=0.4,
                zorder=-1,
                transform=None,
                figure=self.fig,
            )
            self.fig.patches.extend([self.patch])
            self.instructions.set(
                text="Right click to add points. Press ENTER when finished"
            )
            self.instructions.set_backgroundcolor((0.0, 1.0, 0.0, 0.4))
            self.update()

            if len(self.zs) == 1:
                self.z = self.zs[0]
            else:
                self.z = self.CP.z

            self.CTadd_cell(self)

    def delete_cells(self):
        self._reset_CP()
        self.title.set(text="DELETE CELL", ha="left", x=0.01)
        self.instructions.set(
            text="Right-click to delete cell on a plane\nDouble right-click to delete on all planes"
        )
        self.instructions.set_backgroundcolor((1.0, 0.0, 0.0, 0.4))
        self.fig.patch.set_facecolor((1.0, 0.0, 0.0, 0.1))
        self.CP = CellPicker(self.fig.canvas, self.delete_cells_callback)

    def delete_cells_callback(self, event):
        inaxis = get_axis_PACP(self, event)

        if not inaxis:
            return
        lab, z = get_cell_PACP(self, event)
        if lab is None:
            return
        cell = [lab, z, self.t]
        if cell not in self.list_of_cells:
            self.list_of_cells.append(cell)
        else:
            self.list_of_cells.remove(cell)

        if event.dblclick == True:
            self.update()
            self.reploting()
            for id_cell, CT_cell in enumerate(self.jitcells_selected):
                if lab == CT_cell.label:
                    idx_lab = id_cell
            tcell = self.jitcells_selected[idx_lab].times.index(self.t)
            zs = self.jitcells_selected[idx_lab].zs[tcell]
            add_all = True
            idxtopop = []
            for jj, _cell in enumerate(self.list_of_cells):
                _lab = _cell[0]
                _z = _cell[1]
                _t = _cell[2]
                if _lab == lab:
                    if _z in zs:
                        if _t == self.t:
                            add_all = False
                            idxtopop.append(jj)

            idxtopop.sort(reverse=True)
            for jj in idxtopop:
                self.list_of_cells.pop(jj)
            if add_all:
                for zz in zs:
                    self.list_of_cells.append([lab, zz, self.t])
        self.update()
        self.reploting()

    def delete_cells_in_batch(self):
        self._reset_CP()
        self.title.set(text="DELETE CELL (all times)", ha="left", x=0.01)
        self.instructions.set(text="Right-click to select cell to delete")
        self.instructions.set_backgroundcolor((1.0, 0.0, 0.0, 0.4))
        self.fig.patch.set_facecolor((1.0, 0.0, 0.0, 0.1))
        self.CP = CellPicker(self.fig.canvas, self.delete_cells_in_batch_callback)

    def delete_cells_in_batch_callback(self, event):
        inaxis = get_axis_PACP(self, event)
        if not inaxis:
            return
        lab, z = get_cell_PACP(self, event)
        if lab is None:
            return
        cell = [lab, 0, 0]
        if cell not in self.list_of_cells:
            self.list_of_cells.append(cell)
        else:
            self.list_of_cells.remove(cell)

        self.update()
        self.reploting()

    def join_cells(self):
        self._reset_CP()
        self.title.set(text="JOIN CELLS", ha="left", x=0.01)
        self.instructions.set(text="Rigth-click to select cells to be combined")
        self.instructions.set_backgroundcolor((0.5, 0.5, 1.0, 0.4))
        self.fig.patch.set_facecolor((0.2, 0.2, 1.0, 0.1))
        self.CP = CellPicker(self.fig.canvas, self.join_cells_callback)

    def join_cells_callback(self, event):
        inaxis = get_axis_PACP(self, event)
        if not inaxis:
            return
        lab, z = get_cell_PACP(self, event)
        if lab is None:
            return
        cell = [lab, z, self.t]

        if cell in self.list_of_cells:
            self.list_of_cells.remove(cell)
            self.update()
            self.reploting()
            return

        # Check that times match among selected cells
        if len(self.list_of_cells) != 0:
            if cell[2] != self.list_of_cells[0][2]:
                printfancy("ERROR: cells must be selected on same time")
                return
        # Check that zs match among selected cells
        if len(self.list_of_cells) != 0:
            if cell[1] != self.list_of_cells[0][1]:
                printfancy("ERROR: cells must be selected on same z")
                return
        # proceed with the selection
        self.list_of_cells.append(cell)
        self.update()
        self.reploting()

    def combine_cells_z(self):
        self._reset_CP()
        self.title.set(text="COMBINE CELLS MODE - z", ha="left", x=0.01)
        self.instructions.set(text="Rigth-click to select cells to be combined")
        self.instructions.set_backgroundcolor((0.0, 0.0, 1.0, 0.4))
        self.fig.patch.set_facecolor((0.0, 0.0, 1.0, 0.1))
        self.CP = CellPicker(self.fig.canvas, self.combine_cells_z_callback)

    def combine_cells_z_callback(self, event):
        inaxis = get_axis_PACP(self, event)
        if not inaxis:
            return
        lab, z = get_cell_PACP(self, event)
        if lab is None:
            return
        cell = [lab, z, self.t]

        if cell in self.list_of_cells:
            self.list_of_cells.remove(cell)
            self.update()
            self.reploting()
            return

        _, error = _validate_spatial_merge([*self.list_of_cells, cell], self._CTget_cell)
        if error == _SPATIAL_MERGE_GAP:
            printfancy("Select cells to fill gaps in z before merging.")
        elif error is not None:
            printfancy(error)
            return

        # proceed with the selection
        self.list_of_cells.append(cell)
        self.update()
        self.reploting()

    def combine_cells_t(self):
        self._reset_CP()
        self.title.set(text="COMBINE CELLS MODE - t", ha="left", x=0.01)
        self.instructions.set(text="Rigth-click to select cells to be combined")
        self.instructions.set_backgroundcolor((1.0, 0.0, 1.0, 0.4))
        self.fig.patch.set_facecolor((1.0, 0.0, 1.0, 0.1))
        self.CP = CellPicker(self.fig.canvas, self.combine_cells_t_callback)

    def combine_cells_t_callback(self, event):
        inaxis = get_axis_PACP(self, event)
        if not inaxis:
            return
        lab, z = get_cell_PACP(self, event)
        if lab is None:
            return
        cell = [lab, z, self.t]
        # Check if the cell is already on the list
        if len(self.CTlist_of_cells) == 0:
            self.CTlist_of_cells.append(cell)
        else:
            if lab not in np.array(self.CTlist_of_cells)[:, 0]:
                if self.t not in np.array(self.CTlist_of_cells)[:, 2]:
                    self.CTlist_of_cells.append(cell)
            else:
                list_of_cells_t = [[x[0], x[2]] for x in self.CTlist_of_cells]
                if [cell[0], cell[2]] in list_of_cells_t:
                    id_to_pop = list_of_cells_t.index([cell[0], cell[2]])
                    self.CTlist_of_cells.pop(id_to_pop)
                else:
                    printfancy("ERROR: cannot combine a cell with itself")
        self.update()
        self.reploting()

    def separate_cells_t(self):
        self._reset_CP()
        self.title.set(text="SEPARATE CELLS - t", ha="left", x=0.01)
        self.instructions.set(text="Rigth-click to select cells to be separated")
        self.instructions.set_backgroundcolor((1.0, 1.0, 0.0, 0.4))
        self.fig.patch.set_facecolor((1.0, 1.0, 0, 0.1))
        self.CP = CellPicker(self.fig.canvas, self.separate_cells_t_callback)

    def separate_cells_t_callback(self, event):
        inaxis = get_axis_PACP(self, event)
        if not inaxis:
            return
        lab, z = get_cell_PACP(self, event)
        if lab is None:
            return
        cell = [lab, z, self.t]

        # Check if the cell is already on the list
        if len(self.CTlist_of_cells) == 0:
            self.CTlist_of_cells.append(cell)

        else:
            if lab != self.CTlist_of_cells[0][0]:
                printfancy("ERROR: select same cell at a different time")
                return

            else:
                list_of_times = [_cell[2] for _cell in self.CTlist_of_cells]
                if self.t in list_of_times:
                    id_to_pop = list_of_times.index(self.t)
                    self.CTlist_of_cells.pop(id_to_pop)
                else:
                    if len(self.CTlist_of_cells) == 2:
                        printfancy("ERROR: cannot separate more than 2 times at once")
                        return
                    else:
                        self.CTlist_of_cells.append(cell)

        self.update()
        self.reploting()

    def mitosis(self):
        self._reset_CP()
        self.title.set(text="DETECT MITOSIS", ha="left", x=0.01)
        self.instructions.set(
            text="Right-click to SELECT THE MOTHER (1) AND DAUGHTER (2) CELLS"
        )
        self.instructions.set_backgroundcolor((0.0, 1.0, 0.0, 0.4))
        self.fig.patch.set_facecolor((0.0, 1.0, 0.0, 0.1))
        self.CP = CellPicker(self.fig.canvas, self.mitosis_callback)

    def mitosis_callback(self, event):
        inaxis = get_axis_PACP(self, event)
        if not inaxis:
            return
        lab, z = get_cell_PACP(self, event)
        if lab is None:
            return
        CT_cell = _get_cell(self.jitcells_selected, label=lab)
        cont = True
        cell = [lab, z, self.tg]
        if cell not in self.CTmito_cells:
            if len(self.CTmito_cells) == 3:
                printfancy("ERROR: cannot select more than 3 cells")
                cont = False
            if len(self.CTmito_cells) != 0:
                if cell[2] <= self.CTmito_cells[0][2]:
                    printfancy("ERROR: Select Mother then Daughters")
                    cont = False
        idxtopop = []

        pop_cell = False
        if cont:
            for jj, _cell in enumerate(self.CTmito_cells):
                _cell_lab = _cell[0]
                _t = _cell[2]
                if _cell_lab == lab:
                    if _t == self.tg:
                        pop_cell = True
                        idxtopop.append(jj)
            if pop_cell:
                idxtopop.sort(reverse=True)
                for jj in idxtopop:
                    self.CTmito_cells.pop(jj)
            else:
                self.CTmito_cells.append(cell)

        self.update()
        self.reploting()

    def apoptosis(self):
        self._reset_CP()
        self.title.set(text="DETECT APOPTOSIS", ha="left", x=0.01)
        self.instructions.set(text="Right-click to select apoptotic cells")
        self.instructions.set_backgroundcolor((0.0, 0.0, 0.0, 0.4))
        self.fig.patch.set_facecolor((0.0, 0.0, 0.0, 0.1))
        self.CP = CellPicker(self.fig.canvas, self.apoptosis_callback)

    def apoptosis_callback(self, event):
        inaxis = get_axis_PACP(self, event)
        if not inaxis:
            return
        lab, z = get_cell_PACP(self, event)
        if lab is None:
            return
        CT_cell = _get_cell(self.jitcells_selected, label=lab)
        cell = [lab, z, self.tg]
        idxtopop = []
        pop_cell = False
        for jj, _cell in enumerate(self.list_of_cells):
            _lab = _cell[0]
            _t = _cell[2]
            if _lab == lab:
                pop_cell = True
                idxtopop.append(jj)
        if pop_cell:
            idxtopop.sort(reverse=True)
            for jj in idxtopop:
                self.list_of_cells.pop(jj)
        else:
            self.list_of_cells.append(cell)

        self.update()
        self.reploting()

    def pick_cells(self):
        self.title.set(text="PICK CELL", ha="left", x=0.01)
        self.instructions.set(text="Right-click to select cell")
        self.instructions.set_backgroundcolor((1.0, 1.0, 1.0, 0.4))
        self.fig.patch.set_facecolor((0.3, 0.3, 0.3, 0.1))
        self.CP = CellPicker(self.fig.canvas, self.pick_cells_callback)

    def pick_cells_callback(self, event):
        inaxis = get_axis_PACP(self, event)
        if not inaxis:
            return
        lab, z = get_cell_PACP(self, event)
        if lab is None:
            return
        cell = [lab, 0, 0]
        if cell not in self.list_of_cells:
            self.list_of_cells.append(cell)
        else:
            self.list_of_cells.remove(cell)

        self.update()
        self.reploting()

    def _napari_transforms(self):
        """Return the native and display scales, display origin, and axis labels.

        Returns
        -------
        native_scale, display_scale, display_origin, axis_labels : tuple
            TZYX transforms. Time uses batch-local observation indices.
            Complete spatial calibration supplies micrometres. With incomplete
            calibration, all spatial axes use native sample indices.
        """
        z_size, y_size, x_size = self.calibration["voxel_size_um"]
        single_plane = self._plot_stack.shape[1] == 1
        if y_size is not None and x_size is not None and (z_size is not None or single_plane):
            native_scale = (1.0, 1.0 if single_plane else z_size, y_size, x_size)
            axis_labels = ("frame", "plane" if single_plane else "Z (µm)", "Y (µm)", "X (µm)")
        else:
            native_scale = (1.0, 1.0, 1.0, 1.0)
            axis_labels = ("frame", "plane", "Y (px)", "X (px)")
        ny, nx = self._native_yx
        dy, dx = self._plot_stack.shape[2:4]
        display_y = native_scale[2] * ny / dy
        display_x = native_scale[3] * nx / dx
        display_scale = (*native_scale[:2], display_y, display_x)
        # resize() maps the two grids by pixel edges. Shift the displayed centers.
        display_origin = (0.0, 0.0, (display_y - native_scale[2]) / 2,
                          (display_x - native_scale[3]) / 2)
        return native_scale, display_scale, display_origin, axis_labels

    def _refresh_napari_masks(self):
        """Rasterize the current visible masks in native TZYX RGB coordinates."""
        self._napari_masks_stack.fill(0)
        if self.CTplot_masks:
            for cell in self.jitcells_selected:
                color = get_cell_color(cell, self.CTplot_args["labels_colors"], 1, self.CTblocked_cells)
                color = np.rint(color[:3] * 255).astype("uint8")
                set_cell_color(self._napari_masks_stack, cell.masks, cell.times,
                               cell.zs, color, self._native_yx, cell.times, -1)
        else:
            for lab, z, t in self._pre_labs_z_to_plot:
                cell = self._CTget_cell(lab)
                if cell is None:
                    continue
                if self.current_state in ("Del", "blo", "Com"):
                    times, z = cell.times, -1
                else:
                    if self.current_state in ("mit", "apo"):
                        t -= self.global_times_list[0]
                    times = List([t])
                color = get_cell_color(cell, self.CTplot_args["labels_colors"], 1, self.CTblocked_cells)
                color = np.rint(color[:3] * 255).astype("uint8")
                set_cell_color(self._napari_masks_stack, cell.masks, cell.times,
                               cell.zs, color, self._native_yx, times, z)
        self._napari_masks_dirty = False

    def viewer3D(self):
        """Open calibrated Napari image and mask layers for the loaded batch.

        Notes
        -----
        Display images are TZYX or TZYX RGB. Split RGB display slots into
        separate TZYX layers. Mask colors are rasterized from native sparse
        masks on the native grid. Calibrated transforms align both grids,
        including after XY display resizing.
        """
        import napari

        with qt_platform():
            self.napari_viewer = napari.Viewer(ndisplay=3)

        native_scale, display_scale, origin, labels = self._napari_transforms()
        multichannel = self._plot_stack.ndim == 5
        image_layers = self.napari_viewer.add_image(
            self._plot_stack,
            name="hyperstack",
            rgb=False,
            channel_axis=-1 if multichannel else None,
            colormap=["red", "green", "blue"] if multichannel else "gray",
            scale=display_scale,
            translate=origin,
        )
        self._napari_image_layers = image_layers if multichannel else [image_layers]

        self._napari_masks_stack = np.zeros(
            (*self._plot_stack.shape[:2], *self._native_yx, 3), dtype="uint8"
        )
        self._refresh_napari_masks()
        self._napari_mask_layers = self.napari_viewer.add_image(
            self._napari_masks_stack,
            name="masks",
            channel_axis=-1,
            rgb=False,
            colormap=["red", "green", "blue"],
            rendering="iso",
            opacity=0.3,
            contrast_limits=[0, 255],
            iso_threshold=0.0,
            scale=native_scale,
        )
        self.napari_viewer.dims.axis_labels = labels
        self._3d_on = True

    def update_3Dviewer3D(self, update_plot_stacks=False):
        """Refresh rendered masks and, when requested, the batch image layers.

        Parameters
        ----------
        update_plot_stacks : bool, optional
            Replace the images and native mask buffer for the loaded batch.
            Recompute the display transform if the displayed XY grid changed.
        """
        import napari

        if napari.current_viewer() is None or not self.napari_viewer.layers:
            self._3d_on = False
            return

        if update_plot_stacks:
            native_scale, display_scale, origin, labels = self._napari_transforms()
            for channel, layer in enumerate(self._napari_image_layers):
                layer.data = self._plot_stack if self._plot_stack.ndim == 4 else self._plot_stack[..., channel]
                layer.scale = display_scale
                layer.translate = origin
            self._napari_masks_stack = np.zeros(
                (*self._plot_stack.shape[:2], *self._native_yx, 3), dtype="uint8"
            )
            self._napari_masks_dirty = True

        if self._napari_masks_dirty:
            self._refresh_napari_masks()
            for channel, layer in enumerate(self._napari_mask_layers):
                if update_plot_stacks:
                    layer.data = self._napari_masks_stack[..., channel]
                    layer.scale = native_scale
                else:
                    layer.refresh()
        if update_plot_stacks:
            self.napari_viewer.dims.axis_labels = labels

    def visualization(self):
        self._reset_CP()
        self.update()
        self.title.set(text="VISUALIZATION MODE", ha="left", x=0.01)
        self.instructions.set(text="Chose one of the actions to change mode")
        self.fig.patch.set_facecolor((1.0, 1.0, 1.0, 1.0))
        self.instructions.set_backgroundcolor((0.0, 0.0, 0.0, 0.1))
        self.cell_picking()
        self.reploting()

    def _reset_CP(self):
        del self.list_of_cells[:]
        try:
            self.CP.stopit()
            delattr(self, "CP")
        except AttributeError:
            pass


class PlotActionCellPicker(PlotAction):
    def __init__(self, *args, **kwargs):
        super(PlotActionCellPicker, self).__init__(*args, **kwargs)
        self.instructions = self.fig.text(
            0.2,
            0.98,
            "RIGHT CLICK TO SELECT/UNSELECT CELLS",
            fontsize=1,
            ha="left",
            va="top",
        )
        self.selected_cells1 = self.fig.text(
            0.86, 0.89, "Selection\n\n", fontsize=1, ha="right", va="top"
        )
        self.selected_cells2 = self.fig.text(
            0.925, 0.89, "\n", fontsize=1, ha="right", va="top"
        )
        self.selected_cells3 = self.fig.text(
            0.99, 0.89, "\n", fontsize=1, ha="right", va="top"
        )
        self.plot_mean = True
        self.label_list = []
        if self.mode == "CP":
            self.CP = CellPicker_CP(self)
        elif self.mode == "CM":
            self.CP = CellPicker_CM(self)
        self.update()

    def __call__(self, event):
        if self.current_state == None:
            if event.key == "enter":
                if len(self.label_list) > 0:
                    self.label_list = []
                else:
                    self.label_list = list(copy(self.CTunique_labels))
                if self.mode == "CM":
                    self.CT.plot_cell_movement(
                        label_list=self.label_list,
                        plot_mean=self.plot_mean,
                        plot=False,
                    )
                self.update()
            elif event.key == "m":
                self.plot_mean = not self.plot_mean
                if self.mode == "CM":
                    self.CT.plot_cell_movement(
                        label_list=self.label_list,
                        plot_mean=self.plot_mean,
                        plot=False,
                    )
                self.update()

    def update(self):
        self.get_size()
        scale = 90
        if self.figheight < self.figwidth:
            width_or_height = self.figheight / scale
        else:
            width_or_height = self.figwidth / scale

        self.label_list.sort()
        cells_string1 = [
            "cell = " + "{x:d}".format(x=int(x)) for x in self.label_list if x < 50
        ]
        cells_string2 = [
            "cell = " + "{x:d}".format(x=int(x))
            for x in self.label_list
            if 50 <= x < 100
        ]
        cells_string3 = [
            "cell = " + "{x:d}".format(x=int(x)) for x in self.label_list if x >= 100
        ]

        s1 = "\n".join(cells_string1)
        s2 = "\n".join(cells_string2)
        s3 = "\n".join(cells_string3)

        self.selected_cells1.set(
            text="Selection\n" + s1, fontsize=width_or_height * 0.7
        )
        self.selected_cells2.set(text="\n" + s2, fontsize=width_or_height * 0.7)
        self.selected_cells3.set(text="\n" + s3, fontsize=width_or_height * 0.7)

        self.instructions.set(fontsize=width_or_height)
        self.fig.subplots_adjust(right=0.75)
        self.fig.canvas.draw_idle()
        # if self.mode == "CM": self.CT.fig_cellmovement.canvas.draw()
