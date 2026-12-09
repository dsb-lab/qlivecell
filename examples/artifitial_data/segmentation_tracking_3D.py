"""Segment each Z plane with Cellpose-SAM v2, concatenate sections, and track in time."""

from pathlib import Path

from cellpose import models

from qlivecell import cellSegTrack

# Input data and results. Choose a fresh results directory for a new run.
path_cwd = Path(__file__).resolve().parent
path_data = path_cwd / "data" / "AGM_3Dexample"
path_save = path_cwd / "segtrack" / "3Dexample-run"

# Cellpose 4 segments each YX plane using source channel 0.
model = models.CellposeModel(gpu=True, pretrained_model="cpsam_v2")
assert Path(model.pretrained_model).resolve().name == "cpsam_v2", "Cellpose must load cpsam_v2."

segmentation_args = {
    "method": "cellpose2D",
    "model": model,
    "input_channels": [0],
    "normalize": True,
}

# The synthetic images already contain blur. Use native Cellpose normalization.
preprocessing_args = []

# Join sections within a 20 µm lateral gate and require two occupied planes.
concatenation3D_args = {
    "do_3Dconcatenation": True,
    "distance_th": 20.0,
    "distance_th_units": "um",
    "relative_overlap": False,
    "use_full_matrix_to_compute_overlap": True,
    "z_neighborhood": 2,
    "overlap_gradient_th": 0.3,
    "min_cell_planes": 2,
}

# Use the OME pixel sizes. The distance cost penalizes moves beyond one Z step.
# The "volume" cost uses representative-plane mask area.
tracking_args = {
    "method": "hungarian",
    "distance_units": "um",
    "z_th": 8.0,
    "z_th_units": "um",
    "cost_attributes": ["distance", "volume"],
    "cost_ratios": [0.7, 0.3],
}

# Show channel 0 with masks and center dots. Scroll to move through Z.
plot_args = {
    "plot_layout": (1, 1),
    "plot_overlap": 1,
    "masks_cmap": "tab10",
    "plot_centers": [True, False],
    "channels": [0],
    "wheel_motor": "regular",
}

# Manual correction
error_correction_args = {
    "backup_steps": 10,
    "line_builder_mode": "points",
}

# Adjacent review batches share one frame.
batch_args = {
    "batch_size": 6,
    "batch_overlap": 1,
    "name_format": "t{:04d}",
}

cST = cellSegTrack(
    path_data,
    str(path_save),
    segmentation_args=segmentation_args,
    preprocessing_args=preprocessing_args,
    concatenation3D_args=concatenation3D_args,
    tracking_args=tracking_args,
    error_correction_args=error_correction_args,
    plot_args=plot_args,
    batch_args=batch_args,
    analysis_channel=0,  # Native intensity channel for center measurements
)

# cST.run()
cST.load()

cST.plot()
