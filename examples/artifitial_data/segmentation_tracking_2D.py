"""Segment and track a single-plane time lapse with Cellpose-SAM v2."""

from pathlib import Path

from cellpose import models

from qlivecell import cellSegTrack

# Input data and results. Choose a fresh results directory for a new run.
path_cwd = Path(__file__).resolve().parent
path_data = path_cwd / "data" / "AGM_2Dexample"
path_save = path_cwd / "segtrack" / "2Dexample-run"

# path_data = "/home/pcasani@csat.local/Desktop/postdoc/LabernadieLab/Data/Julie/MOCHI/P16_TL_9h_6h_after_NK_seeding.tif"
# path_save = "/home/pcasani@csat.local/Desktop/postdoc/LabernadieLab/Data/Julie/MOCHI/P16_TL_9h_6h_after_NK_seeding_results"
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

# A single optical plane needs no cross-plane reconstruction.
concatenation3D_args = {"do_3Dconcatenation": False}

# The TIFFs lack physical pixel sizes, so track in native pixels.
tracking_args = {
    "method": "greedy",
    "distance_th": 50.0,
    "distance_th_units": "px",
}

# Display channel 0 with its mask overlay and center dots.
plot_args = {
    "plot_layout": (1, 1),
    "plot_overlap": 1,
    "masks_cmap": "tab10",
    "plot_centers": [True, False],
    "channels": [0],
}

# Manual correction
error_correction_args = {
    "backup_steps": 10,
    "line_builder_mode": "points",
}

# Adjacent review batches share one frame.
batch_args = {
    "batch_size": 200,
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
