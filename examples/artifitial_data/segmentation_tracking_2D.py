### LOAD PACKAGE ###
from qlivecell import cellSegTrack, get_file_names, tif_reader_5D, arboretum_napari, check_or_create_dir, fill_channels

### PATH TO YOU DATA FOLDER AND TO YOUR SAVING FOLDER ###
import qlivecell.config as cfg
cfg.CLEARPRINTS = True

import os
path_cwd = os.path.dirname(os.path.abspath(__file__))
# path_cwd = "/home/pablo/Desktop/qlivecell/examples/artifitial_data"
path_data = path_cwd+"/data/AGM_2Dexample/"
path_save = path_cwd+"/segtrack/2Dexample/"

check_or_create_dir(path_save)
import os

### LOAD STARDIST MODEL ###
from stardist.models import StarDist2D
model = StarDist2D.from_pretrained('2D_versatile_fluo')

### DEFINE ARGUMENTS ###
segmentation_args={
    'method': 'stardist2D',
    'model': model,
    'input_channels': [0],
}

preprocessing_args = [
    {'method': 'gaussian', 'sigma': 1, 'sigma_units': 'px', 'scope': 'plane',
     'truncate': 1, 'mode': 'nearest'},
    {'method': 'stardist_normalizer', 'scope': 'plane'},
]

concatenation3D_args = {
    'do_3Dconcatenation': False
}

tracking_args = {
    'method': 'greedy', 
    'distance_th': 1000.0,
    'distance_th_units': 'um',
}

plot_args = {
    'plot_layout': (1,1),
    'plot_overlap': 1,
    'masks_cmap': 'tab10',
    # 'plot_stack_dims': (512, 512), 
    'plot_centers':[False, False], # [Plot center as a dot, plot label on 3D center]
    'channels':[0]
}

error_correction_args = {
    'backup_steps': 10,
    'line_builder_mode': 'points',
}

batch_args = {
    'batch_size':200,
    'name_format':"t{:04d}",
    'extension':".tif",
}


cST = cellSegTrack(
    path_data,
    path_save,
    segmentation_args=segmentation_args,
    preprocessing_args=preprocessing_args,
    concatenation3D_args=concatenation3D_args,
    tracking_args=tracking_args,
    calibration={"voxel_size_um": (None, 1, 1)},  # YX from generate_2D_agent_based_data.py
    error_correction_args=error_correction_args,
    plot_args=plot_args,
    batch_args=batch_args,
    analysis_channel=0
)

cST.run()

plot_args = {
    'plot_layout': (1,1),
    'plot_overlap': 1,
    'masks_cmap': 'tab10',
    # 'plot_stack_dims': (512, 512), 
    'plot_centers':[False, False], # [Plot center as a dot, plot label on 3D center]
    'channels':[0],
}
cST.plot(plot_args=plot_args)

