### LOAD PACKAGE ###
from qlivecell import cellSegTrack, get_file_names, tif_reader_5D, arboretum_napari, check_or_create_dir, fill_channels

### PATH TO YOU DATA FOLDER AND TO YOUR SAVING FOLDER ###
import qlivecell.config as cfg
cfg.CLEARPRINTS = True

import os
path_cwd = os.path.dirname(os.path.abspath(__file__))
path_data = path_cwd+"/data/AGM_3Dexample/"
path_save = path_cwd+"/segtrack/3Dexample/"
# import shutil
# shutil.rmtree(path_save)
check_or_create_dir(path_save)

### LOAD STARDIST MODEL ###
from stardist.models import StarDist2D
model = StarDist2D.from_pretrained('2D_versatile_fluo')

segmentation_args={
    'method': 'stardist2D', 
    'model': model,
    'input_channels': [0],
    # 'n_tiles': (2,2),
}

preprocessing_args = [
    {'method': 'gaussian', 'sigma': 1, 'sigma_units': 'px', 'scope': 'plane',
     'truncate': 1, 'mode': 'nearest'},
    {'method': 'stardist_normalizer', 'scope': 'plane'},
]

concatenation3D_args = {
    'distance_th': 20.0,
    'distance_th_units': 'um', # lateral micrometres
    'relative_overlap':False, 
    'use_full_matrix_to_compute_overlap':True, 
    'z_neighborhood':2, 
    'overlap_gradient_th':0.3, 
    'min_cell_planes': 2,
}

tracking_args = {
    "method": "hungarian",
    "distance_units": "um",
    "z_th": 2.0,
    "z_th_units": "um",
    "cost_attributes": ["distance", "volume"],
    "cost_ratios": [0.7, 0.3],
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
    'batch_size':6,
    'name_format':"t{:04d}",
    'extension':".tif",
}


cST = cellSegTrack(
    path_data,
    path_save,
    segmentation_args=segmentation_args,
    preprocessing_args=preprocessing_args,
    concatenation3D_args=concatenation3D_args,
    calibration={"voxel_size_um": (8, 1, 1)},  # ZYX from generate_3D_agent_based_data.py
    tracking_args=tracking_args,
    error_correction_args=error_correction_args,
    plot_args=plot_args,
    batch_args=batch_args,
    analysis_channel=0
)

cST.run()
# cST.load()
plot_args = {
    'plot_layout': (1,1),
    'plot_overlap': 1,
    'masks_cmap': 'tab10',
    'plot_stack_dims': (256, 256), 
    'plot_centers':[False, False], # [Plot center as a dot, plot label on 3D center]
    'channels':[0],
    'wheel_motor':"regular"
}
cST.plot(plot_args=plot_args)

