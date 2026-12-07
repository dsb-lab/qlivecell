import numpy as np
from qlivecell import agentsim3D, scale_cell_centers3D, create_volume, check_or_create_dir
import os
from tifffile import imwrite
from qlivecell.celltrack.core.tools.tiff_calibration import _ome_spatial_metadata

path_cwd = os.path.dirname(os.path.abspath(__file__))
path_to_save = path_cwd + "/data/AGM_3Dexample/"
name_format = "t{:04d}.ome.tif"
check_or_create_dir(path_to_save)
if any(name.lower().endswith((".tif", ".tiff")) for name in os.listdir(path_to_save)):
    raise FileExistsError(f"Choose an output directory without TIFFs. {path_to_save} already contains TIFFs.")

model = dict(
    Nmax=8,
    rinit=5.0, minit=np.power(10.0, -6), 
    rdiv=1.0/(2.0**(1.0/3.0)), sdiv=0.5, tdiv=50.0,
    mu=2, b=np.power(10.0, -5.5), F0=np.power(10.0, -4),
)

out = agentsim3D(model, h=0.001, record_every=1)  # every step

sel_frames = out["frames"][:-1]  # omit the final, just-divided state
frame_ids = np.rint(np.linspace(0, len(sel_frames)-1, 20)).astype("int32")
sel_frames = [sel_frames[t] for t in frame_ids]

voxel_size=[8,1,1] # [z, y, x]
# x and y voxel sizes must be equal

xdim = 256
ydim = 256
zdim = 256 

xborder_margin=0.25
yborder_margin=0.25
zborder_margin=0.25

corrected_frames = scale_cell_centers3D(sel_frames, xdim=xdim, ydim=ydim, zdim=zdim, xborder_margin=0.1, yborder_margin=0.1, zborder_margin=0.1)

volume=create_volume(
    corrected_frames,
    voxel_size=voxel_size, 
    dtype="uint8", 
    xdim=xdim, 
    ydim=ydim,
    zdim=zdim,
    radii_scale=7,
    blur_sigma=5)

metadata = {"axes": "TZCYX", **_ome_spatial_metadata(voxel_size)}
for t in range(len(volume)):
    pth_save = path_to_save+name_format.format(t)
    with open(pth_save, "xb") as output:
        imwrite(output, volume[t:t+1], ome=True, photometric="minisblack",
                planarconfig="contig", extrasamples=(), metadata=metadata)
