"""Compare interior EDT and exact local thickness on two native grids."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from qlivecell import compute_local_thickness


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path("local_thickness.png"))
args = parser.parse_args()

# Sample a circular body and a curved extension directly on the native YX grid.
plane_spacing = (.6, .6)
y, x = np.ogrid[-17:18, -24:25]
y = y * plane_spacing[0]
x = x * plane_spacing[1]
plane = (x + 4.)**2 + y**2 <= 5.5**2
plane |= (x >= .5) & (x <= 11.) & ((y - .055 * x**2)**2 <= 1.0**2)

# Sample a tilted ellipsoid with a thin extension on an anisotropic ZYX grid.
volume_spacing = (1.8, .6, .9)
z, y, x = np.ogrid[-5:6, -17:18, -18:19]
z = z * volume_spacing[0]
y = y * volume_spacing[1]
x = x * volume_spacing[2]
longitudinal = .9 * (x + 4.) + .3 * z
height = .9 * z - .3 * (x + 4.)
volume = (longitudinal / 6.5)**2 + (y / 5.)**2 + (height / 4.1)**2 <= 1
volume |= (x >= .5) & (x <= 12.6) & (z**2 + (y - .22 * x)**2 <= 1.4**2)

plane_edt = ndi.distance_transform_edt(plane, sampling=plane_spacing)
volume_edt = ndi.distance_transform_edt(volume, sampling=volume_spacing)
plane_radius = compute_local_thickness(plane, spacing=plane_spacing)
volume_radius = compute_local_thickness(volume, spacing=volume_spacing)

panels = [
    ("2D mask · YX", "Y", plane_spacing, plane, plane_edt, plane_radius),
    ("Anisotropic 3D · YX section", "Y", volume_spacing[1:], volume[5], volume_edt[5], volume_radius[5]),
    ("Anisotropic 3D · XZ section", "Z", (volume_spacing[0], volume_spacing[2]),
     volume[:, 17], volume_edt[:, 17], volume_radius[:, 17]),
]
fig, axes = plt.subplots(4, 4, figsize=(13.2, 11), layout="constrained",
                         gridspec_kw={"height_ratios": [1., 1., 1., .85]})
for row, (title, axis, spacing, mask, edt, radius) in enumerate(panels):
    ny, nx = mask.shape
    extent = (0, nx * spacing[1], 0, ny * spacing[0])
    display = dict(origin="lower", extent=extent, interpolation="nearest", vmin=0.)
    maximum = float(plane_radius.max() if row == 0 else volume_radius.max())
    axes[row, 0].imshow(mask, cmap="gray_r", vmax=1., **display)
    axes[row, 0].set_title(title)
    axes[row, 1].imshow(np.where(mask, edt, np.nan), cmap="viridis", vmax=maximum, **display)
    radius_map = axes[row, 2].imshow(np.where(mask, radius, np.nan), cmap="viridis",
                                    vmax=maximum, **display)
    difference = axes[row, 3].imshow(np.where(mask, radius - edt, np.nan), cmap="magma",
                                     vmax=maximum, **display)
    axes[row, 1].set_title("Interior EDT")
    axes[row, 2].set_title("Exact local radius")
    axes[row, 3].set_title("Exact radius minus EDT")
    fig.colorbar(radius_map, ax=axes[row, 1:3], orientation="horizontal",
                 shrink=.64, label="Radius (µm)")
    fig.colorbar(difference, ax=axes[row, 3], orientation="horizontal",
                 shrink=.86, label="Difference (µm)")
    for ax in axes[row]:
        ax.set_xlabel("X (µm)")
        ax.tick_params(labelsize=8)
    axes[row, 0].set_ylabel(f"{axis} (µm)")

grid = axes[3, 0].get_subplotspec().get_gridspec()
for ax in axes[3]:
    ax.remove()
for column, (name, mask, edt, radius) in enumerate((
        ("2D foreground pixels", plane, plane_edt, plane_radius),
        ("Whole 3D foreground volume", volume, volume_edt, volume_radius),
)):
    hist = fig.add_subplot(grid[3, column * 2:column * 2 + 2])
    bins = np.linspace(0, radius.max(), 28)
    hist.hist(edt[mask], bins=bins, histtype="step", lw=1.6, color="tab:blue", label="Interior EDT")
    hist.hist(radius[mask], bins=bins, histtype="step", lw=1.6, color="tab:orange", label="Exact radius")
    hist.set(title=name, xlabel="Radius (µm)", ylabel="Native sites")
    hist.legend()

print(f"2D foreground {plane.sum()}, maximum radius {plane_radius.max():.6g} µm")
print(f"3D foreground {volume.sum()}, maximum radius {volume_radius.max():.6g} µm")
print(f"Local radius exceeds interior EDT at "
      f"{np.count_nonzero(plane_radius > plane_edt)} YX sites and "
      f"{np.count_nonzero(volume_radius > volume_edt)} ZYX sites.")
fig.suptitle("Inscribed digital balls measure thickness across the native object")
fig.savefig(args.output, dpi=155)
plt.show()
