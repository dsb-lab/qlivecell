# Installation and troubleshooting

qlivecell declares Python 3.11 or later. The source checkout identifies version 0.1.0 in [pyproject.toml](../pyproject.toml). The tested core profile uses CPython 3.11.18. Other tested backend versions are recorded in the segmentation profile guide. A compatible build for one backend does not establish coexistence with another backend.

## Install from a checkout

Create and activate a dedicated Python environment. For example, on a POSIX shell:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Developers can use `python -m pip install -e .` for an editable source install. The base dependencies include NumPy, SciPy, scikit-image, scikit-learn, Numba, Matplotlib, tifffile, CSBDeep and Munkres. The base install supports classical or custom segmentation, importing labels, tracking and model-free reopening. A Jupyter frontend and a kernel using the selected environment are needed for notebooks. [Python packaging guide](https://packaging.python.org/en/latest/tutorials/installing-packages/)

## Optional extras

Install the extra that matches the workflow in its own compatible environment. The examples below assume the source directory is the current directory.

| Workflow | Example command |
| --- | --- |
| Cellpose 4 | `python -m pip install '.[cellpose]'` |
| Cellpose 3 | `python -m pip install '.[cellpose3]'` |
| StarDist with CPU TensorFlow | `python -m pip install '.[stardist,tensorflow]'` |
| StarDist with TensorFlow CUDA 12 on Linux | `python -m pip install '.[stardist,cuda12]'` |
| StarDist with the CUDA 13 TensorFlow distribution on Linux | `python -m pip install '.[stardist,cuda13]'` |
| PyQt6 display | `python -m pip install '.[qt]'` |
| Napari viewer | `python -m pip install '.[napari]'` |

StarDist requires an initialized model and an appropriate TensorFlow/Keras runtime. `StarDist2D.from_pretrained("2D_versatile_fluo")` can download its checkpoint on first use. Choose one TensorFlow distribution per environment. The `cuda13` extra installs `tensorflow-cuda13`, whose files share the `tensorflow` namespace with the ordinary distribution. qlivecell rejects having both installed. GPU availability depends on the platform, wheel, driver and runtime. [TensorFlow installation](https://www.tensorflow.org/install/pip) · [TensorFlow CUDA 13 distribution](https://pypi.org/project/tensorflow-cuda13/)

Use one Cellpose generation per environment. Use the documented PyTorch build for your platform and driver when choosing CUDA. Verify `torch.cuda.is_available()` and check the initialized model's device. Use `gpu=False` for CPU inference. Install DINOv3 separately for Cellpose-DINO checkpoints. Keep the separate Cellpose and micro-SAM profiles, which have different owners of the `segment_anything` import namespace. [PyTorch installation](https://pytorch.org/get-started/locally/) · [Tested model profiles](../examples/segmentation/README.md)

Optional backends without an install extra have separate requirements. Consult the profile or notebook before creating an environment for [InstanSeg](../examples/segmentation/instanseg2D.ipynb), [micro-SAM](../examples/segmentation/README.md#micro-sam-dependency-profile), [CellSeg3D](../examples/segmentation/README.md#cellseg3d-dependency-profile), [Omnipose](../examples/segmentation/README.md#omnipose-dependency-profile), [PanSeg](../examples/segmentation/README.md#panseg-3d-dependency-profile) or [CytoNucs](../examples/segmentation/CYTONUCS.md). The listed runtimes are evidence for their stated platforms and tasks. Read the upstream terms for the checkpoint and any model code before acquiring or redistributing it.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Model, dependency or device import fails | Activate the example's intended kernel environment. Run `python -m pip check`, then import the backend and verify the device on the initialized model. Shared namespace conflicts also require import-level checks. |
| TIFF axes are ambiguous | Supply the actual axis order in `batch_args["axes"]` at construction. [TIFF axes](images-and-results.md#tiff-input-axes) |
| Masks fail to reopen | Use the original images and compatible source filename, axes, conversion and calibration settings. Keep the expected raster filenames. [Source association](images-and-results.md#source-association-on-reopening) |
| Physical thresholds lack calibration | Supply native ZYX spacing or choose the supported pixel/plane mode for that operation. [Experiment calibration](images-and-results.md#experiment-calibration) |
| A script runs without a display | Set `MPLBACKEND=Agg` before starting Python. Interactive correction needs a supported interactive backend. |

On Linux, qlivecell prefers Qt's Wayland plugin in a Wayland session and can include XCB when `DISPLAY` is set. Set `QT_QPA_PLATFORM` before creating a Qt application. To inspect Qt plugin loading, try `QT_DEBUG_PLUGINS=1 QT_QPA_PLATFORM=wayland python your_script.py`. On X11 or XWayland, try `QT_QPA_PLATFORM=xcb` for one run and check for required system libraries such as `libxcb-cursor0` on Ubuntu. For headless Qt checks, set `QT_QPA_PLATFORM=offscreen MPLBACKEND=QtAgg`. [Qt platform selection](https://doc.qt.io/qt-6/qpa.html#selecting-a-qpa-plugin) · [Qt runtime requirements](https://doc.qt.io/qt-6/linux-requirements.html)
