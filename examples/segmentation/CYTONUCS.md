# CytoNucs segmentation

CytoNucs is a pretrained nested instance segmentation method using StarDist-guided proposals and prompted mask refinement to predict biological structures and their parent-child relationships. A model can predict cells and nuclei, or a further nested level such as nucleoli. qlivecell's `cytonucs2D` and `cytonucs3D` methods select one instance raster from the upstream prediction. The exact upstream layer name `cytoplasm` denotes the whole-cell mask, including nuclear regions.

## Checkpoints and microscopy modalities

The checkpoint configuration defines the available `levels`, model dimensionality, input channel count, geometry, and calibrated inference settings. Select a model trained for the relevant acquisition modality, staining, object scale and sampling. The following are representative entries in the pinned model collection. The HeLa and synthetic checkpoints have been validated with the qlivecell shared runtime.

| Checkpoint | Intended input | Biological layers and channel convention |
|---|---|---|
| `helacytonuc_e7_clean` | 2D HeLa fluorescence | Nucleus, cytoplasm. RGB red cytoplasmic stain, blue DAPI, unused green. |
| `tissuenet_e7_b32` | 2D multiplexed tissue fluorescence | Nucleus, cytoplasm. RGB green nuclear stain, blue membrane stain, unused red. |
| `bbbc020_e7` | 2D mouse macrophage fluorescence | Nucleus, cytoplasm. Merged RGB CD11b red and DAPI blue. |
| `e_zaug`, `cyto_fullres` | 3D HeLa–MRC-5 spheroid fluorescence | Nucleus, cytoplasm. The authors' RGB composite, with respective half and full lateral sampling. |
| `h3l_syn_2l_rerun` | Synthetic 3D fluorescence | Nucleus, cytoplasm. Three original synthetic RGB channels. |
| `h3l_syn_rerun` | Synthetic 3D fluorescence | Nucleolus, nucleus, cytoplasm. Three original synthetic RGB channels; upstream adds the pair-code channels internally. |
| `kits_e8` | 3D abdominal CT | Mass, kidney. One CT channel with the authors' HU preparation and sampling. |

See the [pinned model card](https://huggingface.co/Podtyazhki1337/cytonucs/blob/ae5382bfe47c6f90b551fbc98a1ce028fd02c790/README.md) for the full selection, including variants and channel-specific dataset converters. The authors' [pinned source](https://github.com/podtyazhki1337/Cyto-Nucs-Stardist-2D-3D/tree/e77ab5e3170671c7990f079ab9904d8ab6eb1475) uses top-level importable Python modules.

## Optional runtime and local checkpoint files

CytoNucs is optional. Its source is a separate checkout with script-based imports. Make the pinned source directory available on `PYTHONPATH`, alongside the installed qlivecell or a candidate `src` directory. Obtain the desired checkpoint directory from the pinned model collection. Retain `config.json`, the HDF5 weights, `geometry.json`, the architecture sidecar, calibrated inference sidecars and any pair or mask calibration files supplied for that checkpoint. The initialization helper uses the upstream configuration resolver, model builder, weight loader and calibration reader. It returns `(predictor, config, calibration, thresholds)` with the initialized weights and inference settings in memory. Configure TensorFlow device visibility and memory growth before initialization. The helper uses only local files supplied by the caller.

The tested shared-runtime profile uses Python 3.11.14, `tensorflow-cuda13==2.22.0`, Keras 3.12.0, NumPy 2.2.6, StarDist 0.9.2, CSBDeep 0.8.2, h5py 3.14.0, ml-dtypes 0.7.0 and compatible compiled libraries. These versions were verified on an RTX 5060 Ti (compute capability 12.0) with NVIDIA driver 595.112.07. The tested wheel profile uses CUDA 13.0-family libraries, cuDNN 9.12.0.46 and **`nvidia-nvvm==13.0.48`**, which supplies the compiler bitcode needed by TensorFlow's compiled GPU operations. The exact constraints and full freeze are retained in the CYTONUCS-GPU-01 development archive. The older author-tested TensorFlow 2.18 and CUDA 12.5 profile ran on CPU in CYTONUCS-01; its Cast kernel failed on this Blackwell GPU. The shared runtime resolves that incompatibility.

To reproduce the validated environment on this workstation, use the existing `cytonucs-qlc` interpreter or create an unused isolated Python 3.11 environment using the frozen profile from CYTONUCS-GPU-01. In a newly created environment only, the following commands reproduce the complete dependency freeze and install qlivecell from the source checkout. Replace the archive path to match the local copy.

```bash
export CYTONUCS_GPU_ARCHIVE=/path/to/cytonucs-gpu-01-shared-runtime-2026-12-22
python3.11 -m venv /path/to/new-cytonucs-qlc
source /path/to/new-cytonucs-qlc/bin/activate
sed '/^qlivecell @ /d' "$CYTONUCS_GPU_ARCHIVE/environment-freeze.txt" > /path/to/new-cytonucs-qlc/frozen-dependencies.txt
python -m pip install -r /path/to/new-cytonucs-qlc/frozen-dependencies.txt
python -m pip install --no-build-isolation --no-deps .
python -m pip check
```

For the tested Python 3.11 pip CUDA library layout, set the runtime paths before importing TensorFlow. The source and weights from the previous archive can be used directly, with `PYTHONPATH` also pointing to the candidate `src` when reviewing an isolated candidate.

```bash
source_dir="$CYTONUCS_GPU_ARCHIVE/upstream/Cyto-Nucs-Stardist-2D-3D-e77ab5e3170671c7990f079ab9904d8ab6eb1475"
export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
site_dir="$VIRTUAL_ENV/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="$(find "$site_dir/nvidia" -type d -name lib | paste -sd:)"
export PATH="$site_dir/nvidia/cu13/bin:$PATH"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$site_dir/nvidia/cu13"
export CUDA_VISIBLE_DEVICES=0
```

Use `CUDA_VISIBLE_DEVICES=""` before the Python process or kernel starts to use CPU execution. The original CPU profile was validated independently on the same weights and inputs. See the [TensorFlow CUDA 13 distribution](https://pypi.org/project/tensorflow-cuda13/2.22.0/) and [NVIDIA CUDA Python installation guide](https://nvidia.github.io/cuda-python/cuda-bindings/13.3.1/install.html). Ordinary qlivecell use and model-free reopening require only the existing qlivecell dependencies. The optional upstream imports occur during model initialization and inference.

The upstream source is distributed under [MIT](https://github.com/podtyazhki1337/Cyto-Nucs-Stardist-2D-3D/blob/e77ab5e3170671c7990f079ab9904d8ab6eb1475/LICENSE). The [checkpoint collection's license statement](https://huggingface.co/Podtyazhki1337/cytonucs/blob/ae5382bfe47c6f90b551fbc98a1ce028fd02c790/README.md#licence) releases the weights for research use, with dataset-specific conditions. TissueNet-trained weights inherit the dataset's modified Apache 2.0 non-commercial conditions; KiTS23-trained weights inherit CC BY-NC-SA 4.0. Check the applicable checkpoint-specific terms for the intended use and redistribution.

## 2D workflow and explicit channel packing

Use `input_channels` to select original acquisition channels in a specified order. `channel_packing` optionally maps positions of **the selected and prepared channels** into model channel slots. An integer entry copies that selected channel. A `None` entry supplies a zero-filled unused model channel. The number of entries must equal the model's `n_image_channels`. When `channel_packing=None` the selected prepared channel order and count are preserved. Indices must be nonnegative integers within the prepared array. Explicit repeated positions repeat a channel, when required by a model convention. qlivecell validates the packing against the effective channel count after any configured channel-changing preprocessing, such as channel combination.

Consider the IF54 acquisition with these four original channels.

| Acquisition index | Signal | Position after `input_channels=[2, 0]` |
|---:|---|---:|
| 0 | DAPI | 1 |
| 1 | Other fluorescence | — |
| 2 | GFP | 0 |
| 3 | Other fluorescence | — |

The HeLaCytoNuc checkpoint expects an appropriate cytoplasmic signal in red, unused green and DAPI in blue. `channel_packing=[0, None, 1]` produces the following mapping.

| Model channel | Selected channel position | Original acquisition channel |
|---|---:|---:|
| Red | 0 | 2 (GFP) |
| Green | `None` | Zero-filled |
| Blue | 1 | 0 (DAPI) |

```python
import tensorflow as tf
from qlivecell import cellSegTrack, load_cytonucs_model

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

model = load_cytonucs_model(config_path, weights_path)
print(model[1].levels, model[1].n_image_channels)

segmentation_args = {
    "method": "cytonucs2D",
    "model": model,
    "input_channels": [2, 0],
    "channel_packing": [0, None, 1],
    "target": "cytoplasm",
}
CT = cellSegTrack(path_to_data, path_to_save,
                  segmentation_args=segmentation_args, analysis_channel=2)
CT.segment()
```

Every acquisition and model channel position in the example is zero-based. `analysis_channel=2` selects the native GFP channel for measurements and remains independent of the model input mapping. TIFF axes and native calibration are handled by qlivecell's TIFF reader. The supplied IF54 example uses the original four-channel plane selected from T=0, Z=9, with native lateral spacing of approximately 0.568738 µm. HeLa-trained weights exhibit substantial domain mismatch on this specimen. The [2D example](cytonucs2D.ipynb) also predicts the nuclear layer on the official held-out HeLa 2408 image with the same model, showing its intended fluorescence convention.

`cytonucs2D` segments each prepared CYX plane and returns one native YX raster. A multi-Z acquisition can use qlivecell's existing optional cross-Z concatenation to associate sections. Set `concatenation3D_args={"do_3Dconcatenation": False}` when separate plane instances are desired. For a single plane, the example disables concatenation.

## 3D workflow and channel identity

Use a volumetric checkpoint and the `cytonucs3D` method. With an already correctly ordered three-channel acquisition, the configuration is simply

```python
segmentation_args = {
    "method": "cytonucs3D",
    "model": model,
    "input_channels": [0, 1, 2],
    "channel_packing": None,
    "target": "nucleus",
}
CT = cellSegTrack(path_to_data, path_to_save,
                  segmentation_args=segmentation_args, analysis_channel=0)
CT.segment()
```

The [3D example](cytonucs3D.ipynb) uses the official synthetic volume and a two-level checkpoint. The adapter passes the prepared ZCYX data as ZYXC to upstream and returns the selected native ZYX raster. Its positive instance IDs apply across Z, including disconnected sections of the same upstream instance. Native 3D segmentation uses those volumetric identities directly, so cross-Z concatenation is unnecessary.

The checkpoint determines its own normalization, tiling, proposal thresholds, mask quality gates, learned grids and anisotropic rays. For instance, the two- and three-level synthetic models use a training voxel aspect of `[2.5, 1, 1]`; the spheroid checkpoints were trained at different anisotropic sampling. These model settings remain in force. Native qlivecell calibration is used for scientific measurements and the ordinary explicit preprocessing API. No checkpoint-driven resampling is inferred from TIFF calibration. Choose a checkpoint and acquisition scale appropriate to the biological objects. When a user explicitly configures spatial preprocessing, qlivecell runs the model on the prepared grid and restores the selected labels to the native grid using its existing label restoration machinery.

## Saving, reopening and limitations

`target` must be a biological level supplied by the initialized model configuration. The validated microscopy models expose `nucleus`, `cytoplasm`, and, for the three-level model, `nucleolus`. Each `CT.segment()` run stores one selected nonnegative integer instance raster following the existing qlivecell label-capacity and geometry rules. To inspect another layer, initialize a separate results directory and select the other target. The upstream hierarchy may be predicted again during that call.

```python
reopened = cellSegTrack(path_to_data, path_to_save)
reopened.load()
# In a desktop session with the GUI dependencies:
# reopened.plot()
```

Current conventional qlivecell persistence stores the single selected layer. Parent-child relationships and simultaneous overlapping biological layers are outside this backend's persistence and tracking model. Record checkpoint identity, source revision, target, packing and other inference provenance with each experiment, as the example notebooks do. Saved native labels and source association suffice for model-free reopening and ordinary correction. GPU performance and memory depend on the input and model, and CPU/GPU prediction boundaries may differ slightly. Native-mask equality through saving and reopening is a separate property from biological prediction accuracy.
