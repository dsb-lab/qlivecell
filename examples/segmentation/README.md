# Cellpose dependency profiles

The [segmentation guide](../../README.md#cellpose-segmentation) explains qlivecell’s Cellpose methods. The [DINO tracking example](cellposeDINO.ipynb) and [four-checkpoint comparison](cellpose_comparison.ipynb) use Cellpose 4. Keep Cellpose 3 and Cellpose 4 in separate Python environments because they use the same `cellpose` distribution. The qlivecell extras are `cellpose3` and `cellpose`, respectively. Install DINOv3 separately for the DINO checkpoints.

## Tested configurations

The table summarizes the validated Linux profiles. All three used CPython 3.11.18, PyTorch 2.8.0 with the CUDA 12.8 wheel and TorchVision 0.23.0 with the matching CUDA wheel. These are key pins from the tested configurations.

| Profile | Cellpose | NumPy | SciPy | DINO-specific pins |
| --- | --- | --- | --- | --- |
| Recommended Cellpose 4 | 4.2.1.1 | 1.26.4 | 1.15.3 | Pinned DINOv3 0.0.1 and OmegaConf 2.4.0 |
| Tested Cellpose 4 with NumPy 2 | 4.2.1.1 | 2.3.5 | 1.16.3 | Pinned DINOv3 0.0.1 and OmegaConf 2.3.0 |
| Legacy Cellpose 3 | 3.1.1.2 | 1.26.4 | 1.15.3 | `cyto3` does not use DINOv3. Cellpose 3.1.1.2 requires NumPy below 2.1. |

## DINOv3 and pretrained checkpoints

Use DINOv3 source revision `6876159a11b4df116f30f667f8c9888617df0751`, which requires Python 3.11 or newer. Its dependencies include PyTorch, TorchVision, TorchMetrics, OmegaConf, ftfy, regex, scikit-learn, submitit and termcolor. [Pinned DINOv3 source](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751) · [DINOv3 licence](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md)

Cellpose 4.2.1.1 supports `cpsam`, `cpsam_v2`, `cpdino` and `cpdino-vitb`. Pass the registered name or the local weight file to `pretrained_model`. Cellpose downloads a named checkpoint if it is missing. For offline use, set `CELLPOSE_LOCAL_MODELS_PATH` before importing Cellpose and place the downloaded weights there with their registered filenames. Inspect `model.pretrained_model` to verify the selected checkpoint. The Cellpose DINO path initializes the encoder without pretrained weights and loads the Cellpose checkpoint, so it needs no separate Meta checkpoint. [Cellpose checkpoint registry](https://huggingface.co/mouseland/cellpose-sam/tree/main)

Use `gpu=False` for CPU inference. For CUDA, verify `torch.cuda.is_available()` and confirm the selected `model.device`. The CUDA validation used an NVIDIA RTX 3060 with driver 580.196.11. The tested mixed-device configuration used Cellpose on CUDA and StarDist on CPU. To reproduce that device assignment, hide GPU devices from TensorFlow before it initializes them while leaving CUDA visible to PyTorch.
