"""Segment and track a single-plane time lapse with Cellpose-SAM v2."""

from argparse import ArgumentParser
from pathlib import Path

from qlivecell import cellSegTrack


if __name__ == "__main__":
    # Paths may point to a generated dataset and a separate results directory.
    here = Path(__file__).resolve().parent
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=here / "data" / "AGM_2Dexample")
    parser.add_argument("--results", type=Path, default=here / "segtrack" / "2Dexample-cpsam_v2")
    parser.add_argument("--no-gui", action="store_true", help="Run or reopen without opening the correction window.")
    options = parser.parse_args()
    path_data = options.data.resolve()
    path_save = options.results.resolve()
    if path_save == path_data or path_data in path_save.parents:
        parser.error("Choose a results directory outside the input dataset.")
    reopening = (path_save / "info.json").is_file()
    if not reopening and path_save.exists() and (not path_save.is_dir() or any(path_save.iterdir())):
        parser.error(f"{path_save} already exists without info.json. Choose a fresh --results directory.")

    # Cellpose segments each YX plane independently using source channel 0.
    # The independently selected analysis_channel supplies native intensities
    # for center measurements.
    segmentation_args = {}
    if not reopening:
        from importlib.metadata import version

        from cellpose import models

        checkpoint = "cpsam_v2"
        if not version("cellpose").startswith("4.") or checkpoint not in models.MODEL_NAMES:
            parser.error("This example requires Cellpose 4 with the cpsam_v2 checkpoint.")
        model = models.CellposeModel(gpu=True, pretrained_model=checkpoint)
        loaded_checkpoint = Path(model.pretrained_model).resolve()
        expected_checkpoint = (models.MODEL_DIR / checkpoint).resolve()
        if loaded_checkpoint != expected_checkpoint or loaded_checkpoint.name != checkpoint:
            parser.error(f"Expected {checkpoint} from the Cellpose model cache, got {loaded_checkpoint}.")
        print(f"Cellpose checkpoint {loaded_checkpoint} on {model.device}")
        segmentation_args = {
            "method": "cellpose2D",
            "model": model,
            "input_channels": [0],
            "normalize": True,
        }

    # The artificial movie already contains blur. Use Cellpose normalization
    # alone and keep the default diameter, flow and mask thresholds.
    # Optional preprocessing runs in order on temporary segmentation inputs.
    # Plane scope treats each YX plane separately. Volume scope uses the ZYX
    # observation. Channels stay independent and measurements use native images.
    preprocessing_args = []

    # A single optical plane needs no cross-plane reconstruction.
    concatenation3D_args = {"do_3Dconcatenation": False}

    # The legacy TIFFs lack physical pixel sizes. The greedy tracker links
    # mutual nearest neighbors within 50 native pixels between observations.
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
    # Use point clicks to draw outlines. Backup steps are for manual curation.
    error_correction_args = {
        "backup_steps": 10,
        "line_builder_mode": "points",
    }
    # Batches limit loaded observations. One shared frame provides context
    # across a boundary while reviewing or correcting tracks.
    batch_args = {
        "batch_size": 40,
        "batch_overlap": 1,
        "name_format": "t{:04d}",
    }

    try:
        cST = cellSegTrack(
            path_data,
            str(path_save),
            segmentation_args=segmentation_args,
            preprocessing_args=None if reopening else preprocessing_args,
            concatenation3D_args=concatenation3D_args,
            tracking_args=tracking_args,
            error_correction_args=error_correction_args,
            plot_args=plot_args,
            batch_args=batch_args,
            analysis_channel=0,
        )
        if reopening:
            # Reuse persisted rasters without loading a model or running inference.
            cST.load()
    except (ValueError, KeyError, OSError) as exc:
        if not reopening:
            raise
        parser.exit(1, f"Could not reopen {path_save}: {exc}\nUse a fresh --results directory.\n")

    if not reopening:
        cST.run()
    if not options.no_gui:
        cST.plot()
