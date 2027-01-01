# Tracking notebook inputs

## Synthetic cases and numerical evidence

The eight compressed fixtures are the original TRACK-00 arrays preserved in
`qlivecell-extended-remote-review-phase-04-2026-12-31.tar.gz` under
`replay-data/synthetic/fixtures`. They use seed 20261228. Each contains
native TZYX images, fixed instance labels, truth, ZYX spacing and observation
times. The notebooks load them unchanged. The small ellipse and crowded
translation controls are generated deterministically by the teaching helper.
The bundled `_tracking_scores.py` is the archive's original independent
matching and scoring implementation, with same-time one-to-one mask-to-truth
matching at IoU ≥ 0.5. Continuation recall is conditional on reference-resolved
detections.

`archived-live-continuations.csv` selects the Greedy centroid, historical
Hungarian distance and lateral-linear adjacent LAP rows from the archived
`replay-data/prior/tables/annotated.csv`. The inputs were curated nuclear
positions from the LIVEtools sample data at revision
`69ddf6c4451d8adce4bd78efc460fe87ed9234f5`. The original sample license notice
is included. The rows cover windows of two recordings, including a dropout
variant of one window. The continuation counts exclude division edges.
The archived case rows are point-based and use their original configurations.
Blank timing fields indicate no recorded timing for that row.
[LIVEtools sample data](https://github.com/johnmurraylab/LIVE_tools/tree/69ddf6c4451d8adce4bd78efc460fe87ed9234f5/sample_data) ·
[Gan et al. (2026)](https://doi.org/10.17912/micropub.biology.001933) · [MIT notice](LIVE-LICENSE.md)

`dense-profile.csv` records three fresh local CPU processes on the same
two-observation crowded teaching pair with 24 detections per observation.
The recorded warm `track()` wall time follows one warm-up. Linux peak RSS
includes Python, imports, TIFF and label I/O, warm-up and the measured run.
These are small examples with a common call path. The probe does not isolate
memory owned by the solver or characterize large-acquisition scaling.
[Profile driver](../profile_dense.py)

## Local Cell Tracking Challenge excerpts

The optional cells use the already available training ZIPs read-only.
Use the datasets in accordance with the CTC terms. Public scientific use
outside the challenge requires the organizers' explicit permission.
The repository and review archive contain no CTC image, mask, reference
annotation or rendered field. Run the notebooks locally with
`QLIVECELL_CTC_DIR` set to the folder containing the two ZIP files to see
the overlays. [CTC data-use conditions](https://celltrackingchallenge.net/datasets/) ·
[Maška et al. (2023)](https://doi.org/10.1038/s41592-023-01879-y)

| Training ZIP | Selections and sampling |
| --- | --- |
| `DIC-C2DH-HeLa.zip` | Sequence 01, frames 32–35 for Greedy and the comparison, 32–34 for the Hungarian example. DIC images with 0.19 µm Y and X sampling, nominal 10 min steps. [Training data](https://data.celltrackingchallenge.net/training-datasets/DIC-C2DH-HeLa.zip) · [Acquisition and provider](https://celltrackingchallenge.net/2d-datasets/) |
| `Fluo-N3DH-CHO.zip` | Sequence 01, frames 0–3 for the comparison and 0–2 for the Hungarian example. Native fluorescence stacks at ZYX spacing (1.0, 0.202, 0.202) µm, nominal 9.5 min steps. [Training data](https://data.celltrackingchallenge.net/training-datasets/Fluo-N3DH-CHO.zip) · [Acquisition and provider](https://celltrackingchallenge.net/3d-datasets/) |

For each window, `01_ST/SEG` silver reference masks supply the same
observed detections to all selected configurations. The `01_GT/TRA` gold
tracking marker raster anchors the reference identity when a mask and marker
are each other's sole overlapping object. Ambiguous or absent marker matches
are unscored. This measures continuation linking on the provided detections
under a local correspondence rule. The short windows cannot establish
independent test-set performance or a Cell Tracking Challenge score.
