# Optional Trackastra tracking

Trackastra predicts associations between existing detections. Supply an
optional Trackastra 0.5.6 environment and a reviewed checkpoint. The
ordinary qlivecell install and model-free result loading use no
Trackastra imports. [PyPI release](https://pypi.org/project/trackastra/0.5.6/) ·
[Official checkpoints](https://github.com/weigertlab/trackastra-models/releases/tag/v0.3.0)

```python
from qlivecell import cellSegTrack, load_trackastra_model

model = load_trackastra_model("ctc", device="cpu")
experiment = cellSegTrack(
    image_path,
    results_path,
    analysis_channel=0,
    tracking_args={"method": "trackastra", "model": model, "mode": "greedy"},
)
experiment.import_segmentation(native_labels, axes="TZYX", label_scope="stack")
experiment.track()
```

The loader downloads the official checkpoint when needed. Use
`model_dir=path` for a local folder containing that checkpoint and its
YAML configurations. CPU validation covered `general_2d` on native YX
images and `ctc` on YX and ZYX, with a temporary singleton Z axis for the
3D checkpoint on YX input. Select `greedy_nodiv`, `greedy` or `ilp`. The
saved tracking settings record the mode, batch size, `delta_t`, checkpoint
name, software version and execution device. The model provenance
contains SHA-256 fingerprints of `model.pt`, `config.yaml` and
`train_config.yaml`. Earlier settings with a weights-only fingerprint
can still be read.

Trackastra sees the selected native measurement channel and detections.
Its spatial inputs use native sample coordinates and `delta_t` limits
links by observation steps. Calibration and elapsed acquisition times
are retained with the qlivecell acquisition. They do not rescale the
pretrained association model. A full input sequence is currently read
for the tracking call. Independent time windows can change associations
at and away from the cuts.

qlivecell takes associations from the solution graph and rewrites
identity values on the original instance partition. Every detection
retains its native sites, including graph-omitted and isolated instances.
The backend receives a separate writable mask buffer for its own
filtered output, which the adapter discards.
Unlinked detections receive fresh identities, a forward continuation
retains its identity across observed endpoints, and each daughter of a
binary split starts a fresh identity. Missing observations do not acquire
synthetic masks. A valid plan fits at most 65,535 distinct positive
stored identities. Existing curator annotations prevent the adapter from
relabeling those results. If `run()` will invoke Trackastra, it checks for
the runtime model and saved or active curator annotations before segmentation.
Direct `track()` calls use the same checks.

`experiment.trackastra_division_proposals` holds the proposals from the
current tracking call. Both daughters of a proposal must be observed
together. The endpoints reference positive stored values in the
relabeled acquisition and retain their original input references in
the measurements. Use `qlivecell.tracking_review.division_suggestions`
with `source="trackastra"` for read-only inspection. The experiment's
existing mitotic events remain the source of confirmed mitoses.

Reopen results using the ordinary `cellSegTrack(...).load()` workflow.
Review proposals are transient and the tracking settings are loadable
without a runtime model.

Trackastra's method and software are by Gallusser and Weigert. qlivecell
implements the native label preservation and the proposal conversion.
The CPU review uses the published software and the original weights.
[Trackastra paper](https://doi.org/10.1007/978-3-031-73116-7_27) ·
[Software](https://github.com/weigertlab/trackastra) ·
[Checkpoint repository license](https://github.com/weigertlab/trackastra-models/blob/main/LICENSE)
