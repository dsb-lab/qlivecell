# Developing qlivecell

Read the relevant source, tests and examples before editing. Follow the author's task-specific scientific and repository instructions. Consult the [architecture guide](docs/architecture.md) for the numerical and data-representation contracts.

## Architecture and readability

- Preserve recognizable execution pathways and original functions wherever they remain correct. Keep new numerical operations independent where possible. Public orchestration should call public operations when they already express the requested workflow.
- Prefer readable scientific Python, NumPy, explicit variables, ordinary loops and simple data structures. Add a helper when it makes responsibilities clearer. Avoid duplicating numerical implementations or introducing wrappers, classes and frameworks solely for uniformity.
- `qlivecell.analysis` is the integrated array-based toolbox for native YX and ZYX label rasters. Keep its numerical functions independent of models, `Cell`/`jitCell`, tracking, visualization and experiment I/O. Reuse these functions for workflow-level postprocessing. [Analysis guide](examples/analysis/README.md)
- Keep `qlivecell.registration` independent of saved-experiment I/O and tracking. Reuse the TIFF readers for standalone acquisitions and bind each source file to its resolved axes and checksum before normalizing to TZCYX. Its equal-grid YX and ZYX maps use reference-to-moving sample coordinates. Preserve field precision and the v1 interchange contract. Retain the original route separately when evaluating acquired support through composed maps. [Registration guide](examples/registration/README.md)
- Keep package-root exports, public parameters, meaningful defaults and saved experiment compatibility unless an approved change specifies otherwise. Review callers and existing examples before renaming or relocating public operations.

## Scientific and numerical contracts

- A mask's exact pixel or voxel membership is authoritative. Never reconstruct authoritative masks from outlines. Preserve original IDs and exclusive foreground ownership unless an operation explicitly defines a change. Treat zero background, external IDs, stored raster values and temporal labels as distinct conventions.
- Use *image* for YX, *stack* for spatial ZYX and *hyperstack* for acquisitions with time or channel axes. State array layout, channel order and working versus native sampling wherever relevant. Keep physical axis order explicit. Use the independent calibrated sizes of Y and X and the actual calibrated Z spacing for physical calculations.
- Preserve original acquisitions, curated segmentations, calibrations and prior results. Apply requested intensity preparation to model inputs. Reconstruct inferred labels on the native grid before authoritative measurement and persistence. Document thresholds, units, equality, ties and boundary assumptions where they can change scientific results.
- Native LAP defaults to last-position tracking and needs explicit opt-in for gap reconnection. Constant velocity uses calibrated acquisition times and changes position gates and costs. Native masks remain the basis for overlap and size. [Tracking guide](docs/tracking-and-curation.md#native-linear-assignment-lap)
- Respect the actual experimental hierarchy and documented replicate or pairing structure. Treat model agreement and synthetic references as the evidence they are. Add biological conclusions only when requested and supported.
- Prioritize correctness and maintainability over speculative optimization. Reuse numerical primitives with the required semantics. Inspect actual allocations and include realistic timing, memory and exact-result comparisons when optimizing.

## Scientific attribution and licensing

qlivecell builds on the contributions of the scientific and open-source bioimage-analysis communities.

- Cite original algorithms and relevant software implementations. Distinguish direct external integrations, adapted algorithms, independent implementations of established methods, and original qlivecell contributions.
- Explicitly acknowledge the source of borrowed scientific or computational strategies. Include method-specific references in source documentation, researcher-facing guides and notebooks.
- Review licensing compatibility before incorporating external source code. Preserve applicable licenses, copyright notices and attribution requirements.
- For linear assignment tracking, acknowledge established LAP methodology, including [Jaqaman et al. (2008)](https://doi.org/10.1038/nmeth.1237). Cite [TrackMate](https://doi.org/10.1016/j.ymeth.2016.09.016) when discussing or adapting its particular strategies. Describe independent TrackMate-inspired implementations separately from executions of the external software.

## Validation and examples

- Validate normal public entry points as well as targeted numerical cases. Include controls for invalid inputs, calibration, boundaries, identity capacity and failure cleanup where relevant. Report actual tests, skips and discrepancies. Reuse locked evidence when source, data and runtime equivalence have been verified.
- Keep notebooks educational. Use small sequential cells, describe input provenance, selection, units and variables before calculations, and keep each complete figure in one cell. Show original images and masks alongside relevant intermediates and results. Use the actual library implementations. Keep formal numerical comparisons in tests.
- Execute affected notebooks in fresh kernels when feasible and inspect the outputs. Preserve stored results for unchanged notebooks. Define equations and physical axes clearly and keep figure colors consistent where identities correspond.

## Dependencies and repository safety

- Use established dependencies and separate validated backend environments where required. Changes to package metadata, environments, datasets and checkpoints need task-specific authorization. Do not fetch private data into public examples.
- Prepare unapproved changes in an isolated candidate. Record the opening revision, index, relevant file hashes, exact patches and reproducible validation. Production integration requires author approval for the specific candidate. An autonomous investigation or candidate campaign grants no standing production authorization.
- Never stage, unstage, commit, push or reset repository changes. Treat remote GitHub repositories as strictly read-only, including branches, issues, pull requests and releases. Verify that unrelated files, environments, datasets and prior archives are preserved.
- Maintain [ROADMAP.md](ROADMAP.md) as the authoritative development record. Update the relevant milestone after each approved integration or author decision. Record the completed scope, remaining work and acceptance criteria. Keep investigation results, isolated candidates, author approval and production integration distinct. Keep detailed evidence in the development archive.
