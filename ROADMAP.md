# qlivecell development roadmap

This roadmap records the status of `modernization` for 0.1.0 as of 31 December 2026. **Integrated** means present in the production working tree. An **isolated candidate** is an implementation submitted for review. **Investigation complete** means evidence is available for a decision. Author approval and integration are recorded separately.

**Working tree and HEAD.** Committed HEAD `d14358d` contains TRACK-06 and the scientific attribution policy. TRACK-07, TRACK-16A/B and the final native LAP nomenclature are integrated in the working tree. **Reported integration baseline.** 5,024 tests and 291 subtests passed with zero failures or skips.

Each entry gives the delivered scope or existing evidence and the next step or acceptance criteria. Original milestone identifiers are retained. The public guides describe how to use the current code. [Documentation index](docs/README.md) · [Development conventions](AGENTS.md)

## Completed and integrated milestones

| Milestone | Objective and integrated result | Acceptance and follow-up |
| --- | --- | --- |
| Early integrity modernization | Make native mask membership authoritative. Repair Cell/jitCell copying and conversion, identity reallocation and propagation, native edits and time navigation. Outlines support display. | Exact native ownership and stable identities across correction, save and reopen. Broader audit findings are tracked below. |
| M2, including M2.4, M2.5, M2.6 and M2.7.1 | Establish ordered TIFF inputs and saved source association, independent ZYX spacing and acquisition timing, original dtype by default, safe OME-TIFF and BigTIFF writing and label export. Reject unsupported linked multifile OME-TIFF. | Preserve source pixels, calibration, observation order and legacy reopening. Selective reads, time selection and new layouts belong to DATA and M10. [Image and result formats](docs/images-and-results.md) |
| M3.1, M3.2a–e, M3.4/M3.4a and SEG-05/SEG-06 | Audit segmentation and define model channels, segmentation-only preprocessing, native mask ownership and calibrated reconstruction. Integrate 34 preprocessing operations, fixed intensity and percentile controls, Custom2D/3D, Watershed2D/3D and Sobel2D. | Maintain reference image and native geometry parity. Training and backend compatibility remain separate. [Preprocessing catalogue](examples/preprocessing/README.md) |
| Native segmentation expansion | Extend the catalogue to 17 methods, eight direct volumetric. Integrations cover InstanSeg, Omnipose, 2D and 3D micro-SAM (including volumetric APG), CellSeg3D with WNet3D output selection, PanSeg and CytoNucs, alongside the original Cellpose and StarDist families. Cellpose-DINO is documented under the existing Cellpose methods. | Keep model-specific input, native reconstruction and model-free reopen checks. Publish only verified backend installation profiles and document inference limitations. [Segmentation backends](docs/segmentation.md) |
| TRACK-01, TRACK-02, TRACK-03 and API-01 | Fix empty observations for Greedy and Hungarian, run tracking from two observations, and expose `segment()` and `track()`. `run()` orchestrates both. | Preserve fresh IDs after empties, saved geometry, calibration and model-free reopen. Further tracking science belongs to M4. [Tracking and curation](docs/tracking-and-curation.md) |
| TRACK-04A, TRACK-04B and TRACK-04C | Exclude axial-ineligible Greedy pairs, validate Hungarian cost vectors and avoid inactive Hungarian pairwise features. | Preserve eligible Greedy ties, valid Hungarian costs and assignments, and saved results. Finite signed weights and repeated names retain their legacy behavior. |
| TRACK-05 · Tracking centers | Select geometric or fluorescence-weighted centers in an occupied XY section or full native volume. Explicit representative-plane configurations default to maximum area. | Historical settings and Hungarian size and shape definitions retain their original behavior. Verified native calibration, geometry and saved result parity. [Tracking centers](docs/tracking-and-curation.md#choose-tracking-centers) |
| TRACK-06 · Native linear assignment | Offer opt-in one-to-one temporal assignment using calibrated inclusive gates, normalized lateral cost and an explicit unmatched cost per endpoint. | Preserve original mask geometry, Greedy and historical Hungarian defaults, fresh identities, saved-results compatibility and existing tie behavior. [Tracking guide](docs/tracking-and-curation.md) |
| TRACK-07 · Native association costs | Add independently weighted distance, native overlap and size. Support linear or squared lateral distance and IoU or relative overlap. | Normalize active weights, preserve the default TRACK-06 assignments, and allow resolved settings to round-trip through saved metadata. [Tracking guide](docs/tracking-and-curation.md) |
| TRACK-16A / TRACK-16B · Core native frame-to-frame LAP tracker | Complete the adjacent-observation tracker with lateral, Euclidean and independently normalized anisotropic distance costs and opt-in `connected_components` assignment. Public method `lap` writes canonical metadata. The `assignment` alias reads and reuses old settings. | Dense remains the default and compatibility reference. Verify calibrated gates, mask and identity parity, explicit nonmatches, and equal-optimum solver behavior. [Tracking guide](docs/tracking-and-curation.md#native-linear-assignment-lap) |
| IMPORT-01–IMPORT-06 | Import native arrays, ordered iterables, NPY/TIFF and acquisition-indexed directories. Support plane, stack and track identity scopes, explicit axes, configurable background and compact mappings. Ship an import guide and executable examples. | Preserve masks and external identities as requested, reject overflow and incomplete sources, stage new results safely, and support model-free tracking and reopen. [Import guide](examples/import_segmentation/README.md) |
| FIX-01 (ARCH-01 A1), FIX-02 scope (A4), A2 and A3 | Check saved raster shape before use and writes in the covered paths. The subsequent checkout validates batch sizes and overlaps, restores the stored center convention and uses axis-specific display transforms. The `CT_info` terminology migration also shipped with legacy metadata reading. | Preserve valid schedules, exact saved geometry and old results. Shape validation alone cannot establish registration. Broader navigation, write and dimension conventions remain open. |
| COMB-01, COMB-02, COMB-03A and COMB-03B | Provide exact instance overlaps, complementary combination, reference-based consensus and symmetric consensus. | Keep native ownership and each method's threshold, matching, source provenance and conflict semantics. Review persistence of reports separately. [Combined segmentation](examples/segmentation/COMPLEMENTARY.md) |
| COMB-04A, COMB-04B, COMB-04C.1 and COMB-04C.2 | Add reference-guided contraction and instance QC in YX and calibrated ZYX, with physical volumetric radii and native-grid subset protection. | Preserve valid historical 2D results and diagnostics, target IDs and ownership. Validate 3D against full-volume reference calculations. |
| COMB-05A–COMB-05D | Add exact native local thickness, thresholded protrusion identification, reconnection and opt-in instance-level geometry recovery. | Preserve original foreground ownership and exact recovery-disabled behavior. Fluorescence screening remains COMB-05E. |
| COMB-06A–COMB-06C | Add named sources, independent preparation and cross-Z settings, observation-first multi-model inference and ordered combination and refinement. Publish the final segmentation and release intermediates after last use. | Keep dictionary and singleton behavior and demonstrate standalone sequential parity. Intermediate prediction persistence belongs to DATA-04 / COMB-06D. [Named-source workflow](examples/segmentation/SEGMENTATION_SOURCES.md) |
| ZASSOC-01A, ZASSOC-02, ZASSOC-03B.1, ZASSOC-03B.2 and ZASSOC-03B.2B | Preserve legacy banded overlap results, validate active settings, separate association from valley correction, allow optional correction and configure pass count. | When enabled, use the configured number of correction passes followed by final association and filtering. Preserve the two-pass default and signed-intensity behavior. ZASSOC-01B was skipped by author decision. |
| ZASSOC-03B.3A, ZASSOC-03B.3B, ZASSOC-03B.4 and ZASSOC-03B.5B | Add geometric centroids, reciprocal IoU and relative overlap, hybrid Hungarian and optional deferred restoration of ambiguous sections. Weighted centroid and barrier removal remain the defaults. | Preserve earlier identity results under their original settings. Restore eligible sections after final association and filter by minimum plane count afterward. Provide executable visual notebooks for each public method. |
| ZASSOC-04.1 | Expose `associate_z_sections()` for native plane-local rasters with calibrated geometry, optional fluorescence where applicable and optional section mapping. | Preserve geometry, validate labels and capacity, and match equivalent `cellSegTrack` workflows. [Cross-Z association](docs/cross-z-association.md) |
| TILE-01, TILE-02, TILE-03, TILE-04.1, TILE-05.1 and TILE-07B | Document native backend tiling. Add fixed owner cores, conservative shared-window stitching, external YX and ZYX inference, progressive prediction release and bounded provisional rendering. | Preserve exclusive core geometry and exact deterministic IDs after reconciliation, with source-wide preprocessing and one native reconstruction. Validate backend-specific limits, covering-core parity, memory and reopening. [Tiling guide](examples/tiling/README.md) |
| ANALYSIS-00–ANALYSIS-09 | Provide standalone native-raster measurements, threshold reports, filtering, morphology, regions and ID operations. Include unit-invariant GMM thresholds, strict KDE minima, optional cavity exclusion, border tuples and microscopy notebooks. The toolbox covers the standalone portions of POST-01, POST-03 and POST-04. | Preserve explicit scientific thresholds, native ownership and calibration. Workflow stage integration stays with POST-02 and POST-05. [Analysis examples](examples/analysis/README.md) |
| ANALYSIS-10 / ANALYSIS-10B | Explore and preview instance-size thresholds on saved 2D and 3D results. Import filtered labels into a new experiment for independent tracking and model-free reopening. | Verified native geometry and observation correspondence, partial calibration, and original-data preservation. [Threshold notebook](examples/analysis/threshold_exploration.ipynb) |
| DOC-01–DOC-11 / M12 | Integrate the researcher-facing README, developer instructions, roadmap, guides and example indexes. Document the integrated analysis toolbox. | Links, public APIs and the checkpoint-free quick start were verified. |
| POST-02A · Postprocessing configuration and dispatch | Validate and run ordered native-label filters and morphology on YX and ZYX arrays. Resolve only the calibration axes used by each operation. | Exact standalone parity verified. Workflow integration is tracked separately in POST-02B and POST-02C. |
| POST-02B · Single-source postprocessing | Apply source operations before final-result operations after native reconstruction and cross-Z association. Use YX by default for one plane and preserve explicit ZYX operations. | Verified standalone parity, final geometry, model-free reopening and recovery-directory retention when publication rollback fails. [Workflow guide](docs/segmentation.md#single-source-postprocessing) |
| POST-02C · Multi-source postprocessing | Complete workflow-level postprocessing with named source operations before combination and general operations on the final native raster. | Verified standalone stage parity, exact native geometry, parity with postprocessing disabled, safe publication and model-free reopening. Pre-association and saved-result use remain separate milestones. [Workflow guide](docs/segmentation.md#multi-source-and-final-output-postprocessing) |

## Current implementation candidates

| Milestone | State and delivered scope | Review and integration gate |
| --- | --- | --- |
| TRACK-08 | Optional LapTrack comparator on fixed adjacent detections, rebased over native LAP. | Review backend precision and objective differences before considering workflow exposure. |
| TRACK-09 | Opt-in elapsed-time motion across native LAP metrics and solvers. | Review directed and irregularly sampled trajectories, using verified acquisition times and acquired masks. |
| TRACK-10 | Conservative gap reconnection over the isolated TRACK-09 candidate. | Review the linear lateral gap policy and the scope of any future overlap, size or other distance evidence. |
| TRACK-11 | Standalone division proposals over native LAP. | Preserve explicit ambiguity and keep proposals separate from confirmed biology. |
| TRACK-12 | Standalone lineage confirmation over the isolated TRACK-11 candidate. | Review confirmation rules and defer results persistence, editing and legacy annotation mapping. |
| TILE-07A | Earlier isolated renderer candidate. TILE-07B integrated its bounded provisional rendering approach as part of the shared progressive implementation. | Keep TILE-07A as a comparator. No standalone application is planned against the newer renderer. |

## Completed investigations awaiting review

These studies remain evidence for independent decisions. A production option that arose from a study is listed in the integrated milestones above.

| Milestone | Evidence delivered | Remaining decision or acceptance criteria |
| --- | --- | --- |
| ARCH-01 | Function-level preservation and complexity audit. Its shape, saved center, display scale and invalid batch findings have integrated follow-ups. | Review A5–A7 separately, with focused reproduction and explicit approval of any refactor. |
| POST-00 | Compared native rejection and geometry edits by size, extent, border, connectivity and morphology. | Decide workflow stages and provenance. Reuse the integrated analysis functions and require explicit opt-in edits that preserve ownership and valid defaults. |
| TRACK-00 / M4 | Audited Greedy and Hungarian and benchmarked alternatives including LapTrack, Trackpy, TrackMate, btrack and Ultrack. | Separate defects from changes to matching policy. Choose the first biological use case, annotated data, displacement units and metrics. |
| TRACK-16 | Ran Fiji TrackMate 7.14.0 on the frozen synthetic and annotated tracking panel. | Keep direct execution distinct from independently implemented strategies. Use the evidence for curation and solver decisions. |
| TRACK-16A/B studies | Benchmarked distance, nonmatch and solver choices on frozen detections. Configurable metrics and connected-component assignment are integrated above. | Retain fixed endpoint costs and dense default. Carry tie and ambiguity evidence forward to TRACK-15. |
| DATA-00 / M5, M7, M9, M10 | Audited data paths, dimensions, memory and saved state. Measured TIFF and label access and compared result organization and prediction checkpoint strategies. | Agree on reopen semantics, provenance and versioning before changing persistence. Require byte-exact legacy compatibility and realistic I/O evidence. |
| UNDO-00 / M5–M7 | Reproduced inactive undo and backup consistency limitations. Compared bounded native edit records with snapshots. | Decide reversible state, count and byte limits, and save/batch boundaries. Require exact restoration of masks, IDs, queued substitutions and annotations. |
| NAPARI-00 / M6, M8, M11 | Audited editing and exercised read-only layers and native correction reuse in isolation. | Approve a viewer-first scope and supported GUI versions. Verify calibrated display, optional dependencies and correction parity before enabling writes. |
| HIERARCHY-00 | Established feasibility of independent native populations and geometry-based parent proposals with an explicit unassigned state. | Approve storage, cardinality and ambiguity policies. Compare against annotated relations and keep parent/child links distinct from temporal lineage. |
| COMB-04C.0/C.0B and COMB-05.0/05.0B/05.0C | Compared volumetric boundary metrics and radius search, and studied protrusion detection and reconnection. These informed the integrated contraction and recovery work. | Keep alternative metrics and automatic thickness thresholds as evidence only. Reopen decisions only with a documented improvement on controlled and annotated masks. |
| COMB-05E.0 and COMB-06.0 | Studied fluorescence-based screening and multi-model workflow design. Sequential workflows shipped, while fluorescence screening and intermediate checkpoints are deferred. | Decide measurement and provenance contracts under quantification and DATA, respectively. |
| ZASSOC-00, ZASSOC-03A–03A.6, ZASSOC-03B.2A, ZASSOC-03B.5/5A and ZASSOC-04.0 | Benchmarked cross-Z association, correction passes, barrier policies and the standalone interface. Approved variants shipped under the production IDs above. | Keep alternative orthogonal reconstruction, missing-plane linkage and the partitioned restoration prototype as research. Any new method needs native-geometry, merger/fragmentation and annotated validation. |
| TILE-00, TILE-04/05 prototypes, TILE-06, TILE-07 and TILE-08 | Compared tiling architectures, identity and ownership policies, frontier release and adaptive layouts. Fixed-grid execution and progressive release shipped. | Fixed owner cores remain the reference. Whole-cell or halo recovery and adaptive layouts need measurable benefits without added mergers, contamination or excess memory. |

## Approved development order

1. TRACK tracking modernization.
2. DATA data management, results, persistence and recovery.
3. NAPARI read-only image, segmentation and trajectory visualization.
4. Shared editing architecture.
5. Shared qlivecell undo and redo.
6. NAPARI interactive editing and shared history integration.
7. HIERARCHY independent populations and relationships.
8. QUANTIFICATION.
9. RELEASE preparation.

Efficient manual and semi-automatic curation, accessible downstream analysis, reproducibility and interoperability are central objectives. The long-term evaluation goal is to reduce the researcher effort required to reach reliable biological conclusions while preserving scientific accuracy. Keep the public Python API understandable to researchers and usable for LLM-assisted analysis. Optional AI/MCP functionality remains exploratory.

Matplotlib and Napari will call the same scientific correction and history mechanisms. The shared undo and redo mechanism belongs to qlivecell and is independent of either frontend.

## Pending milestones for version 0.1.0

This is the planning queue. Confirm which larger families are required for 0.1.0 and which can ship later before treating them as release blockers. Each change needs individual approval. Existing code and saved results are the compatibility baseline.

| Milestone | Starting point and next work | Acceptance criteria |
| --- | --- | --- |
| TRACK-08–12 | Review optional LapTrack, elapsed-time motion, opt-in gaps, division proposals and standalone lineage. | Separate motion, gap hypotheses, and curated events. Preserve native masks and use verified acquisition times. Defer experiment storage decisions to DATA. |
| TRACK-13A–C and TRACK-14 | Evaluate Trackastra, Trackpy and btrack in order, then feasibility of Ultrack joint segmentation and tracking. | Demonstrate a useful regime, verified runtime compatibility and licensing before proposing an optional adapter. Keep joint mask hypotheses separate from fixed-detection comparisons. |
| TRACK-15 · High priority | Identify and prioritize suspicious associations, gaps, divisions and fragments for review. | Report diagnostics by error type at a fixed review budget. Preserve curator control and saved labels. |
| TRACK-17 · High priority | Make tracking results accessible to Python users and interoperable with standard Napari Tracks layers and Arboretum. | Verify observation indices, calibrated coordinates, track IDs, lineage graph and round-trip semantics on native saved results. |
| CURATE | Plan local resegmentation, point-prompted micro-SAM, user-guided Cellpose reconstruction, local retracking and guided error correction. | Preserve unedited native foreground and identities. Verify previews, boundaries, annotations, undo and correction review on realistic cases. |
| COMP-00, NOVELTY-00 and PUB-00 | Compare bioimage-analysis software and architectures, review the literature for specific contributions, and plan manuscript positioning, comparative benchmarks and user studies. | Attribute related methods, identify measured contributions, and test scientific correctness and researcher effort through an approved study design. |
| DATA-01–DATA-04 / M5, M7, M9, M10 | Clarify dimensions and legacy metadata read behavior. Propose selective reads, explicit read-only inspection, result versions, provenance and optional named prediction reuse (COMB-06D). Review overlap-only terminal batches separately. | Reopen old experiments, validate source association, calibration, raw-data immutability and pending edits. Verify publication and recovery, avoid default duplication and retain model-free replay across backend environments. |
| UNDO-01–UNDO-03 | Design bounded undo/redo for native edits, then cross-batch actions and checkpoints. Reuse DATA result versioning. | Restore exact saved and in-memory state, including events, allocation and pending label changes. Verify cancellation, history eviction, redo branching and interrupted writes. |
| NAPARI-01–NAPARI-03 and UNDO-04 / M6, M8, M11 | Start with an optional native read-only viewer. Review shared corrections, then tracking tools and existing history. | Keep qlivecell usable headlessly. Verify calibrated images, labels and tracks, exact edit parity with Matplotlib, and safe batch navigation. |
| HIERARCHY-01–HIERARCHY-03 | Review independent population references, geometry-based parent association and versioned temporal relations. Establish this design before multi-compartment quantification. | Preserve one acquisition, native geometry and independent IDs. Test overlapping populations, unassigned children, parent changes and divisions. |
| Quantification | Define native fluorescence inputs, calibrated compartments and background before active fluorescence screening. | Validate signal and mask definitions with controls. Preserve original intensities and geometry-only paths. Review fluorescence filters under their own milestones. |
| Dependency compatibility and release engineering / M12–M13 | Review base and optional dependencies, platform/device profiles, clean source and wheel installs, and evidence for public lock distribution. | Publish only tested claims. Run the final regression and release checklist against the approved revision. |

## Deferred to later modernization milestones

These items depend on earlier decisions or implementations. Their target release remains open.

| Milestone | Follow-up and prerequisite |
| --- | --- |
| POST-05 | Review filtering before cross-Z association separately from POST-02. Require evidence that changing plane-level inputs improves association and ownership. |
| COMB-05E and COMB-06D | Review fluorescence-based protrusion validation after quantification and named prediction reuse in DATA-04. |
| DATA-05–DATA-07 / M9, M13 | Measure sparse/display memory and partial I/O first. Evaluate lazy TIFF, optional OME-Zarr or remote access, incremental export and wider IDs on real access patterns. Validate transforms, timings, edit behavior and legacy reopen. |
| DATA · Experiment citations | Investigate experiment-specific method references, software versions and optional BibTeX export. A possible public interface is `cST.get_citations()`. | Agree how to distinguish direct software calls, adapted methods and reproducible settings while reopening existing metadata. |
| DATA · Postprocess saved experiments | Investigate a model-independent public method, provisionally `cST.postprocess(postprocessing_args=postprocessing_args, output_path="filtered_results")`. Reuse the approved dispatcher. Review result versioning, tracking identities, annotation preservation, configuration provenance and memory-efficient processing before implementation. |
| NAPARI-04/05 and HIERARCHY-04/05 | Consider graphical recipes, previews, multi-population editing, joint model outputs and interoperable relationships after result and undo contracts are stable. Require consistent coordinates, ownership and provenance. |
| NAPARI · Interactive threshold exploration | Develop measurement selection, histogram, KDE and GMM displays, interactive minimum and maximum thresholds, and live retained/rejected overlays. Export the corresponding `postprocessing_args` and apply explicitly to a new result set once the DATA result and provenance contracts are reviewed. |

## Deferred scientific and architectural decisions

- **Scientific defaults.** Preserve legacy triangular valley overlap (ARCH-01 A6) until its directional denominator has a reviewed interpretation. Keep cross-Z and temporal gaps distinct. Keep automatic tracking lineage, confidence gates, and model-based hypotheses separate from current curated annotations.
- **Native LAP research.** Defer adaptive nonmatch costs, TrackMate-style multiplicative feature penalties, direct sparse assignment, automatic solver selection and additional shape costs. Review each separately against the integrated native LAP tracker.
- **Standalone analysis.** Defer calibrated perimeter and surface estimators, circularity and sphericity, calibrated 3D hulls and solidity, per-instance thickness summaries, isolation metrics, continuous boundary smoothing and automated splitting. Review each definition and validate it against independent references. Universal debris cutoffs and automatic thickness thresholds remain research questions. Quantification must define background scale, channel and units before active screening.
- **Persistence and capacity.** Resolve ARCH-01 A5 write effects and action counts before changing editing saves. Review the legacy full-movie time-index helper (A7) with scalability. Preserve native NPY, current label capacity and TIFF interchange until a compatible migration is approved. Under M10, review one serializable effective configuration with separate runtime models, explicit observation selection, physical calibration and preprocessing order.
- **Deferred preprocessing.** Retain the bilateral, non-local means and total variation evidence. Bilateral needs an official centered implementation with symmetry checks. Non-local means and total variation need separate numerical review. MOCHI channel-background work is paused.
- **Backend limitations and compatibility.** Maintain separate tested profiles for Cellpose/micro-SAM ownership conflicts, legacy Omnipose and PanSeg. Record CellSeg3D ITK packaging and watershed/score-remapping limits, and micro-SAM precision and volumetric-block trade-offs. Public locks require the general compatibility decision. Keep unverified configurations clearly identified.
- **Source and editor boundaries.** Any transport of tracking/annotation state, persistent conflict reports, unattended recovery or abstraction of the editor requires a dedicated review. Treat old saved metadata and manual corrections as inputs to compatibility validation.

## Potential functionality beyond version 0.1.0

These are exploratory research directions. Inclusion in a release requires demonstrated benefit and author approval.

| Direction | Next evidence and acceptance |
| --- | --- |
| Advanced association and tiling | Consider gap-aware global lineage, multiple hypotheses, missing-plane association, orthogonal reconstruction and adaptive tiles only after suitable independent benchmarks. Retain the current simpler paths as references. |
| Additional model and preprocessing research / M3 | Revisit alternative instance reconstruction and score-remapping controls, interactive micro-SAM, further volumetric modes, outstanding model access/compatibility, training TIFF modernization and preprocessing extensions when suitable data and reproducible profiles exist. |

## Release-readiness checklist

The current evidence includes a local review wheel, verified public signatures, model-free segmentation/import/tracking/reopening, OME-TIFF export and a named-source external tiling workflow. Its dependency and notebook checks apply to the documented environment and revision.

- [ ] Approve the 0.1.0 scope and all selected candidates. Record deferred items and known scientific limitations.
- [ ] Agree on the supported Python, OS and CPU/CUDA matrix. Verify fresh base and optional backend installs, weight licensing and cache instructions. Establish dependency ownership and public profile distribution.
- [ ] Review package-root imports and the size of the base dependency set. Verify the integrated analysis import and dependency contract on the release profiles.
- [ ] Build and verify the final wheel and source distribution in clean environments. Run complete regressions, representative backend/device checks and round trips for legacy saved experiments.
- [ ] Recheck public signatures, examples, datasets and checkpoints. Update the relevant guides for the integrated TRACK, DATA, UNDO, NAPARI, HIERARCHY, analysis, postprocessing and quantification scope.
- [ ] Improve the main README figure and check its rendered caption before release.
- [ ] Retain the MIT software license. Review third-party software, checkpoint and dataset licenses before distributing release artifacts.
- [ ] Add `CITATION.cff` with verified authorship and a prominent scientific citation policy in the README.
- [ ] Archive version 0.1.0 on Zenodo with a version-specific DOI after release approval.
- [ ] Review rendered package-index links and figures, release notes and known limitations. Obtain explicit approval before publication or tagging.
