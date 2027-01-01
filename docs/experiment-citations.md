# Experiment-specific citations

This DATA proposal uses registration as the first worked example. Its
[registration bibliography](../examples/registration/references.bib) contains
stable BibTeX keys for method papers, software implementations and biological
applications. Use those keys when reviewing future experiment citation
records. The bibliography is reference material and has no runtime dependency.

The citation selection should reflect the evidence in the saved result.
Record the executed operation and backend, software version or revision,
and relevant settings. Distinguish a software dependency from format
compatibility, and a fitted transform from an imported or supplied transform.
Deduplicate repeated references across observations by DOI or software
identifier while retaining the provenance of each operation.

| Recorded registration operation | Citations to carry forward |
| --- | --- |
| qlivecell phase-correlation fit | Credit qlivecell, the installed scikit-image version and `guizar-sicairos-2008`. |
| qlivecell reads, composes or applies a v1 transform | Credit qlivecell's independent implementation and acknowledge `gatocor-registration-tools` for the interchange. Report an external fitting method when its provenance is available. |
| External fit through gatocor with VT | Credit the recorded `gatocor-registration-tools` revision, `inria-vt` and the underlying methods `ourselin-2000` and `ourselin-2001`. Acknowledge `guignardlab-registration-tools` as the earlier microscopy implementation and `guignard-2014` as its associated method reference. |
| External fit through gatocor with SimpleITK | Credit the recorded gatocor and SimpleITK versions and the actual fitting method. Retain the Guignard Lab software lineage in the acknowledgement. |
| Discussion of biological applications | Include `fiuza-2025`, `guignard-2020` or `mcdole-2018` when the experiment report discusses the corresponding work. |

Older results with missing provenance should report that uncertainty.
Format recognition alone establishes compatibility. DATA review will decide
how to store provenance and expose citations or BibTeX from reopened
experiments. [Roadmap](../ROADMAP.md#deferred-to-later-modernization-milestones) ·
[Scientific and software lineage](../examples/registration/README.md#scientific-and-software-lineage)
