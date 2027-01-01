# Temporal tracking notebooks

Open a notebook from this directory in a kernel with the current qlivecell
checkout installed. The tutorials start with fixed native segmentations and
use separate temporary result directories. Begin with a method or compare
the three on the same input. [Tracking API and settings](../../docs/tracking-and-curation.md) ·
[Data provenance and optional real examples](fixtures/README.md)

The optional Trackastra backend has its own [configuration and native mask guide](trackastra.md).

| Notebook | What to explore |
| --- | --- |
| [Greedy](greedy.ipynb) | Mutual nearest neighbors, calibrated displacement limits, center choice and fresh identities. |
| [Historical Hungarian](hungarian.ipynb) | Actual Munkres cost matrices, representative-plane area, native outline distance and the finite axial penalty. |
| [Tracking comparison](tracking_comparison.ipynb) | Greedy, Hungarian and LAP with identical detections in controlled and annotated cases. |
| [Tracking centers](tracking_centers.ipynb) | Geometric and weighted centers, representative planes, native microscopy and display centers. |
| [Native LAP](native_assignment.ipynb) | Calibrated hard gates and explicit nonmatches through the public workflow. |
| [LAP costs](assignment_costs.ipynb) | Effects of native overlap, size and distance terms. |
| [LAP distance metrics](assignment_distance_metrics.ipynb) | Lateral, Euclidean and anisotropic distance costs and physical calibration. |
| [LAP solver comparison](assignment_components.ipynb) | Dense and connected-component assignment with the same objective. |
| [Elapsed-time motion](elapsed_time_motion.ipynb) | Constant-velocity prediction with actual observation times. |
| [Gap reconnection](gap_reconnection.ipynb) | Conservative reconnection across missing observations and its limits. |

For the optional image-based studies, point `QLIVECELL_CTC_DIR` at a
directory containing the authorized Cell Tracking Challenge training ZIPs.
The notebooks read these ZIPs in place. Local microscopy figures can be
generated in the notebook and the shipped outputs contain aggregate scores.
The built-in phantoms and archived LIVEtools score table run without those ZIPs.
[Input details and terms](fixtures/README.md#local-cell-tracking-challenge-excerpts)

The three trackers share one-to-one temporal linking but differ in their use
of eligibility, local versus global choices, and options for leaving a
detection unmatched. Calibrate gates and judge recovered and incorrect
links on the intended sampling and specimen. Native LAP follows established
linear assignment methodology, and the historical Hungarian tests use
Python Munkres. [Jaqaman et al. (2008)](https://doi.org/10.1038/nmeth.1237) ·
[Kuhn (1955)](https://doi.org/10.1002/nav.3800020109) ·
[Munkres (1957)](https://doi.org/10.1137/0105003)
