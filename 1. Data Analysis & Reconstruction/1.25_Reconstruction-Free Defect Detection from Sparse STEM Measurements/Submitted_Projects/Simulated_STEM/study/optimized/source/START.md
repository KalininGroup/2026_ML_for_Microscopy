# Physical reader parity check

This source-only package is for a **software comparison** on one 20% mask family. It has no compiled libraries, research images, test predictions, model weights or personal paths. The numerical rulebook contains only aggregate operating thresholds. The two Python and C++ reader implementations share the original registration and decision definitions.

From this folder run the reference checks with an existing Python, NumPy and SciPy environment. No compiler is required for this step.

~~~sh
python3 -IB selftest.py
~~~

To compare the native reader, use a local C++17 compiler, a new private build directory and the same environment. There is no download or library installation.

~~~sh
python3 -IB build_kernel.py ../cpu-build
python3 -IB selftest.py --library ../cpu-build
python3 -IB read_packet.py demo --library ../cpu-build
~~~

Read [the input contract and implementation notes](README.md) before using a saved packet. The deterministic example uses an analytic lattice, without the simulation field generator or any previous acquisition. The checks exercise the 150-rank order, Continuous boundaries, exact preservation of measured values, malformed input handling and a flat-field refusal. The optional compiled checks compare both complete score vectors, candidate orders, returned coordinates and all decision counts with the reference and use the same numerical tolerances as the study. They do not rerun a timing experiment. Verify on each architecture. Use only a local library compiled from trusted source.

## What was timed

The source files listed in TIMED.sha256 are the exact implementations used in the paired engineering test. SHA256SUMS also covers this guide and the new source-only test. The study used 48 independent synthetic fields, two paired digital stresses, four order-balanced rotations and a single numerical CPU thread. In this particular configuration, both native readers met the illustrative 100 ms target on every repeated full-software call. The native parent-median analysis times were 38.83 ms direct and 59.51 ms completed. The difference is about 21 ms. Eight of 384 native direct calls incurred the charged reference fallback. The observed exact parity applies to the delivered results on this host. A zero error on this finite numerical exercise does not imply correct defect identification or numerical identity on other machines.

The clock covers a fresh mask, observed packet, checks, registration, physical analysis and candidate output. It excludes compilation, interpreter startup, camera readout, movement and file transfer. The experiment was independent of the discovery and accuracy panels, so those panels should never be used as if they supplied these times.
