# Two matched, optional CPU readers for a 20% STEM packet

This offline research tool measures the cost of scoring observed pixels directly or first reconstructing the missing pixels with a periodic template. It reuses the original lattice registration, physical weighted intensity score and frozen list cutoffs. No training data, annotation files, CNN weights, instrumentation or remote calls are involved.

## Run locally

Use Python 3.12.12, NumPy 2.3.5 and SciPy 1.17.0. These were the tested versions on one arm64 Mac. A local clang++ or g++ with C++17 is needed only for native mode. Other builds, including Linux, need their own verification. Use a fresh directory for each build and a trusted local compiler. Keep the source folder together. Do not load a third party's binary or accept an untrusted kernel directory. The receipt detects a changed local file; it does not prove software authenticity.

~~~sh
shasum -a 256 -c SHA256SUMS
python3 -IB read_packet.py demo
python3 -IB build_kernel.py ../cpu-build
python3 -IB fixture.py ../cpu-build
python3 -IB read_packet.py demo --library ../cpu-build
~~~

The demo is a mathematical drawing for software comparison only. The fixture also checks a flat input, invalid support, nonfinite observations, exact agreement in rank ordering and calls, numerical tolerances, and tie-sensitive fallback. The compiler disables fast math and contraction. Do not use Python optimization mode. No library is built or loaded without choosing native mode explicitly.

## Supply a packet

~~~sh
python3 -IB read_packet.py packet --input "$PACKET" --field-id 42 --arm direct --out ../direct.json
python3 -IB read_packet.py packet --input "$PACKET" --field-id 42 --arm completed --library ../cpu-build --out ../completed.json
~~~

Use a trusted, regular, single-plane .npy file with 1,024 × 1,024 C-contiguous float32 pixels. An address is either a finite measured intensity or NaN. The only accepted pattern uses exactly 209,715 measurements and must match the supplied unsigned field ID and the frozen 20% projected mask. Use the same backend to isolate the effect of completion. The two commands illustrate the two available backend choices. Keep output coordinates private. Output paths must be new.

The pattern generator in readers20.py uses NumPy seed [24081507, field ID, 0, 8] and slope two, independently phased 128-row strips of a one-in-five interleave, followed by exact count correction. It is suitable for the documented WSe₂-like monolayer simulation with roughly 16 pixels between equivalent columns. A numerical registration can be wrong under another camera, lattice or polarity.

Read the status before using any result. A flat field or unsupported registration is withheld. A valid empty list does not imply a defect-free field. The optional JSON contains a stable top-150 list of (x, y, score) in native pixels and selected coordinates under Continuous. The upper-left pixel center is (0.5, 0.5). Continuous asks whether a rank beats its frozen intact-field score boundary. Tuned and archived are separate controls. Top-capacity counts are diagnostic inspection budgets. No output authorizes a physical or chemical interpretation.

## What is optimized

Both readers run the same measured-only registration independently. Native direct scoring reuses registered pixel order and normalized intensities. Native completion streams a five-row interpolation filter, restores observed entries exactly and accumulates shared moments on the completed float32 raster. Both paths use the same small periodic Gaussian filters and robust standardization. If a score gap, threshold distance or unsupported native geometry risks a changed outcome, the native wrapper reruns the reference score calculation with the same registration and marks the fallback. This is a numerical safeguard, not a universal guarantee.

The numerical sources here were developed for the private microscopy project with substantial Codex assistance. The lattice, scan and reference routines retain the archived Python source bytes. The C++ pass derives from the earlier same-project physical-reader kernels. NumPy and SciPy are separate dependencies. The frozen controls are simulation-calibrated. A mobile, low-power, or other architecture requires a fresh numerical check before use. No dose, laboratory latency or hardware advantage follows.
