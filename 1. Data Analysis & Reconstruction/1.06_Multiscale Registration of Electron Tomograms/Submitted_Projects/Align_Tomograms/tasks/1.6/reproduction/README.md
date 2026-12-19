# 1.6 · Check tomogram placements

Of 14 placements, 12 had regional support, one had partial support and one remained unresolved. None passed the three-landmark test within 8 nm.

## Check the saved result

From the repository root with Python 3.10 or later, run

```sh
python3 -B tools/reproduce.py 1.6 --details
```

## Run with inputs

Follow the [isolated setup](../../../REPRODUCIBILITY.md#isolated-setup) for this task first. Run the following in the copied reproduction folder.

Use Python 3.13, mrcfile 1.5.4, NumPy 2.5.5, SciPy 1.18.1 and scikit-image 0.26.0. Install the [RFI organizer package](https://github.com/rosalindfranklininstitute/ML4MicroscopyHackathon3/tree/07daee431579a27525445f765c48aade109fe9da) at that revision. Supply the original corrected high and medium MRC files in a single directory with the basenames in `placements.json`.

```sh
python3 -m pip install -e /absolute/path/to/rfi
python3 code/replay.py /absolute/path/to/rfi /absolute/path/to/volumes --jobs 1
```

Allow substantial RAM per process. The checker converts the physical matrices to voxel coordinates and verifies the corners. It remeasures native structural similarity and absolute difference against each stored target at 1e−8 absolute tolerance. The search and landmark review are separate from this test.

## Verification scope

All 64 archived poses passed, including alternatives and displaced controls. The organizer routine issued normalization and cast warnings on some regions. The returned scores matched within tolerance. Image agreement alone cannot verify the absolute location of a point.
