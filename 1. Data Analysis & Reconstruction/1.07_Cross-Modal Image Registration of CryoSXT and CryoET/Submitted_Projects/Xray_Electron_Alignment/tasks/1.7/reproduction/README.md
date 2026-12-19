# 1.7 · Compare eligible and control slabs

With three fits per slab, the eligible slab wins both measures for 17 of 50 distinct volumes. The archive contains 51 entries because one volume is duplicated.

## Check the saved result

From the repository root with Python 3.10 or later, run

```sh
python3 -B tools/reproduce.py 1.7 --details
```

## Run with inputs

Follow the [isolated setup](../../../REPRODUCIBILITY.md#isolated-setup) for this task first. Run the following in the copied reproduction folder.

Use Python 3.13, system libdeflate and the six ZIPs named in [archives.json](archives.json) at their recorded paths. Check out [RFI](https://github.com/rosalindfranklininstitute/ML4MicroscopyHackathon3/tree/07daee431579a27525445f765c48aade109fe9da) as `rfi/`. The launcher verifies revision and checksums, then prepares the maps and compares the shortlisted placements.

```sh
python3 -m pip install -r requirements.txt
bash run.sh
```

## Verification scope

The control pass repeated the 17/50 count from the stored search candidates and volumes. The whole archive extraction and search were not repeated. Physical placement remains unresolved.
