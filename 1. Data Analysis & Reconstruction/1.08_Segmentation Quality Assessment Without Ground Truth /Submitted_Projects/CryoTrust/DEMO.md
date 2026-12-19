## Run the guided demo

Discovery in Focus · Microscopy Hackathon 3 · Challenge 1.8

Extract the archive first. Open a terminal in the extracted directory and run `python3 demo.py` with Python 3.10 or newer (`py demo.py` on Windows). First use needs pip, venv, internet access for NumPy, SciPy and Pillow, and a writable folder. Subsequent launches reuse the local environment and checked rankings.

Open [CryoTrust](http://127.0.0.1:8765/) and click **Guided demo**. The terminal reports progress while the rankings are built. Stop with Ctrl+C. Use `python3 demo.py --port 8766` if the first port is occupied and use the printed address. The demo runs on your own machine.

## Independent review

For a fresh session, open [independent review](http://127.0.0.1:8765/independent) directly before opening ranked results. Substitute the active port. Reviewers must use identical inputs, source files and runtime versions. Start with a private alias. Record a visible cue and confidence, inspect the masks, then select A–D or defer. Export completed cases before moving to another browser. Use **Compare reviews** with two JSON files to inspect disagreements and save resolutions. See [the full protocol](INDEPENDENT.md).

## What to look for

1. **Four candidates** · Start at img_0015. A–D refer to the same masks under every scoring method. The overlay can change independently of your review decision.
2. **Pixel disagreement** · The guide centers row 612, column 917. One mask differs from the other three. Compare that local 25% disagreement with the much lower image-wide mean.
3. **Tied ranking** · On img_0023, Combined score gives A and B equal credit. Equal leaders stay visible.
4. **16-bit evidence** · On img_0014, compare Boundary contrast with Combined score. The image is scaled for display only.
5. **Boundary review** · On img_0085, inspect B and D at the lower edge. Use **Differences only** and **Figure** to export a labeled SVG of the crop.
6. **Across images** · Check the total on the Methods page. A four-image sample demonstrates navigation. Only a complete run supports full-release counts. Export a filtered comparison and the run manifest.

The guide skips absent examples. A **Case report** exports the saved choice and omits free-text notes. **Export reviews** includes notes, so keep it private. Review decisions stay in the browser. A change of host, port or run can give you a different set of decisions.

## Run all eight methods

After the first launch, stop the server and use a fresh bundle directory.

```sh
python3 demo.py --research-bundle outputs/research
python3 demo.py --bundle outputs/research
```

The second command opens the viewer with Boundary Blend and Chelsea 50/40/10 alongside the six baseline methods. For a full 169-image run, stop the viewer and freeze the grouped study with the same inputs.

```sh
python3 demo.py --bundle outputs/research --grouped --freeze outputs/grouped
python3 demo.py --bundle outputs/research --check-snapshot outputs/grouped
```

The 19 exports comprise eight rankings, eight queues, comparisons, split membership and six rule trials. Grouping creates a separate experiment ID and preserves the viewer ID for checking figures. Use the offline evaluator separately. With the four-image sample, omit the grouping step and use `--verify-images` instead of `--grouped` for a small snapshot.

## Reproduce the six-method baseline

```sh
python3 demo.py --verify-images --freeze outputs/verified-01
```

Choose a new folder each time. To check it again with the same inputs, run `python3 demo.py --check-snapshot outputs/verified-01`. This repeats image checks when the snapshot includes decoded pixel hashes. The snapshot contains six ranking tables, six priority queues, 30 directed comparisons and a manifest with checksums. Input files are kept separate. The generator uses only the manifest and its TIFFs. An imported team method requires a matching base run. A sample has its own base ID.

The combined score ranks agreement, boundary contrast and shape within each image. The other five methods use the same blind evidence. The gap is in the selected method’s units. Agreement and disagreement cannot establish accuracy. The viewer never loads an answer key.

## Attribution

Images and masks from Berger and Darrow, [Dataset 3 v1](https://zenodo.org/records/24786597), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The package selects original TIFFs and rebuilds a blind manifest. Display changes include grayscale scaling, colored overlays, disagreement maps and crops. Source and measurement credits belong to the Discovery in Focus contributors. See the original repository history for authorship.
