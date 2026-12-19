# Reproduce the 240 Cascade Hunters predictions

**Submitted by Fabijan for team anpit on 18 December 2026.** This is the scored Task 2 entry for MIC3 challenge 2.3. The organizer score is pending.

## Regenerate the submitted CSV

Start in the root of a clean checkout of this repository. Use Bash, Git and Python 3.12 on Linux. The commands below create a temporary workspace, check out the [organizer code](https://github.com/omniscale-ai/cascade-hunters/tree/8939a6f1ddae4e637b2b1c8d1a9452294f72674d) and download only the theory templates and test inputs from the [replacement dataset](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/tree/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc). Earlier releases reused some case IDs with different spectra.

```bash
work=$(mktemp -d)
cp -R tasks/2.3/reproduction "$work/reproduction"
cd "$work/reproduction"
python3.12 -m venv "$work/venv"
source "$work/venv/bin/activate"
python3 -m pip install numpy==2.5.5 scipy==1.18.1 huggingface_hub

export CASCADE_SOURCE="$work/cascade-hunters"
git clone https://github.com/omniscale-ai/cascade-hunters.git "$CASCADE_SOURCE"
git -C "$CASCADE_SOURCE" checkout --detach 8939a6f1ddae4e637b2b1c8d1a9452294f72674d
python3 - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="omniscale-ai/cascade-hunters", repo_type="dataset",
    revision="1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc",
    allow_patterns=["theory/ipt/*", "pseudo/test/*"],
    local_dir="data",
)
PY
bash run.sh test
```

The submission file is **`results/blind-predictions.csv`**. Each row gives the case ID, twist angle in degrees, dielectric screening, tunnelling ratio and three uncertainty estimates. The runner checks for 240 distinct IDs and compares the SHA-256 digest of the entire CSV, including the header and uncertainties, with the submitted file.

```text
90970d729152dfb01bc803de9bd05544461922aa076a6ba29f39d42377369826
```

A fresh single-threaded CPU run on Linux with Python 3.12.3 and the NumPy and SciPy versions above reproduced every byte. If the digest differs, check the dataset revision first. Numerical libraries and CPU architecture can affect the final digits. A matching digest verifies the predictions. Only the organizer can score them.

## What the command does

1. [predict.py](code/predict.py) reads only `bias.npy`, `gate.npy` and `didv.npy` from each test case. The [full matcher](code/matcher.py) ranks 86 templates using every third gate column, then refines the best eight on all columns, fitting bias offset and drift along with spectral broadening and orbital weighting.
2. [pack.py](code/pack.py) reads `results/test_full.json`, sorts cases by ID and adds uncertainty estimates from the spread among the shortlisted templates. These estimates describe sensitivity to the template choice. The intermediate four-column `test_full.csv` omits them.

## Optional development checks

To rerun the three development matchers, add `"pseudo/dev/*"` to the download patterns above, repeat the download and run `bash run.sh dev` in the same workspace. The default `bash run.sh` also runs development only. The development answer key is used for scoring after prediction.

On 60 previously examined cases, the starter, fixed and fitted matchers recovered 43, 56 and 60 exact triples. Their weighted scores were 100, 120 and 120 out of 120. To check only these recorded results offline, run `python3 -B tools/reproduce.py 2.3 --details` from the repository root.
