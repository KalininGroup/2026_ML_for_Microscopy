# Running TEMPO on a Mac

Commands assume a terminal opened in the repository folder.

## 0. Once

```bash
xcode-select --install            # git and compilers, skip if present
brew install python@3.13          # for the simulator; the factory itself runs on any Python >= 3.10
```

## 1. Offline checks (no key, no simulator, under a minute)

```bash
shasum -a 256 -c SHA256SUMS | grep -v ': OK$' || echo "all files match"
./FINAL_VERIFY.sh
./run.sh
open dashboard/TEMPO-Dashboard.html
open paper/TEMPO-Summary.pdf
```

Simulator rows show SKIP until step 2.

## 2. Simulator (about 5 to 10 minutes, 1.5 GB)

```bash
PYTHON=python3.13 ./setup.sh
./FINAL_VERIFY.sh
```

`setup.sh` clones MLM3_Challenges and EDMORE twice, at the historical and the current public commits, and builds
one virtual environment in `upstream/.venv`. If the pinned package versions do not install on your machine it
falls back to unpinned ones and `FINAL_VERIFY.sh` records what was used.

## 3. All five skills on the current public benchmark (3 to 5 minutes)

```bash
./FINAL_VERIFY.sh --sim
```

Expect 3/3 for each task on development seeds 1 to 3. The particle survey needs several GB of memory; close other
applications on an 8 GB machine.

## 4. Both benchmark revisions (about 10 minutes)

```bash
./FINAL_VERIFY.sh --compat
```

Expected: C2 V5.1 file 3/3 on public and 0/3 on historical; C2 V5 file the reverse; `find_particles` on public
3/3. The last one had not been measured when we packaged the repository, so report what you get.

## 5. Live model runs (uses API credit; each command is capped)

```bash
cp .env.example .env && open -e .env     # paste your key after ANTHROPIC_API_KEY=
python3 -m factory generate --task eucentric_height --propose --dry-run
python3 -m factory ablation --pilot                 # prints the plan and the worst-case cost
python3 -m factory ablation --pilot --live          # runs arms A to E on eucentric_height, at most $1.00
python3 -m factory repair --task center_c2_aperture \
  --incumbent experiments/refined_factory/records/full-01/merged/center_c2_aperture.py \
  --profile public --llm-diagnosis --max-cost 0.25 --max-iterations 3 --run-dir runs/c2-live-repair
python3 -m factory lineage --run-dir runs/c2-live-repair
python3 -m factory compare                          # refreshes results/comparison_AE.* with measured rows
```

An interrupted run continues with `--resume`. The ledger is persistent, so nothing is charged twice.

## 6. Switching the C2 file

Only if the evaluation uses the historical benchmark (`d6834ac`):

```bash
cp releases/V5/skills/center_c2_aperture.py skills/
./FINAL_VERIFY.sh --freeze
```

## Notes

- Seeds: development 1 to 60 only. The scripts refuse 1001 to 1020.
- Port in use: `export MICRA_PORT=7600`.
- Twin does not start: `rm -rf upstream/.venv && PYTHON=python3.13 ./setup.sh`.
