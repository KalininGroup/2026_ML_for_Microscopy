# Training on ISAAC

Same training as [`../TRAINING.md`](../TRAINING.md), as Slurm jobs. Compute nodes are assumed to have no internet, so
everything is downloaded once on a login node.

1. Copy the bundle (code + Google Drive data zip, no `.env`) from your laptop:
   `scp isaac-bundle.zip <netid>@login.isaac.utk.edu:~/`
2. On the login node: `unzip -q isaac-bundle.zip && cd microscopy-hackathon`, then
   `bash segmentation/isaac/setup.sh data/SAM-full-training-for-google-drive-*.zip`
   It must end with `recordings: 24 of 24` and `Setup OK`. (Or clone the repo and copy the data zip in yourself.)
3. Find your account, GPU partition and QOS: `sacctmgr show assoc user=$USER format=account,partition,qos` and `sinfo -s`.
4. Test (about 10 min once it starts):
   `sbatch --account=<acct> --partition=<gpu partition> --qos=<qos> segmentation/isaac/train.sbatch test`
   Pass: `runs/sam/slurm-<job>.out` shows the GPU, a `step ... s/step` line every 10 steps, then one line of scores.
   Note the s/step: steps per hour = 3600 / s/step.
5. Full run (8 training hours by default):
   `sbatch --account=<acct> --partition=<gpu partition> --qos=<qos> segmentation/isaac/train.sbatch full`

| Watch | Command |
|---|---|
| Queue | `squeue -u $USER` |
| Progress | `tail -f runs/sam/models/full/train.out` |
| Scores | `grep val_mean_iou runs/sam/models/full/log.jsonl \| tail -3` |
| Restarts | `cat runs/sam/models/full/supervisor.log` |

- **Stop rule:** `val_mean_iou` has not risen in 3 checks in a row (1,500 steps). `scancel <job>`; `best.pt` is kept.
- **Killed by the time limit, or more training needed:** submit step 5 again with `MINUTES=720 sbatch ...` (any number above
  the minutes already used). It resumes from `last.pt`.
- **Wrong GPU or no CUDA:** the job stops at once with a message. Check the partition, then that `setup.sh` printed a cuda build.
- **GPU idle, slow steps:** raise `--cpus-per-task` (workers = CPUs - 2), e.g. `sbatch --cpus-per-task=32 ...`.
- `--batch 2` (tested, 8.3 GB) halves the steps a given number of frames takes; larger batches are untested.

Bring back `runs/sam/models/full/best.pt` (about 360 MB) and `log.jsonl`, then test on the laptop as in TRAINING.md step 6.
