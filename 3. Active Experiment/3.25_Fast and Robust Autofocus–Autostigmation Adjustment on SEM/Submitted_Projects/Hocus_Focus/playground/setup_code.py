"""Copy the searches' code into vendor/ at pinned commits: the team's from this repo, the RL agent from GitHub. serve.py runs this."""
import io
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
CODE = {   # folder: (branch, commit, paths)
    "jmgerac_night-survey": ("jmgerac/night-survey", "5c5d824307680661e7607008f1c8588304a599db",
                             ["env.py", "feat.py", "configs", "tables", "v3_clean", "v4", "v4_reorder", "finish/fc02_skip.py", "night2/out/j2/final_model"]),
    "koandgo_full-workspace": ("koandgo/full-workspace", "774f5912078ea83ad2461e60e1f77ed8a67a1590",
                               ["workspace/local/ms_search.py", "workspace/local/ms_signals.py", "workspace/local/ms_finish.py",
                                "workspace/local/ms_round2.py", "workspace/local/ms_scores.py", "workspace/outputs/baselines/bank",
                                "workspace/outputs/fixed_starts_inner.csv", "workspace/outputs/model_search/runs/final_out.jsonl",
                                "workspace/outputs/model_search/runs/final_in.jsonl", "workspace/outputs/model_search/PLAN.md",
                                "workspace/outputs/model_search/RESULTS.md"]),
    "koandgo_untrained-search": ("koandgo/untrained-search", "11cb06ab57a851a3fb6891a880fdb79ba1cd27a8",
                                 ["untrained_search/code", "bayes_search/search.py", "bayes_search/tables", "bayes_search/results/per_start.csv"]),
}
GYM = ("zzy-kevin_SEM-FASTGym", "https://github.com/zzy-kevin/SEM-FASTGym.git", "95d5048c8623050ba747a8a16940952c23c87350")


def setup():
    for name, (branch, commit, paths) in CODE.items():
        paths = [p for p in paths if not (VENDOR / name / p).exists()]
        if not paths:
            continue
        print(f"Copying code from {branch} at {commit[:7]} ...", flush=True)
        git = ["git", "-C", str(HERE)]
        if subprocess.run([*git, "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True).returncode:
            sys.exit(f"Commit {commit[:7]} is not in this clone. Run this, then try again:\n\n    git fetch origin {branch}\n")
        top = subprocess.run([*git, "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip()
        tar = subprocess.run(["git", "-C", top, "archive", commit, *paths], capture_output=True, check=True).stdout
        part = VENDOR / f"{name}.part"
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(tar)) as t:
            t.extractall(part, filter="data")
        shutil.copytree(part, VENDOR / name, dirs_exist_ok=True)      # keeps models trained into vendor/ earlier
        shutil.rmtree(part)
    link = VENDOR / "koandgo_full-workspace" / "workspace" / "local" / "sem-afas-review" / "tables"
    if (VENDOR / "koandgo_full-workspace").is_dir() and not link.exists():   # Kohen's scripts read v4's feature tables here
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(Path("../../../../jmgerac_night-survey/tables"))
    name, url, commit = GYM
    if not (VENDOR / name).is_dir():
        print(f"Downloading the RL agent and simulator from {url} at {commit[:7]} (about 1 MB) ...", flush=True)
        part = VENDOR / f"{name}.part"
        shutil.rmtree(part, ignore_errors=True)
        for cmd in (["init", "-q", str(part)], ["-C", str(part), "fetch", "-q", "--depth", "1", url, commit],
                    ["-C", str(part), "-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD"]):
            if subprocess.run(["git", *cmd]).returncode:
                sys.exit("Could not download it. Check the internet connection, then start again.")
        part.rename(VENDOR / name)


if __name__ == "__main__":
    setup()
