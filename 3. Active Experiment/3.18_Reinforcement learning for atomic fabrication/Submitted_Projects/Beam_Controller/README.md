# AtomFab: planning, learning and the physical ceiling of Si-dopant fabrication in graphene

Microscopy Hackathon 3 · challenge 3.18 "Reinforcement learning for atomic fabrication" · team Zero One

Neuhauser Roman · Kausel Christoph · Pak Vsevolod · Gogri Dhanish Nilesh

An agent moves silicon dopants through a graphene sheet with a simulated electron beam
([AtomFab Gym](https://github.com/glorenz1/atomfab-gym)) until they form a target structure. Our model is a
graph-neural-network Double DQN taught by a risk planner. We test it on ten targets, five of them our own
designs, and compare it with the exact optimum on the smallest one.

- Write-up: [SUMMARY.md](SUMMARY.md)
- Notebook with all results: [run_controllers.ipynb](run_controllers.ipynb)
- Video of the talk: [Videos/team_1_submission.mp4](Videos/team_1_submission.mp4)
- Submission bundle with offline replay: [fabrication.zip](fabrication.zip)

## Results

Exact completion on a fresh evaluation seed: 1024 paired episodes per target, mean of 3 training seeds
(`runs/final_test/final_test.csv`). Accuracy, damage rate, exposure and commands are means over the ten targets.

| Controller | Completed, mean of 10 targets | Accuracy | Damage rate | Exposure | Commands |
|---|---|---|---|---|---|
| random | 1.0 % | 46.3 % | 71.0 % | 34.5 | 17.3 |
| greedy | 74.5 % | 93.7 % | 20.9 % | 11.9 | 11.9 |
| dose_aware | 86.9 % | 97.4 % | 13.0 % | 9.6 | 5.4 |
| planner (gym reference) | 90.8 % | 97.8 % | 9.1 % | 10.2 | 5.6 |
| **ours_graph_q_survival** | **90.7 %** | 97.9 % | 9.0 % | 10.2 | 5.9 |
| risk planner (ours, no learning) | 90.8 % | 97.9 % | 8.9 % | 10.0 | 5.8 |

Our model matches the planner that taught it and does not beat it. On the bent trimer the exact optimum is
95.1 %, and both are within a point of it. Findings, the reward ablation and the limitations are in
[SUMMARY.md](SUMMARY.md).

## Setup and run

Python 3.11 or 3.12, CPU only.

```bash
pip install "atomfab-gym[notebook,physics] @ git+https://github.com/glorenz1/atomfab-gym@28e3492c5cb6b50b943d418387cbcced1f6af98b" pandas matplotlib
```

```bash
jupyter lab run_controllers.ipynb        # the whole pipeline, section by section
python final_test.py                     # fresh-seed test of the trained checkpoints in runs/
python pareto.py                         # exact ceiling and frontier
python ablation.py                       # reward ablation (ablation_extra.py: the same on two own targets)
```

The trained checkpoints are in `runs/all_targets_v2/` and `runs/general_v2/`; the replay reports of the runs
are not included (several GB).

## Acknowledgements

Built on [AtomFab Gym](https://github.com/glorenz1/atomfab-gym) (MIT licence, © 2026 Gregory Lorenz) and its
starter notebook.
