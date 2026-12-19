# Reproduction and submission

Python 3.12 recommended. From repository root:

```sh
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python task2/predict.py --split test --checkpoint submission/artifacts/resnet18_checkpoint.pt
python task2/predict.py --split dev --checkpoint submission/artifacts/resnet18_checkpoint.pt
python task3/fit_real.py --checkpoint submission/artifacts/resnet18_checkpoint.pt
python task2/benchmark.py
python task1/compare.py
python task3/fit_templates.py
```

For CPU-only PyTorch, install torch 2.6.0 and torchvision 0.21.0 from the official CPU wheel index if needed. The dataset loader pins organizer revision `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`; alternatively set `CASCADE_HUNTERS_DATA` to that local snapshot. Data are not bundled. Checkpoint placement and hash: [artifacts/README.md](artifacts/README.md).

