# 快速、自校准的三维针尖–样品势能重建（Hackathon 3 · Challenge 3.5）

[English](README.md) | **中文**

用 [TipVoxel](https://github.com/yunusedogan/TipVoxel) 动态 AFM 模拟器，在约 25 s 的模拟测量时间内，
定量重建 CoPc 分子的针尖–样品势能 U(x, y, z)，同时给出只依赖测量数据的 95% 置信带，
并把针尖顶端（apex）和针尖整体（bulk）的贡献分开。

**总览图：** [reports/overview/overview.png](reports/overview/overview.png)

![overview](reports/overview/overview.png)

## 主要结果（25.6 s 模拟预算，一个 CoPc 数据集 + 一个合成样品）

| | 经典基线 | 本工作 |
|---|---:|---:|
| 势能 RMSE（相对平滑后的稠密参考） | 2.87 meV | **0.58 meV**（12.8 s：0.85） |
| 同上，加 0.01 Å/s Z 漂移和 0.01 Hz 读数噪声 | – | **0.76 meV** |
| 整条曲线 95% 置信带，不使用参考数据 | – | ±3–5 meV，14/14 次测试全部覆盖 |
| 顶端/整体分离误差（合成样品，真值已知） | 37–87 meV（四角中位数法） | 约 1 meV |
| 反演误差（合成样品，对照解析真值） | 10.8 meV（教科书 Sader–Jarvis） | 0.0003 meV |

## 快速开始

Python 3.12。全新 clone 之后：

```bash
git submodule update --init --recursive
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements-lock.txt      # Linux/macOS: .venv/bin/python
curl -fL https://zenodo.org/records/25105350/files/CoPc_Current_FrequencyShift_clean.h5 \
     -o TipVoxel/CoPc_Current_FrequencyShift_clean.h5
python -m unittest discover                       # 87 项测试，几秒钟
python src/pipeline.py --budget 25.6 --grid 16 32 --drift 0.01 --noise 0.01 --absolute
```

首次运行会在 `.cache/` 下建立约 1.9 GB 的参考缓存（**只**用于评分）。
每次运行在 `results/pipeline-<时间戳>/` 下写出 `fields.npz`（U、顶端分量、整体分量、顶端不确定度、
电流图、全部读数）、`metrics.json` 和 `summary.png`。

## `pipeline.py` 做了什么

第 1–7 步只使用模拟器公开的读数；参考数据在全部完成之后才读取，仅用于评分。

1. **电流预扫描** —— 降到 z = 0 稳定后，以 0.1 ms/点做 64×64 隧穿电流扫描（电流没有仪器滞后）。
2. **电流–高度标定** —— 在 64 个位置测 ln I(z)，z = 0…1.2 Å。
3. **稳定换层的短停留 Δf 扫描** —— 16 层二次间距、自上而下；Z 平台只在换层时等待稳定；每个位置读三次，用悬臂/PLL 动力学方程反推平衡 Δf（`transient.py`）。
4. **漂移标定** —— 回到那 64 个位置重读电流，用各点的 ln I(z) 反推高度偏移 → 漂移速度 → 修正所有高度（`drift_study.py`）。
5. **随高度调整的 GP** —— 每层一个 Matérn GP，先验允许远离表面的层取更长的相关长度和更大的噪声（`gp_xy.py`，`wide` 版本）；z 方向用 PCHIP。无噪声时它相对普通插值的提升有限，精度主要来自多测的点；有读数噪声时它是关键一步，因为普通 GP 会把远场噪声当成结构去拟合，而 z 方向的积分会把误差累加起来（25.6 s、16×32：0.01 Hz 下 1.18 → 0.78 meV，0.05 Hz 下 4.76 → 1.31 meV；见 `reports/noise`）。GP 方差也是置信带的出发点。
6. **反演** —— Sader–Jarvis（`physics.py`）；加 `--absolute` 时，计入 30 Å 以外的指数 Δf 尾巴，并用正向模型迭代消除 SJ 近似偏差（`bulk_model.tail_invert`、`inversion.py`）。
7. **顶端/整体分离与置信度** —— 在电流最低的像素上拟合针尖整体背景（`apex_bulk.py`）；只依赖数据的 95% 置信带，由跨层相关蒙特卡洛 + 长度下限 + Z 插值项组成（`confidence.robust_band`）。

## 仓库结构

```
src/        全部代码：流程、各模块和各阶段研究脚本
tests/      87 项单元测试（在仓库根目录运行 python -m unittest discover）
reports/    每个开发阶段一个文件夹：README、图、数据 CSV
docs/       开发记录、进度、物理说明、环境配置
TipVoxel/   模拟器（git 子模块，上游项目）
```

`src/` 里的主要文件：

| 路径 | 内容 |
|---|---|
| `src/pipeline.py` | 端到端实验、评分、出图 |
| `src/transient.py`、`src/density_scan.py` | 短停留反演、换层等待安排 |
| `src/gp_xy.py`、`src/layered.py` | 逐层 GP、重建、评分目标 |
| `src/physics.py`、`src/inversion.py`、`src/bulk_model.py` | SJ 反演、正向模型修正、远端尾巴与整体模型 |
| `src/apex_bulk.py` | 顶端/整体分离 |
| `src/drift_study.py` | 用电流测 Z 漂移 |
| `src/confidence.py` | 自校准置信带 |
| `src/synthetic_sample.py` | 真值已知的合成样品，用于端到端验证 |
| `reports/<阶段>/README.md` | 每个开发阶段一份报告，附数据 CSV 和复现命令 |
| `README.md` | 本文档的英文版 |
| [`docs/DEVELOPMENT_CN.md`](docs/DEVELOPMENT_CN.md)、[`docs/STATUS_CN.md`](docs/STATUS_CN.md) | 完整开发记录（英文版去掉 `_CN`） |

`src/` 里的模块之间按平铺的模块名互相导入；脚本统一在仓库根目录以 `python src/<名字>.py` 运行。

各阶段报告（中文，图表为英文）：经典基线 [`joint`](reports/joint/README_CN.md)、GP 与主动选点 [`active`](reports/active/README_CN.md)、
瞬态反演 [`transient`](reports/transient/README_CN.md)、XY 加密 [`density`](reports/density/README_CN.md)、误差下限 [`floor`](reports/floor/README_CN.md)、
电流预扫描 [`prescan`](reports/prescan/README_CN.md)、读数噪声 [`noise`](reports/noise/README_CN.md)、顶端/整体分离 [`apex_bulk`](reports/apex_bulk/README_CN.md)、
漂移 [`drift`](reports/drift/README_CN.md)、端到端 [`pipeline`](reports/pipeline/README_CN.md)、再分配 [`allocation`](reports/allocation/README_CN.md)（未采用）、
合成样品 [`synthetic`](reports/synthetic/README_CN.md)、自校准 [`selfcal`](reports/selfcal/README_CN.md)、按精度停机 [`precision`](reports/precision/README_CN.md)、
整体模型 [`bulk_model`](reports/bulk_model/README_CN.md)、反演修正 [`inversion`](reports/inversion/README_CN.md)、
长度先验 [`footprint`](reports/footprint/README_CN.md)、稳健置信带 [`holdout`](reports/holdout/README_CN.md)。

## 评分方式与诚实说明

- 稠密 CoPc 参考是对稠密数据做同样的 SJ 反演得到的，并不是独立的真值。它带有像素级、沿 z 相关的纹理，贡献约 4.7 meV，任何稀疏方法都无法预测，因此我们在原指标之外另报一个 2 像素平滑的目标（原指标：经典 5.59 → 本工作 4.84 meV）。
- 只有一个真实数据集；真值已知的合成样品是独立检验。读数噪声模型是假设的，漂移为匀速，未模拟电流噪声。
- 尝试过但未采用：GP 驱动的主动 XY 选点、三维 GP、粗扫后再分配、把电流作为 GP 协变量。"扫到够准就停"的循环能在 4–13 s 内达到 4 meV 目标；更严格的目标目前还不可靠。
