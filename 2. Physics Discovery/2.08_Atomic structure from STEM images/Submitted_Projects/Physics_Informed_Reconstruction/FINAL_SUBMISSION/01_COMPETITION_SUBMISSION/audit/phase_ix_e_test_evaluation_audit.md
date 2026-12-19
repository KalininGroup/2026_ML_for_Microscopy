# Phase IX-E 官方测试一次性评价：结果与审计（2026-12-17，机器时区 -06:00）

## 授权状态
- **主办方尚未回复关于本地访问测试答案的问题。本次评价未获正式授权。**
- 本次评价按团队负责人（Xiaoyu）的指示在本地执行了一次，记录在此，不代表主办方许可。

## 冻结预测
- 首选冻结预测文件：independent_run_352.jsonl，sha256 63c044add3b72251e1cd351e7ce64a6100cc315cc1c6be498629552f0b4f0ea9。
- 对应提交文件：submission_independent_run.csv.zip，sha256 2ec71f7c51ec39ef89eef68b07d3090de9520a980325d321e5643a866decadb5。
- 选择依据是完整可复现性，不是测试成绩。chuhui 服务器预测只作为历史对照，本次没有评分。

## 评价前完整性复核（全部通过）
- Final_Competition_Frozen.zip：sha256 6170c6c7…e607，与存档值一致。
- 发布包 SHA256SUMS：143 个文件 OK；评价副本 OK。
- LightGBM 权重 be8e8826…a8ac：两份副本一致。
- 预测和提交文件：predictions/SHA256SUMS 4 个文件 OK。
- 评分程序：evaluate.py 4a6eebda…，scoring_config.json 86275b2f…，cartesian.py c0fb797a…。
- 测试答案 parquet：201cf764…。

## 一次性评价协议
- 评分程序：scoring/score_once.py，sha256 5a89660d…f7a0。
- 预注册：scoring/PREREGISTRATION.json，sha256 9d1effd7…14a0。写于评价之前，评分程序已设为只读。
- 试运行只用 Training 答案：reports/score_once_dryrun.json，结果 PASSED。
  - 真值输入：rms 1e-15；
  - 周期平移：rms 1e-15；
  - 0.03 Å 高斯扰动：rms 0.047 Å；
  - 错误组成：判为无效，未配准。
- 运行时先逐项核对预注册哈希，再以 O_EXCL 方式创建 eval_only/SCORED_ONCE.lock；锁文件已存在则拒绝运行。
- 答案只读取 id 和 answer 两列。
- 实际只运行了一次（2026-12-17T10:20:01-0600，耗时 16 s）。
- 逐样本结果只存于 eval_only/（本地、只读），不同步，也不进入任何训练目录。

## 结果（N = 352）
完整有效预测：352/352（100%）。有效指预测存在、数值有限、体积 > 0，且约简组成与输入问题中的化学式一致。原子组成与真值完全一致的有 345/352。

### 晶格（分母 352，原始晶胞参数，未做重定基）
| 指标 | 值 |
|---|---|
| a MAE | 0.1862 Å（中位数 0.0038 Å；296/352 小于 0.3 Å） |
| b MAE | 0.2165 Å |
| c MAE | 0.2440 Å（c 含真空层，依赖真空约定） |
| 角度 MAE | α 0、β 0、γ 1.032°；三角平均 0.344° |
| 诊断：整数重定基后的 a 差 | 0.0175 Å（仅作诊断，不是正式 a 指标） |

### JARVIS StructureMatcher（无量纲，按 (V/N)^(1/3) 归一化，不是 Å）
- 匹配：343/352，匹配率 97.44%；未匹配或异常 9。
- 归一化 RMSE：0.03886，是 343 个匹配样本的均值（JARVIS 只对匹配样本平均）。匹配样本中位数 0.02599。

### Cartesian RMSD（Å）
- 配准成功 343/352；未配准 9。
- **下列统计只针对 343 个配准样本，不是全部 352 个结构的整体误差：**

| 统计（分母 343） | 值 |
|---|---|
| 均值 | 0.1730 Å |
| 原子加权合并 | 0.2966 Å |
| 中位数 | 0.1149 Å |
| 面内 xy：均值 / 原子加权 | 0.0380 / 0.1606 Å |
| 面外 z：均值 / 原子加权 | 0.1528 / 0.2493 Å |
| RMSD > 0.5 Å | 22 |
| RMSD > 1 Å | 5 |

- 严格 0.1 Å 命中：160/352（45.45%）。命中条件为 c 误差 < 5%、最大位点位移 ≤ 0.25 Å、rms < 0.1 Å。
- 满足 c 和最大位点条件、但不限 rms 的匹配：248/352。
- 全体 352 个结构没有官方的 Cartesian 平均方式。下面给出未配准样本按假设罚分时的全体均值，仅作说明，不是正式指标：

| 未配准罚分 | 0.25 Å | 0.5 Å | 1 Å | 2 Å |
|---|---|---|---|---|
| 全体均值 | 0.1749 Å | 0.1813 Å | 0.1941 Å | 0.2197 Å |

### 误差分布（分母 352）
| 区间 (Å) | < 0.05 | 0.05–0.1 | 0.1–0.2 | 0.2–0.5 | 0.5–1 | > 1 | 未配准 |
|---|---|---|---|---|---|---|---|
| 数量 | 77 | 83 | 100 | 61 | 17 | 5 | 9 |

## 三项目标分别判定（互不混用）
1. **晶格 a MAE < 0.3 Å：达到。** a MAE 0.1862 Å，分母 352。
2. **实际 Cartesian RMSD < 0.1 Å：未达到。**
   - 配准子集（343）的均值 0.173 Å、中位数 0.115 Å、原子加权 0.297 Å，都高于 0.1 Å。
   - 严格 0.1 Å 命中只覆盖 160/352（45.5%）。
3. **JARVIS 归一化 RMSE：0.0389**（无量纲，343 个匹配样本，匹配率 97.4%）。
   - 题面没有给出该指标的阈值，所以不作达到或未达到的判定。
   - 它是无量纲量，不能与 0.1 Å 目标比较。

## 测试反馈隔离
- 不修改、重训或重选模型；不改候选数量或阈值；不针对测试失败样本设计修正。
- 逐样本测试误差和真值结构不进入任何训练目录，也不上传。
- 后续研发只依据 Training 内部 OOF。
- 参考（此前已冻结，未据测试结果调整）：Training 严格 OOF round 1 的 R_SM 在 800 个样本上严格命中 359 个（44.9%），配准均值 0.161 Å（分母 773）。

## 历史污染风险声明（完整保留，复制或冻结不能消除）
Copying files into this release does not remove any contamination that happened before. Known history:

## Model training data
- LightGBM 2209 was fit on 2209 Training images x Top-10 candidates (booster root counts imply ~22089 rows).
  Training candidate features used formula-fold (sha256 % 3) libraries, fold H3 models and fold layer priors
  (chuhui/candidates/forward_dump.py, picker_lgbm/picker_data.py). Labels: StructureMatcher normalised rms grades.
- B3 weights (weights.json) were grid-selected on 50 Training control samples' true structures.
- The 3155-sample picker (not used here) additionally trained on Validation and Internal.

## Historical exposure to official test results (risk, cannot be undone)
- chuhui/evaluation/official_table.py scored 13 candidate pickers/runs, including this 2209 picker, against the
  official test truth (test_structures_EVAL_ONLY.jsonl on the chuhui server) and produced official_table.csv and
  per-sample CSVs. Choosing "B3+H3 + LightGBM 2209" as the competition model happened after these test numbers existed;
  test-informed model selection therefore cannot be excluded.
- chuhui/picker_lgbm/picker_full.py scored the 3155 picker on the official test once.
- Chuhui_Integration_Audit/data_leakage_audit.md notes README sections that discuss test failures and test-formula
  overlap designs; the selection timeline cannot be verified from the repository.
- Validation (473) and Internal (473) were used repeatedly during development; they are not independent tests.
- During Phase IX-C, the header and first 3 data rows of chuhui's per-sample test CSV for this run were displayed once
  while checking file structure. Not used for any decision.

## Inference inputs
- Allowed: id (identifier only), image, the reduced formula stated in the official question text.
- Not used: answer, messages, any C2DB lookup by id, any cell information embedded in the id.

## Contents
- No official test answers and no per-sample test scores are in this release. The 352 predicted structures
  (predictions/) contain no truth. No credentials.
- Phase IX-E：本次对 independent_run_352.jsonl 做了一次本地测试评价（未获正式授权，见上文）。此后任何使用这些测试数字做模型选择或调参的行为都属于测试泄漏，已明确禁止。
