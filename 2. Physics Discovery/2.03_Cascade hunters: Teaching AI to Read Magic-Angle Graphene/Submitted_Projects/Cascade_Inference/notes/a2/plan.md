# Research Plan and Preregistration — A2 (Weighted Multi-Template Inference)

## 1. Governance, Provenance, and Preflight

- **Owner:** A2 researcher (`agent/a2`), worktree `../cascade-agents/a2`
- **Lead / Reviewer:** Nilesh Garg
- **Authorization:** Explicitly authorized on 2026-12-17 via session launch prompt ("I approve the research assignment in the root-level GOAL.md.").
- **Goal snapshot:** Exact byte-for-byte archive committed at `notes/a2/GOAL.md`
  - `GOAL.md` SHA-256: `a0b383614fe9957ba490ebeac647c4b3f73d55bf291f39dddffb503e28010ff6`
  - Reviewed for sensitive material: none present.
- **Revisions:**
  - Stated reviewed common base in `GOAL.md`: `01f29085bd6303f2576d3a0df5baf0d7483baf83`
  - Actual starting SHA on `agent/a2` and `main`: `fa18a9f236b0fe132e334d579085e25d02b9063a`
  - Intervening lead commit (`fa18a9f2`): authored by Nilesh Garg on 2026-12-17 01:11:49 -0600, "Standardize local GOAL.md handoff and per-agent approved snapshots", common to `main` and `agent/a2` (touches `.gitignore`, `AGENTS.md`, `GOAL_TEMPLATE.md`, `README.md`, `docs/protocol.md` only; shared evaluator and simulator unchanged).
- **Pinned environment and dataset:**
  - Dataset revision: `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`
  - Verified `theory` digest: `a611ccb7ca0b0cb56b370b0acbe4cf49a992d55c40dee189aad5cbb87ab4865a`
  - `uv.lock` SHA-256: `49076b577022edcd26ab0c19927475c5fa533cfce9039e9b3201ef892fd1b7c9`
  - Simulator protocol: `cascade-v1`
  - Pinned starter commit: `8939a6f1ddae4e637b2b1c8d1a9452294f72674d`
  - Preflight checks passed on `fa18a9f2`: `.venv/bin/python -m evaluation.check theory` and `.venv/bin/python -m unittest discover -s tests -v` (5/5 OK).
- **Prior exposure:** Public IPT 86-template grid structure (`w0w1` counts 20 / 42 / 24; $\Delta\theta = 0.02^\circ$; $\Delta\epsilon = 2$ for $w_0/w_1 \in \{0.7, 0.9\}$ and $\Delta\epsilon = 1$ for $w_0/w_1 = 0.8$), published scoring rules, dev baseline aggregates in README, and distortion-profile structure in `cascade_hunters`. No case-level observations, tuning scores, dev cases, holdout cases, real maps, blind files, or other approaches inspected.

## 2. Scientific Hypotheses

All experiments hold the official spectral matcher (`cascade_hunters.baseline.Baseline.scores(didv, gate)`) strictly fixed and vary only how its 86 Pearson correlation scores $r_0, \dots, r_{85}$ map to a parameter estimate $(\hat{\theta}, \hat{\epsilon}, \hat{w})$ and optional uncertainties.

1. **H1 (Primary):** A similarity-weighted joint decision over top-5 templates (`a2/window5`) strictly improves the official weighted near-hit rate $S = (h_{\text{easy}} + 2 h_{\text{medium}} + 3 h_{\text{hard}})/6$ over `baseline/official` on fresh synthetic realizations. A nonpositive difference fails to support H1.
2. **H2 (Mechanism):** Similarity gaps carry information beyond top-$K$ rank membership, and decision loss affects performance independently of weighting. Tested via:
   - Weighting contrast at fixed $K=5$ and voting rule: `a2/vote5` (fitted exponential weights) and `a2/proportional5` (literal $\max(r_i, 0)$ weights) vs `a2/uniform5` (equal weights).
   - Decision-rule contrast at fixed fitted exponential weights ($K=5$): `a2/window5` (joint near-hit utility over the 86 grid actions $A$) vs `a2/vote5` (ratio majority vote + conditional weighted means).
   - Training-only mechanism controls: `uwindow5` (equal top-5 mass under the joint utility rule) and equal-ratio prior sensitivity (`pi_i \propto 1 / N_{w_i}`), separating grid-density / unequal-prior / coverage-widening effects from genuine physical identification (exact-hit and parameter-MAE evidence).
3. **H3 (Uncertainty):** Posterior disagreement among ranked templates predicts error frequency. Tested on the reserved training diagnostic partition (`training(480..719)`):
   - Primary near-hit confidence $c = \sum_{i=0}^{85} q_i^{(86)} H(a, z_i)$ achieves lower Brier score for realized nominal near hits than the constant fit-set (`training(0..479)`) primary near-hit frequency $\bar{p}_{\text{fit}}$.
   - Empirical error rate decreases across higher-confidence bins (5 fixed equal-width bins: $[0,0.2), [0.2,0.4), [0.4,0.6), [0.6,0.8), [0.8,1.0]$). Confident shared failures count against H3.

## 3. Exact Mathematical Specification

### 3.1 Fixed Spectral Matcher and Ordering
- Use `cascade_hunters.baseline.Baseline().scores(sample["didv"], sample["gate"])` directly, preserving nominal $\nu = V_g / 9.5$, $|V| \le 60\text{ mV}$, nonnegative clipping, per-column mean normalization, 1.5 meV Gaussian bias smoothing, and exact starter index ordering `0..85` from `ch.theory_index()`.
- Rank templates deterministically by descending correlation `(-r_i, i)` (ties broken by ascending starter index `i`, matching `Baseline.predict`). Let $S_K$ be the first $K$ indices under this ordering.

### 3.2 Score Families and Temperature Fitting
1. **Linear correlation score:** $u_i = r_i$.
2. **Profiled Gaussian log-likelihood score:**
   $$r_i^+ = \min(\max(r_i, 0.0),\; 1.0 - \delta), \quad \delta = 10^{-12},$$
   $$s_i = -\tfrac{1}{2}\log\big(1 - (r_i^+)^2\big)$$
   evaluated stably as $-\tfrac{1}{2}\operatorname{log1p}(-(r_i^+)^2)$ for $r_i^+ \le 0.5$ and $-\tfrac{1}{2}(\log(1 - r_i^+) + \operatorname{log1p}(r_i^+))$ for $r_i^+ > 0.5$.
3. **Full 86-way distribution:** With uniform prior masses $\pi_i = 1/86$ (matching `cascade-v1` uniform grid sampling),
   $$q_i^{(86)}(\beta) = \frac{\pi_i \exp\{\beta(u_i - u_{\max})\}}{\sum_{j=0}^{85} \pi_j \exp\{\beta(u_j - u_{\max})\}}, \qquad u_{\max} = \max_j u_j,$$
   computed in log space via `logsumexp`.
4. **Fitting rule:** Fit a single nonnegative inverse temperature $\hat{\beta}_{\text{lin}}$ (for $u_i = r_i$) and a single nonnegative multiplier $\hat{\beta}_{\text{prof}}$ (for $u_i = s_i$) independently on `training(0..479)` ($N_{\text{fit}} = 480$) by minimizing mean 86-way generating-template negative log-likelihood:
   $$\mathcal{L}(\beta) = -\frac{1}{480}\sum_{n=0}^{479} \log q_{y_n}^{(86)}(\beta; X_n)$$
   over the predeclared bounded interval $\beta \in [0.0, 5000.0]$ using `scipy.optimize.minimize_scalar(..., method="bounded", options={"xatol": 1e-8})` with explicit endpoint checks at $0.0$ and $5000.0$ and first-derivative verification. Boundary solutions will be reported explicitly.
5. **Top-$K$ truncation:** For $i \in S_K$, renormalize $q_i^{(K)} = q_i^{(86)} / \sum_{j \in S_K} q_j^{(86)}$ (computed stably in log space over $S_K$); $q_i^{(K)} = 0$ for $i \notin S_K$.

### 3.3 Decision Rules
- **Proportional / weighted voting (`uniform5`, `proportional5`, `vote5`):**
  - `uniform5`: $q_i^{(5)} = 1/5$ for $i \in S_5$.
  - `proportional5`: $w_i = \max(r_i, 0.0)$ for $i \in S_5$; if $\sum_{j \in S_5} w_j > 0$, $q_i^{(5)} = w_i / \sum_{j \in S_5} w_j$, else uniform $1/5$.
  - `vote5`: fitted exponential weights $q_i^{(5)}(\hat{\beta}_{\text{lin}})$ on $S_5$.
  - Compute summed weight per ratio $W(w) = \sum_{i \in S_K:\, w_i = w} q_i^{(K)}$. Select ratio $w^*$ maximizing $W(w)$; resolve ties (within $10^{-12}$ float guard) by the ratio containing the highest-ranked member in $S_K$ (smallest rank $0 \le \text{rank} < K$).
  - Return conditional weighted means within $w^*$:
    $$\hat{\theta} = \frac{\sum_{i \in S_K,\, w_i = w^*} q_i^{(K)} \theta_i}{W(w^*)}, \qquad \hat{\epsilon} = \frac{\sum_{i \in S_K,\, w_i = w^*} q_i^{(K)} \epsilon_i}{W(w^*)}, \qquad \hat{w} = w^*.$$
  - Never average $w_0/w_1$ across classes; keep $(\hat{\theta}, \hat{\epsilon})$ in physical units.
- **Joint near-hit utility (`window2`, `window3`, `window5`, `window86`, `profile5`, plus training-only `window1`, `uwindow5`, `window5_eqratio`):**
  - Action set $A$ is the fixed 86-point IPT grid in starter order.
  - Physical nominal neighborhood indicator $H(a, z_i) = \mathbf{1}\{|a_\theta - \theta_i| \le 0.02^\circ,\; |a_\epsilon - \epsilon_i| \le 1,\; a_w = w_i\}$, evaluated in exact physical grid units (integer hundredths of a degree `abs(round(a_theta*100) - round(theta_i*100)) <= 2` on the grid, and with $10^{-12}$ IEEE-754 guard for general off-grid $a$, never exploiting the scorer's `0.021`/`1.0001` slack).
  - Maximize $U(a_j) = \sum_{i \in S_K} q_i^{(K)} H(a_j, z_i)$ over $a_j \in A$.
  - Deterministic tie-breaking (with $10^{-12}$ float guard on $U$ and $q^{(K)}$ to avoid summation-order artifacts):
    1. Highest utility $U(a_j)$
    2. Greatest individual mass $q_j^{(K)}$
    3. Highest original Pearson correlation $r_j$
    4. Lowest starter index $j$.

### 3.4 Uncertainty Reporting Policy
- For all variants backed by a fitted full 86-way probability model (`window5`, `vote5`, `window2`, `window3`, `window86`, `profile5`), compute full-weight RMS distance around the returned action $a = (\hat{\theta}, \hat{\epsilon}, \hat{w})$:
  $$\sigma_\theta = \sqrt{\sum_{i=0}^{85} q_i^{(86)} (\theta_i - \hat{\theta})^2}, \quad \sigma_\epsilon = \sqrt{\sum_{i=0}^{85} q_i^{(86)} (\epsilon_i - \hat{\epsilon})^2}, \quad \sigma_w = \sqrt{\sum_{i=0}^{85} q_i^{(86)} (w_i - \hat{w})^2}.$$
- Verify non-degeneracy on the fit partition `training(0..479)` before locking configs (no post-hoc inflation or scaling; no Gaussian 95% interpretation). Emit all three optional `*_sigma` fields on these six probabilistic variants if non-degenerate (median $\sigma_\theta > 0$ and $\sigma_\epsilon > 0$ on fit set); otherwise omit them.
- For `uniform5` and `proportional5` (heuristic top-5 rules without a fitted 86-way posterior), omit all three optional `*_sigma` fields.
- On reserved diagnostics (`training(480..719)`), additionally report near-hit confidence $c = \sum_i q_i^{(86)} H(a, z_i)$, categorical ratio probability $P(w = \hat{w} \mid X)$, retained top-$K$ mass, posterior covariance, interval widths, and empirical joint $2\sigma$ coverage for $(\theta, \epsilon)$.

## 4. Partitions, Seeds, and Ordered Matrix

- `training(0..11)`: Timing and exact baseline parity check before completing the fit range.
- `training(0..479)` ($N = 480$, 160 per level, 120 per profile): Fit $\hat{\beta}_{\text{lin}}$, $\hat{\beta}_{\text{prof}}$, constant confidence reference $\bar{p}_{\text{fit}}$ (primary `window5` nominal near-hit rate on 0–479), and verify RMS sigma non-degeneracy.
- `training(480..719)` ($N = 240$, 80 per level, 60 per profile): Single reserved diagnostic pass AFTER locking all parameters and variant definitions. No refitting, tuning, or reranking here.
- `tune` ($N = 60$, 20 per level): Canonical runner `.venv/bin/python -m evaluation.run tune <spec>` strictly in the 9-look order below (max 9 looks, below repo cap of 10).
- Seeds: method seed `31` for all A2 variants; baseline seed `0`; paired bootstrap seed `20261217` with `10,000` repetitions (within-level stratified paired resampling with identical indices).

### Ordered 9-Look Tuning Matrix (Look 9 Retained as `a2/profile5`)
Look 9 is retained as `a2/profile5` (not replaced) because directly testing the Zucker (2003) profiled Gaussian log-likelihood transform on tuning provides the cleanest predeclared likelihood sensitivity test complementary to the linear-correlation family, while the uniform-joint (`uwindow5`) and equal-ratio prior controls are thoroughly evaluated on reserved training diagnostics.

| Look | Spec | Decision and Purpose |
|---:|---|---|
| 1 | `baseline/official` | Unmodified top-1 Pearson correlation (baseline comparator) |
| 2 | `a2/window5` | Primary (H1): top-5 fitted exponential weights + joint near-hit utility |
| 3 | `a2/uniform5` | H2 control: top-5 equal weights + ratio vote & conditional means |
| 4 | `a2/proportional5` | Original proposal literal test: top-5 $\max(r_i, 0)$ weights + ratio vote & conditional means |
| 5 | `a2/vote5` | H2 ablation: top-5 fitted exponential weights + ratio vote & conditional means |
| 6 | `a2/window2` | Truncation ablation: top-2 fitted exponential weights + joint near-hit utility |
| 7 | `a2/window3` | Truncation ablation: top-3 fitted exponential weights + joint near-hit utility |
| 8 | `a2/window86` | Untruncated ablation: full 86-way fitted exponential weights + joint near-hit utility |
| 9 | `a2/profile5` | Likelihood sensitivity: top-5 fitted profiled Gaussian weights + joint near-hit utility |

## 5. Selection, Uncertainty, and Stopping Rules

- **Primary metric:** $S = (h_{\text{easy}} + 2 h_{\text{medium}} + 3 h_{\text{hard}}) / 6$ using unmodified official scorer.
- **Deterministic selection:** Among complete, valid, reproducible A2 tuning runs, rank by: (1) highest $S$, (2) highest pooled exact count, (3) highest hard near count, (4) earlier matrix order. Recommend at most one finalist iff it strictly exceeds `baseline/official` on $S$; otherwise recommend retaining the baseline. Keep the primary H1 contrast (`a2/window5` vs `baseline/official`) explicit regardless of winner.
- **Paired uncertainty:** Computed via 10,000 stratified within-level paired bootstrap repetitions (seed `20261217`) on reserved training diagnostics (`480..719`). Because the canonical tuning runner reports aggregates only, tuning paired intervals are marked unavailable (never reconstructed from tuning labels or marginal rates) and requested for lead confirmation on the 240-map frozen holdout.
- **Budget and stopping:** CPU only, 1 job, $\le 2$ logical CPUs, single-thread BLAS, 6 GiB RAM, 8 GiB new files, 45 cumulative compute minutes (30-minute prediction timeout included). Stop immediately upon resource limit, exhausted 9-look matrix, baseline parity failure, or integrity failure.
