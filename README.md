# HEOA: Human Evolutionary Optimization Algorithm Reproducibility & Constrained Engineering Design

> **Paper Reading, Mathematical Verification & Enhanced Constrained Optimization Reproduction**  
> Based on Lian et al. (2024), *"Human Evolutionary Optimization Algorithm"*, *Expert Systems with Applications*, 241, 122638.

---

## 1. Overview · 项目简介

本仓库对 **人类进化优化算法（Human Evolutionary Optimization Algorithm, HEOA）** 进行了完整的数学公式梳理、统一核心算子实现、无约束基准函数可视化复现，以及面向 **三杆桁架工程约束优化问题（3-Bar Truss Design Problem）** 的约束处理机制（Constraint Handling Techniques, CHT）增强实验。

针对原论文在强非线性不等式约束边界附近易出现不可行解振荡的问题，本项目在标准 HEOA 的 **探索阶段（Exploration）** 与 **发展阶段（Development）** 基础上，引入了 **Deb 可行性优先准则**、**动态 $`\epsilon`$-约束松弛调度**、**自适应罚函数缩放** 以及 **可行域方向修复算子（Candidate Repair）**，在 30 次独立随机实验中实现了 **100% 严格可行率（30/30 Feasible）** 与稳定的高精度收敛，并透明记录了目标函数与约束函数的精确评估次数（FE Budget）。

> **Ongoing Research Extension (RHEOA · Under Revision)**: 本仓库公开基础 HEOA 算法复现与三杆桁架约束处理基准；面向城市多水源联合配置的改进型多目标 **RHEOA** 算法及完整实验代码处于审稿修改阶段（*In Revision*），论文接收后将同步开源。相关代理辅助多目标进化基准可参见 [EvoOpt-Surrogate-Bench](https://github.com/WenNinghan/EvoOpt-Surrogate-Bench)。

---

## 2. Algorithm Formulation · 核心数学机制

无约束基准脚本 [`heoa_repro/heoa_visual.py`](heoa_repro/heoa_visual.py) 与工程约束脚本 [`heoa_repro/heoa_truss_repro.py`](heoa_repro/heoa_truss_repro.py) 共享 [`heoa_repro/heoa_core.py`](heoa_repro/heoa_core.py) 中的统一进化算子：

### 2.1 混沌映射初始化（Logistic Chaos Mapping, Eqs. 1–2）
采用 Logistic 混沌序列提升初始种群在搜索空间 $`[lb, ub]^D`$ 内的遍历性与均匀度（$`\alpha = 4.0`$）：

```math
z_{i}^{(k+1)} = \alpha \, z_{i}^{(k)} \left(1 - z_{i}^{(k)}\right), \qquad X_i^0 = lb + (ub - lb) \odot z_i
```

### 2.2 人类探索阶段（Human Exploration Stage, $`t \le \lfloor \text{Maxiter}/4 \rfloor`$, Eqs. 3–7）
前 $`1/4`$ 迭代通过 **Mantegna Lévy 飞行**、**自适应反馈向量 $`\beta = 0.2(1 - t/\text{Maxiter})(X_i^t - X_{\text{mean}}^t)`$** 与 **量化随机跳跃向量（Jumping Strategy）** $`J = s \odot \lfloor U / f_{\text{jump}} \rfloor \odot f_{\text{jump}}`$（其中 $`f_{\text{jump}} = |ub - lb| / \delta,\; \delta \sim \mathcal{U}(100, 2000),\; U \sim \mathcal{U}(0,1)^D,\; s \in \{-1, +1\}^D`$）执行全局搜索：

```math
X_i^{t+1} = \beta \left(1 - \frac{t}{\text{Maxiter}}\right) (X_i^t - X_{\text{best}}) \odot \mathrm{Levy}(\gamma) + X_{\text{best}}\left(1 - \frac{t}{\text{Maxiter}}\right) + (X_{\text{mean}}^t - X_{\text{best}}) \odot J
```

### 2.3 人类发展阶段（Human Development Stage, $`t > \lfloor \text{Maxiter}/4 \rfloor`$, Eqs. 8–12）
后 $`3/4`$ 迭代按适应度（或 Deb 准则）排序将种群划分为四类协同演化角色：
- **Leaders（前 40%，Eq. 8）**：结合余弦衰减知识系数 $`\omega = 0.2\cos\left(\frac{\pi}{2}(1 - \frac{t}{\text{Maxiter}})\right)`$ 与除零保护分母 $`\max(r, 10^{-12})\cdot\text{Maxiter}`$ 进行局部精细开发与高斯扰动探索；
- **Explorers（40%–80%，Eq. 10）**：先将坐标按搜索盒跨度无量纲归一化 $`u = (X - lb)/(ub - lb) \in [0, 1]^D`$，再以安全截断指数 $`\exp\left(\mathrm{clip}\left(\frac{u_{\text{worst}}^2 - u_i^2}{\text{rank}^2}, -50, 50\right)\right)`$ 维持中层种群多样性（在单位域 $`[0, 1]^D`$ 上与原式逐项等价，同时彻底消除宽定义域如 Griewank $`[-600, 600]`$ 下的 IEEE-754 浮点上溢）；
- **Followers（80%–90%，Eq. 11）**：向当前全局最优解 $`X_{\text{best}}`$ 定向跟随收敛；
- **Losers（最后 10%，Eq. 12）**：围绕 $`X_{\text{best}}`$ 执行对称高斯重构以淘汰劣质解。

---

## 3. Constrained Engineering Optimization · 三杆桁架约束优化（Eq. 13）

### 3.1 数学模型
最小化三杆桁架结构体积 $`f(x)`$，设计变量为杆件截面积 $`x = [x_1, x_2]^\top \in [0, 1]^2`$：

```math
\min_{x \in [0,1]^2} f(x) = \left(2\sqrt{2}\,x_1 + x_2\right) \cdot l
```

受限于 3 条应力不等式约束（$`l = 100, \; P = 2, \; \sigma = 2`$）：

```math
\begin{aligned}
g_1(x) &= \frac{\sqrt{2}\,x_1 + x_2}{\sqrt{2}\,x_1^2 + 2x_1 x_2} P - \sigma \le 0 \\
g_2(x) &= \frac{x_2}{\sqrt{2}\,x_1^2 + 2x_1 x_2} P - \sigma \le 0 \\
g_3(x) &= \frac{1}{\sqrt{2}\,x_2 + x_1} P - \sigma \le 0
\end{aligned}
```

理论 KKT 精确解析最优解为 $`x^* = \left[\frac{3+\sqrt{3}}{6},\; \frac{1}{\sqrt{6}}\right] \approx [0.788675,\; 0.408248]`$，$`f(x^*) = 100\sqrt{2}\left(1 + \frac{\sqrt{3}}{2}\right) \approx 263.895843`$（主约束 $`g_1(x^*) = 0`$ 紧致激活）。

### 3.2 约束处理增强机制（Constraint Handling Techniques）
在 [`heoa_repro/heoa_truss_repro.py`](heoa_repro/heoa_truss_repro.py) 中实现了四重约束保障机制：
1. **严格 Deb 可行性优先排序（`rank_population` / `is_better`）**：可行解始终优于不可行解；同为可行解时比较原始目标 $`f(x)`$，同为不可行解时严格按约束违背度 $`\nu(x) = \sum_{j=1}^3 \max(0, g_j(x))`$ 排序（与 `is_better` 完全一致）。
2. **动态 $`\epsilon`$-约束松弛调度（`epsilon_schedule`）**：以初始种群违背度分位数 $`\epsilon_0`$ 为起点，按幂律 $`\epsilon(t) = \epsilon_0 (1 - t/\text{Maxiter})^p`$ 平滑收缩至 $`0`$，帮助早期种群穿越狭窄可行域边界。
3. **自适应罚系数调节（`update_penalty`）**：监控每代可行解比例，动态缩放罚系数 $`\lambda_t \in [10^6, 10^{12}]`$，并在 $`\lambda_t`$ 更新后同步重算缓存罚后适应度。
4. **越界与不可行候选修复算子（`repair_candidate` & `sample_feasible`）**：对超出 $`\epsilon(t)`$ 的候选解执行朝向 $`X_{\text{best}}`$ 的凸组合内插搜索与可行池局部采样。

### 3.3 统计结果与评估预算披露（30 Independent Runs, $`N=50, \text{Maxiter}=300`$）

| 指标 (Metric) | 数值 (Value) | 说明 |
| :--- | :--- | :--- |
| **Best Objective $`f(x^{*})`$** | **`263.896314`** | Best seed = `24`，距理论 KKT 最优值 `263.895843` 仅差 `+4.70e-4`；$`g_1(x^{*}) = -3.42 \times 10^{-6} \le 0`$ |
| **Optimal Design $`x^{*}`$** | **`[0.788516, 0.408704]`** | $`g(x^{*}) = [-3.42\times 10^{-6}, \; -1.4636, \; -0.5364]`$ |
| **Mean $`\pm`$ Std** | **`264.833634 ± 0.814305`** | 30 次独立随机种子实验均值与总体标准差 |
| **Median / Worst** | `264.564444` / `267.600563` | 中位数与最差运行结果 |
| **Feasibility Rate** | **`100.0% (30 / 30)`** | 全部独立运行均收敛至严格可行域内（`select_best_run_index` 可行优先选优） |
| **Objective Evaluations (`n_obj_evals`)** | **`15,050`**（`1.00×` 名义预算） | 严格等于 $`N \times (\text{Maxiter} + 1) = 50 \times 301`$（无冗余重复评估） |
| **Constraint Evaluations (`n_constraint_evals`)** | **`68,851.6`**（区间 `64,535–70,362`，`4.57×` 名义预算） | 含 `15,050` 次主种群约束评估 + 修复算子与可行池探测产生的额外约束检查 |

> **Fair-Budget Disclosure（评估预算透明说明）**：在开启候选修复（`repair=True, repair_tries=10`）与可行域局部采样时，目标函数评估次数严格等于标准名义预算 `15,050`，但约束函数因候选修复共额外调用约 `53,802` 次（总计平均 `68,851.6` 次）。与其他约束优化算法横向比较时，应同时对齐总约束评估次数，而非仅对比名义代数 $`N \times \text{Maxiter}`$。

#### 三杆桁架综合分析视图
![3-Bar Truss Comprehensive Report](heoa_repro/heoa_truss_report.png)

| 收敛与阶段切换曲线 | 约束违背度与可行率演化 |
| :---: | :---: |
| ![Convergence](heoa_repro/heoa_truss_convergence.png) | ![Feasibility](heoa_repro/heoa_truss_feasibility.png) |

---

## 4. Unconstrained Benchmark Visualization & Center-Bias Disclosure · 无约束基准与中心偏置说明

[`heoa_repro/heoa_visual.py`](heoa_repro/heoa_visual.py) 提供了 5 个经典无约束基准函数（`sphere`, `rastrigin`, `ackley`, `griewank`, `rosenbrock`）及平移诊断基准 `shifted_sphere`（最优解平移至 $`x^* = [20, 20]`$）的复现与可视化。下表为 `D=2, N=50, Maxiter=300, seed=0`（`15,050` 次评估）在 `-W always::RuntimeWarning` 下的实测结果：

| Benchmark | Search Domain | True Optimum $`x^*`$ | Best $`f(\hat{x})`$ | Best $\hat{x}$ | `RuntimeWarning` |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`sphere`** | `[-100, 100]^2` | `[0, 0]` | `3.1883e-88` | `[-5.59e-45, -1.70e-44]` | **0** |
| **`rastrigin`** | `[-5.12, 5.12]^2` | `[0, 0]` | `0.0000e+00` | `[1.91e-10, 5.36e-15]` | **0** |
| **`ackley`** | `[-32, 32]^2` | `[0, 0]` | `4.4409e-16` | `[-9.67e-24, 9.38e-21]` | **0** |
| **`griewank`** | `[-600, 600]^2` | `[0, 0]` | `0.0000e+00` | `[-1.18e-20, 4.12e-19]` | **0** |
| **`rosenbrock`** | `[-30, 30]^2` | `[1, 1]` | `1.3261e-03` | `[0.96534, 0.93077]` | **0** |
| **`shifted_sphere`** | `[-100, 100]^2` | `[20, 20]` | `4.8175e-01` | `[20.47155, 19.49070]` | **0** |

> **Honest Center-Bias Note（零原点偏置诚实说明）**：原论文 HEOA 的探索主项 $`X_{\text{best}}(1 - t/\text{Maxiter})`$ 与 Leaders 更新项 $`\omega X_i \exp(\cdot)`$（$`\omega \le 0.2`$）存在**原生零原点乘性收缩偏置（Zero-Origin / Center-Bias）**。因此在最优解恰好位于原点的未平移基准（Sphere/Rastrigin/Ackley/Griewank）上算法可收敛至机器精度 `0.0`–`1e-88`；但一旦将同一二次凸函数平移至非零最优点（如 `shifted_sphere` $`x^*=[20, 20]`$），误差立即从 `3.19e-88` 升高至 `4.82e-01`。实际工程应用（如非原点约束极值）中应结合平移/旋转基准评估真实性能，切勿仅凭未平移基准上的 `0.0` 误差高估算法泛化能力。

以 2D Rastrigin 函数为例的可视化输出（`heoa_outputs_fixed/`）：

| 目标函数 3D 曲面 | 种群搜索轨迹与角色收敛 |
| :---: | :---: |
| ![Surface](heoa_outputs_fixed/surface.png) | ![Trajectory](heoa_outputs_fixed/trajectory.png) |
| **适应度对数收敛曲线** | **种群多样性与四类角色演化** |
| ![Benchmark Convergence](heoa_outputs_fixed/convergence.png) | ![Diversity and Roles](heoa_outputs_fixed/diversity_roles.png) |

---

## 5. Quick Start & Testing · 快速复现与测试

### 环境依赖
```bash
python -m pip install -e ".[dev]"
# 或仅安装运行时依赖：
python -m pip install -r requirements.txt
```

### 1) 运行单元测试（数值无溢出、Deb 准则、FE 精确统计与 KKT 校验）
```bash
pytest -q
```

### 2) 复现三杆桁架约束优化（生成 30 次统计 JSON/CSV 与分析图）
```bash
python heoa_repro/heoa_truss_repro.py
```
运行后将更新：
- 统计数据：[`heoa_repro/heoa_truss_results.json`](heoa_repro/heoa_truss_results.json)、[`heoa_repro/heoa_truss_results.csv`](heoa_repro/heoa_truss_results.csv)
- 可视化图表：`heoa_repro/heoa_truss_*.png`

### 3) 运行基准测试函数可视化
```bash
python heoa_repro/heoa_visual.py --func rastrigin --dim 2 --n_pop 50 --max_iter 300 --seed 0 --out heoa_outputs_fixed
# 平移基准中心偏置诊断示例：
python heoa_repro/heoa_visual.py --func shifted_sphere --dim 2 --n_pop 50 --max_iter 300 --seed 0 --out heoa_outputs_shifted
```

---

## 6. Repository Structure · 目录结构

```text
HEOA/
├── heoa_repro/
│   ├── __init__.py                  # 包入口
│   ├── heoa_core.py                 # 统一 HEOA 进化算子（含安全指数归一化与除零保护）
│   ├── heoa_truss_repro.py          # 三杆桁架约束优化主程序（含增强 CHT、FE 统计与可视化）
│   ├── heoa_visual.py               # 无约束基准函数（含 shifted_sphere）复现与轨迹可视化
│   ├── heoa_truss_results.json      # 30 次独立实验完整统计记录（含 FE 预算字段）
│   ├── heoa_truss_results.csv       # 30 次独立实验表格汇总
│   └── heoa_truss_*.png             # 三杆桁架收敛、可行域边界与种群演化图
├── heoa_outputs_fixed/              # Rastrigin 基准函数 3D 曲面、轨迹与多样性演化图
├── tests/
│   └── test_heoa.py                 # 16 项自动化回归测试（无溢出/Deb/FE/动态切换/KKT）
├── .github/workflows/ci.yml         # GitHub Actions CI 工作流
├── pyproject.toml                   # 标准打包与 pytest 配置
├── requirements.txt                 # Python 依赖声明 (NumPy, Matplotlib)
├── LICENSE                          # MIT 开源许可
└── README.md                        # 项目文档
```

---

## 7. Reference · 参考文献

- Lian, J., Hui, G., Ma, L., Zhu, T., Wu, X., Heidari, A. A., Chen, Y., & Chen, H. (2024). Human evolutionary optimization algorithm. *Expert Systems with Applications*, 241, 122638. https://doi.org/10.1016/j.eswa.2023.122638
