# DCCF 与 TIDCCF 深度优化计划（v2 迭代路线图）

> **编制日期**：2026-12-10  
> **适用范围**：基于 v1 审计结论（分支 `codex/dccf-experiment-handoff`，提交 `dcb5743`），面向 **模型效果提升、机理闭环验证、实验严谨性补全、报告与交付升级** 的全流程可靠执行方案。  
> **前置参考**：[大作业要求](../01-作业要求/大作业要求.md) · [初版实施方案](DCCF复现与创新方案.md) · [v1 主对比记录](../04-实验记录/E1-主对比.md) · [交接说明](../../HANDOFF.md)

---

## 0. 优化目标与核心原则

### 0.1 v1 现状锚点（为什么必须做 v2 优化）

v1 已完成了 ReChorus 框架下的纯 PyTorch 移植、5 项算子单测、7 模型 × 2 数据集 × 3 种子双协议主对比与 E1–E9 大部分诊断实验，工程完成度高、数据诚实可靠。但审计暴露出 **4 项实质性短板**：

| 维度 | v1 实测现象 | 问题实质 |
|---|---|---|
| **DCCF 基座性能** | Grocery 采样 `0.2784` / 全量 `0.02040`（明显低于 LightGCN `0.2987` / `0.02146` 和 DirectAU `0.3136` / `0.02660`）；MovieLens 采样 `0.2924` / 全量 `0.03392`（低于 LightGCN `0.3090` / `0.03935`） | **模型在第 2–3 轮即过拟合早停**（基线均训练 52–98 轮），DCCF 尚未正常收敛 |
| **意图解纠缠闭环** | MovieLens 上 I2 使原型最大余弦 `0.9174 → 0.0725`，但节点最大意图概率仍为 `0.00783 ≈ 1/128`，分配熵 `4.8520 ≈ ln(128)`；E3 去掉意图通道或 CL 反而略升 | 原型范数被 `cen_reg` 压扁到 `0.011`，且未归一化点积导致 softmax 退化为均匀分布，**意图支路实质休眠** |
| **创新模块收益** | TIDCCF 仅在 Grocery 全量上比 DCCF 高 `+0.00076`；在 Grocery 采样（`p=0.067`）和 MovieLens 双协议（`p=0.174`）均略低；30% 噪声下掉点（15.3%）远重于 LightGCN（8.4%） | 时间先验未适配 MovieLens 的全局时间划分，且 `time_mode=both` 同时改写基础图度归一化并在噪声下放大近期伪边 |
| **实验与报告细节** | E5 仅做 Grocery 8 轮单种子、E3 仅单种子、跨设备训练耗时不可比；Word 报告仅 1 图 2 公式，Git 分支未合 `main` 且仓库仍 Private | 理论深度、视觉呈现和交付链路尚有明显提分空间 |

### 0.2 五条硬性科研与工程红线

1. **零测试集泄漏（Zero Test Leakage）**：所有超参网格、结构选择、温度与正则调优**严格限定在验证集（`--dev_only`）**完成；锁定最终配置后，才允许一次性跑多种子正式训练并读取测试集指标。
2. **非破坏性版本隔离（Non-Destructive Versioning）**：保留全部 v1 归档（`E1-temp1-ssl0.001`、88 组原生日志、`v1` CSV），所有新实验使用独立前缀（`E5v2-*`、`E1v2-*`、`E3v2-*`、`E4v2-*`、`E7v2-*`），确保新旧版本可随时对照、可随时回退。
3. **先修基座，再谈创新（Fix Base Before Innovating）**：必须先让原版 DCCF 摆脱“第 2 轮早停 + 意图休眠”，恢复健康收敛和合理性能，再在此基座上验证与升级 TIDCCF。
4. **阶段门控（Stage-Gated Go/No-Go）**：每一阶段设定明确量化验收门槛；任何组件若在验证集上无正收益（或破坏稳定性），**果断剪枝**并在记录中如实汇报，不凑复杂模块。
5. **双协议协同把关**：鉴于 v1 已发现采样（99 负例）与全量目录排序之间存在排名反转（Krichene & Rendle, KDD'20），v2 验证选参阶段**同时监控验证集采样 NDCG@10 与验证集全量 NDCG@10**。

---

## 1. 根因机理拆解（指导优化的理论依据）

通过逐行比对 [DCCF.py](../../ReChorus/src/models/general/DCCF.py)、[TIDCCF.py](../../ReChorus/src/models/general/TIDCCF.py)、官方 `HKUDS/DCCF`（`model.py` / `utility/load_data.py`）与 [native_logs.zip](../../results/native_logs.zip)，我们定位出 4 个精确的数学/工程根因：

### 根因 1：前向 20× 幅度放大 + `lr` 未调 + `emb_reg` 随 `batch_size` 缩水 5 倍
- **前向尺度**：LightGCN 对各层做**均值聚合**（`mean`），嵌入范数保持 $O(1/\sqrt{d})$；DCCF 忠实遵循原论文，每层将 5 路正相关表征直接**求和**（$\mathbf{E}^{(l+1)}=\mathbf{E}^{(l)}+\mathbf{E}_{\text{gnn}}+\mathbf{E}_{\text{int}}+\mathbf{E}_{\text{gaa}}+\mathbf{E}_{\text{iaa}}$），跨层再次**求和**（$\mathbf{E}=\sum_{l=0}^L \mathbf{E}^{(l)}$）。2 层传播后输出范数约为初始嵌入的 **15–25 倍**，打分内积放大数百倍。
- **正则尺度失配**：在官方 `DCCF/model.py` 与当前 `DCCF.py` 第 134 行中，BPR 损失是批内**均值**，而嵌入正则 `emb_reg * ego` 是批内**求和**：
  $$\mathcal{L}_{\text{rank}}=\frac{1}{B}\sum_{b=1}^B \mathrm{softplus}(s_b^--s_b^+),\qquad \mathcal{L}_{\text{emb}}=\lambda_{\text{emb}}\sum_{b=1}^B\left(\|\mathbf{e}_{u_b}\|_2^2+\|\mathbf{e}_{i_b^+}\|_2^2+\|\mathbf{e}_{i_b^-}\|_2^2\right)$$
  等价的**单样本正则强度**为 $\lambda_{\text{emb}}\cdot B$。官方使用 $B=10240, \lambda_{\text{emb}}=2.5\times 10^{-5}$（等效 $0.256$），ReChorus 改为 $B=2048$ 后未同步缩放，**实际嵌入正则被削弱了 5 倍**（等效 $0.0512$）。叠加未调优的 `lr=1e-3`，模型在 2 轮内即迅速背下训练集（训练 loss 5 轮内从 `0.94` 跌至 `0.13`），验证指标直线下滑。

### 根因 2：`cen_reg` 压扁原型 + 未归一化点积 → 意图支路休眠与“均匀抵消效应”
- **原型坍缩至零**：`cen_reg = 5e-3` 对全局原型矩阵 $\mathbf{P}_u, \mathbf{P}_i$ 在**每个 mini-batch**施加惩罚。官方每轮仅 `n_batch=40` 步，而 ReChorus 在 MovieLens 上每轮多达 **278 个 batch（7 倍衰减频次）**。实测 [intent_selected_movielens.csv](../../results/intent_selected_movielens.csv) 显示，仅 2 轮后原型平均范数就从初始化的 `~0.82` 被压扁至 **`0.011`**。
- **均匀抵消悖论**：DCCF 路由公式为 $\mathbf{a}_n=\mathrm{softmax}(\mathbf{e}_n^\top\mathbf{P})$，未做归一化或温度缩放。当 $\|\mathbf{e}_n\|$ 与 $\|\mathbf{p}_k\|$ 都很小时，内积幅度仅 $O(10^{-3}\sim 10^{-2})$，$\mathrm{softmax}$ 必然退化为均匀分布 $a_{n,k}\approx 1/K$（实测最大概率 `0.00783` vs $1/128=0.0078125$）。此时：
  $$\mathbf{h}_n^{\text{int}} = \sum_{k=1}^K a_{n,k}\mathbf{p}_k \approx \frac{1}{K}\sum_{k=1}^K \mathbf{p}_k = \bar{\mathbf{p}}$$
  - 所有节点获得**几乎相同的常量向量**，意图自适应图 `iaa` 的边权退化为常数，等价于普通随机游走卷积；
  - 更讽刺的是，当 TIDCCF 的 I2 正则成功把 $K=128$ 个原型均匀分散到 $d=64$ 维超球面（形成正交+对跖构型，见 [prototype_similarity_s0.png](../../results/prototype_similarity_s0.png)）时，$\bar{\mathbf{p}}\approx \mathbf{0}$，**原型越均匀，未锐化的意图支路输出反而越接近零向量！** 这精确解释了为什么 MovieLens 原型最大余弦骤降 92% 却几乎不改变排序分数。

### 根因 3：对比损失梯度量级与短预算调参偏差
- `contrast()` 累加了 $2\text{层}\times 3\text{视图}\times 2\text{侧}=12$ 项 InfoNCE 损失，单次求和量级约 $12\ln B\approx 90$，梯度随 $1/\tau$ 放大。v1 的 `tune_dccf.py` 仅在 8 轮（Grocery）/ 3 轮（MovieLens）预算下、锁定 `lr=1e-3` 扫了 6 组 `(temp, ssl_reg)`，把 BPR 极速过拟合与 CL 泛化效应混在了一起，最终迫使 `ssl_reg` 被压到 `0.001`（几乎等于关闭 CL）。

### 根因 4：时间先验未按数据生成机制区分作用位置与参考基准
- Grocery 为按用户留出（用户度中位数 5），`user` 逆序排名 + `L=10` 契合近期购买偏好；MovieLens 为全局时间 80/10/10 切分且用户历史长、长期题材偏好稳定，陡峭的 `L=10`、`beta=0.2` 会过度削弱早期高价值交互。
- v1 将时间先验同时写入基础图与增强图（`time_mode=both`），直接改变了基础二部图对称度归一化；当噪声实验（E7）的伪边复用真实时间戳时，近期伪边反而被先验加权，放大了噪声损伤。代码已实现的 `--time_ref global` 与 `--time_mode aug` 在 v1 均未验证。

---

## 2. 总体执行路线图（5 阶段门控流程）

```mermaid
flowchart TD
    P0["Phase 0：仓库治理与超算（海陆通）并行基础设施<br/>推送 dcb5743 · 打 v1.0 标签 · 切 opt/v2 分支 · 准备 Slurm/批处理脚本"]
    P1["Phase 1：DCCF 训练健康化（先修基座）<br/>验证集全预算调 lr / emb_reg / cen_reg / K / temp / ssl_reg + 损失范数诊断"]
    G1{"Gate 1：DCCF 是否摆脱第 2 轮早停<br/>且验证集双协议大幅超越 v1？"}
    P2["Phase 2：TIDCCF-v2 算法升级<br/>M1 余弦带温度路由 + 真解纠缠 · M2 场景适配时间先验（aug/global/beta） · M3 可选软去假负例"]
    G2{"Gate 2：单测全过 + 意图分布真分化<br/>+ 验证集相对 DCCF-v2 有正收益？"}
    P3["Phase 3：冻结超参，跑全套正式实验（E1-v2 ~ E9-v2）<br/>3–5 种子主对比 · 全量选轮对照 · 3 种子消融 · 同卡效率 · 题材语义对齐"]
    P4["Phase 4：报告升级、仓库收尾与提交验收<br/>增补 5 图 + 6 公式 + 机理闭环叙事 · 合并 main · 改 Public · 重打 ZIP"]

    P0 --> P1 --> G1
    G1 -- "通过" --> P2
    G1 -- "原版内积路由仍休眠<br/>（记录为强动机）" --> P2
    P2 --> G2
    G2 -- "通过（剪枝无效模块）" --> P3 --> P4
    G2 -- "某模块无收益→剪枝调参" --> P2
```

---

## 3. 分阶段详细实施方案

### Phase 0：仓库治理、版本隔离与超算“海陆通”准备

#### 0.1 Git 分支与基线冻结
1. 先将本地 `codex/dccf-experiment-handoff` 领先的 `dcb5743` 推送到远端，并在当前完整 v1 状态打不可变标签 `v1.0-baseline-audit`。
2. 合并 PR #1 到 `main`（使 `main` 不再停留在空文档状态），再从 `main` 切出新开发分支 `opt/v2-dccf-tidccf` 开展全部 v2 改造。
3. **继续保持仓库为 Private**，直到 Phase 4 全部定稿并终审通过后再切换为 Public。

#### 0.2 实验目录与结果隔离规范
为保证 v1 的 88 组归档结果不被破坏，所有 v2 运行严格遵循独立命名空间：

| 实验类别 | v1 stage 目录 | v2 stage 目录（互不覆盖） | 结果文件前缀 |
|---|---|---|---|
| 验证集调参 / 敏感性 | `ReChorus/log/E5/` | `ReChorus/log/E5v2/` | `results/v2/val_*.csv` |
| 主对比（DCCF / TIDCCF） | `E1-temp1-ssl0.001` | `E1v2-<tag>` | `results/v2/main_*.csv` |
| DCCF 通道消融 | `E3-*-temp1-ssl0.001` | `E3v2-<ablation>-<tag>` | `results/v2/ablation_*.csv` |
| TIDCCF 模块消融 | `E4-*-temp1-ssl0.001` | `E4v2-<ablation>-<tag>` | `results/v2/ablation_*.csv` |
| 噪声鲁棒性 | `E7-temp1-ssl0.001` | `E7v2-<tag>` | `results/v2/noise_*.csv` |

> 基线模型（POP / BPRMF / LightGCN / BUIR / DirectAU）在 v1 已于种子 0、1、2 上完整通过复核且与 ReChorus 官方表吻合，**无需推翻重跑**；仅在升级到 5 种子时补跑种子 3、4，并在 Phase 3 同卡效率测速中统一重测单种子耗时。

#### 0.3 本机 RTX 4060 与超算“海陆通”分工方案
- **本机 RTX 4060（8GB）**：开发代码、跑单元测试、做单种子 1 轮冒烟、做 Grocery 快速诊断（约 5s/epoch，1 组 50 轮仅 4 分钟）、离线画图与撰写报告。
- **超算“海陆通”**：承担高密度并行任务——MovieLens 全预算验证网格（约 30–50s/epoch）、双数据集 3–5 种子主实验与 3 种子 E3/E4 消融、E5-v2 双数据集全预算敏感性。
- **上线超算前需确认的 4 项清单**（写进新增脚本 `experiments/hpc/check_env.sh`）：
  1. 调度器类型（Slurm `sbatch` / PBS `qsub` / 平台 Web 队列）与单卡 GPU 型号、显存及最长运行时限；
  2. 计算节点能否联网（如离线，先在登录节点或本地导出 `requirements-v2.txt` + wheel 缓存）；
  3. 数据准备一致性：在超算运行 `prepare_ml1m_topk.py` 后，强制比对 `dev.csv` / `test.csv` 的 SHA-256 与 v1 记录（`26e3875f...` / `84c5abab...`）**逐字节一致**；
  4. 提供参数化 Linux 入口 `experiments/hpc/run_grid.sh` 与 Slurm 作业数组模板 `experiments/hpc/submit_array.sbatch`（每行一个配置对应 `$SLURM_ARRAY_TASK_ID`，断点续跑，跑完打包 `log/` 与 `model/` 回传本地汇总）。

---

### Phase 1：DCCF 训练健康化与原版能力恢复（先修基座）

> **核心原则**：本阶段**不修改 DCCF 的核心数学公式**（仍保持与官方 `HKUDS/DCCF` 的算子严格等价），仅修复超参尺度失配与调参预算不足，测出**纯正版 DCCF 在 ReChorus 两个数据集上的真实天花板**。

#### 1.1 脚本与诊断工具升级
1. **升级 [experiments/tune_dccf.py](../../experiments/tune_dccf.py)**：
   - 新增参数 `--lr`、`--emb-reg`、`--cen-reg`、`--batch-size`、`--n-intents`、`--n-layers`（支持列表网格）、`--eval-full-dev`（训练完自动用 `full_rank.py` 评验证集全量 NDCG@10，**绝不触碰测试集**）、`--stage-dir E5v2`。
   - 默认 `--epochs` 从 `8` 提升至 **`80`**（配合 `--early_stop 10`），让慢收敛配置能够真正跑满收敛周期。
2. **升级 [experiments/run_main.py](../../experiments/run_main.py)**：
   - 支持显式传入 `--lr`、`--emb-reg`、`--cen-reg`、`--n-intents`、`--batch-size` 及 TIDCCF-v2 参数，并支持 `--tag` 写入独立 stage 目录。
3. **新增诊断脚本 `experiments/tools/diagnose_training.py`**：
   - 在验证集小规模诊断中，逐轮打印并导出 CSV：`bpr_loss`、`emb_loss`、`cen_loss`、`cl_loss`、输出嵌入平均范数 `||E_total||`、原型平均范数 `||P_u||`/`||P_i||`、`mean_top_probability`、`mean_assignment_entropy`、`dev_NDCG@10`。
   - **价值**：直接画出“v1 第 2 轮过拟合 & 原型范数坍缩 vs v2 平滑收敛 & 原型活跃”的对比诊断证据！

#### 1.2 分步验证集调优计划（严格 `--dev_only`，种子 0，两数据集独立选参）

采用**分阶段坐标网格**而非笛卡尔爆炸，控制总算力在 40–60 组验证运行以内（Grocery 约 2–3 小时，MovieLens 在海陆通并行约 2–3 小时）：

| 步骤 | 固定项 | 扫描网格（仅看验证集） | 规模 | 诊断目的 |
|---|---|---|---|---|
| **Step 1A：止血过拟合** | `K=128, temp=1.0, ssl_reg=0.001, cen_reg=1e-4, epochs=80` | `lr ∈ {1e-4, 3e-4, 1e-3}` × `emb_reg ∈ {2.5e-5, 1.25e-4, 5e-4, 2e-3}` | 12 组/数据集 | 检验缩小 `lr` + 按 batch 补偿 `emb_reg` 是否消除 Epoch 2 早停并大幅提升 dev 采样与全量 NDCG@10 |
| **Step 1B：唤醒意图原型** | 取 1A 最优 `(lr*, emb_reg*)` | `cen_reg ∈ {0, 1e-5, 1e-4, 1e-3}` × `n_intents K ∈ {16, 32, 64, 128}` | 12–16 组/数据集 | 阻止原型范数归零，检验 `K ≤ d=64` 是否缓解冗余并提升 dev 指标 |
| **Step 1C：重估对比学习** | 取 1A/1B 最优 `(lr*, emb_reg*, cen_reg*, K*)` | `temp ∈ {0.2, 0.5, 1.0}` × `ssl_reg ∈ {0, 5e-4, 2e-3, 1e-2, 5e-2}` | 15 组/数据集 | 在长收敛周期下重新评估 CL 的真实泛化贡献（含 `ssl_reg=0` 对照线） |
| **Step 1D：Batch 对照（可选）** | 取 1C 最优 | `batch_size ∈ {2048, 4096}` | 2 组/数据集 | 检验更大负例池对 InfoNCE 质量与吞吐的影响 |

> **选参规则（双协议加权 / 帕累托检验）**：记录每组配置的 `dev_sampled_NDCG@10` 与 `dev_full_NDCG@10`；优先选择**同时处于帕累托前沿且两项指标均衡最优**的配置，避免选出“采样极高但全量塌方”的偏科超参。

#### 1.3 Phase 1 验收门控（Gate 1）
- [ ] **收敛健康**：DCCF 在 Grocery 和 MovieLens 上的 `best_epoch` 不再卡在第 2 轮（目标进入 ≥ 10 轮以上的平滑上升区间），且 `diagnose_training.py` 确认 `bpr_loss`、`cl_loss` 量级匹配、无单一项失控。
- [ ] **指标显著跃升**：验证集采样和全量 `NDCG@10` 均较 v1 的 DCCF 有明显提升（Grocery dev 采样显著超过 v1 的 `0.3352`，力争逼近/超越 LightGCN 的 `0.3590`；MovieLens dev 采样显著超过 v1 的 `0.3241`，力争逼近/超越 LightGCN）。
- [ ] **原型状态诊断清晰**：记录 1B/1C 最优权重下的 `mean_prototype_norm`、`mean_top_probability` 与 `mean_assignment_entropy`。
- **回退预案**：若原版 `softmax(E @ P)` 即使在 `cen_reg=0` 下仍因点积尺度偏小而趋近均匀（`mean_top_probability < 2/K`），则锁定最佳收敛参数作为 **DCCF-v2**，并把这一实测现象作为 Phase 2 升级 M1（余弦带温度路由）的直接实验动因。

---

### Phase 2：TIDCCF-v2 算法升级（围绕核心矛盾做克制而深刻的创新）

在 Phase 1 锁定的健康基座 **DCCF-v2** 之上，针对审计发现的 3 个核心瓶颈，设计 **2 个主升级（M1、M2）+ 1 个条件可选探索（M3）**。所有升级通过命令行参数开关控制，全部关闭时严格逐元素退化为 `DCCF-v2`。

#### 升级 M1（核心创新升级）：余弦带温度意图路由 + 超球面解纠缠正则（打通“原型分散 → 节点分化 → 排序增益”闭环）

- **解决的实际问题**：v1 暴露出“原型在球面上已分散（最大余弦 `0.07`），但节点分配依然均匀（`0.00783 ≈ 1/128`）”的割裂现象；且在 `K=128 > d=64` 时，均匀性正则迫使原型形成正反抵消的对跖对（余弦 `-1`）。
- **数学设计**：
  1. **余弦带温度路由（Cosine-Temperature Routing）**：在 `propagate()` 的意图支路（及 `balance_reg` 计算）中，改用 L2 归一化后的余弦相似度除以意图路由温度 $\tau_{\text{int}}$：
     $$\mathbf{a}_n^{(l)} = \mathrm{softmax}\!\left(\frac{\bar{\mathbf{e}}_n^{(l)\top}\bar{\mathbf{P}}}{\tau_{\text{int}}}\right),\qquad \mathbf{h}_n^{\text{int},(l)} = \mathbf{a}_n^{(l)}\mathbf{P}^\top$$
     其中 $\bar{\mathbf{e}}_n = \mathbf{e}_n / (\|\mathbf{e}_n\|_2+\epsilon)$、$\bar{\mathbf{p}}_k = \mathbf{p}_k / (\|\mathbf{p}_k\|_2+\epsilon)$。
     - **理论好处**：路由概率与嵌入/原型范数**彻底解耦**，即便 `cen_reg` 或初始范数较小，只要节点与不同原型存在方向夹角差异，$\tau_{\text{int}} \in \{0.1, 0.2, 0.5\}$ 就能把概率真正锐化到主导意图上，使不同用户/物品聚合出**差异化的意图表示**，从而同时盘活 `int` 通道与 `iaa` 自适应图！
  2. **超球面原型均匀性 + 批分配均衡正则（沿用并配合 `K ≤ d`）**：
     $$\mathcal{L}_{\text{proto}} = \log\!\left(\frac{2}{K(K-1)}\sum_{1\le j<k\le K}\exp\!\big(-4(1-\bar{\mathbf{p}}_j^\top\bar{\mathbf{p}}_k)\big)\right)$$
     $$\mathcal{L}_{\text{bal}} = \mathrm{KL}\!\left(\frac{1}{|B|}\sum_{n\in B}\mathbf{a}_n^{(0)}\ \Big\|\ \mathcal{U}_K\right)$$
     - 当配合 `K ≤ d`（如 `K=32` 或 `K=64`）时，原型可在 $S^{d-1}$ 上接近正交而非产生 `-1` 对跖配对；
     - **协同机制**：$\tau_{\text{int}}$ 推动**单个节点**的分配熵**降低**（聚焦到少数主意图），而 $\mathcal{L}_{\text{bal}}$ 推动**批次平均**的分配熵**升高**（所有意图原型均被使用、不坍缩到少数原型）——二者合起来才是信息论意义上严格最大化互信息 $I(\text{Node}; \text{Intent}) = H(\bar{\mathbf{a}}) - \frac{1}{N}\sum_n H(\mathbf{a}_n)$ 的标准解纠缠目标！
- **代码改动点（[TIDCCF.py](../../ReChorus/src/models/general/TIDCCF.py)）**：
  - 新增 `--intent_routing {dot, cosine}`（默认 `cosine`；设为 `dot` 即兼容 v1）、`--intent_temp`（默认 `0.2`）；
  - 在 `TIDCCF` 中覆写一个轻量辅助方法 `route_intent(x, centers)` 供 `propagate()` 与 `loss()` 共用（`DCCF.py` 抽出一行 `self.route_intent(...)` 钩子，保持 `DCCF` 默认行为 100% 不变）；
  - 同步更新 `intent_analysis.py`，使其自动读取模型配置的 `intent_routing` 和 `intent_temp`，避免分析脚本与前向传播口径不一致！
- **验证集超参网格**：`intent_temp ∈ {0.1, 0.2, 0.5}` × `proto_reg ∈ {1e-3, 1e-2, 5e-2}` × `balance_reg ∈ {1e-3, 1e-2, 5e-2}`（采用分步筛选约 9–12 组）。
- **四项可证伪诊断指标**：
  - `max_pair_cosine` 明显下降（原型无冗余）；
  - `mean_top_probability` 显著高于 $1/K$（例如从 `1×(1/K)` 升至 `3×–15×(1/K)`）；
  - `mean_assignment_entropy` 显著低于 $\ln K$（单节点专精）；
  - `effective_intents` 保持在 $\ge 0.7K$（全局不坍缩）；即**互信息下界 $\widehat{I} = H(\bar{\mathbf{a}}) - \overline{H(\mathbf{a}_n)}$ 显著增大**！

#### 升级 M2（核心创新升级）：场景适配的时间先验（解决 MovieLens 反向生效与噪声放大）

- **解决的实际问题**：v1 仅测了 `time_mode=both, time_ref=user, L=10, beta=0.2`，未区分基础图与增强图的作用差异，也未验证 `global` 模式对全局时间切分数据集（MovieLens）的适配性。
- **核心假设与验证网格（严格在验证集进行）**：
  1. **作用位置对比 `--time_mode ∈ {aug, base, both}`**：
     - 重点验证 **`aug`（仅作用于自适应增强图）**：保持基础图 $\hat{\mathbf{A}}$ 为无偏对称归一化二部图（保留完整长期结构信息），仅在动态增强图 `gaa`/`iaa` 中引入时间先验 $\tilde{\alpha}_{ui}=\alpha_{ui}\cdot\pi_{ui}$，让“长期稳定图视图”与“近期动态增强视图”天然形成**多尺度互补对比视图**！
     - 同时预期在噪声注入（E7）下，`aug` 模式比 `both` 更稳健，因为基础图不被近期伪边扭曲。
  2. **时间基准对比 `--time_ref ∈ {user, global}`**：
     - Grocery（leave-one-out，时间跨度数年、稀疏短历史）：重点测 `user` 逆序排名；
     - MovieLens（全局 80/10/10 切分，按绝对时间外推）：对照 `user` 与 `global`（按天衰减）。
  3. **衰减强度平滑化**：扫描 `beta ∈ {0.2, 0.5, 0.8}` × `time_window L ∈ {10, 30, 100}`（对 `global` 模式 `L` 对应天尺度 `{30, 90, 365}`），防止过度抹杀老用户稳定偏好。

#### 升级 M3（条件探索，非必须）：意图引导的连续软假负例降权（原方案 I3 的平滑版）

- **启用前提**：**仅当 M1 达成清晰的节点意图分化**（`mean_top_probability ≥ 3/K`）后才启动测试；若 M1 意图仍偏平，直接跳过。
- **数学设计**：在 `contrast()` 的批内 InfoNCE 分母中，利用当前 batch 节点的一阶意图分配向量 $\mathbf{a}_i, \mathbf{a}_j$ 的内积相似度 $s_{ij}^{\text{int}} = \mathbf{a}_i^\top \mathbf{a}_j \in [0, 1]$（detach，防止作弊推高相似度），对非对角负样本施加连续降权：
  $$w_{ij} = \begin{cases} 1, & i=j \\ 1 - \eta_{\text{fn}}\cdot \mathrm{sg}(\mathbf{a}_i^\top \mathbf{a}_j), & i\ne j \end{cases},\qquad \mathcal{L}_{\text{CL}}^{\text{fn}} = -\frac{1}{|B|}\sum_{i}\log\frac{\exp(z_{ii}/\tau)}{\exp(z_{ii}/\tau) + \sum_{j\ne i} w_{ij}\exp(z_{ij}/\tau)}$$
  - 只需 1 个平滑超参 `fn_weight` $\eta_{\text{fn}} \in \{0, 0.3, 0.5, 0.8\}$，避免硬阈值 `argmax` 的离散跳变与额外阈值超参；
  - **剪枝铁律**：在验证集上对比 $\eta_{\text{fn}} > 0$ 与 $\eta_{\text{fn}} = 0$，只有双协议验证集均值明确提升才保留，否则果断剪枝。

#### 升级 M4（兜底备选，仅在 Phase 1 仍出现深度震荡时启用）：通道残差缩放
- 如果 Phase 1 中即使将 `lr` 降至 `1e-4`、增大 `emb_reg`，5 路求和结构仍导致梯度尖峰，则在 TIDCCF 中测试引入 `--channel_scale`（如 `1/5` 均值化或可学习 softmax 通道门控），并在报告中定量对比其对收敛轮数与最优性能的影响。若 Phase 1 已稳定收敛，则**不启用 M4**，保持模型简洁聚焦。

#### 2.4 Phase 2 验收门控（Gate 2）
- [ ] **单测全通过**：扩展 [experiments/tests/test_dccf_ops.py](../../experiments/tests/test_dccf_ops.py)，新增用例覆盖：① `intent_routing=cosine` 数值稳定与梯度有限；② 所有 v2 开关置回默认/关闭时与原版 DCCF 逐元素一致；③ M3（若实现）`fn_weight=0` 与标准 `F.cross_entropy` 逐元素等价、正例不降权；④ `intent_analysis.py` 路由口径与模型前向完全一致。
- [ ] **解纠缠指标成立**：M1 下节点意图互信息 $\widehat{I}$ 显著高于 DCCF-v2（原型分散 + 节点分配分化 + 高有效意图覆盖三者同时成立）。
- [ ] **验证集排序收益**：在双协议验证集上，最终定型的 `TIDCCF-v2` 至少在一个核心协议上超过 `DCCF-v2` 且不在另一协议上出现严重倒退（且显著优于 v1 的 TIDCCF）。

---

### Phase 3：冻结超参后的正式全套实验（E1-v2 ~ E9-v2）

超参在 Phase 1–2 验证集上**彻底冻结后**，严禁再根据测试集微调任何参数。借助“海陆通”超算一次性跑完下列实验矩阵，全面补齐 v1 的统计功效与诊断短板：

| 编号 | 实验内容 | 种子数 | 估算规模 | 相比 v1 的关键补强 |
|---|---|---:|---:|---|
| **E1-v2** | 7 模型 × 2 数据集主对比（采样 + 全量双协议） | **5 种子**（0–4；若仅用本机则 3 种子） | 基线补跑 s3/s4（16 次）+ DCCF-v2/TIDCCF-v2（20 次） | 种子从 3 扩至 5，显著降低随机波动并提升配对 t 检验自由度（`df: 2 → 4`） |
| **E2-v2** | 全量排序对比 + **选轮协议敏感性对照** | 5 种子（主）+ 1 种子（选轮对照） | 全量评测离线完成 + 4 次按全量 dev 选轮对照 | 直接回应 v1 报告第 6 节局限：“按全量 dev 选轮是否改变采样/全量排名反转结论？” |
| **E3-v2** | DCCF-v2 通道消融（`no-int`/`no-gaa`/`no-iaa`/`no-cl`） | **3 种子**（0–2） | 2 × 4 × 3 = 24 次 | 补齐 v1 只有单种子的短板，验证健康收敛后各视图的真实贡献 |
| **E4-v2** | TIDCCF-v2 模块消融（`DCCF-v2` / `+M1` / `+M2` / `+M3(若保留)` / `完整`） | **5 种子**（或 3 种子） | 2 × 2 × 5 = 20 次 | 给出**采样 + 全量双协议的配对 t 检验**（v1 仅做了采样 t 检验） |
| **E5-v2** | 超参敏感性（`K`、`τ_int`、`L`、`beta`、`ssl_reg`） | 种子 0（全预算验证集） | 两数据集各 ~15 次 | 弥补 v1 仅测 Grocery 8 轮短预算的缺陷，出双数据集敏感性图 |
| **E6-v2** | 用户活跃度（1–3 / 4–9 / 10+）× 物品流行度（Head 20% / Tail 80%）分组 | 全部正式种子 | 离线脚本计算 | **同时报告采样与全量两种口径的分组增益** |
| **E7-v2** | Grocery 10%/20%/30% 噪声鲁棒性（LightGCN vs DCCF-v2 vs TIDCCF-v2 `aug` vs `both`） | **3 种子**（或种子 0） | 4 × 3 × (1–3) 次 | 检验健康收敛与 `time_mode=aug` 是否扭转 v1 抗噪弱于 LightGCN 的局面 |
| **E8-v2** | 效率、显存与缓存加速基准 | 种子 0 | 同卡 6 次短测 + CPU 缓存测速 | **在同一块 GPU 上统一计时** LightGCN / DCCF-v2 / TIDCCF-v2，消除 v1 跨设备不可比瑕疵 |
| **E9-v2** | 意图几何 + **语义对齐可视化** | 种子 0 | 离线脚本分析 | 新增：利用已有 `item_meta.csv`（Grocery `i_category` 与 MovieLens `i_genre_c` / `movies.dat` 电影题材），计算物品主意图与真实类别的 **NMI / Purity** 并绘题材富集热力图，检验“原型是否对应真实语义群体”！ |

#### 数据管线同步更新
- 扩展 `experiments/tools/collect_results.py`、`summarize_main.py`、`compare_protocols.py`、`paired_test.py`、`summarize_ablations.py`，支持通过 `--version v2`（或读取 `results/v2/`）自动生成所有 Markdown / CSV 汇总表，并支持同时计算**全量 NDCG@10 配对 t 检验**。
- 所有新增原生日志打包至 `results/v2/native_logs_v2.zip`（保留原 `results/native_logs.zip` 供历史回溯）。

---

### Phase 4：报告升级、图表编排与交付终审

> 目标：在严格符合课程要求（**3000–5000 字、图片 ≤ 10 张、含小组分工与可访问代码链接**）的前提下，把报告打造成一篇有“发现问题 → 理论诊断 → 针对性创新 → 多维验证”完整闭环的高分研究报告。

#### 4.1 报告内容升级重点（目标字数：4,200–4,800 字）
1. **强化理论建模与公式表达（从 2 处公式增至 5–6 处标准 `oMath` 公式）**：
   - 补齐 DCCF 4 通道传播方程、自适应边权归一化、批内 InfoNCE 总损失；
   - 给出 TIDCCF-v2 的时间先验公式、余弦带温度意图路由、原型超球面均匀性 + 批分配均衡（附互信息解纠缠解释）。
2. **打造最亮眼的“v1 → v2 机理诊断”章节**：
   - 用实测证据简明呈现 v1 移植初期遇到的两大真实陷阱（第 2 轮过拟合 + 原型范数坍缩导致均匀抵消），再引出 v2 的尺度对齐与余弦路由改进——这在机器学习理论课中比“直接报一个黑盒涨点数字”更有说服力。
3. **图表预算（精选 6 张，严守 ≤ 10 张红线，全部高清中文/规范英文标注）**：
   - **图 1**：TIDCCF-v2 整体架构与双视图增强/意图路由机制示意图（新绘矢量/高清图）；
   - **图 2**：v1（第 2 轮早停）vs v2（平滑收敛）训练验证曲线对比图（直击核心诊断）；
   - **图 3**：超参敏感性双数据集折线图（原型数 $K$、路由温度 $\tau_{\text{int}}$、时间窗口 $L$）；
   - **图 4**：用户活跃度与物品流行度分组增益图（TIDCCF-v2 vs DCCF-v2，双数据集）；
   - **图 5**：Grocery 噪声鲁棒性曲线（LightGCN vs DCCF-v2 vs TIDCCF-v2，含 `aug` vs `both` 对照）；
   - **图 6**：意图解纠缠双面板诊断图（左：原型余弦分布；右：节点最大意图概率分布 / MovieLens 意图–电影题材富集热力图）。
   - 主对比、全量对照、消融、效率继续使用规范三线表（不占图片配额）。

#### 4.2 交付前阻塞项终审清单（必须 100% 打勾后再提交对分易）
- [ ] **代码同步**：所有 v2 代码、实验脚本、文档、结果表合并至 `main` 分支并推送至 `origin/main`（确保 `git status` 干净、无未推送提交）。
- [ ] **仓库公开**：将 https://github.com/ABooo0/DCCF-ReChorus 由 `Private` 改为 **`Public`**，并用浏览器无痕模式打开验证助教可直接浏览 `README.md` 与源码。
- [ ] **报告链接修正**：报告第 7 节同时写明**明文 URL** `https://github.com/ABooo0/DCCF-ReChorus` 并绑定正确超链接（不再指向临时分支 `codex/...`）。
- [ ] **数字一致性自动审计**：运行脚本交叉核对报告中的所有表格数字与 `results/v2/*.csv` 零误差。
- [ ] **提交包验收**：重新打包 `交付/期末作业-小组编号(41)-吴腾岳-武正阳.zip`，检查：
  - 命名严格符合 `期末作业-小组编号(41)-吴腾岳-武正阳.zip`；
  - 根目录含 Word 最终版报告 + 干净代码目录（无 `.pt`、`.pth`、`.pkl`、临时 `log/`、原始 `ml-1m.zip`）；
  - 在一个空白临时目录解包，按 `README.md` 命令执行单测 + 汇总脚本复核全部通过。

---

## 4. 风险评估与止损预案

| 风险项 | 发生概率 | 影响 | 预防与止损预案 |
|---|---|---|---|
| **调参后 DCCF-v2 仍未全面超越 DirectAU / LightGCN** | 中 | 中 | 在推荐系统稀疏留出场景下，DirectAU/LightGCN 确实是极强基线；只要 DCCF-v2 摆脱第 2 轮早停、大幅超越 v1 并达到与 LightGCN/BPRMF 相当量级，且 TIDCCF-v2 相对 DCCF-v2 给出清晰可复现增益与机理验证，报告依然极具学术价值，**绝不编造或挑种子** |
| **M1 余弦路由温度 $\tau_{\text{int}}$ 过小导致意图坍缩（少数原型吃掉所有节点）** | 中 | 中 | 同步提高 `balance_reg` 并以 `effective_intents ≥ 0.7K` 作为硬约束过滤；若低 $\tau_{\text{int}}$ 不稳定则回退到中等温度 $\tau_{\text{int}} \in [0.3, 0.5]$ |
| **海陆通超算计算节点无法联网 / 环境版本受限** | 中 | 低 | Phase 0 先做环境探针；如离线则用登录后下载的 wheel 包或镜像源离线装依赖；最坏情况（无法使用超算）退回本机 RTX 4060，保留 **3 种子**方案（全流程估算约 15–20 GPU 小时，2–3 个晚上可跑完） |
| **M3 假负例降权无明显收益或增加训练开销** | 高 | 低 | M3 定位为条件可选模块；单种子验证集无正收益即刻剪枝，不进入 Phase 3 正式矩阵 |
| **距离期末截止时间变紧** | 中 | 中 | 严格按优先级截断：**必保** Phase 0 + Phase 1 + Phase 2（M1/M2）+ Phase 3（3 种子 E1/E2/E4/E9）+ Phase 4；可弹性裁减项为 5 种子扩增、M3、MovieLens E5 全网格 |

---

## 5. 算力估算、排期与两人分工建议

> 下列排期按 **5–7 天从容推进** 估算（若使用海陆通多卡并行，Phase 1–3 可压缩至 **2–3 天**）。

| 阶段 | 预计耗时（本地 4060 / 海陆通并行） | 成员 A（吴腾岳：基座、超算、主实验与对比） | 成员 B（武正阳：TIDCCF-v2、消融、诊断与图表） |
|---|---|---|---|
| **Phase 0** | 0.5 天 | 推送合并 `main`、打 `v1.0` 标签、切 `opt/v2` 分支、搭海陆通环境与 Slurm 脚本 | 确认 `ml-1m` SHA-256、升级 `tune_dccf.py` / `run_main.py` 参数接口 |
| **Phase 1** | 1.0–1.5 天 / 0.5 天 | 执行双数据集 Step 1A–1D 验证集调参，产出 `diagnose_training.py` 曲线 | 复核 Gate 1 双协议验证指标，输出 DCCF-v2 冻结配置与诊断记录 |
| **Phase 2** | 1.0–1.5 天 / 0.5 天 | 负责 M2 时间先验（`aug/base/both` × `user/global`）验证扫描与单测 | 实现 M1 余弦带温度路由（+可选 M3）、扩展 `test_dccf_ops.py` 与 `intent_analysis.py`，复核 Gate 2 |
| **Phase 3** | 2.0 天 / 0.5–1.0 天 | 跑 E1-v2 主对比、E2-v2 全量与选轮对照、E8-v2 同卡耗时测速 | 跑 E3-v2/E4-v2 消融、E5-v2 敏感性、E6-v2/E7-v2/E9-v2 语义对齐与配对检验 |
| **Phase 4** | 1.0 天 | 统一汇总 CSV、修订报告第 1/2/4/5.1/7 节、合并 `main` 并改 Public、验收 ZIP | 绘制最终 6 张高清图、修订报告第 3/5.2–5.4/6 节、交叉核对全部表格数字 |

---

## 6. 启动前确认点

本计划已就绪，开始执行 Phase 0 / Phase 1 前仅需确认以下两项（其余均可直接按默认值推进）：

1. **海陆通超算接入方式**：是直接通过 SSH + Slurm（`sbatch`）提交，还是平台网页提交？我们是否先在本机 4060 上跑完 Grocery 的 Phase 1 快速诊断（约 1 小时见效），验证根因成立后再把全套双数据集网格推上海陆通？
2. **正式实验种子数偏好**：保持 **3 种子**（复用现有基线，最快）还是借助海陆通扩至 **5 种子**（统计检验更强）？
