# DCCF 复现 + 对比 + 创新：实施方案（ReChorus 框架）

## 0. 目标与背景

**论文**：Disentangled Contrastive Collaborative Filtering（DCCF, SIGIR'23, Ren et al.）  
**作业硬性要求**（来自 `理论课-大作业要求.pdf`）：

| 要求 | 对应方案 |
|---|---|
| ③ 采用提供的框架进行算法复现 —— **ReChorus** | 把 DCCF 移植为 ReChorus 的 `GeneralModel`（纯 PyTorch，不依赖 torch-sparse） |
| ④ 与框架中**同类别**算法（≥2个）对比 | ReChorus `general` 类：BPRMF、LightGCN、BUIR、DirectAU（+可选 NeuMF） |
| ④ 在**框架提供的数据集**上（≥2个） | `Grocery_and_Gourmet_Food`（自带）+ `MovieLens_1M`（用框架 notebook 生成 TopK 版） |
| 鼓励创新、解决实际问题 | 见第 4 节：时间先验增强、真解纠缠正则、意图引导去假负例 + 实际场景诊断 |
| 报告 3000–5000 字、≤10 张图；代码上传 GitHub 且有 README | 第 6 节图表预算 + 仓库结构 |

> [!IMPORTANT]
> 你给的提示说“建议优先通过 SSLRec 复现”，但 PDF 写明**必须用 ReChorus**，而且要求在“框架提供的数据集”上实验。所以本方案**以 ReChorus 为主**，DCCF 原论文的 Gowalla / Amazon-book / Tmall **不作为主实验**。官方 DCCF 和 SSLRec 只用来对照实现细节、核对超参。

---

## 1. 调研结论（已读源码）

### 1.1 ReChorus 关键机制
- `GeneralModel`：每条训练交互产出 `(user, pos, neg×num_neg)`，`forward` 返回 `prediction[batch, 1+neg]`，`loss()` 默认为 BPR。每个模型可以覆写 `loss(out_dict)`，往 `out_dict` 里塞额外张量（DirectAU 就是这么做的），**加入对比损失不需要改 Runner**。
- `BaseRunner.fit` 会**随机打乱 `item_id` 列**（防止模型记住第 0 列是正样本），所以 DCCF 的“正样本 item 侧对比”要另外从 feed_dict 里拿 `pos_item`，这一点需要在 Dataset 里补上。
- 评测：dev/test 默认**每条正样本配 99 个采样负样本**，指标 HR@K、NDCG@K；加 `--test_all 1` 就是全量排序。默认按 dev 上 `main_metric` 早停（patience 10）。
- 现有 `LightGCN` 每个 batch（含评测 batch）都重新做一遍全图传播，评测阶段效率低。我们的 DCCF 会加**评测期嵌入缓存**。
- 官方依赖 `torch==1.12`、Python 3.10。本机是 RTX 4060 Laptop 8GB、conda 25.5，打算新建 `rechorus` 环境（Python 3.10 + torch 2.x CUDA 12.x）。Windows 下建议 `--num_workers 0`（spawn 模式下 pickle 带 CUDA 的 model 引用会出问题）。

### 1.2 数据集
| 数据集 | 用户 | 物品 | 交互 | 划分 | 特点 |
|---|---|---|---|---|---|
| Grocery_and_Gourmet_Food | 14,681 | 8,713 | 151,254（训练 121,892） | Leave-one-out（最后 1 条做 test，倒数第 2 条做 dev） | 密度 0.12%，**用户度中位数仅 5**；前 20% 物品占 64.5% 交互；时间戳到“天”；test 中没有重复购买 |
| MovieLens_1M（ML_1MTOPK） | ≈6.0k | ≈3.1k | ≈57万（评分≥4 视为正样本） | **全局时间线 80/10/10** | 稠密，dev/test 都在未来时间段 → 存在**兴趣漂移** |

两个数据集的测试集都在训练集的“未来”。而 ReChorus 自带的结果里，序列模型（SASRec 0.39 / TiSASRec）普遍好于 general 模型，这说明**时间信息在这两个数据集上有价值**，而 DCCF 完全没用到。这一点是创新点 I1 的动机。

### 1.3 DCCF 官方实现要点（`model.py`）
每层 l，在 `E^(l)` 上并行算 4 个通道，再求和残差：

$$
\mathbf{E}^{(l+1)} = \underbrace{\hat{A}\mathbf{E}^{(l)}}_{\text{gnn}} + \underbrace{\mathrm{softmax}(\mathbf{E}^{(l)}\mathbf{P})\mathbf{P}^\top}_{\text{int}} + \underbrace{\tilde{A}_{g}\mathbf{E}^{(l)}}_{\text{gaa}} + \underbrace{\tilde{A}_{i}\mathbf{E}^{(l)}}_{\text{iaa}} + \mathbf{E}^{(l)}
$$

- `P ∈ R^{d×K}`：用户和物品各一组全局意图原型（默认 K=128、d=32）。
- 自适应增强：边权 `α_uv = (cos(h_u, h_v)+1)/2`，再做行归一化 `D^{-1}α`。`gaa` 用 gnn 嵌入算 α，`iaa` 用意图嵌入算 α。
- 损失：`BPR + emb_reg·‖E0‖² + cen_reg·‖P‖² + ssl_reg·Σ_l InfoNCE(gnn, {int, gaa, iaa})`，对比对象是 batch 内去重后的用户和正样本物品。
- 默认超参：`lr=1e-3, emb_reg=2.5e-5, cen_reg=5e-3, ssl_reg=0.1, n_layers=2, n_intents=128, temp=1, batch=10240`。
- **发现的问题**（创新点 I2 的动机）：
  1. 代码中**没有任何意图之间的独立性/解纠缠约束**，只有 L2 正则，“disentangled”主要靠结构上的暗示；
  2. K=128 > d=32，**128 个原型在 32 维空间里不可能两两正交**，原型很可能冗余或坍缩；
  3. softmax 意图分配没有均衡约束，可能少数几个原型吃掉所有节点（intent collapse）。

---

## 2. 整体架构

```mermaid
flowchart TD
    subgraph Data["ReChorus 数据层"]
        G["Grocery_and_Gourmet_Food"]
        M["ML_1MTOPK（notebook→脚本生成）"]
        N["Grocery_noise10/20/30（噪声注入，诊断用）"]
    end
    subgraph Models["src/models/general"]
        B1["BPRMF"]
        B2["LightGCN"]
        B3["BUIR"]
        B4["DirectAU"]
        D["DCCF（复现，纯PyTorch）"]
        O["TIDCCF（ours）= DCCF + I1 时间先验增强 + I2 解纠缠正则 + I3 去假负例"]
    end
    subgraph Eval["评测与分析"]
        E1["采样99负例 HR/NDCG@5,10,20"]
        E2["全量排序 --test_all 1"]
        E3["分组：用户活跃度 / 物品流行度"]
        E4["噪声鲁棒性 / 效率 / 意图可视化"]
    end
    Data --> Models --> Eval
    D --> O
```

---

## 3. 复现与对比方案

### 3.1 环境
```powershell
conda create -n rechorus python=3.10 -y
conda activate rechorus
pip install torch --index-url https://download.pytorch.org/whl/cu124   # 4060 可用
pip install numpy pandas scipy scikit-learn tqdm pyyaml matplotlib seaborn jupyter
```
- 仅做最小兼容修补（如果 torch 2.x 下 `torch.sparse.FloatTensor` 报错，就改成 `torch.sparse_coo_tensor`），并在 README 里注明。

### 3.2 DCCF 移植要点（`[NEW] src/models/general/DCCF.py`）
- 用 `index_add_` / `torch.sparse.mm` 代替 `torch_sparse.spmm/spspmm`，**彻底去掉 torch-scatter/torch-sparse 依赖**，这也算工程贡献之一。
- 处理 ReChorus 的 0 号保留 id（度为 0 的节点归一化系数置 0）。
- 评测期缓存最终嵌入，`model.train()` 时让缓存失效。
- `--l2 0`（DCCF 自带显式 `emb_reg`，避免和优化器的 weight decay 重复正则）。

核心代码草图：
```python
class DCCF(GeneralModel):
    reader, runner = 'BaseReader', 'BaseRunner'
    extra_log_args = ['emb_size', 'n_layers', 'n_intents', 'ssl_reg', 'temp', 'batch_size']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64)
        parser.add_argument('--n_layers', type=int, default=2)
        parser.add_argument('--n_intents', type=int, default=128)
        parser.add_argument('--temp', type=float, default=1.0)
        parser.add_argument('--emb_reg', type=float, default=2.5e-5)
        parser.add_argument('--cen_reg', type=float, default=5e-3)
        parser.add_argument('--ssl_reg', type=float, default=0.1)
        # 消融开关：通道 int / gaa / iaa 可单独关掉
        parser.add_argument('--use_int', type=int, default=1)
        parser.add_argument('--use_gaa', type=int, default=1)
        parser.add_argument('--use_iaa', type=int, default=1)
        return GeneralModel.parse_model_args(parser)

    def _spmm(self, values, x):            # out[h] += v * x[t]，对 values 可导
        return torch.zeros_like(x).index_add_(0, self.h, values.unsqueeze(1) * x[self.t])

    def _adaptive_values(self, emb, prior=None):
        hn, tn = F.normalize(emb[self.h]), F.normalize(emb[self.t])
        alpha = ((hn * tn).sum(1) + 1) / 2
        if prior is not None:               # ← 创新 I1 的挂载点
            alpha = alpha * prior
        deg = torch.zeros(self.n_nodes, device=alpha.device).index_add_(0, self.h, alpha)
        return alpha / deg.clamp_min(1e-12)[self.h]

    def propagate(self):
        E = [torch.cat([self.u_emb.weight, self.i_emb.weight])]
        views = {'gnn': [], 'int': [], 'gaa': [], 'iaa': []}
        for l in range(self.n_layers):
            gnn = self._spmm(self.G_values, E[l])
            u, i = E[l].split([self.user_num, self.item_num])
            intent = torch.cat([torch.softmax(u @ self.P_u, 1) @ self.P_u.T,
                                torch.softmax(i @ self.P_i, 1) @ self.P_i.T])
            gaa = self._spmm(self._adaptive_values(gnn, self.edge_prior), E[l])
            iaa = self._spmm(self._adaptive_values(intent, self.edge_prior), E[l])
            ...  # 记录 views，然后 E.append(gnn + intent + gaa + iaa + E[l])
        return torch.stack(E, 1).sum(1), views

    def loss(self, out):
        bpr = super().loss(out)              # num_neg=1 时就是标准 BPR
        reg = self.emb_reg * out['ego_norm'] + self.cen_reg * (self.P_u.norm()**2 + self.P_i.norm()**2)
        ssl = self.ssl_reg * self.cal_ssl_loss(out['users'], out['pos_items'], out['views'])
        return bpr + reg + ssl

    class Dataset(GeneralModel.Dataset):
        def _get_feed_dict(self, index):
            fd = super()._get_feed_dict(index)
            if self.phase == 'train':
                fd['pos_item'] = self.data['item_id'][index]   # 不受 Runner 打乱影响
            return fd
```

### 3.3 保真度校验（不依赖原数据集就能证明“复现正确”）
1. **算子等价单测**：在随机小图上，用稠密矩阵实现 `D^{-1/2}AD^{-1/2}`、自适应 mask、意图聚合，与我们的稀疏实现对比，`allclose(atol=1e-5)`，梯度也逐项对比。
2. **对照官方**：逐行对照 `HKUDS/DCCF/model.py`，把差异列成表写进报告（例如早停 vs 固定 epoch、batch 大小、d=64 vs 32）。
3. （可选，时间允许）把官方 Gowalla 数据转成 ReChorus 格式，用我们的 DCCF 跑一次，看 Recall@20 是否接近论文的 0.1876 量级。

### 3.4 对比实验设计
| 维度 | 设置 |
|---|---|
| 模型 | POP（参考线）、BPRMF、(NeuMF)、LightGCN、BUIR、DirectAU、**DCCF**、**TIDCCF(ours)** |
| 数据集 | Grocery、ML_1MTOPK |
| 公平性 | 统一 `emb_size=64`；图模型统一 batch 2048；早停 patience=10、`--main_metric NDCG@10`；每个模型在 dev 上做小网格调 lr / l2（起点用 ReChorus `Topk_Amazon.sh` 里的官方配置） |
| 指标 | 主表：采样 99 负例的 HR/NDCG@{5,10,20}；补充表：`--test_all 1` 全量排序（与 DCCF 原文的 Recall/NDCG@20 设定一致） |
| 统计 | 3 个随机种子（0/1/2），报告 mean±std；对 ours vs DCCF 做配对 t 检验 |

示例命令：
```powershell
cd ReChorus\src
python main.py --model_name LightGCN --emb_size 64 --n_layers 3 --lr 1e-3 --l2 1e-8 --batch_size 2048 --dataset Grocery_and_Gourmet_Food --topk 5,10,20 --main_metric NDCG@10 --num_workers 0 --random_seed 0
python main.py --model_name DCCF --emb_size 64 --n_layers 2 --n_intents 128 --ssl_reg 0.1 --temp 0.2 --lr 1e-3 --l2 0 --batch_size 2048 --dataset ML_1MTOPK --topk 5,10,20 --main_metric NDCG@10 --num_workers 0
```

---

## 4. 创新点设计（多角度思考）

整体思路：DCCF 的自适应增强**只看嵌入相似度**，意图原型**没有真正的解纠缠约束**，对比学习**没处理假负例**；而真实推荐场景还面临**兴趣漂移、稀疏/长尾、噪声点击、算力受限**这些问题。下面是按“实际问题 → 方法 → 预期”整理的候选菜单：

| 编号 | 实际问题 | 方法 | 实现难度 | 预期收益 | 推荐 |
|---|---|---|---|---|---|
| **I1** | 用户兴趣随时间漂移，测试集在未来 | **时间先验引导的自适应增强** | ★★ | 高（两个数据集都是未来预测） | ✅ 主创新 |
| **I2** | “解纠缠”名不副实：K>d 时原型冗余、意图坍缩 | **原型超球面均匀性 + 意图分配均衡正则** | ★ | 中，且可解释性强（容易出图） | ✅ 主创新 |
| **I3** | InfoNCE 把相似用户当负例（假负例） | **意图引导的假负例屏蔽** | ★★ | 中 | ⭕ 可选 |
| I4 | 长尾商品曝光不足 / 冷启动用户 | 流行度先验（I1 框架下的另一种 prior）+ 分组评测 | ★ | 视情况 | ⭕ 先做分析，变体可选 |
| I5 | 噪声交互（误点击） | 噪声注入鲁棒性诊断：LightGCN vs DCCF vs ours | ★ | 分析型 | ✅ 分析 |
| I6 | 部署成本、环境依赖 | 纯 PyTorch 实现 + 评测缓存，对比效率 | ★ | 工程型 | ✅ 顺带完成 |

最终模型命名为 **TIDCCF**（**T**ime-aware & **I**ndependent-intent DCCF）= DCCF + I1 + I2（+ I3）。

### I1 时间先验引导的自适应增强（Prior-Guided Adaptive Augmentation）
**动机**：DCCF 的 `α_uv` 完全由当前嵌入相似度决定，没有用到交互发生的时间。可是 Grocery 是 leave-one-out（预测最后一次购买），ML-1M 按时间切分，最近的交互对未来更有预测力。

**方法**：给每条训练边 (u,i) 一个时间先验 `π_ui`，同时作用于基础图和增强图：

$$
\pi_{ui} = \beta + (1-\beta)\exp\!\left(-\frac{r_{ui}}{L}\right),\qquad
\tilde{\alpha}_{ui} = \alpha_{ui}\cdot\pi_{ui},\qquad
\hat{A}^{\pi} = D_\pi^{-1/2} A_\pi D_\pi^{-1/2}
$$

- `r_ui`：交互 i 在用户 u 训练历史中的**逆序名次**（0 表示最新；同一天的并列，用 dense rank 处理）。用名次而不用绝对时间差，可以抵消不同用户活跃度差异的影响。
- `L`：衰减窗口，`β`：下限（防止旧兴趣被完全抹掉）。`L→∞` 时退化为原版 DCCF，**原版是我们的特例**。
- 开关 `--time_mode none|base|aug|both`，加 `--time_ref user|global` 变体（global 是相对训练集终点的绝对时间衰减，更适合 ML-1M 的全局时间切分）。
- 统一视角：`π` 可以换成任何先验，比如流行度去偏 `π_ui = deg_i^{-γ}`（这就是 I4 的变体），报告里可以作为可扩展性讨论。

### I2 真·解纠缠的意图原型正则
**动机**：见 1.3 节的 3 个问题。K>d 时“正交”约束不可行，所以改用**超球面均匀性**（借鉴 DirectAU / Wang & Isola 2020），让原型在单位球面上尽量分散；同时约束**意图分配的批平均分布接近均匀**，避免坍缩。

$$
\mathcal{L}_{proto} = \log \frac{1}{K(K-1)}\sum_{j\ne k} e^{-2\|\bar p_j-\bar p_k\|^2},\qquad
\mathcal{L}_{bal} = \mathrm{KL}\!\left(\tfrac{1}{|B|}\textstyle\sum_{n\in B}\mathrm{softmax}(e_n P)\ \Big\|\ \mathcal{U}_K\right)
$$

$$
\mathcal{L} = \mathcal{L}_{DCCF} + \lambda_p(\mathcal{L}^u_{proto}+\mathcal{L}^i_{proto}) + \lambda_b(\mathcal{L}^u_{bal}+\mathcal{L}^i_{bal})
$$

```python
def proto_uniformity(P):                  # P: d×K
    Pn = F.normalize(P.T, dim=1)
    return torch.pdist(Pn).pow(2).mul(-2).exp().mean().log()

def assign_balance(E, P):
    q = torch.softmax(E @ P, dim=1).mean(0)
    return (q * (q * q.numel()).clamp_min(1e-12).log()).sum()
```
**可解释性分析**（适合出图）：原型两两余弦相似度的分布或热力图、**有效意图数** `exp(H(q))`、每个节点意图分配的平均熵，比较 DCCF 和 +I2 的差异。

### I3（可选）意图引导的假负例屏蔽
在 InfoNCE 的分母里，如果负样本 j 和锚点 a 的**主意图相同**（argmax 分配一致）并且视图相似度高于阈值，就降权：`neg_ij ← (1-m)·neg_ij`。这样意图信息可以反过来服务于对比学习，形成闭环。

### 实际场景诊断（I4/I5/I6，以分析为主）
- **分组评测**：按训练度把用户分成 [1-3]/[4-9]/[10+] 三组（Grocery 中位数是 5，冷启动用户很多），物品按流行度分成 head 20% / tail 80%。从 ReChorus 自动保存的 `rec-*.csv` 离线算各组指标，回答“对比学习和意图对冷启动用户、长尾商品帮助更大吗？”
- **噪声鲁棒性**：往 Grocery 训练集中随机注入 10/20/30% 的伪交互（dev/test 不变），比较 LightGCN、DCCF、TIDCCF 的相对下降幅度，验证自适应增强“去噪”的说法。
- **效率**：s/epoch、显存峰值、收敛轮数；也比较带缓存和不带缓存的评测耗时。
- **评测协议反思**：对比采样 99 负例和全量排序下的**模型排名是否一致**（参考 Krichene & Rendle, KDD'20 "On Sampled Metrics"），体现对实验方法本身的思考。

---

## 5. 实验清单

| ID | 实验 | 规模 | 产出 |
|---|---|---|---|
| E1 | 主对比（7 模型 × 2 数据集 × 3 种子） | ~42 次运行 | 主表 |
| E2 | 全量排序补充（LightGCN/DirectAU/DCCF/ours） | ~8–24 次 | 补充表 + 协议一致性讨论 |
| E3 | DCCF 自身消融：w/o int、w/o gaa、w/o iaa、w/o CL | 2 数据集 × 4 | 验证原文结论在新数据集上是否成立 |
| E4 | 我们的模块消融：+I1、+I2、+I3、全部 | 2 数据集 × 4 × 3 种子 | 消融表 |
| E5 | 超参敏感性：K∈{16,32,64,128,256}、temp∈{0.1,0.2,0.5,1}、ssl_reg、L∈{5,10,20,50,∞} | ~30 次 | 折线图 |
| E6 | 用户 / 物品分组 | 离线计算 | 柱状图 |
| E7 | 噪声注入 0/10/20/30% | 3 模型 × 4 | 折线图 |
| E8 | 效率 | 从日志提取 | 表 |
| E9 | 意图可视化 | 离线 | 直方图 / 热力图 |

**算力粗估**：Grocery 图很小（2.4×10⁵ 条有向边），DCCF 预计 10–30 s/epoch；ML-1M 约 9×10⁵ 条边，`index_add_` 中间张量约 235MB/次，2 层显存估计 3–4GB，8GB 卡够用。全部实验预计 GPU 时间 30–60 小时，可以夜间批量跑。

---

## 6. 仓库结构与改动清单

```
理论大作业/
├─ ReChorus/                         # fork 上游 THUwangcy/ReChorus
│  ├─ src/models/general/
│  │  ├─ DCCF.py                     [NEW] 复现（纯 PyTorch）
│  │  └─ TIDCCF.py                   [NEW] 继承 DCCF，加 I1/I2/I3
│  ├─ src/models/general/LightGCN.py [MODIFY?] 仅在 torch2.x 不兼容时做最小修补
│  └─ data/MovieLens_1M/prepare_ml1m_topk.py  [NEW] 从 notebook 抽出 TopK 部分，可复现
├─ experiments/
│  ├─ run_main.ps1 / run_ablation.ps1 / run_sensitivity.ps1 / run_noise.ps1   [NEW]
│  ├─ tools/collect_results.py       [NEW] 解析 log → CSV / Markdown 表
│  ├─ tools/group_eval.py            [NEW] 分组指标
│  ├─ tools/make_noisy_dataset.py    [NEW]
│  ├─ tools/intent_analysis.py       [NEW] 意图利用率 / 原型相似度
│  ├─ tools/plot_figures.py          [NEW]
│  └─ tests/test_dccf_ops.py         [NEW] 算子等价与梯度单测
├─ results/                          # CSV 与图
└─ README.md                         [NEW] 环境、数据、复现命令、结果
```

**报告图表预算（≤10 张）**：①TIDCCF 框架图 ②超参敏感性（K、L）③分组性能 ④噪声鲁棒曲线 ⑤意图利用率 / 原型相似度 ⑥训练曲线或效率图（主结果和消融用表格，不占图片配额）。

---

## 7. 时间线与分工建议（两人）

| 周 | 时间 | 同学 A（框架 / 基线 / 分析） | 同学 B（模型 / 创新） |
|---|---|---|---|
| W1 | 12/10–12/16 | 环境、跑通 BPRMF/LightGCN、生成 ML_1MTOPK | DCCF 移植 + 单测 + 冒烟训练 |
| W2 | 12/17–12/23 | 基线调参，E1 基线部分 | DCCF 调参，E1/E2/E3 |
| W3 | 12/24–12/30 | 分组评测、噪声数据集工具 | I1/I2/I3 实现，E4/E5 |
| W4 | 12/31–01/06 | E6/E7/E8 与作图 | E9 意图分析，补跑 |
| W5 | 01/07– | 报告 + README + GitHub 整理 | 报告 + README + GitHub 整理 |

---

## 已确认事项（2026-12-09）

| 问题 | 结论 |
|---|---|
| Q1 框架 | ✅ 只用 **ReChorus**，SSLRec / 官方 DCCF 只作参考 |
| Q2 创新点 | ✅ **I1（时间先验）+ I2（解纠缠正则）做主创新**，I3 视时间决定，I4–I6 作为分析与工程贡献 |
| Q3 风险 | ✅ 没有提升时如实报告并分析原因 |
| Q4 算力 | ✅ 本机 RTX 4060（开发调试、冒烟测试）+ **超算平台“海陆通”**（批量跑主实验、多种子、网格搜索） |
| Q5 托管 | ✅ GitHub 仓库 [`ABooo0/DCCF-ReChorus`](https://github.com/ABooo0/DCCF-ReChorus)（当前 Private，提交前改 Public） |

### 超算平台使用策略
- 本机负责开发、单测、1 epoch 冒烟，以及 Grocery 上的小规模调参。
- 超算负责 E1–E5、E7 的批量运行（多种子、网格搜索）。准备 Linux 版 `run_*.sh`，如果平台是 Slurm 再加 `sbatch` 模板（作业数组，一个超参组合对应一个 task）。上去后先确认平台的调度系统、CUDA 版本和联网情况。
- 所有脚本用相对路径和统一的 `--log_file` 命名，结果 CSV 拉回本地后由 `collect_results.py` 统一汇总。
- 有了超算，种子数可以从 3 增加到 5，网格也可以放宽。

## Open Questions（仍待确认，不阻塞开工）

**Q6**：第三个数据集 MIND_Large 太大（数 GB），我建议不用，两个数据集已满足“≥2”的要求。同意吗？

**Q7**：提交截止日期是哪天？用来校准第 7 节的时间线。

**Q8**：海陆通的调度系统是什么（Slurm / PBS / 网页提交）？能否联网 pip 安装？

---

## Verification Plan

### Automated Tests
```powershell
conda activate rechorus
cd d:\学习\大三上\机器学习\理论大作业
python -m pytest experiments/tests/test_dccf_ops.py -v      # 稀疏 vs 稠密：前向 / 梯度等价、度为 0 节点、缓存失效
cd ReChorus\src
python main.py --model_name DCCF --dataset Grocery_and_Gourmet_Food --epoch 1 --num_workers 0   # 冒烟
python main.py --model_name TIDCCF --dataset Grocery_and_Gourmet_Food --epoch 1 --time_mode both --num_workers 0
```
- 基线复现核对：BPRMF / LightGCN / BUIR / DirectAU 在 Grocery 上的 HR@5 应接近 ReChorus 官方表（0.3549 / 0.3705 / 0.3701 / 0.3911），用来确认环境无误。
- `collect_results.py` 自动从日志生成主表，避免手抄出错。

### Manual Verification
- 检查训练曲线：loss 下降、dev 指标上升，SSL 损失不发散。
- 抽查 `rec-*.csv`，确认推荐结果合理（例如不会全是热门物品）。
- 审阅报告初稿中的数字与 `results/*.csv` 是否一致。
