# DCCF 论文/官方代码 与 ReChorus 框架要点

> 读源码时做的笔记，供组员快速上手。完整方案见 [DCCF复现与创新方案](../02-方案设计/DCCF复现与创新方案.md)。

## 1. DCCF（SIGIR'23）

- 论文：Xubin Ren, Lianghao Xia, Jiashu Zhao, Dawei Yin, Chao Huang. *Disentangled Contrastive Collaborative Filtering*. SIGIR 2023, pp. 1137–1146.
- 官方代码：[HKUDS/DCCF](https://github.com/HKUDS/DCCF)（`model.py`），依赖 `torch==1.11`、`torch-scatter==2.0.9`、`torch-sparse==0.6.14`。

### 1.1 每层传播（4 个通道 + 残差）

| 通道 | 计算 | 含义 |
|---|---|---|
| gnn | $\hat A E^{(l)}$，$\hat A = D^{-1/2} A D^{-1/2}$ | 普通 LightGCN 式消息传递 |
| int | $\mathrm{softmax}(E^{(l)}P)P^\top$ | 全局意图原型 $P\in\mathbb{R}^{d\times K}$ 上的意图感知聚合（用户和物品各有一组） |
| gaa | $\tilde A_g E^{(l)}$ | 自适应增强图，边权 $\alpha=(\cos(h_u^{gnn},h_v^{gnn})+1)/2$，行归一化 |
| iaa | $\tilde A_i E^{(l)}$ | 同上，用意图嵌入算边权 |

$E^{(l+1)} = \text{gnn} + \text{int} + \text{gaa} + \text{iaa} + E^{(l)}$；最终表示为各层之和。

### 1.2 损失

$$
\mathcal L = \mathcal L_{BPR} + \lambda_{emb}\|E^{(0)}_B\|^2 + \lambda_{cen}(\|P_u\|^2+\|P_i\|^2) + \lambda_{ssl}\sum_l \big[\mathrm{InfoNCE}(\text{gnn},\text{int}) + \mathrm{InfoNCE}(\text{gnn},\text{gaa}) + \mathrm{InfoNCE}(\text{gnn},\text{iaa})\big]
$$

对比学习对象是 batch 内去重后的用户和**正样本**物品，L2 归一化后做 InfoNCE。

### 1.3 默认超参（`utility/parser.py`）

| 参数 | 值 | 参数 | 值 |
|---|---|---|---|
| embed_size | 32 | n_layers | 2 |
| n_intents | 128 | temp | 1 |
| lr | 1e-3 | batch_size | 10240 |
| emb_reg | 2.5e-5 | cen_reg | 5e-3 |
| ssl_reg | 0.1 | epoch | Gowalla 150 / Amazon 100 / Tmall 100（固定轮数，无早停） |

### 1.4 读代码发现的问题（创新点的出发点）

1. 没有任何**意图之间的独立性约束**，只有 L2 正则；
2. K=128 > d=32，原型**不可能两两正交**，容易冗余或坍缩；
3. 意图分配没有均衡约束，可能出现少数原型“吃掉”所有节点；
4. 自适应边权**只看嵌入相似度**，没有用到时间、流行度等先验；
5. InfoNCE 没有处理**假负例**（相似用户被当成负样本）。

## 2. ReChorus 框架

- 仓库：[THUwangcy/ReChorus](https://github.com/THUwangcy/ReChorus)，官方环境为 Python 3.10、torch 1.12。
- 入口：`src/main.py --model_name XXX --dataset YYY`，模型类决定 Reader / Runner。

### 2.1 关键机制

| 机制 | 说明 | 对 DCCF 移植的影响 |
|---|---|---|
| `GeneralModel` | 每条训练交互产出 `(user, pos, neg×num_neg)`；`forward` 返回 `prediction[batch, 1+neg]`；`loss(out_dict)` 默认是 BPR | 往 `out_dict` 里塞视图嵌入，覆写 `loss()` 加对比损失，不用改 Runner |
| `BaseRunner.fit` | 训练时**随机打乱 `item_id` 列**，算完 loss 前再还原 prediction 的顺序 | 正样本 item 要在 Dataset 里另存为 `pos_item` |
| 评测 | dev/test 默认每条正样本配 **99 个采样负例**，指标 HR@K / NDCG@K；`--test_all 1` 为全量排序 | 主表用采样协议，补充表用全量排序 |
| 早停 | 按 dev 上的 `main_metric` 早停，patience 为 10 | DCCF 原版是固定轮数，需在报告中说明 |
| LightGCN 实现 | 每个 batch（包括评测）都重做全图传播 | DCCF 加评测期嵌入缓存 |
| Windows | DataLoader 多进程会 pickle 模型 | 用 `--num_workers 0` |

### 2.2 同类别（general）模型与官方 Grocery 结果（HR@5 / NDCG@5，采样 99 负例）

| 模型 | HR@5 | NDCG@5 |
|---|---|---|
| POP | 0.2065 | 0.1301 |
| BPRMF | 0.3549 | 0.2486 |
| NeuMF | 0.3237 | 0.2221 |
| LightGCN | 0.3705 | 0.2564 |
| BUIR | 0.3701 | 0.2567 |
| DirectAU | 0.3911 | 0.2779 |

### 2.3 数据集

| 数据集 | 用户 | 物品 | 交互 | 划分 | 备注 |
|---|---|---|---|---|---|
| Grocery_and_Gourmet_Food | 14,681 | 8,713 | 151,254 | Leave-one-out | 密度 0.12%，用户度中位数 5；前 20% 物品占 64.5% 交互；时间戳精确到天 |
| MovieLens_1M（ML_1MTOPK） | ≈6.0k | ≈3.1k | ≈57 万（评分 ≥4） | 全局时间 80/10/10 | 需运行 `data/MovieLens_1M/MovieLens-1M.ipynb` 生成 |
| MIND_Large | — | — | — | — | 体积大，本组不用 |
