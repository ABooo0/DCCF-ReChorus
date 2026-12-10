# Grocery 主对比，种子 0

每行用同一份 Grocery 测试集的 14,681 次交互评估。采样排序保留上游的 99 个负例位置。训练模型以验证 NDCG@10 选取 checkpoint，耐心值为 10。POP 直接按训练集中物品的交互次数排序。下表中全量结果复用同一份权重。

| 模型 | 最佳轮 | 测试 HR@5 | 测试 HR@10 | 采样 NDCG@10 | 全量 NDCG@10 |
|---|---:|---:|---:|---:|---:|
| POP | — | 0.2031 | 0.3300 | 0.1689 | 0.00392 |
| BPRMF | 71 | 0.3453 | 0.4525 | 0.2740 | 0.02134 |
| LightGCN | 88 | 0.3777 | 0.4992 | 0.2998 | 0.02146 |
| BUIR | 86 | 0.3649 | 0.4908 | 0.2947 | 0.02306 |
| DirectAU | 98 | 0.3892 | 0.5018 | **0.3126** | **0.02676** |
| DCCF | 2 | 0.3522 | 0.4699 | 0.2824 | 0.02028 |
| TIDCCF | 2 | 0.3535 | 0.4681 | 0.2816 | 0.02084 |

DirectAU 在这两种评测协议下都排第一。DCCF 与 TIDCCF 的相对次序随候选范围改变。TIDCCF 的采样 NDCG@10 比 DCCF 低约 0.0008，全量 NDCG@10 高约 0.00056。单种子结果无法判断该差异能否复现。

DCCF 和 TIDCCF 共用在 Grocery 验证集选定的温度 1.0 与对比损失权重 0.001。四项可训练基线使用上游起始学习率和正则值。这张表呈现当前设置下的单次结果，各模型的调参预算不同。BPRMF、BUIR、DirectAU 使用 batch 256，LightGCN、DCCF、TIDCCF 使用 batch 2,048。基线在 CPU 环境运行，DCCF 与 TIDCCF 在 RTX 4070 Laptop GPU 上运行。耗时比较应另行控制硬件和软件版本。

![六个训练模型的验证 NDCG@10 曲线，圆点为选中的轮次](../../results/grocery_selected_training.png)

### 分组、效率与意图分配

训练交互数至少为 10 的用户组包含 3,212 条测试记录。DCCF 与 TIDCCF 的采样 NDCG@10 分别为 0.30691 和 0.30903。训练交互数为 1–3 的用户组包含 4,194 条记录，两者分别为 0.26973 和 0.26704。按物品分组，TIDCCF 相对 DCCF 在头部组下降 0.00178，在长尾组上升 0.00012。[DCCF 分组](../../results/group_DCCF_selected_Grocery_s0.csv) · [TIDCCF 分组](../../results/group_TIDCCF_selected_Grocery_s0.csv)

两个模型都训练了 11 轮。DCCF 和 TIDCCF 的平均训练时间分别为每轮 5.07 秒和 5.27 秒。训练与验证期间 PyTorch 记录的 GPU 显存分配峰值分别为 1,033.0 MiB 和 1,034.9 MiB，计时含首轮初始化开销。

选中权重的用户原型最大两两余弦相似度从 DCCF 的 0.5374 降至 TIDCCF 的 0.5103，物品侧从 0.5275 降至 0.5034。在所有训练用户或所有训练物品上取平均，两侧的意图分配均接近均匀，节点平均熵也都接近 ln(128)。这些统计刻画了原型方向和分配集中程度，具体兴趣类别仍待验证。[原型与分配统计](../../results/intent_selected_grocery.csv)

逐项核对可查看[采样运行汇总](../../results/local_runs.csv)、[六组验证参数](../../results/validation_Grocery_s0.csv)、[参考模型全量评测](../../results/full_rank_reference.csv)、[DirectAU 全量评测](../../results/full_rank_DirectAU_Grocery_s0.csv)和[其余三个图模型的全量评测](../../results/full_rank_selected_Grocery_s0.csv)。
