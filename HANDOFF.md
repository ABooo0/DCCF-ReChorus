# DCCF-ReChorus 实验交接

截至 2026 年 12 月 10 日，两个数据集的 38 组主实验均已完成采样及全量排序。两个数据集的四种 DCCF 通道消融和两种 TIDCCF 模块消融均已完成种子 0。Grocery 的模块消融已补齐三个种子，噪声与敏感性结果也已保存。[主结果](docs/04-实验记录/E1-主对比.md) · [消融进度](results/ablation_summary.csv) · [实验索引](docs/04-实验记录/README.md)

## 接着跑 MovieLens 消融

在仓库根目录执行命令。用 Python 3.10 建环境，安装 README 列出的 PyTorch 和依赖。Grocery 的固定划分随代码提供。MovieLens 从 GroupLens 下载原始文件后生成固定划分。[运行环境](README.md#运行与复核) · [MovieLens 1M 下载页](https://grouplens.org/datasets/movielens/1m/)

```powershell
python ReChorus/data/MovieLens_1M/prepare_ml1m_topk.py ml-1m.zip
python -m zipfile -e results/native_logs.zip ReChorus/log
python experiments/run_main.py --datasets ML_1MTOPK --models TIDCCF --ablation time-only --temp 1 --ssl-reg 0.001 --seeds 2
python experiments/run_main.py --datasets ML_1MTOPK --models TIDCCF --ablation intent-only --temp 1 --ssl-reg 0.001 --seeds 1 2
python experiments/tools/collect_results.py
python experiments/tools/summarize_ablations.py
```

解包日志后，汇总脚本会同时读入旧结果和新跑出的结果。在已有实验输出的工作目录里，先备份 `ReChorus/log/` 再解包。上次的 `time-only` 种子 2 停在第 7 轮，运行器会保留未完成日志并用相同种子从头开始。已完成的日志会被跳过。前两项消融分别保留时间先验或意图正则。模型权重仍按验证 NDCG@10 选取。

## 核对结果与整理报告

- `results/local_runs.csv` 记录正式实验、消融、噪声注入和一轮验证。原生文本日志随 `results/native_logs.zip` 归档，包含训练参数与指标。
- `results/main_test_summary.csv` 与 `results/protocol_comparison.csv` 分别给出采样主表和同权重的采样、全量对照。配对检验和分组图见实验索引。
- 权重和逐样本推荐列表保存在原训练机。若要在新机器上重生成某次运行的权重，在独立工作目录跳过解包该次日志，再按日志的配置训练。
- 报告可从现有提纲开始。Grocery 的时间先验提升了全量 NDCG@10，MovieLens 的主对比未重现这一提升。Grocery 上单一种子的噪声注入结果显示 LightGCN 的降幅最小。报告中的分工按两位组员的实际投入填写。[报告提纲](docs/05-报告/README.md)
