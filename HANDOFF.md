# DCCF-ReChorus 实验交接

截至 2026 年 12 月 10 日，两个数据集的 38 组主实验均已完成采样及全量排序。两个数据集的 DCCF 通道消融均已完成种子 0，TIDCCF 的两个独立模块均已完成种子 0、1、2 的采样和全量排序。[主结果](docs/04-实验记录/E1-主对比.md) · [Grocery 消融](docs/04-实验记录/E3-E4-Grocery消融.md) · [MovieLens 消融](docs/04-实验记录/E3-E4-MovieLens消融.md) · [实验索引](docs/04-实验记录/README.md)

## 复核结果

在新检出的目录中，用 [README 环境](README.md#运行与复核) 执行下列命令，检查算子、解析归档日志并重建汇总表。在已有训练输出的目录中，先备份 `ReChorus/log/` 再解包。

```powershell
python experiments/tests/test_dccf_ops.py -v
python -m zipfile -e results/native_logs.zip ReChorus/log
python experiments/tools/collect_results.py
python experiments/tools/summarize_main.py
python experiments/tools/compare_protocols.py
python experiments/tools/summarize_ablations.py
```

归档包含 88 组完整运行，主对比的采样和全量匹配数均为 38。MovieLens 补跑新增四份可与采样日志配对的全量结果，包含每份权重的验证和测试指标。[逐次采样记录](results/local_runs.csv) · [补跑全量明细](results/full_rank_ablations_MovieLens_s1s2.csv)

## 重训 MovieLens 消融

在独立工作目录使用 [GroupLens 原始数据](https://grouplens.org/datasets/movielens/1m/) 生成固定划分，然后直接训练。运行器发现已有完整日志时会跳过对应配置。训练权重按验证集 NDCG@10 选取，`full_rank.py` 从训练日志定位同一权重。

```powershell
python ReChorus/data/MovieLens_1M/prepare_ml1m_topk.py ml-1m.zip
python experiments/run_main.py --datasets ML_1MTOPK --models TIDCCF --ablation time-only --temp 1 --ssl-reg 0.001 --seeds 0 1 2
python experiments/run_main.py --datasets ML_1MTOPK --models TIDCCF --ablation intent-only --temp 1 --ssl-reg 0.001 --seeds 0 1 2
$logs = Get-ChildItem -Path 'ReChorus/log/E4-*/TIDCCF-ML_1MTOPK-s[0-2].txt' -File
python experiments/tools/full_rank.py $logs.FullName --output results/reproduced_movielens_e4.csv
```

补跑使用 RTX 4060 Laptop GPU、Python 3.14.2、PyTorch 2.10.0 与 CUDA 12.6，评测脚本使用 CPU。权重与逐交互推荐列表保存在训练机。提交包配有完整报告、源码和结果，报告提纲见 [docs/05-报告](docs/05-报告/README.md)。
