# DCCF-ReChorus

接手实验请从 [交接说明](HANDOFF.md) 开始。

机器学习理论课期末大作业：基于 **[ReChorus](https://github.com/THUwangcy/ReChorus)** 框架复现图对比协同过滤算法 **DCCF**（SIGIR 2023），与同类别基线（BPRMF、LightGCN、BUIR、DirectAU）在多数据集上对比分析，并提出改进模型 **TIDCCF**（时间先验引导增强 + 意图原型解纠缠正则）。

- **参考论文**：Xubin Ren et al., *Disentangled Contrastive Collaborative Filtering*, SIGIR 2023.
- **官方代码**：[HKUDS/DCCF](https://github.com/HKUDS/DCCF) / [HKUDS/SSLRec](https://github.com/HKUDS/SSLRec)
- **复现框架**：[THUwangcy/ReChorus](https://github.com/THUwangcy/ReChorus)（纯 PyTorch 移植，去除 `torch-sparse` / `torch-scatter` 依赖）

---

## 文档导航（已分类）

| 目录 | 文档 | 内容简介 |
|---|---|---|
| `docs/01-作业要求/` | [大作业要求.md](docs/01-作业要求/大作业要求.md) | 课程要求整理、本组选题与提交自查清单 |
| `docs/02-方案设计/` | [DCCF复现与创新方案.md](docs/02-方案设计/DCCF复现与创新方案.md) | 整体架构、ReChorus 移植方案、对比实验设计、TIDCCF 创新点、超算策略与分工 |
| `docs/02-方案设计/` | [DCCF与TIDCCF深度优化计划.md](docs/02-方案设计/DCCF与TIDCCF深度优化计划.md) | 基于 v1 审计结果的 v2 五阶段优化路线（收敛修复、余弦意图路由、时间先验适配、正式实验与报告升级） |
| `docs/03-论文与框架解读/` | [DCCF与ReChorus要点.md](docs/03-论文与框架解读/DCCF与ReChorus要点.md) | DCCF 核心公式/代码分析与 ReChorus 框架机制、数据集统计笔记 |
| `docs/04-实验记录/` | [README.md](docs/04-实验记录/README.md) | 本地运行结果、数据检查与 E1–E9 实验记录索引 |
| `docs/05-报告/` | [README.md](docs/05-报告/README.md) | 期末报告提纲与草稿目录（待后期补充） |

---

## 目录规划

```text
DCCF-ReChorus/
├─ README.md
├─ docs/
│  ├─ 01-作业要求/             # 作业要求与自查清单
│  ├─ 02-方案设计/             # 复现、对比与创新总体方案
│  ├─ 03-论文与框架解读/       # DCCF 论文/代码与 ReChorus 机制笔记
│  ├─ 04-实验记录/             # E1–E9 各项实验记录
│  └─ 05-报告/                 # 报告提纲与文稿
├─ ReChorus/                   # 框架、数据准备脚本、DCCF 与 TIDCCF
├─ experiments/                # 训练入口、指标汇总、分组评测、算子测试
└─ results/                    # 已完成的实验与候选集检查结果
```

---

## 当前进度

- [x] 阅读作业要求、调研 ReChorus 与 DCCF 官方源码
- [x] 完成复现、对比与创新方案设计（含 TIDCCF 创新点）
- [x] 建立个人 GitHub 仓库并分类归档文档
- [x] 本机运行 ReChorus 基线，生成 ML_1MTOPK
- [x] 移植纯 PyTorch 版 DCCF，完成前向、梯度、对比损失与缓存测试
- [x] 实现 TIDCCF 的训练边时间先验、原型均匀性与分配均衡
- [x] 完成两个数据集七模型的[多种子主对比](docs/04-实验记录/E1-主对比.md)，38 份正式结果均完成采样与全量评测
- [x] 完成两个数据集种子 0 的 DCCF 通道消融和三个种子的 TIDCCF 模块消融，均有采样和全量排序
- [x] 完成 Grocery 的敏感性和噪声实验，以及两个数据集的分组、效率和原型诊断
- [x] 完成期末报告正文与结果图表，报告随本地提交包交付

## 运行与复核

本地引入的上游框架为 [ReChorus c164ec4](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5)。上游许可证保存在 `ReChorus/LICENSE`。LightGCN 的归一化稀疏邻接矩阵随模型移动到训练设备。

在仓库根目录执行以下命令。MovieLens 使用 GroupLens 发布的 [ml-1m.zip](https://files.grouplens.org/datasets/movielens/ml-1m.zip)，下载到当前目录或传入实际路径。

Python 3.10 的本机 CUDA 环境依赖如下。独立 CPU 环境运行的结果在汇总表中标为 `cpu`。

```powershell
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy==1.23.5 pandas==1.5.3 scipy==1.10.1 scikit-learn==1.3.2 pyyaml tqdm
```

```powershell
python ReChorus/data/MovieLens_1M/prepare_ml1m_topk.py ml-1m.zip
python experiments/tests/test_dccf_ops.py -v
python experiments/run_main.py --datasets Grocery_and_Gourmet_Food --models DCCF TIDCCF --smoke
python experiments/run_main.py --datasets Grocery_and_Gourmet_Food ML_1MTOPK --models POP BPRMF LightGCN BUIR DirectAU --seeds 0 1 2
python experiments/run_main.py --datasets Grocery_and_Gourmet_Food ML_1MTOPK --models DCCF TIDCCF --temp 1 --ssl-reg 0.001 --seeds 0 1 2
python experiments/tools/collect_results.py
python experiments/tools/summarize_main.py
```

例如，`--models DCCF --ablation no-cl` 会关闭对比损失。`--models TIDCCF --ablation time-only` 或 `intent-only` 运行单个创新模块。传入 `--smoke` 可在一个完整训练轮次内验证配置。每个配置使用独立的日志和模型目录。

在 Grocery 上调节对比损失时，`python experiments/tune_dccf.py --dataset Grocery_and_Gourmet_Food --epochs 8` 只评估验证集。固定选定的参数后，用 `run_main.py` 的 `--temp 1 --ssl-reg 0.001` 重训并测试。相应结果和原始参数的结果保存在不同目录。

运行记录见 [实验索引](docs/04-实验记录/README.md)。`results/local_runs.csv` 收录完整日志中的最终 dev/test 指标。`smoke` 为一轮流程验证，`E1` 为按验证集 NDCG@10 选轮的主对比。已归档的原生日志可从 `results/native_logs.zip` 恢复。新训练的日志、推荐列表和模型权重分别写入 `ReChorus/log/` 和 `ReChorus/model/`。

### v2 实验与提交复核

两套数据分别在验证集上确定基座和时间先验后冻结配置。正式主对比对训练模型使用种子 0–4，通道消融使用种子 0–2。`results/v2` 保存冻结参数、两种评测协议的结果、原生训练日志与报告表格数字来源。验收会在空目录解包，重跑算子和验证隔离测试、检查各实验的配置与种子，并复算结果汇总。 [v2 执行记录](docs/04-实验记录/v2-执行记录.md) · [冻结参数](results/v2/frozen_frozen-v2.json)

```powershell
python experiments/tools/audit_submission.py '期末作业-小组编号(41)-吴腾岳-武正阳.zip' --tag frozen-v2
```

从源码重跑时，先按上方说明准备 MovieLens，再使用冻结标签导出相应作业表。`--study` 可取 `E1`、`E2`、`E3`、`E4`、`E5` 或 `E7`。运行 E7 前，执行 `python experiments/tools/make_noisy_dataset.py --seed 0` 生成三档训练噪声。

```powershell
python experiments/formal_grid.py --tag frozen-v2 --study E1 --output e1-grid.tsv
```

在 Slurm 环境下，使用 `experiments/hpc/submit_array.sbatch` 逐行训练和评测，并用 `experiments/hpc/restore_grid.py` 取回相应产物。采样与全量评测共享同一权重，E2 的额外选轮对照采用全量验证。 [集群提交说明](docs/04-实验记录/v2-执行记录.md#slurm-命令)
