# DCCF-ReChorus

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
| `docs/03-论文与框架解读/` | [DCCF与ReChorus要点.md](docs/03-论文与框架解读/DCCF与ReChorus要点.md) | DCCF 核心公式/代码分析与 ReChorus 框架机制、数据集统计笔记 |
| `docs/04-实验记录/` | [README.md](docs/04-实验记录/README.md) | E1–E9 实验记录索引（待实验启动后陆续补充） |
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
├─ ReChorus/                   # （待引入）框架代码与新增模型 DCCF / TIDCCF
├─ experiments/                # （待编写）批量运行脚本、评测与可视化工具、单元测试
└─ results/                    # （待生成）汇总表格与图表
```

---

## 当前进度

- [x] 阅读作业要求、调研 ReChorus 与 DCCF 官方源码
- [x] 完成复现、对比与创新方案设计（含 TIDCCF 创新点）
- [x] 建立个人 GitHub 仓库并分类归档文档
- [ ] 配置本地 / 超算环境，跑通 ReChorus 基线
- [ ] 移植纯 PyTorch 版 DCCF 并完成算子等价单测
- [ ] 实现 TIDCCF 并完成对比、消融、敏感性与诊断实验
- [ ] 整理实验图表、撰写报告并公开仓库
