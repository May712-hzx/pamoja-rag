# PamojaRAG：面向低资源语言的检索增强推理系统

> **一句话介绍**：PamojaRAG 是一个面向低资源语言（斯瓦希里语）的 CPU 端检索增强推理系统，把**少样本特征校准**（融合权重、对角度量、列表排序读者、边际置信度）与段落证据图上的 **A\*/MCTS 路径搜索**组合为一条可复现的问答流水线，无需 GPU 即可在真实基准上完成对比实验、消融与人工盲评。

- 仓库名：`pamoja-rag`
- 仓库地址：`https://github.com/<username>/pamoja-rag`（待创建后替换）
- 课程论文：[`paper/PamojaRAG_课程论文_黄思桦.docx`](paper/PamojaRAG_课程论文_黄思桦.docx)
- 运行环境：Windows / Linux / macOS，纯 CPU（本文全部结果在 Windows 11、8 逻辑线程 CPU、Python 3.13 上得到）

---

## 一、项目目的

低资源语言（如斯瓦希里语）缺乏标注数据与算力资源，而现有的检索增强问答（RAG）方法大多默认英语等高资源语言和 GPU 环境。本项目对应课程大作业主线 C：**实现一个面向低资源语言的检索增强推理系统，集成 A\*/MCTS 路径搜索与特征校准模块，做数据集上的对比实验与人工评估**。具体目标：

1. **少样本系统级校准**：仅用 32 条按问句类型分层、且与测试集在标题/段落层面严格隔离的校准样本，同时适配 BM25 与稠密检索的分数尺度、融合权重、嵌入各维度的可靠性、段落重排先验以及抽取式读者。
2. **可解释的多跳证据推理**：在由词面、实体与稠密相似度构成的段落证据图上，用加权 A* 与 PUCT-MCTS 联合搜索证据路径，并把路径得分转化为段落重排先验。
3. **CPU-only 可复现实验**：两个真实基准上 12 组配置的主对比、8 组消融、配对自助法显著性检验、K 敏感性、置信度可靠性与分题型分析，全部能在普通计算机上端到端复现。
4. **真实可信的评估**：提供匿名 A/B 人工盲评协议与本地标注工具；不虚构、不夸大人工评价或实验结果。

---

## 二、用到的方法

| 模块 | 方法 | 关键设计 |
| --- | --- | --- |
| 稀疏检索 | BM25（自实现，含 z-score 标准化） | 词项匹配，作为互补通道与诊断基线 |
| 稠密检索 | `intfloat/multilingual-e5-small` 的 ONNX 权重 `model_O4.onnx` | 384 维、`query:`/`passage:` 前缀、最大长度 256、CPU 批大小 32；**批次不变**（同一文本在任意批次组合下向量完全一致，已替换存在批次相关数值差异的 int8 动态量化权重） |
| 检索融合 | 四通道：`bm25_z`、`dense_z`、`rrf_bm25`、`rrf_dense` | 融合权重由少样本列表排序校准（softmax 温度 2.0、L2 正则拉向先验 `(0.10, 0.90, 0.05, 0.20)`） |
| 特征校准 | 对角度量校准（384 维权重 `w=exp(θ)`，`|θ|≤1.25`，温度 0.08，L2 0.08，L-BFGS-B） | 以 16 个困难负例做列表交叉熵；消融中另实现 PCA 白化（保留 90% 方差）后校准的变体 |
| 证据图 | `PassageGraph`：TF-IDF 余弦 0.45 + 实体 Jaccard 0.25 + 稠密余弦 0.30，每段 top-8 邻居 | 实体为标题及句中大写词项（忽略 1<df≤200 之外的噪声） |
| 路径搜索 | 加权 A* + PUCT-MCTS（`astar+mcts`） | 路径最多 3 个节点；A* 启发式权重 0.85、最多展开 96 次；MCTS 64 次模拟、`c_puct=1.25`、由 A* 前 4 条路径热启动；路径得分 = 0.35×锚点相关 + 0.25×末端相关 + 0.20×连贯度 + 0.20×查询词覆盖 − 0.05×长度惩罚；边衰减 0.55 聚合为段落路径先验，重排分数 `rel + 0.50×prior` |
| 抽取式读者 | 候选片段生成 + 34 维特征 + ListNet 列表排序 | 读者考察重排后的前 5 个段落；特征覆盖语义相似（问句/句子余弦及其 z-score）、词覆盖、问句类型线索（who/where/when/count/what/why）、段落上下文（分数、排名、路径先验、重排分）与结构线索；仅用校准样本训练（L2=4.0，分数裁剪 ±4.0）；强制追加的金段落采用中性上下文特征 |
| 置信度可靠性 | 边际 Platt 校准（top1、top2、margin 三维特征） | 仅用未参与训练的留出校准样本拟合，报告 ECE 与 Brier |
| 统计检验 | 配对自助法（1000 次重采样，种子 2026） | 报告差值、双侧 p 值与显著性标记；EM/F1 成对剔除不可评测题目 |
| 人工评估 | 匿名 A/B 盲评（每基准 12 题，共 24 题，种子 2026） | Flask 本地标注界面，系统身份存 `key.json` 对标注者保密；汇总胜率、严格胜率与“两者都错”比例 |

---

## 三、主要成果

全部数据来自本仓库 `results/` 中保存的真实运行结果（固定种子 2026，K=32，`model_O4.onnx`）；逐题记录、拟合信息与检验结果均为 JSON/JSONL，可用脚本逐条复核。

### 3.1 主对比结果（测试集）

**TyDiQA-SW**（同语种抽取式，测试集 499 题；EM/F1 在全部 499 题上计算）

| 配置 | R@1 | R@5 | MRR@10 | NDCG@10 | EM | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 | 0.511 | 0.749 | 0.616 | 0.661 | 0.000 | 0.073 |
| Dense（E5） | 0.669 | 0.866 | 0.754 | 0.787 | 0.006 | 0.087 |
| Hybrid（RRF） | 0.597 | 0.838 | 0.707 | 0.749 | 0.002 | 0.080 |
| PamojaRAG（零样本） | 0.669 | 0.902 | 0.774 | 0.815 | 0.006 | 0.093 |
| **PamojaRAG（完整）** | **0.675** | **0.902** | **0.775** | **0.816** | **0.070** | **0.159** |

**AfriQA-SW**（跨语种开放检索，测试集 215 题；EM/F1 在 183 道答案可评测题上计算）

| 配置 | R@1 | R@5 | MRR@10 | NDCG@10 | EM | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 | 0.274 | 0.474 | 0.365 | 0.403 | 0.011 | 0.044 |
| Dense（E5） | 0.665 | 0.819 | 0.737 | 0.766 | 0.066 | 0.117 |
| Hybrid（RRF） | 0.465 | 0.642 | 0.553 | 0.612 | 0.033 | 0.069 |
| PamojaRAG（零样本） | 0.567 | 0.795 | 0.671 | 0.712 | 0.044 | 0.091 |
| **PamojaRAG（完整）** | **0.660** | **0.833** | **0.745** | **0.775** | **0.098** | **0.156** |

### 3.2 关键发现（均附配对自助法检验）

- **完整系统显著优于 BM25 与无校准 RRF 混合**：两个基准上全部指标均 p<0.001。
- **相对稠密基线 dense**：TyDiQA-SW 上 EM +0.064、F1 +0.072、R@5 +0.036、MRR@10 +0.022、NDCG@10 +0.029（均 p<0.001），但 R@1 +0.006（p=0.248，不显著）；AfriQA-SW 上 F1 +0.040（p=0.026）显著，EM +0.033（p=0.062）、R@5 +0.014（p=0.086）、R@1 −0.005（p=0.894）均不显著。
- **少样本校准 vs 零样本**：AfriQA-SW 上提升显著且全面（R@1 +0.093、MRR +0.074、F1 +0.066，p≤0.004）；TyDiQA-SW 上答案质量显著提升（EM +0.064、F1 +0.067，p<0.001），但检索指标与零样本几乎相同（R@1 p=0.584，R@5 p=1.000）。
- **消融（Δ = 完整模型 − 消融配置）**：
  - 读者校准是最稳定的收益来源：缺少它时 F1 在 TyDiQA-SW 下降 0.063（p<0.001）、在 AfriQA-SW 下降 0.038（p=0.048）。
  - 度量校准：AfriQA-SW 上去掉后 R@1 −0.023（p=0.014）、MRR −0.016（p<0.001）、F1 −0.025（p=0.044），显著；TyDiQA-SW 上各项差异不显著。
  - 融合校准：两项基准上均不显著（TyDiQA-SW 与完整模型结果完全相同；AfriQA-SW 各项 p≥0.328）。
  - A*/MCTS 路径搜索：仅在 TyDiQA-SW 的 R@5（+0.036，p<0.001）、MRR（+0.022，p<0.001）、NDCG（+0.030，p<0.001）上显著，但对 R@1（p=0.246）与答案 F1（+0.005，p=0.596）不显著；AfriQA-SW 上各项均不显著（如 R@1 −0.005，p=0.746；F1 +0.016，p=0.286）。仅 A* 与 A*+MCTS 的结果几乎一致。
  - PCA 白化变体：AfriQA-SW 上检索更高（R@1 0.702 对 0.660），但 F1 差异不显著（白化 0.139 对完整模型 0.156，完整模型−白化 = +0.017，p=0.164）；TyDiQA-SW 上白化后 F1 反而更高（0.198 对 0.159，完整模型−白化 = −0.039，p<0.001），说明校准空间的选择值得进一步研究。
- **CPU 时延**：完整模型测试阶段平均每查询 37 ms（TyDiQA-SW）与 73 ms（AfriQA-SW）；一个基准的全部 12 组主实验（含拟合与逐题评估）在 8 线程 CPU 上约 7–9 分钟内完成。

### 3.3 少样本规模 K 与置信度可靠性（补充实验）

**K 敏感性**（完整模型配置；K=0 即零样本；主实验固定 K=32；AfriQA-SW 校准集共 80 题，故无 K=128）

| 基准 | K | R@1 | MRR@10 | NDCG@10 | F1 | EM | 拟合耗时 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TyDiQA-SW | 0 | 0.669 | 0.774 | 0.815 | 0.093 | 0.006 | 0.2 |
| TyDiQA-SW | 8 | 0.677 | 0.777 | 0.817 | 0.164 | 0.106 | 2.3 |
| TyDiQA-SW | 16 | 0.681 | 0.780 | 0.819 | 0.165 | 0.058 | 2.4 |
| TyDiQA-SW | 32 | 0.675 | 0.775 | 0.816 | 0.159 | 0.070 | 4.0 |
| TyDiQA-SW | 64 | 0.673 | 0.774 | 0.815 | 0.214 | 0.096 | 8.6 |
| TyDiQA-SW | 128 | 0.673 | 0.774 | 0.815 | 0.234 | 0.108 | 13.2 |
| AfriQA-SW | 0 | 0.567 | 0.671 | 0.712 | 0.091 | 0.044 | 0.0 |
| AfriQA-SW | 8 | 0.614 | 0.708 | 0.741 | 0.126 | 0.060 | 2.4 |
| AfriQA-SW | 16 | 0.684 | 0.753 | 0.781 | 0.148 | 0.098 | 3.2 |
| AfriQA-SW | 32 | 0.660 | 0.745 | 0.775 | 0.156 | 0.098 | 4.8 |
| AfriQA-SW | 64 | 0.665 | 0.747 | 0.778 | 0.144 | 0.098 | 11.0 |

- 少量校准（K=8–16）即可把 F1 从零样本的 0.093 / 0.091 提升到 0.164–0.165（TyDiQA-SW）与 0.126–0.148（AfriQA-SW）；K≥8 后检索指标基本持平（TyDiQA-SW 的 MRR@10 在 0.774–0.780 之间），说明校准主要改善答案抽取而不是检索排序。
- F1 随 K 并不单调：TyDiQA-SW 在 K=64、128 时升至 0.214、0.234，AfriQA-SW 在 K=32 达到最高的 0.156 后于 K=64 回落至 0.144，读者校准受小样本抽样方差影响明显。
- 拟合耗时随 K 增大近似线性增长（0.2 s → 13.2 s），但拟合完成后的单查询平均时延仍稳定在约 39–52 ms（TyDiQA-SW）与 66–96 ms（AfriQA-SW），K 的代价主要在一次性的拟合阶段。

**答案置信度可靠性**（“答对”= token F1 ≥ 0.5；Platt 校准器只用未参与训练的同分布留出校准样本拟合）

| 基准 | 置信度估计 | ECE↓ | Brier↓ | n |
| --- | --- | --- | --- | --- |
| TyDiQA-SW | σ(s1−s2)（未校准） | 0.340 | 0.266 | 499 |
| TyDiQA-SW | Platt（留出有效样本 120 条，其中答对 27 条） | 0.045 | 0.149 | 499 |
| AfriQA-SW | σ(s1−s2)（未校准） | 0.360 | 0.270 | 183 |
| AfriQA-SW | Platt（留出有效样本 45 条，其中答对 5 条） | 0.060 | 0.144 | 183 |

- 测试集上按 F1≥0.5 定义的正确率为 18.0%（TyDiQA-SW，90/499）与 16.9%（AfriQA-SW，31/183）。未校准的 σ(s1−s2) 几乎对所有题输出约 0.52 的置信度，存在系统性过度自信（ECE≈0.34–0.36）。
- Platt 校准把绝大多数题的概率压到基础正确率附近：TyDiQA-SW 有 492/499 题落在 0.2–0.3 区间（平均置信 0.225，实际 0.183），AfriQA-SW 有 179/183 题落在 0.1–0.2 区间（平均置信 0.114，实际 0.173）。因此 ECE 与 Brier 的大幅下降主要来自**纠正过度自信**，并不代表置信度具有强的逐题区分度；并且 AfriQA-SW 留出集只有 5 个正例，Platt 拟合的监督信号很弱，不应把校准后的置信度解读为高精度的答对概率预测。

### 3.4 人工盲评状态（如实披露）

- 已按协议生成 24 条匿名 A/B 盲评样本（`results/human_eval/items.jsonl`、`key.json`、`meta.json`），并实现本地 Flask 标注界面与汇总脚本。
- **截至提交，尚未收集到独立标注者提交的真实评分（有效标注 0 条）**。因此本项目与课程论文**不报告任何人工偏好比例或显著性结论**，人工评价是当前明确未完成的工作与局限；`human-eval summarize` 在无标注时会如实返回 `no_annotations`。补充真实标注后重新运行 `human-eval summarize` 与 `figures` 即可生成汇总表与图 6。

---

## 四、目录结构

```text
pamoja-rag/
├─ src/pamoja_rag/            # 核心 Python 包
│   ├─ retrieval.py           # BM25、z-score、RRF 与行内归一化
│   ├─ embedder.py            # ONNX 多语言 E5 编码器（CPU）与内容寻址嵌入缓存
│   ├─ calibration.py         # 对角度量校准、融合校准、ListwiseRanker、MarginPlattCalibrator
│   ├─ graph.py               # 段落证据图（TF-IDF/实体/稠密边权，top-8 邻居）
│   ├─ search.py              # 加权 A* 与 PUCT-MCTS 路径搜索及路径先验聚合
│   ├─ reader.py              # 34 维特征候选生成与校准式抽取读者
│   ├─ pipeline.py            # BenchmarkData、BenchmarkPipeline（fit / predict）
│   ├─ metrics.py             # 检索/问答指标、配对自助法、ECE/Brier、汇总与对比
│   ├─ experiments.py         # 主实验、消融、K 敏感性、可靠性、人工样本构建
│   ├─ human_eval.py          # 盲评样本构建、Flask 标注界面与汇总
│   ├─ figures.py             # 论文插图（fig0–fig6）
│   ├─ data.py / text.py      # 原始数据下载/预处理/清洗/去重与文本工具
│   └─ config.py / cli.py     # 路径与默认参数、命令行入口
├─ scripts/
│   ├─ download_models.py     # 下载 model_O4.onnx 及分词器（约 235 MB）
│   ├─ fetch_wiki_distractors.py  # 抓取 1000 篇英文维基干扰段落（可复现数据构建）
│   ├─ run_experiments.py / make_figures.py  # CLI 便捷包装
│   └─ build_paper.py         # 由 results/ 与 data/processed/ 生成课程论文 DOCX
├─ tests/test_core.py         # 单元测试（unittest）
├─ data/raw/                  # 原始数据（TyDiQA-GoldP、AfriQA、维基干扰段落）
├─ data/processed/            # 预处理后的语料/校准集/测试集 JSONL 与 stats.json
├─ models/                    # ONNX 模型（.gitignore 忽略，由 download_models.py 获取）
├─ results/                   # main_results.json、comparisons.json、k_sensitivity.json、
│                             # reliability.json、各基准逐题记录与 human_eval/
├─ paper/                     # 课程论文 DOCX 与 figures/ 插图
├─ requirements.txt / pyproject.toml / README.md
```

---

## 五、复现命令

以下命令均在仓库根目录执行（Python ≥ 3.11，CPU 即可；Windows 可用 Git Bash，CMD/PowerShell 注意设置 `PYTHONPATH` 的写法）。

```bash
# 0) 安装依赖
pip install -r requirements.txt          # 或 pip install -e .

# 1) 下载确定性 ONNX 模型（约 235 MB -> models/multilingual-e5-small/）
python scripts/download_models.py

# 2) 数据准备（仓库已自带 data/raw 与 data/processed，可跳过；如需从原始数据重建划分）
python scripts/fetch_wiki_distractors.py  # 可选：仅当 data/raw/wiki/en_random_distractors_1000.json 缺失时
export PYTHONPATH=src                     # Windows CMD: set PYTHONPATH=src；PowerShell: $env:PYTHONPATH="src"
python -m pamoja_rag.cli prepare

# 3) 运行实验（两基准 × 12 配置主实验/消融 + K 敏感性 + 置信度可靠性）
python -m pamoja_rag.cli experiments --benchmark all --suite all
#   也可分套件运行：--suite main / k / reliability；加 --force 忽略已有结果重跑
#   单配置推理示例：
python -m pamoja_rag.cli run --benchmark tydi_sw --config pamoja_full --split test
python -m pamoja_rag.cli list-configs     # 列出全部主实验配置 ID

# 4) 生成论文插图（fig1–fig5；存在真实人工标注后生成 fig6）
python -m pamoja_rag.cli figures

# 5) 人工盲评（盲评样本已生成；标注步骤需由人工完成）
python -m pamoja_rag.cli human-eval make        # 由测试记录生成 24 条匿名 A/B 样本
python -m pamoja_rag.cli human-eval serve       # 打开 http://127.0.0.1:5057/ 完成盲评
python -m pamoja_rag.cli human-eval summarize   # 汇总；无标注时返回 no_annotations

# 6) 单元测试与论文构建
python -m unittest discover -s tests -v
python scripts/build_paper.py                   # 生成 paper/PamojaRAG_课程论文_黄思桦.docx
```

> 提示：`models/` 与 `artifacts/cache/` 被 `.gitignore` 忽略；首次运行会重新计算嵌入（TyDiQA-SW 全量嵌入约需数分钟），随后主实验、K 敏感性与可靠性实验复用本地缓存。

---

## 六、说明与限制

1. **人工评价未完成**：已准备盲评样本与工具，但未获得独立标注者的真实评分，故不报告人工偏好结论。
2. **抽取式读者**：只返回证据段落中的连续片段，无法生成自然语言回答；AfriQA-SW 的 EM/F1 以英文枢轴答案为金标准。
3. **统计检验**：逐指标配对自助法检验，未做多重比较校正，p 值应视为探索性证据；K 敏感性与分题型结论受样本量限制。
4. **路径搜索的收益依赖基准**：A*/MCTS 仅在 TyDiQA-SW 的 R@5/MRR/NDCG 上显著，对答案 F1 与 AfriQA-SW 无显著提升；仅 A* 与 A*+MCTS 几乎等价。
5. **校准置信度的区分度有限**：Platt 校准后概率高度集中于基础正确率附近（读者整体答对率仅约 17%–18%），ECE/Brier 的改善主要源于纠正未校准分数的过度自信；AfriQA-SW 留出集仅 5 个正例，Platt 拟合不稳定。K=32 也并非 F1 的全局最优（见 3.3 节），敏感性结果仅作趋势参考，主实验未据测试集反向挑 K。
6. **数据来源**：TyDiQA-GoldP（Swahili）、AfriQA（Swahili）与英文维基百科随机条目摘要，仅用于课程学术研究；预处理脚本与划分统计见 `data.py` 与 `data/processed/stats.json`。
