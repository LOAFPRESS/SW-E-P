# 一条命令复现全部数字

按提案验收默认入口时，安装依赖并把附录解压到仓库旁，执行 `python run.py`。运行结束会打印新的完成目录。打开其中的 `data-evaluation/scored-annotations.csv` 可查看 150 条人工标签与保存的 DeepSeek v2.1 预测，`data-evaluation/table-vii.csv` 列出两组四项评估，`ml-analysis/` 提供两套重训模型的 SHAP 图。该模式可以离线运行。显式指定 `annotate` 可运行新的标注批次。

`scripts/reproduce_all.py` 把仓库里散在四个地方的数字收进同一个出口，避免写报告时
从五份文档里各抄一行、抄错一个小数点。

从原始附录重建 RQ1–RQ3、对五套归档预测重新打分并重训模型，使用 `python run.py rebuild`。[整合报告与命令](replication-report.md)

## 1. 使用既有标注的复现流程

| 命令 | 做什么 | 花钱 | 用时 |
| --- | --- | --- | --- |
| `run.py reproduce` | 使用已有标注 CSV 和 RQ3 指标，重跑数据校验、标注对比、四条结论核对和标签灵敏度分析 | 0 | 随机器而异 |
| `run.py reproduce --recompute` | 使用已有标注 CSV，重新训练两套随机森林（全量 3,879 条、AI-only 2,990 条），计算 SHAP | 0 | 约 1–3 min |
| `run.py reproduce --rerun-llm` | 运行两套 DeepSeek 标注配置生成 CSV，使用已有 RQ3 指标 | 取决于缓存和 API 用量 | 无缓存约 40 min（历史实测） |

两个开关可独立使用，也可组合使用。`run.py reproduce` 将选项传给 `scripts/reproduce_all.py`。
`--rerun-llm` 需要 `DEEPSEEK_API_KEY`，并遵循两份标注配置中的缓存设置。

### 从 GitHub 克隆后准备文件

先安装 `requirements.txt` 中的依赖。仓库内已有 `data/gold150.jsonl`。将 [Zenodo 附录](https://doi.org/10.5281/zenodo.19562450) 解压到与 `SW-E-P/` 并列的 `AIReviewActionAnalysis(Zenodo)/`。确认附录的 `address_feature_matrix/` 下有这两个文件。

- `_selected_reviews_with_features/reviews_contains_valid_by_LLM_lda_topics_selected.csv`
- `labels/all_reviews_with_LLM_labels.csv`

从 GitHub 克隆仓库并准备好附录后，运行 `python run.py reproduce --recompute` 即可用随仓库发布的两份预测重建报告。只复核表 VII 时，运行 `python scripts/compare_with_paper.py` 即可，这一步仅需仓库内的数据。

| 文件 | 何时需要 |
| --- | --- |
| `artifacts/deepseek-paper/annotations.csv` 和 `artifacts/deepseek-v21/annotations.csv` | 可选。每个版本优先使用本地完整标注，缺失时读取 `data/predictions/` 下相应版本的历史标签 |
| `artifacts/rq3/all_reviews/rq3_metrics.json` 和 `artifacts/rq3/ai_only/rq3_metrics.json` | 复用已有 RQ3 指标时。缺失时可用 `--recompute` 本地重训 |
| `artifacts/rq3/all_reviews/rq3_feature_importance.csv` | 可选。标签灵敏度分析用它加入与历史全量模型的排名对照 |

如需重新调用模型生成标注，显式添加 `--rerun-llm`。入口会在开始运行前列出所缺的文件。仅需检查安装和数据加载时，可以运行 `python run.py validate-data -c config/config.gold150.yaml`。

## 2. 产物

`artifacts/reproduction/`（已被 `.gitignore` 忽略，随时可重生）：

| 文件 | 内容 |
| --- | --- |
| `report.md` | 可直接粘进报告的 Markdown：输入哈希、RQ2 四视角对照、分来源表、RQ3 指标与 SHAP 前十、四条结论的分组采纳率、标签灵敏度 |
| `manifest.json` | 报告版本、Python 与包版本、gold、特征矩阵、RQ3 标签以及实际使用的两份标注文件的路径和 SHA-256 |
| `rq2-paper.json` | 两份预测按表 VII 重算的逐来源指标、混淆矩阵、来源等权平均和样本覆盖情况 |
| `rq2-ab.json` | `compare_runs.py` 的完整输出（两 run 的逐视角指标、一致率、标签转移表） |
| `conclusions.json` | 四条结论的原始计数 |
| `label-sensitivity.json` | 两套标签的一致率与 κ、两次 RF 指标、SHAP 名次移动 |

`report.md` 的表 VII 按文件级、代码块级和人工评论分别算分，再对三种来源等权平均。第二阶段只评估人工和模型均判为有效建议的评论，因此两个版本的分母可以不同。随后单列表格保留了小组诊断用的合并样本指标。

## 3. 它复现了哪些结论

| 出处 | 数字 | 在哪一节 |
| --- | --- | --- |
| 论文 Table VII | 四个视角的 accuracy / macro-F1（v2、v2.1、论文三列） | `report.md` §RQ2 |
| 论文 Table XI / XII | 随机森林 3,879 条 与 2,990 条 AI-only 的两个指标 | §RQ3 |
| 论文 Table XI 的 SHAP 排序 | 全体与 AI-only 的 mean\|SHAP\| 前十 | §RQ3 |
| 论文 Table XIII–XVI | 触发方式、代码片段、评论长度、粒度的采纳率（全体与 AI-only 两套） | §RQ3 四条结论 |
| `docs/rq3-label-sensitivity.md` | 换标签后的一致率 92.7 %、κ 0.835、两次 RF 指标、SHAP 名次移动 3.78 | §RQ3 标签灵敏度 |
| `docs/rq2-results.md` | 两个 prompt 的一致性 130/150 = 86.7 %、其中 13 条 Stage-1 改变 | §RQ2 |

## 4. 已知的边界

- 默认模式读取 `artifacts/rq3/*/rq3_metrics.json`。需要用当前数据重训时，加 `--recompute`。
  重训结果写入 `artifacts/reproduction/rq3-all/` 和 `artifacts/reproduction/rq3-ai/`。RF 和 SHAP 使用固定随机种子，复核时应对照依赖版本。
- **`--rerun-llm` 不可能逐位复现**：模型服务端的浮点累加与批次调度不受我们控制
  （DEV-04 只跑单次而非论文的五次，DEV-09 换成了 DeepSeek flash）。同配置重跑会出现
  少量标签翻转，这正是 `--repeat` 存在的理由。
- `report.md` 的论文参照值来自表 VII。整体均值保存在 `src/swep/paper_evaluation.py`，分来源六分类参照值保存在 `scripts/compare_with_paper.py`。成员 A 的重建命令可独立复算论文归档的五次预测。
- **四个结论的 AI-only 视图没有 human 行**：Human 本来就被过滤掉了；两个视图里
  file-level / hunk-level 的计数之所以在过滤后不变，是因为 Human 不属于这两类。

## 5. 加一步新分析时

1. 让新步骤写一个 JSON 到 `artifacts/`（不要只 print）；
2. 在 `scripts/reproduce_all.py` 里加一个 `step_*()`，只读那个 JSON；
3. 在 `markdown()` 里加一节，并给 `tests/test_reproduce.py` 的 `_payload()` 补上对应键——
   那三个测试的作用就是防止某个键的形状变化把整份报告打崩。

