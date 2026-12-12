# SW-E-P（Software Engineering Project）

> 软件工程项目 · 小组编号：8
> 项目网站：https://github.com/LOAFPRESS/SW-E-P
>
> ![tests](https://github.com/LOAFPRESS/SW-E-P/actions/workflows/tests.yml/badge.svg)
> 推送到 `main` 或提交 PR 时，在 Python 3.8 / 3.10 / 3.11 上运行离线测试（`.github/workflows/tests.yml`）。

## 项目简介

复现一篇 TSE 2026 论文《Does AI Code Review Lead to Code Changes? A Case Study of GitHub Actions》中的 LLM 辅助实证分析框架：重建两阶段 LLM 标注流水线（评论分类 + 采纳判断），并用随机森林（Random Forest）+ SHAP 做可解释性分析。复用公开的 Zenodo 数据集与原始 prompt，无需重新采集数据。

## 第二次课堂汇报

[英文 PPT（含中文备注）](docs/final/Group8-Pre2-EN.pptx) · [分人中文讲稿与演示操作](docs/final/Group8-Pre2-Script-ZH.docx)

全程预计 17 分 10 秒。尹捷睿讲系统设计和数据校验，刘思懿演示两阶段标注、测试与隐私决策，杨弋驰讲模型结果、职业责任和知识产权。第 9 页使用 12 条合成评论和本地模拟客户端，演示命令在讲稿首页。

## 从 Zenodo 附录重建两项分工

英文项目答辩共 18 页，建议三人合讲 18 分 20 秒。内容从提案和需求设计讲到数据重建、两阶段标注、提示词实验、随机森林与 SHAP、工程验收和研究局限。每页附中文演讲者备注，独立讲稿给出逐页时间、换人节点及 15 分钟精简讲法。[中文总结报告](docs/final/Group8-Final-Report-ZH.docx) · [英文汇报 PPT](docs/final/Group8-Final-Review-EN.pptx) · [逐页中文讲稿](docs/final/Group8-Presenter-Script-ZH.docx)

准备好相邻的 Zenodo 附录和 Python 依赖后，直接运行 `python run.py`。默认命令用随仓库保存的 v2.1 预测重建评估和两套模型，在新的完成目录内输出 `data-evaluation/scored-annotations.csv`、`data-evaluation/table-vii.csv` 和 `ml-analysis/` 下的 SHAP 图。在线生成新预测使用 `python run.py annotate`。小组需求分析总稿、答辩 PPT 和中文讲稿见 [Task 3 交付目录](docs/task3)。

[英文实验报告](docs/replication-report.md) · [六页英文结果汇报](docs/group8-replication-briefing.pptx) · [尹捷睿分工：数据与评估](docs/member-a-data-evaluation.md) · [杨弋驰分工：建模与解释](docs/member-c-ml-analysis.md)

安装 `requirements.txt` 的依赖后，在仓库根目录运行下列命令。默认读取相邻的 Zenodo 解压目录，重新生成结果的过程可离线运行。

```powershell
python run.py rebuild --zenodo-root "../AIReviewActionAnalysis(Zenodo)"
```

命令会在 `artifacts/rebuild/` 中打印本次完成目录。目录内含重建的 gold、逐来源评估、全量采纳统计、两套模型的五折结果及 SHAP 图。如需复核某次本地标注，可追加 `--annotations artifacts/deepseek-v21/annotations.csv`。

## 团队成员

| 姓名 | 角色 | 模块 | 强项 |
|------|------|------|------|
| 尹捷睿 | 组长 | 数据与评估 | Python 数据处理、清洗、指标计算、单元测试、集成与进度协调 |
| 刘思懿 | 成员 | LLM 标注流水线 | LLM API 集成、prompt 工程、批量推理脚本、调试 |
| 杨弋驰 | 成员 | ML 可解释性 | 机器学习建模、SHAP 分析、数据可视化、报告撰写 |

## 功能特性

- 加载并校验评论数据集（评论文本、代码 diff/hunk、触发方式、工具类型、标签）
- 自动将评论分类为 None / General / Valid（Stage-1）
- 为 Valid 评论提取可执行的问题清单
- 判断采纳状态（Uncertain / Unaddressed / Partially-Addressed / Fully-Addressed，Stage-2）
- 按预定义 schema 导出标注结果 CSV
- 训练随机森林模型并输出 Overall Accuracy 与 Macro-F1
- 生成 SHAP 特征重要性及方向性可视化
- 通过 `python run.py` 一条命令端到端运行全流程

## 目录结构

```
SW-E-P/
├── README.md                      # 项目介绍（本文件）
├── proposal.md                    # 项目提案（Task1，Markdown 版）
├── Task1-Project Proposal-Final.docx  # 项目提案（Word 版，含格式模板）
├── run.py                         # 唯一入口（annotate / validate-data / rq3 / reproduce）
├── requirements.txt               # 运行依赖（标注流水线 + RQ3 建模）
├── config/
│   ├── config.yaml                # 默认配置（mock provider，离线可跑）
│   ├── config.gold150.yaml        # 真实 150 条 gold 的 mock 冒烟
│   ├── config.deepseek.yaml       # 真实标注：deepseek-flash（Stage-1 不思考 / Stage-2 思考）
│   ├── config.qwen.yaml           # 真实标注：qwen-plus + qwen-max
│   └── config.openai.yaml         # OpenAI 对照实验（limit: 5）
├── prompts/
│   ├── stage1_v2_original.md      # 论文附录原版 Stage-1（当前主用，format: text）
│   ├── stage2_v2_original.md      # 论文附录原版 Stage-2
│   ├── stage1.md / stage2.md      # 早期重建版（JSON 契约，mock 演示用）
│   └── CHANGELOG.md               # prompt 版本与来源对照（DOM-1.2）
├── src/swep/                      # 两阶段标注流水线源码
│   ├── cli.py  config.py  pipeline.py  schema.py  metrics.py  export.py  providers.py
│   ├── features.py  rf.py  explain.py  rq3.py  # RQ3：特征矩阵 / 5 折 RF / SHAP / 编排
│   ├── data/loader.py             # 多格式读取 + column_map 列名适配
│   ├── data/zenodo.py             # Zenodo 附录 → 150 条 gold + provenance
│   ├── prompts/builder.py         # 模板渲染、上下文截断、版本指纹
│   └── llm/                       # mock / OpenAI 兼容客户端、解析、重试、缓存、计价
├── scripts/
│   ├── build_gold_dataset.py      # 从本机 Zenodo 目录重建 data/gold150.jsonl
│   ├── reproduce_all.py           # 一条命令复现报告里的全部数字
│   ├── run_rq3.py                 # RQ3 入口：分层 5 折 RF + SHAP（--ai-only 对照）
├── data/
│   ├── README.md                  # 数据来源、构建规则、字段契约、别名表
│   ├── gold150.jsonl              # 150 条真实 gold（+ .provenance.json）
│   └── samples/sample_comments.jsonl  # 12 条合成样例（synthetic: true）
├── tests/                         # 离线 pytest 用例
├── docs/
│   ├── annotation-pipeline.md     # 标注模块设计说明（架构/配置/用法/产物）
│   ├── annotation-csv-schema.md   # annotations.csv 21 列数据契约
│   ├── rq3-rf-shap.md             # RQ3 复现协议、结果对照与交接说明
│   ├── reproduction.md            # reproduce_all.py 的三种模式与产物
│   └── paper-deviations.md        # 与论文的偏差登记（DEV-01 ~ DEV-13）
└── artifacts/                     # 运行产物（gitignore，可重建）
```

## 标注模块（刘思懿）· W3–W4 里程碑

两阶段 LLM 标注流水线已可运行，三种方式任选：

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt

# A) 离线演示（12 条合成样例，无需 key）
.\.venv\Scripts\python.exe run.py annotate -c config/config.yaml --write-report

# B) 真实 150 条 gold + mock（验证管线能吞下真实数据）
.\.venv\Scripts\python.exe scripts\build_gold_dataset.py
.\.venv\Scripts\python.exe run.py annotate -c config/config.gold150.yaml --no-cache --write-report

# C) 真实模型（DeepSeek，论文原版 prompt）
#    key 只留在你的终端环境里，不要贴进对话或写进仓库
setx DEEPSEEK_API_KEY "sk-..."     # 执行一次后重开终端；或当前会话 $env:DEEPSEEK_API_KEY = "sk-..."
.\.venv\Scripts\python.exe run.py annotate -c config/config.deepseek.yaml --limit 3 --dry-run   # 先看成本
.\.venv\Scripts\python.exe run.py annotate -c config/config.deepseek.yaml --limit 3 --no-cache  # 3 条试跑
.\.venv\Scripts\python.exe run.py annotate -c config/config.deepseek.yaml --write-report       # 150 条正式跑

.\.venv\Scripts\python.exe -m pytest tests -q
```

`config/config.deepseek.yaml` 用的是 DeepSeek 2026-11 的模型名：`deepseek-flash`
（Stage-1 关闭思考 `reasoning_effort: none`，Stage-2 打开思考 `high`）；想用更强的
`deepseek-v4-pro` 只改 `stage2_model` 并相应提高 `llm.budget.max_usd`。

Qwen 只需换 `-c config/config.qwen.yaml` 并设 `DASHSCOPE_API_KEY`；OpenAI 对照用 `config/config.openai.yaml`。
稳定性实验：加 `--repeat 5`（自动禁用缓存，输出运行间一致率与逐次分布）。
prompt 迭代：`config/config.deepseek-v21.yaml` 用 `prompts/stage1_v2_1_guidance.md`
（在附录原文上补四条消歧规则），结果与 v2 的 A/B 对照见 `docs/rq2-results.md`。

产物在 `artifacts/`：`annotations.csv`（21 列固定 schema）、`summary.json`（含分来源指标
`evaluation.per_source`、`--repeat>1` 时的 `stability`）、`run_report.md`、
`requests.jsonl`（逐次调用的 token/费用审计）、`run.log`、`cache.sqlite3`（断点续跑）。

- 模块设计、配置项、CLI 与退出码：[docs/annotation-pipeline.md](docs/annotation-pipeline.md)
- CSV 列字典与标签定义（给组长/杨弋驰的接口）：[docs/annotation-csv-schema.md](docs/annotation-csv-schema.md)
- 与论文的偏差（模型替代、`describe_code_change` 重建、gold 口径待核等）：[docs/paper-deviations.md](docs/paper-deviations.md)
- 数据来源与列名映射：[data/README.md](data/README.md)

**下一步**：`--repeat 5` 补运行间一致性（DEV-04）→ v2.1 规则做 held-out 复核（DEV-13）
→ 与组长对齐 DEV-10 的 RQ3 标签口径。

### 真实跑批结果（2026-11-05 / 11-09，已完成）

两次运行都在 150 条 gold 上零失败跑完（v2 `config.deepseek.yaml`：262 次调用、$0.2401、15 分钟；
v2.1 `config.deepseek-v21.yaml`：265 次调用、$0.2962、21 分钟）。与论文 Table VII 对照：

| 指标（准确率 / Macro-F1） | DeepSeek v2 | DeepSeek v2.1 | 论文 Table VII |
| --- | --- | --- | --- |
| 第一阶段，有效建议 / 其他 | 90.7% / 86.4% | 94.0% / 90.7% | 94.5% / 90.8% |
| 第二阶段，双方均判有效时的采纳二分类 | 91.2% / 89.0% | 90.7% / 89.5% | 91.8% / 88.5% |
| 最终六类 | 78.0% / 67.2% | 81.3% / 68.6% | 86.1% / 74.6% |
| 全部样本，采纳 / 其他 | 91.3% / 89.6% | 91.3% / 89.9% | 91.5% / 89.8% |

每种来源先独立计算，再对三种来源取等权平均。DeepSeek 各跑一次，论文汇总五次。两份提示词的六分类准确率相差 3.3 个百分点，v2.1 在这批样本上调过规则。[按来源评估](docs/member-a-data-evaluation.md) · [两份提示词的错误分析](docs/rq2-results.md)

安装依赖后，在仓库根目录运行 `python scripts/compare_with_paper.py` 即可离线重算上表和各来源的六分类结果。命令读取仓库随附的两份历史预测和 150 条人工标签。

## RQ3 模块（特征 + 随机森林 + SHAP）· W5–W6

用附录给的同一份特征矩阵（3879 条 LLM 判 Valid 的评论 × 33 列）与标签，复现论文的
分层 5 折随机森林与 SHAP 解释，**不需要重建特征、不需要 API key**：

```powershell
# 主实验：3879 条，保留 Human（36 个特征）
.\.venv\Scripts\python.exe run.py rq3 --output artifacts\rq3\all_reviews

# 对照实验：去掉 Human 的 2990 条（33 个特征）
.\.venv\Scripts\python.exe run.py rq3 --ai-only --output artifacts\rq3\ai_only

# 论文四条实践结论在本数据上的采纳率（供报告"复现原结论"一节）
.\.venv\Scripts\python.exe scripts\rq3_conclusions.py --json artifacts\rq3\conclusions.json
```

`scripts/run_rq3.py` 仍是可用的薄封装（参数相同），但推荐用 `run.py rq3`，
这样整个项目只有一个入口（URS REQ-1.13）。

复现结果与论文对照：

| 变体 | 样本 | 本项目 Accuracy / Macro-F1 | 论文 | 差 |
| --- | --- | --- | --- | --- |
| 主实验 | 3879 | **0.8876 / 0.8484** | 0.886 / 0.846 | +0.16 pp / +0.0024 |
| AI-only | 2990 | **0.9187 / 0.6553** | 0.917 / 0.647 | +0.17 pp / +0.008 |

产物：`rq3_metrics.json`、`rq3_feature_importance.csv`（含 rank）、`rq3_group_importance.csv`、
`rq3_shap_summary.png`、`rq3_shap_bar.png`、`rq3_report.md`（五折表 + SHAP Top-15 + 缺失列清单）。

- 协议逐条对齐、SHAP 结果表、交接给杨弋驰的说明：[docs/rq3-rf-shap.md](docs/rq3-rf-shap.md)
- 论文四条实践结论的逐条核对：[docs/rq3-conclusions.md](docs/rq3-conclusions.md)
- **换成我们自己的标签，RF 与 SHAP 还稳吗**：[docs/rq3-label-sensitivity.md](docs/rq3-label-sensitivity.md)
  （110 条重叠样本：标签一致率 92.7%、κ 0.835、SHAP 排序平均移动 3.78 位）
- Table X 的 36 个入模特征和标签来源见 [DEV-11 / DEV-12](docs/paper-deviations.md)。

## 一键复现（W7–W8 集成）

复现入口汇总 RQ2 与 RQ3 的结果。首次克隆后，按复现说明准备 Zenodo 附录，再用 `--recompute` 重训 RQ3。两套历史标注已随仓库发布。[复现说明](docs/reproduction.md)

```powershell
.\.venv\Scripts\python.exe run.py reproduce              # 复用已有标注和 RQ3 指标，无 API 调用
.\.venv\Scripts\python.exe run.py reproduce --recompute  # 再重训 RF + SHAP，1–3 min
```

产物包括 `artifacts/reproduction/report.md`、逐来源表 VII 指标 `rq2-paper.json`，以及记录 Git 提交、包版本和输入哈希的 `manifest.json`。三种模式、覆盖哪些表、已知边界见
[docs/reproduction.md](docs/reproduction.md)。

## 项目进度与交接

计划书 8 周任务、仓库里实际有的东西、还空着的活：**[docs/project-status.md](docs/project-status.md)**。
W7–W8 的集成结果、论文对照和外部效度讨论已收入[实验报告](docs/replication-report.md)。

## 有效性威胁

写报告最后一节时直接引 **[docs/threats-to-validity.md](docs/threats-to-validity.md)**：
19 条威胁（T-01…T-19）分四类，每条都带我们手上的证据、已经做的处理、以及"报告里该怎么写 /
不要声称什么"。和 `docs/paper-deviations.md` 的分工是：偏差记"我们和论文哪里不同"，
威胁记"这些不同会让结论错在哪里"。

## 数据来源与引用（Data availability）

语料、150 条人工标注、RQ3 特征矩阵与标签、原版 prompt 和论文的研究脚本来自 Zenodo 附录。
Git 仓库提供派生的 `data/gold150.jsonl`、复现代码和结果说明。实际跑批的标注 CSV 和指标保存在本地 `artifacts/`。

原始数据：Sun K., Kuang H., Zhou X., Zhang H., Ma X., Rong G., Baltes S., Treude C.
*Replication package for "Does AI Code Review Lead to Code Changes? A Case Study of
GitHub Actions"*. Zenodo, 2026. <https://doi.org/10.5281/zenodo.19562450>

报告里可直接用的三句：

> The replication package of the original study was used as the sole data source; no new
> data were collected. The corpus, the 150 human-labelled comments, the feature matrix and
> the original prompts are distributed with the paper's Zenodo appendix
> (DOI 10.5281/zenodo.19562450). All numbers in this report were produced from that package
> by the code in this repository.

两点注意：

- 附录 README 自己写明示例评论取自 `PathfinderHonorManagerUI`、`AlarmClock`、`aeon_mecha`
  等公开仓库的 PR —— 引用时**引 Zenodo DOI**，不要直接再分发 254 MB 原始 CSV
  （`.gitignore` 已排除 `data/raw/`），也不要把 GitHub 上的评论当成本项目的数据。
- 附录包本身没有附 license 文件（只在 Zenodo 记录页声明），所以仓库里只放派生结果，
  不放原始数据副本。



