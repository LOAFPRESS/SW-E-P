# When are AI code review comments addressed?

**Group 8 · Software Engineering · Replication report · 5 December 2026**

In the released study data, 274 of 4,486 AI comments (6.1%) and 699 of 1,166 human comments (59.95%) were judged partially or fully addressed. There was substantial variation even among AI tools. The two hunk-level tools together had an addressing rate of 16.8%, compared with 3.5% for the two file-level tools. These are observations from the study's merged pull requests. The archived judgments identify a subsequent change consistent with a suggestion; they cannot establish what motivated the developer.

## Material and responsibilities

The project reproduces Sun and colleagues’ empirical study using its released GitHub Actions data. The data/evaluation role assigned to Yin Jierui (尹捷睿) covers the adoption census, reconstruction of human labels, evaluation, and integration. The modelling role assigned to Yang Yichi (杨弋驰) covers feature construction, the random forests, SHAP, and interpretation. The group’s earlier two-stage annotation pipeline supplies the optional DeepSeek comparison. The role descriptions follow the project proposal. [Project proposal](../proposal.md) · [Original study](https://doi.org/10.1109/TSE.2026.3688237) · [Replication package](https://doi.org/10.5281/zenodo.19562450)

## RQ1. How were the actions adopted?

We counted repository declarations for all 16 actions, matched them to the archive’s mature-repository configuration records, and counted distinct PRs and comments in the published activity maps. The maturity rule in the paper is at least 50 PRs. For configuration, we counted each mature repository once if it set any of the nine optional parameter categories.

| Measure | Rebuilt count | Interpretation |
| --- | ---: | --- |
| Repositories declaring an action | 718 | Starting population for adoption |
| Mature repositories | 178 | Population for the configuration analysis |
| Mature repositories with observed comments | 112 | 66 had a declaration and no recorded activity |
| PRs with recorded activity | 3,002 | 22,326 action comments across these PRs |
| Mature repositories using an optional setting | 147 | 82.6% of 178 |

The four most active actions generated 22,074 of the 22,326 comments (98.9%). The overall counts reproduce Table IV. The concentration explains why the addressing analysis below focuses on four tools. [Data and evaluation methods](member-a-data-evaluation.md)

## RQ2. How often were suggestions addressed?

We joined the released input comments, Stage-1 validity decisions and final resolutions by comment URL. The rebuild checks unique identifiers, full coverage and agreement of the two stages on validity. Each row contributes once to its tool’s denominator. Partially and fully addressed comments both count as addressed.

| Source | Addressed | All comments | Addressed rate |
| --- | ---: | ---: | ---: |
| anc95/ChatGPT-CodeReview (file) | 119 | 2,831 | 4.2% |
| mattzcarey/code-review-gpt (file) | 7 | 773 | 0.9% |
| coderabbitai/ai-pr-reviewer (hunk) | 137 | 713 | 19.2% |
| aidar-freeed/ai-codereviewer (hunk) | 11 | 169 | 6.5% |
| Human | 699 | 1,166 | 59.95% |
| **All sources** | **973** | **5,652** | **17.2%** |

Across all six outcomes there were 756 comments without a suggestion, 941 general comments, 76 valid suggestions with uncertain status, 2,906 valid unaddressed suggestions, 188 partially addressed and 785 fully addressed. The four tool rates reproduce Table IX. For human reviews, the table reports 60.0%, and the released counts give 699/1,166. These counts use the authors’ released model decisions. [Machine-readable counts and input hashes](results/rq2-adoption.json)

### How reliable was the annotation?

We independently rebuilt the 150-comment gold set from three sample files and three adjudicated human-label files. Each source contributes 50 comments. We rescored five archived prediction sets from the paper’s GPT-4.1/o3-mini configuration. For each run we computed scores within each source, then averaged across sources and runs. The Stage-2 comparison includes only comments both annotators classified as valid. The historical DeepSeek v2.1 run meets that condition on 113 comments. Each cell below gives accuracy and Macro-F1.

| Evaluation | Archived predictions, five runs | Paper, Table VII | Project DeepSeek v2.1, one run |
| --- | ---: | ---: | ---: |
| Validity, binary | 94.5% / 90.8% | 94.5% / 90.8% | 94.0% / 90.7% |
| Addressing, conditional on validity | 91.8% / 88.5% | 91.8% / 88.5% | 90.7% / 89.5% |
| Final outcome, six classes | 86.1% / 74.6% | 86.1% / 74.6% | 81.3% / 68.6% |
| Addressed, all 150 comments | 91.5% / 89.8% | 91.5% / 89.8% | 91.3% / 89.9% |

All eight archived scores match the published rounding. The DeepSeek run comes close on the binary outcome, while the six-class Macro-F1 falls 6.0 percentage points below the paper. The previously reported 80.1% six-class Macro-F1 pools all 150 comments. Averaging the three source-level Macro-F1 values gives the comparable 68.6%. The four v2.1 prompt adjustments were developed on these same cases, so this evaluation cannot estimate their benefit on unseen comments. [Annotation experiment and error analysis](rq2-results.md)

## RQ3. What predicts addressing?

Of 3,955 valid suggestions, 76 had uncertain addressing status. We retained the 3,879 definitive cases, rebuilt their binary labels from Stage-2 resolutions, joined the upstream feature table and the six published LDA topic probabilities, and constructed the Table X feature groups. We fitted a fresh random forest for each fold of stratified five-fold cross-validation (seed 42). Each test-fold comment also received a positive-class TreeSHAP explanation. The AI-only model uses the same protocol after dropping human reviews and simplifying the source encoding.

| Cohort | Addressed / eligible | Features | Rebuilt accuracy / Macro-F1 | Paper accuracy / Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| All valid, definitive reviews | 973 / 3,879 | 36 | 88.76% / 0.8484 | 88.6% / 0.846 |
| AI-only valid, definitive reviews | 274 / 2,990 | 33 | 91.87% / 0.6553 | 91.7% / 0.647 |

Only 9.2% of eligible AI reviews were addressed. Predicting “unaddressed” for every AI review would already yield 90.8% accuracy, which makes the Macro-F1 essential to interpretation. In the full model, human authorship ranked first by mean absolute SHAP (0.0422). Its feature values had a Pearson correlation of +0.988 with their SHAP contributions. In the AI-only model, prior commits by the code author ranked first (0.0215, correlation −0.675). Four observations put these rankings in context.

- **Code content.** Among eligible AI comments, 96 of 417 above a 0.52 code-to-text ratio were addressed (23.0%), compared with 27 of 642 with no code (4.2%). The AI-only correlation for code-to-text ratio was +0.779.
- **Trigger and granularity.** Manual triggers had 15/104 addressed versus 259/2,886 for automatic triggers. Hunk-level AI reviews had 148/689 addressed versus 126/2,301 for file-level reviews. These conditional rates use the RQ3 denominator.
- **Length.** The shortest group (up to 120 characters) had 413/605 addressed in the mixed cohort and 7/84 among AI comments. Inside the AI cohort the longest group had 200/2,142 addressed. A general advantage for shorter AI comments is unsupported by those counts.
- **Prior experience.** Among AI comments on changes by authors with at most 30 prior commits, 35/218 were addressed. The corresponding count for authors with more than 1,013 prior commits was 24/728. This association concerns the author of the reviewed change.

The figure shows the largest contributions in each cohort and the sign of the feature–SHAP correlation. The beeswarm plots and fold metrics are in the [modelling report](member-c-ml-analysis.md).

![SHAP importance and direction in the full and AI-only review cohorts](results/member-c/shap-comparison.png)

## Validity and reproducibility

The gold sample deliberately emphasizes files with subsequent changes. Its 71 addressed comments out of 150 cannot estimate prevalence in the 5,652-comment corpus. The validation sample, five archived model runs, and single local DeepSeek run answer different questions about annotation reliability. We did not commission new human judgments. Reconstructing the published metrics tests the evaluation code and data alignment.

The model uses released labels and upstream feature measurements, including published topic probabilities. Topic fitting and feature selection occurred before these cross-validation folds. Comments from one repository or PR can also appear in different folds. The reported scores therefore describe held-out comments in this corpus. New-repository or future-period performance requires a separate grouped or temporal evaluation. Generalization is further limited by the English-language selection, merged-PR filter and concentration in four GitHub Actions. SHAP describes the fitted predictor; changing a feature in a workflow is a separate intervention.

Run the following command from the repository root after installing the pinned dependencies.

```powershell
python run.py rebuild --zenodo-root "../AIReviewActionAnalysis(Zenodo)"
```

The command prints the completed directory under `artifacts/rebuild/`. It contains the reconstructed gold and per-run metrics in `data-evaluation/`, Table IX counts and input hashes in `rq2-adoption.json`, and the two retrained models’ metrics, SHAP arrays and figures in `ml-analysis/`. To reproduce the optional project comparison, add `--annotations artifacts/deepseek-v21/annotations.csv` using the historical project CSV. The standard run uses only the public release and makes no LLM calls.
