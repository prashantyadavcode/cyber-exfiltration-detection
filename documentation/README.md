# Cyber Exfiltration Detection — Documentation

This folder contains evaluation documentation for the **11.2M full-scale inference pipeline**.

## Contents

| File | Description |
|------|-------------|
| [FullScale_Evaluation_Report.pdf](FullScale_Evaluation_Report.pdf) | **PDF version** — full report with tables and confusion-matrix screenshots |
| [FullScale_Evaluation_Report.md](FullScale_Evaluation_Report.md) | Markdown source of the report |
| [images/](images/) | Screenshots extracted from the evaluated notebook (ROC/PR/CM plots) |

## Source

Results are taken from:

`final-evaluation-nb/Evaluated_FullScale_Inference_11_2M.ipynb`

## Quick results

- **Corpus size:** 11,201,000 rows
- **Best test Mal-F1:** Tabular-BERT 0.9555
- **Best test Mal-Recall:** Ensemble 98.15%
- **Full corpus ensemble ROC-AUC:** 0.9944
- **Fastest model:** LightGBM (0.0043 ms/sample)

See the full report for detailed tables, confusion matrix screenshots, and pipeline explanation.
