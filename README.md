# Deep learning for ectopic pregnancy prediction

Sameer Khaliqi · MSc in Artificial Intelligence, Afghan International Islamic University (AIIU) · Deep Learning (M.AI.0207) semester project, December 2026

**Phase 1** trains and tunes five deep learning architectures (MLP, ResNet, DCN-V2, FT-Transformer, TabNet) on a public Brazilian dataset of 2,495 women (212 with ectopic pregnancy) and compares them with logistic regression, gradient boosting and a lookup table. **Phase 2** is simulated on a synthetic Afghan cohort built from the published figures of a Kabul case-control study, because Afghan patient records are not yet available. It tests the models under a change in prevalence, recalibration with few local records, and transfer learning.

## What is in this repository

| Path | What it is |
|---|---|
| [`EP_project_2026-12-13_2246/`](EP_project_2026-12-13_2246/) | The complete project: paper, slides, presenter guide, live demo, research code, data and results. Its own [README](EP_project_2026-12-13_2246/README.md) explains every folder. |
| `ML and DL Concepts Guide - Ectopic Pregnancy Study.docx` | A 97-page, step-by-step guide to every machine learning and deep learning concept used in the study. Each concept has its explanation, code, printed output and diagrams drawn from the study's own data and trained networks. |
| [`ML_DL_concepts_guide_code.ipynb`](ML_DL_concepts_guide_code.ipynb) | The guide's code as one notebook, in the same order as the guide. |

## Main results (Phase 1, 499 held-out test women)

| Model | Test AUROC | 95% CI | AUROC, inconclusive scans | Calibration slope |
|---|---|---|---|---|
| Logistic regression | 0.9925 | 0.9854–0.9979 | 0.909 | 1.16 |
| MLP | 0.9926 | 0.9851–0.9979 | 0.907 | 0.74 |
| DCN-V2 | 0.9876 | 0.9767–0.9956 | 0.917 | 0.70 |
| FT-Transformer | 0.9868 | 0.9718–0.9972 | 0.823 | 0.77 |
| ResNet | 0.9838 | 0.9690–0.9950 | 0.858 | 0.74 |
| TabNet | 0.9837 | 0.9670–0.9947 | 0.890 | 0.76 |

The tuned networks did not beat logistic regression. ResNet and TabNet were significantly worse (paired bootstrap difference wholly below 0). In the Phase 2 simulation, the best possible model (the Bayes oracle) reaches AUROC 0.9982. In the 15%-prevalence scenario, recalibrating the MLP on 500 local records brings its calibration slope to 0.83–1.10 (5th–95th percentile of 20 draws). With 1,200 local women, transfer learning beats training from scratch for every architecture.

## Running the guide's code

The notebook expects the `EP_project_2026-12-13_2246` folder next to it, as in this repository.

- **On your computer:** clone or download this repository, open `ML_DL_concepts_guide_code.ipynb` in Jupyter from the top folder, and run the cells in order.
- **In Colab:** upload `EP_project_2026-12-13_2246.zip` (or this repository's ZIP download) with the Files panel and run the first cell. It unzips the project and installs Graphviz if needed.

It needs numpy, pandas, scipy, scikit-learn, matplotlib, openpyxl and the Graphviz `dot` program. PyTorch is **not** needed: the guide runs the trained networks with NumPy from `results/phase1_models.pt`. All the cells together take under a minute.

To reproduce the research itself (66 minutes on a Colab T4 GPU), run `EP_project_2026-12-13_2246/code/EP_Phase1_Phase2_synthetic.ipynb`, as described in the project README.

## Data

- **Brazilian dataset** (Phase 1): Savaris R. *Diagnosing ectopic pregnancy using the Bayes theorem: a retrospective cohort study* [dataset]. Harvard Dataverse; 2021. doi:10.7910/DVN/HSCPKZ. Released under CC0.
- **Kabul figures** (Phase 2): Atta N, Aram F, Naseri N, Sahak M. *Risk factors for ectopic pregnancy: a multi-center case control study.* Research Square [preprint]; 2021. doi:10.21203/rs.3.rs-136639/v1. No Afghan patient records were used: the synthetic cohorts are generated from the paper's published aggregate figures.

This work is for research and teaching only, not for clinical decisions.
