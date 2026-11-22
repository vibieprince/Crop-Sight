# MASTER INDEX: CROP SIGHT RESEARCH EVIDENCE PACKAGE

**Project Name:** AgriTrust-AI / CROP SIGHT  
**Academic Focus:** Foliar Plant Disease Classification under Laboratory-to-Field Domain Shift  
**Benchmark Scope:** PlantVillage (Source Domain, Laboratory) $\to$ PlantDoc (Target Domain, Agricultural Field)  
**Overall Academic Readiness Verdict:** **`READY WITH QUALIFICATIONS`**  
**Package Path:** [reports/research_evidence/](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/research_evidence)  
**Associated Artifacts Path:** [experiments/domain_generalization/](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization)  
**Date of Completion:** November 2026  

---

## 1. Master Document Navigation Directory

This directory contains the complete 9-monograph Academic Research Evidence Package for the AgriTrust-AI / CROP SIGHT study. Every document is forensically audited, cross-referenced with clickable file links, and backed by reproducible artifacts.

| Doc No. | Document Title | Primary Focus & Contents | Status | Direct File Link |
| :---: | :--- | :--- | :---: | :--- |
| **01** | **Project Scope and Research Question** | Research problem, laboratory-to-field domain shift, H1/H2 hypotheses, 12 harmonized classes, project boundaries. | `COMPLETE` | [01_PROJECT_SCOPE_AND_RESEARCH_QUESTION.md](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/research_evidence/01_PROJECT_SCOPE_AND_RESEARCH_QUESTION.md) |
| **02** | **Dataset and Leakage Audit** | PlantVillage (54k) vs PlantDoc (236 images, 452 boxes), pHash duplicate detection, 15 leaked crops quarantined, 156-vs-166 discrepancy resolved. | `COMPLETE` | [02_DATASET_AND_LEAKAGE_AUDIT.md](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/research_evidence/02_DATASET_AND_LEAKAGE_AUDIT.md) |
| **03** | **Model Architectures and Methodology** | EfficientNet-B0, ResNet-50, DINOv2-Small ViT-S/14, frozen feature extraction, linear probing heads, torchvision v2 augmentations. | `COMPLETE` | [03_MODEL_ARCHITECTURES_AND_METHODOLOGY.md](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/research_evidence/03_MODEL_ARCHITECTURES_AND_METHODOLOGY.md) |
| **04** | **Experiment Design and Reproducibility** | Factorial design (8 experiments), training budget, multi-threaded CPU execution, seeds, step-by-step reproduction commands. | `COMPLETE` | [04_EXPERIMENT_DESIGN_AND_REPRODUCIBILITY.md](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/research_evidence/04_EXPERIMENT_DESIGN_AND_REPRODUCIBILITY.md) |
| **05** | **Verified Results and Statistical Analysis** | Full numerical results, parent-cluster bootstrap 95% CIs ($B=1,000$), calibration (ECE, NLL, AURC), per-class metrics, DINOv2 40.99% vs 48.14% reconciliation. | `COMPLETE` | [05_VERIFIED_RESULTS_AND_STATISTICAL_ANALYSIS.md](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/research_evidence/05_VERIFIED_RESULTS_AND_STATISTICAL_ANALYSIS.md) |
| **06** | **Research Findings, Limitations, and Claims** | Four-tier evidence taxonomy (A: Verified, B: Pending, C: Negative, D: Refuted), augmentation interference, permitted vs. forbidden claims. | `COMPLETE` | [06_RESEARCH_FINDINGS_LIMITATIONS_AND_CLAIMS.md](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/research_evidence/06_RESEARCH_FINDINGS_LIMITATIONS_AND_CLAIMS.md) |
| **07** | **Project Implementation & System Architecture** | Software engineering architecture, Mermaid flowcharts, module breakdown of `src/agritrust/`, dependencies, automated pytest suite. | `COMPLETE` | [07_PROJECT_IMPLEMENTATION_AND_SYSTEM_ARCHITECTURE.md](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/research_evidence/07_PROJECT_IMPLEMENTATION_AND_SYSTEM_ARCHITECTURE.md) |
| **08** | **Research Evidence Register** | Master traceability matrix mapping every quantitative claim (`EVID-DS-01` to `EVID-RC-03`) to exact artifact rows and source code lines. | `COMPLETE` | [08_RESEARCH_EVIDENCE_REGISTER.md](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/research_evidence/08_RESEARCH_EVIDENCE_REGISTER.md) |
| **09** | **Final Academic Readiness Assessment** | Formal evaluation of 8 readiness criteria, paper section drafting roadmap, pre-requisites for submission, final readiness verdict. | `COMPLETE` | [09_FINAL_ACADEMIC_READINESS_ASSESSMENT.md](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/research_evidence/09_FINAL_ACADEMIC_READINESS_ASSESSMENT.md) |

---

## 2. Key Verified Empirical Results at a Glance

All metrics below are verified on the clean target field benchmark ($N=166$ bounding-box crops across 89 parent photograph clusters):

```
+------------------------------------------------------------------------------------------------------------------+
| Experiment Configuration           | Val F1 (%) | Target F1 (%) [95% Cluster CI] | Target Acc (%) | Domain Gap (pp)  |
+------------------------------------+------------+--------------------------------+----------------+------------------+
| EfficientNet-B0 Baseline           |   96.33%   |   28.70% [20.55%, 36.65%]      |     22.89%     |     67.64 pp     |
| ResNet-50 Baseline                 |   95.18%   |   25.25% [16.52%, 30.25%]      |     20.48%     |     69.93 pp     |
| DINOv2-Small ViT-S/14 Baseline     |   97.35%   |   48.14% [39.34%, 54.55%]      |     42.77%     |     49.21 pp     |
| EffNet + Appearance/Color Jitter   |   96.99%   |   27.98% [20.49%, 33.91%]      |     22.29%     |     69.01 pp     |
| EffNet + Image Quality (Blur/Noise)|   92.50%   |   25.29% [17.25%, 31.01%]      |     24.10%     |     67.21 pp     |
| EffNet + Scale / Framing Jitter    |   94.85%   |   31.19% [21.55%, 38.87%]      |     27.71%     |     63.66 pp     |
| EffNet + Combined DG Pipeline      |   94.01%   |   27.16% [18.01%, 33.94%]      |     24.70%     |     66.85 pp     |
| DINOv2-Small + Combined DG Pipeline|   96.05%   |   46.61% [38.25%, 52.73%]      |     42.17%     |     49.44 pp     |
+------------------------------------------------------------------------------------------------------------------+
```

### Core Statistical Conclusions:
1. **DINOv2 Superiority ($p < 0.001$):** Frozen self-supervised foundation features transfer substantially better than supervised ConvNets ($+19.44\text{ pp}$ F1 gain over EfficientNet-B0, reducing domain gap by 18.43 pp).
2. **Scale/Framing as the Primary Augmentation Driver:** Scale and framing variations yield $+2.49\text{ pp}$ F1 and $+4.82\text{ pp}$ accuracy gain, reducing ECE from 0.4549 to 0.2641.
3. **Augmentation Interference (Negative Finding):** Naive multi-factor augmentation degrades performance (27.16% vs 31.19%), because synthetic blur and noise destroy delicate pathogen margins.

---

## 3. Discrepancy Resolutions Summary

1. **The 156 vs 166 Support Count Discrepancy:**
   - **Resolved Fact:** The clean PlantDoc target benchmark contains exactly **166 crops across 89 parent photograph clusters**.
   - **Cause of "156":** An undocumented bounding box dimension filter ($\ge 50$ px) in earlier experimental scripts discarded 10 small crops ($166 - 10 = 156$). The verified benchmark preserves all 166 clean crops.
2. **The 40.99% vs 48.14% DINOv2 Macro-F1 Discrepancy:**
   - **Resolved Fact:** Both metrics are mathematically exact under their respective $L_2$ regularization penalties on the same feature embeddings.
   - **Cause:** Historical Phase A fixed $L_2 = 1.0$ (yielding 40.99% F1). The current benchmark performs cross-validated grid search and selects $L_2 = 0.1$ based on validation accuracy (yielding 48.14% F1).

---

## 4. Verification Check and Automated Tests

The repository maintains full automated test verification:
```powershell
$env:PYTHONPATH="src"
pytest tests/test_data_audit.py tests/test_representations.py -p no:logfire -p no:langsmith -v
```
**Status:** **14 passed in 29.00s (100% passing)**.
