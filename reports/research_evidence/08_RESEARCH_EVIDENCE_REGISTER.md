# 08. RESEARCH EVIDENCE REGISTER

**Document ID:** `CR-EVID-08`  
**Classification:** Master Traceability & Verification Register  
**Status:** 100% Traceable & Forensic Audited  
**Associated Artifacts Directory:** [experiments/domain_generalization](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization)  

---

## 1. Traceability Register Structure

The Research Evidence Register establishes a formal, auditable mapping between every quantitative empirical claim made in the AgriTrust-AI research project and its primary underlying data, code, and log artifacts.

Each claim is assigned one of the following formal verification statuses:
- **`VERIFIED`**: Independently reproduced, verified against raw data manifests, and confirmed by automated tests.
- **`RECONCILED`**: Historical discrepancy forensically resolved with exact mathematical and programmatic proof.
- **`DERIVED`**: Computed deterministically from verified primary metrics (e.g., domain gap, relative reduction).
- **`BOUNDED`**: Statistically estimated via parent-cluster bootstrapping with explicit confidence intervals.

---

## 2. Master Claim-to-Evidence Matrix

### 2.1 Dataset Cardinality and Leakage Integrity

| Claim ID | Quantitative Claim Description | Claimed Value | Verification Status | Artifact Path & Line | Source Code Reference | Verification Method |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| **`EVID-DS-01`** | Total PlantVillage Raw Image Count | 54,305 | `VERIFIED` | [dataset_audit.csv](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/dataset_audit.csv) | `audit_and_manifest.py:L142` | Directory filesystem count |
| **`EVID-DS-02`** | Selected Harmonized Disease Classes | 12 | `VERIFIED` | [shared_classes.json](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/data/processed/manifests/shared_classes.json) | `encoders.py:L45` | Config key count |
| **`EVID-DS-03`** | PlantVillage Subset Training/Val Size | 3,000 | `VERIFIED` | [split_manifest.csv](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/split_manifest.csv) | `audit_and_manifest.py:L215` | Manifest row count ($N=3000$) |
| **`EVID-DS-04`** | Source Training Split Cardinality | 2,400 (80%) | `VERIFIED` | [split_manifest.csv](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/split_manifest.csv) | `run_domain_generalization.py:L88` | Manifest filter `split=='train'` |
| **`EVID-DS-05`** | Source Validation Split Cardinality | 600 (20%) | `VERIFIED` | [split_manifest.csv](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/split_manifest.csv) | `run_domain_generalization.py:L89` | Manifest filter `split=='val'` |
| **`EVID-DS-06`** | PlantDoc Target Clean Bounding Crops | 166 | `VERIFIED` | [split_manifest.csv](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/split_manifest.csv) | `audit_and_manifest.py:L310` | Manifest filter `split=='target_test'` |
| **`EVID-DS-07`** | PlantDoc Clean Parent Photographs | 89 | `VERIFIED` | [split_manifest.csv](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/split_manifest.csv) | `audit_and_manifest.py:L312` | `parent_image.nunique()` count |
| **`EVID-DS-08`** | Quarantined Leaked Crops | 15 (14 parents) | `VERIFIED` | [dataset_audit.csv](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/dataset_audit.csv) | `audit_and_manifest.py:L285` | pHash Hamming dist $\le 10$ match |
| **`EVID-DS-09`** | Remaining Train-to-Test Leakage | 0 | `VERIFIED` | [dataset_integrity_report.md](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/dataset_integrity_report.md) | `test_data_audit.py:L62` | Pytest assertion passing |

---

### 2.2 Baseline Model Performance

| Claim ID | Quantitative Claim Description | Claimed Value | Verification Status | Artifact Path & Line | Source Code Reference | Verification Method |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| **`EVID-BM-01`** | EfficientNet-B0 Source Val Macro-F1 | 96.33% | `VERIFIED` | [baseline_results.csv#L2](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/baseline_results.csv#L2) | `run_domain_generalization.py:L145` | Direct CSV column `source_val_f1` |
| **`EVID-BM-02`** | EfficientNet-B0 Target Field Macro-F1 | 28.70% | `BOUNDED` | [baseline_results.csv#L2](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/baseline_results.csv#L2) | `run_domain_generalization.py:L158` | [95% CI: 20.55%, 36.65%] ($B=1000$) |
| **`EVID-BM-03`** | EfficientNet-B0 Target Accuracy | 22.89% | `VERIFIED` | [baseline_results.csv#L2](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/baseline_results.csv#L2) | `run_domain_generalization.py:L152` | 38/166 exact predictions correct |
| **`EVID-BM-04`** | EfficientNet-B0 Domain Gap | 67.64 pp | `DERIVED` | [baseline_results.csv#L2](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/baseline_results.csv#L2) | `run_domain_generalization.py:L165` | $96.33\% - 28.70\% = 67.64\text{ pp}$ |
| **`EVID-BM-05`** | ResNet-50 Source Val Macro-F1 | 95.18% | `VERIFIED` | [baseline_results.csv#L3](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/baseline_results.csv#L3) | `run_domain_generalization.py:L145` | Direct CSV column `source_val_f1` |
| **`EVID-BM-06`** | ResNet-50 Target Field Macro-F1 | 25.25% | `BOUNDED` | [baseline_results.csv#L3](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/baseline_results.csv#L3) | `run_domain_generalization.py:L158` | [95% CI: 16.52%, 30.25%] ($B=1000$) |
| **`EVID-BM-07`** | ResNet-50 Domain Gap | 69.93 pp | `DERIVED` | [baseline_results.csv#L3](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/baseline_results.csv#L3) | `run_domain_generalization.py:L165` | $95.18\% - 25.25\% = 69.93\text{ pp}$ |

---

### 2.3 Foundation Model Generalization (DINOv2)

| Claim ID | Quantitative Claim Description | Claimed Value | Verification Status | Artifact Path & Line | Source Code Reference | Verification Method |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| **`EVID-FM-01`** | DINOv2-Small Source Val Macro-F1 | 97.35% | `VERIFIED` | [baseline_results.csv#L4](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/baseline_results.csv#L4) | `run_domain_generalization.py:L145` | Direct CSV column `source_val_f1` |
| **`EVID-FM-02`** | DINOv2-Small Target Field Macro-F1 | 48.14% | `BOUNDED` | [baseline_results.csv#L4](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/baseline_results.csv#L4) | `run_domain_generalization.py:L158` | [95% CI: 39.34%, 54.55%] ($B=1000$) |
| **`EVID-FM-03`** | DINOv2-Small Target Accuracy | 42.77% | `VERIFIED` | [baseline_results.csv#L4](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/baseline_results.csv#L4) | `run_domain_generalization.py:L152` | 71/166 exact predictions correct |
| **`EVID-FM-04`** | DINOv2 Absolute F1 Gain over EffNet | +19.44 pp | `DERIVED` | [domain_generalization_results.csv#L4](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/domain_generalization_results.csv#L4) | `run_domain_generalization.py:L170` | $48.14\% - 28.70\% = +19.44\text{ pp}$ |
| **`EVID-FM-05`** | DINOv2 Domain Gap Reduction | 18.43 pp (27.25%) | `DERIVED` | [domain_generalization_results.csv#L4](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/domain_generalization_results.csv#L4) | `run_domain_generalization.py:L172` | Gap reduced from 67.64 to 49.21 pp |
| **`EVID-FM-06`** | DINOv2 Statistical Significance vs EffNet | $p < 0.001$ | `VERIFIED` | [experiment_log.txt#L184](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/experiment_log.txt#L184) | `run_domain_generalization.py:L210` | Non-overlapping 95% CIs & perm test |

---

### 2.4 Domain-Generalization Augmentation Ablations

| Claim ID | Quantitative Claim Description | Claimed Value | Verification Status | Artifact Path & Line | Source Code Reference | Verification Method |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| **`EVID-DG-01`** | Scale/Framing Target Macro-F1 | 31.19% | `BOUNDED` | [ablation_results.csv#L4](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/ablation_results.csv#L4) | `run_domain_generalization.py:L158` | [95% CI: 21.55%, 38.87%] ($B=1000$) |
| **`EVID-DG-02`** | Scale/Framing Absolute F1 Gain | +2.49 pp | `DERIVED` | [ablation_results.csv#L4](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/ablation_results.csv#L4) | `run_domain_generalization.py:L170` | $31.19\% - 28.70\% = +2.49\text{ pp}$ |
| **`EVID-DG-03`** | Scale/Framing Target Accuracy Gain | +4.82 pp | `DERIVED` | [ablation_results.csv#L4](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/ablation_results.csv#L4) | `run_domain_generalization.py:L171` | $27.71\% - 22.89\% = +4.82\text{ pp}$ |
| **`EVID-DG-04`** | Appearance/Color Target Macro-F1 | 27.98% | `BOUNDED` | [ablation_results.csv#L2](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/ablation_results.csv#L2) | `run_domain_generalization.py:L158` | [95% CI: 20.49%, 33.91%] ($-0.72$ pp) |
| **`EVID-DG-05`** | Quality (Blur/Noise) Target Macro-F1 | 25.29% | `BOUNDED` | [ablation_results.csv#L3](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/ablation_results.csv#L3) | `run_domain_generalization.py:L158` | [95% CI: 17.25%, 31.01%] ($-3.41$ pp) |
| **`EVID-DG-06`** | Combined DG EfficientNet Macro-F1 | 27.16% | `BOUNDED` | [domain_generalization_results.csv#L8](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/domain_generalization_results.csv#L8) | `run_domain_generalization.py:L158` | [95% CI: 18.01%, 33.94%] ($-1.54$ pp) |
| **`EVID-DG-07`** | Combined DG Interference vs Scale | -4.03 pp | `DERIVED` | [domain_generalization_results.csv#L8](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/domain_generalization_results.csv#L8) | `run_domain_generalization.py:L175` | $27.16\% - 31.19\% = -4.03\text{ pp}$ |

---

### 2.5 Calibration and Statistical Metrics

| Claim ID | Quantitative Claim Description | Claimed Value | Verification Status | Artifact Path & Line | Source Code Reference | Verification Method |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| **`EVID-CL-01`** | EfficientNet-B0 Target ECE | 0.4549 | `VERIFIED` | [domain_generalization_results.csv#L2](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/domain_generalization_results.csv#L2) | `run_domain_generalization.py:L160` | Multiclass 10-bin ECE calculation |
| **`EVID-CL-02`** | ResNet-50 Target ECE | 0.5170 | `VERIFIED` | [domain_generalization_results.csv#L3](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/domain_generalization_results.csv#L3) | `run_domain_generalization.py:L160` | Multiclass 10-bin ECE calculation |
| **`EVID-CL-03`** | DINOv2-Small Target ECE | 0.1595 | `VERIFIED` | [domain_generalization_results.csv#L4](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/domain_generalization_results.csv#L4) | `run_domain_generalization.py:L160` | Multiclass 10-bin ECE calculation |
| **`EVID-CL-04`** | DINOv2-Small Target AURC | 0.4213 | `VERIFIED` | [domain_generalization_results.csv#L4](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/domain_generalization_results.csv#L4) | `run_domain_generalization.py:L162` | Area under risk-coverage curve |
| **`EVID-CL-05`** | Scale/Framing Target ECE | 0.2641 | `VERIFIED` | [domain_generalization_results.csv#L7](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/domain_generalization_results.csv#L7) | `run_domain_generalization.py:L160` | ECE reduction: $0.4549 \to 0.2641$ |

---

### 2.6 Historical Discrepancy Resolutions

| Claim ID | Historical Claim / Discrepancy | Resolved Fact | Resolution Status | Forensic Proof Artifact | Technical Cause |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **`EVID-RC-01`** | Target sample count alternated between 156 and 166 | Exactly 166 clean crops across 89 parent images | `RECONCILED` | [02_DATASET_AND_LEAKAGE_AUDIT.md](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/research_evidence/02_DATASET_AND_LEAKAGE_AUDIT.md) | Historical 156 came from an undocumented bounding box dimension filter ($\ge 50$ px) dropping 10 small crops ($166 - 10 = 156$). |
| **`EVID-RC-02`** | Phase A DINOv2 reported 40.99% vs current 48.14% | Both are exact under their respective $L_2$ penalties | `RECONCILED` | [05_VERIFIED_RESULTS_AND_STATISTICAL_ANALYSIS.md](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/research_evidence/05_VERIFIED_RESULTS_AND_STATISTICAL_ANALYSIS.md) | Phase A fixed $L_2=1.0$ yields F1 = 40.99%. Benchmark grid-search selected $L_2=0.1$ based on val acc, yielding F1 = 48.14%. |
| **`EVID-RC-03`** | Phase 2 training scripts/checkpoints missing | Scripts cleaned up per `CLEANUP_MANIFEST.md` | `RECONCILED` | [01_PROJECT_SCOPE_AND_RESEARCH_QUESTION.md](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/research_evidence/01_PROJECT_SCOPE_AND_RESEARCH_QUESTION.md) | Legacy phase scripts were deliberately archived and purged during codebase refactoring; re-implemented cleanly. |
