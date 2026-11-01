# AgriTrust-AI
## An Intelligent and Explainable Crop Disease Detection and Risk Assessment System Using Domain-Adaptive Deep Learning

> **Project Name:** AgriTrust-AI  
> **Workspace Name:** `CROP SIGHT`  
> **Current Status:** **PHASE 1 COMPLETE** (Automated Dataset Auditing, Cross-Dataset Label Harmonization, Data Integrity Validation, and Research-Ready Dataset Preparation). Phases 2–7 are planned research stages.  
> **Authors / Research Team:** Prince Singh | Prakhar Gupta | Pranav Kumar | Mrityunjay Thakur  
> **Target Audience:** College Project Guides, Academic Teammates, Technical Reviewers, and Independent ML Researchers.

---

## 1. Executive Abstract

Deep learning models for plant leaf disease recognition have achieved near-perfect accuracy (exceeding 98–99%) on curated laboratory datasets. However, when deployed in natural field conditions, their diagnostic reliability degrades severely. Real-world agricultural photographs contain uncontrolled illumination, complex soil/foliage backgrounds, shadows, multiple overlapping leaves, varying sensor resolutions, and non-target vegetation. Under such domain shifts, conventional classifiers frequently exhibit **shortcut learning**—relying on background or camera artifacts rather than true pathological lesions—while producing overconfident, incorrect predictions.

**AgriTrust-AI** is a research framework designed to investigate whether an **uncertainty-aware, explainability-informed, domain-adaptive workflow** can improve the reliability of multi-crop disease classification under laboratory-to-field domain shifts. Rather than treating disease recognition as an unconstrained black-box classifier, AgriTrust-AI integrates:
1. Supervised representation learning on controlled source imagery [**PlantVillage**](https://huggingface.co/datasets/mohanty/PlantVillage).
2. Unsupervised domain adaptation via Correlation Alignment (**CORAL**) to bridge the feature distribution gap to in-the-wild target imagery [**PlantDoc**](https://huggingface.co/datasets/agyaatcoder/PlantDoc).
3. Post-hoc probability calibration (Temperature Scaling) and Conformal Prediction for calibrated prediction sets with statistical coverage guarantees.
4. Out-of-Distribution (OOD) detection via energy-based scoring to flag unfamiliar crops or background foliage.
5. Visual interpretability through **Grad-CAM** to inspect whether model attention grounds on genuine lesion morphology.
6. A **reliability-aware decision workflow** that abstains from low-confidence or unexplainable predictions and recommends image retake or certified agricultural expert review.

Phase 1 establishes the empirical foundation: auditing 56,883 images across both datasets, identifying critical train/test leakage in target benchmarks, formalizing 12 approved biologically grounded shared classes, and creating reproducible audit pipelines.

---

## 2. Problem Statement

Automated crop disease identification has immense potential to aid smallholder farmers and agricultural extension workers in early pathogen diagnosis. Nevertheless, deep neural networks face severe operational failure modes when transitioning from experimental benchmarks to agricultural practice:

1. **Laboratory-to-Field Domain Shift:** Curated datasets such as PlantVillage photograph detached leaves placed against uniform gray or white backing boards under fixed artificial lighting. Real-world photographs contain variable sunlight, shadows, wet leaf surfaces, soil, weeds, and varying focal depths.
2. **Shortcut Learning & Confounding Backgrounds:** Convolutional networks easily latch onto background textures (e.g., laboratory table patterns, camera noise) that correlate with disease labels in the training set rather than the biological pathology.
3. **Overconfidence Under Distribution Shift:** Standard softmax outputs fail to quantify uncertainty. When given an unfamiliar weed, an unseen crop species, or a blurry photograph, neural networks frequently assign >95% confidence to an arbitrary disease class.
4. **Lack of Transparent Reasoning:** Black-box outputs provide no visual verification of which leaf regions triggered the prediction, preventing agronomists from detecting false positives.
5. **Harm of Erroneous Agricultural Diagnoses:** Recommending inappropriate fungicide or pesticide applications due to a hallucinated classification causes crop loss, economic waste, and environmental contamination.

### Primary Research Problem
*How can a multi-crop plant disease recognition system maintain diagnostic reliability, detect its own failure modes, and provide inspectable explanations when evaluated on unconstrained field imagery differing fundamentally from its training distribution?*

---

## 3. Research Question & Hypothesis

### Central Research Question
> *"Can an uncertainty-aware and explainability-informed domain-adaptive workflow improve the reliability of multi-crop disease classification under laboratory-to-field domain shift compared with a source-only baseline?"*

### Research Hypothesis
> **Hypothesis:** By combining unsupervised feature alignment (CORAL) between controlled and field domains with post-hoc calibration, out-of-distribution energy scoring, and Grad-CAM spatial validation, an agricultural vision system can achieve:
> 1. Higher target-domain macro-F1 and balanced accuracy than source-only models.
> 2. Significantly reduced Expected Calibration Error (ECE) under domain shift.
> 3. Effective selective classification (abstention) that isolates low-reliability predictions for expert human review.

*Note: This is an unproven experimental research hypothesis to be tested empirically across subsequent phases.*

---

## 4. Project Objectives

The project is structured around five core technical objectives:
1. **Empirical Dataset Integrity & Harmonization (Phase 1 — COMPLETED):** Audit source and target datasets, identify exact and perceptual duplicates, uncover train/test contamination, and build an approved shared-class manifest grounded in plant pathology.
2. **Source Baseline Benchmark (Phase 2):** Train and evaluate EfficientNet-B0 and ResNet-50 classifiers on the approved source classes using class-weighted loss to handle extreme class imbalance.
3. **Domain Shift Adaptation (Phase 3):** Implement unsupervised domain adaptation (Deep CORAL) aligning source and target feature covariance matrices, measuring target-domain performance gains while isolating the target test split.
4. **Uncertainty Calibration & OOD Detection (Phase 4):** Implement temperature scaling, conformal prediction sets (guaranteeing $1 - \alpha$ coverage), and energy-score OOD filtering to reject non-plant and unfamiliar inputs.
5. **Visual Explanation & Reliable Decision Workflow (Phases 5–7):** Generate Grad-CAM heatmaps, verify lesion localization, construct a reliability-aware decision policy (`supported`, `low confidence`, `unfamiliar input`, `retake / expert review recommended`), and wrap the pipeline in a research demonstration prototype.

---

## 5. System Workflow & Architecture

The planned AgriTrust-AI end-to-end inference workflow operates as a risk-controlled pipeline:

```
[User Image Upload]
       │
       ▼
[Stage 1: Image Quality & Integrity Check]
  ├── Verify dimensions, readable JPEG/PNG, non-corrupt buffer
  └── Check minimum resolution and aspect ratio
       │
       ▼
[Stage 2: Feature Extraction & OOD Detection]
  ├── Backbone: EfficientNet-B0 (adapted via Deep CORAL)
  ├── Compute Free-Energy Score: E(x; T) = -T * logsumexp(f(x)/T)
  └── If Energy > Threshold -> [OUTPUT: "Unfamiliar Image / Non-Target Input"]
       │
       ▼
[Stage 3: Calibrated Prediction & Conformal Set]
  ├── Temperature-Scaled Probabilities: p_i = exp(z_i / T) / sum(exp(z_j / T))
  ├── Conformal Prediction Set: C(x) = {y : cumsum(p) <= 1 - alpha}
  └── Check prediction set size |C(x)| and maximum softmax probability
       │
       ▼
[Stage 4: Visual Explanation (Grad-CAM)]
  ├── Backpropagate target class gradient to final conv feature maps
  ├── Compute weighted activation map: L_Grad-CAM = ReLU(sum(alpha_k * A^k))
  └── Generate spatial heatmap overlay on original leaf image
       │
       ▼
[Stage 5: Reliability-Aware Decision Logic]
  ├── CASE A (High confidence, small conformal set, high energy in-distribution):
  │     => Output Predicted Class + Grad-CAM + Curated Agronomic Management Guide
  ├── CASE B (Moderate confidence / ambiguous conformal set):
  │     => Output Top Candidates + "Retake with clearer lighting/focus recommended"
  └── CASE C (Low confidence / OOD / anomalous Grad-CAM focus):
        => ABSTAIN + Recommend Certified Local Extension Expert Review
```

---

## 6. Datasets & Empirical Audit Summary (Phase 1 Results)

### 6.1 Datasets Overview

1. **Source Domain: PlantVillage**
   - **Path:** `data/PlantVillage/raw/color/`
   - **Total Images:** 54,305
   - **Classes:** 38
   - **Crops:** 14
   - **Characteristics:** Detached leaves, uniform neutral backgrounds, standardized 256x256 resolution.
2. **Target Domain: PlantDoc**
   - **Path:** `data/PlantDoc/` (Hugging Face Arrow format)
   - **Total Images:** 2,578 (Train: 2,342, Test: 236)
   - **Total Annotated Objects:** 8,910 (Train: 8,458, Test: 452)
   - **Categories:** 29
   - **Characteristics:** Natural field conditions, multiple leaves, complex canopy context, bounding-box annotations.

### 6.2 Key Empirical Audit Findings

| Metric | PlantVillage (Source) | PlantDoc (Target) |
|---|---:|---:|
| **Total Images** | **54,305** | **2,578** (2,342 train, 236 test) |
| **Total Object Annotations** | N/A (1 leaf per image) | **8,910** (Train: 8,458, Test: 452) |
| **Unique Classes / Categories** | **38** classes | **29** categories |
| **Crops Covered** | 14 crops | 13 crops |
| **Resolution / Dimensions** | 100% 256x256 RGB | Varied (e.g. 525x395 up to 4000x3000) |
| **Corrupt / Unreadable Images** | **0** | **0** |
| **Exact Internal Duplicates (SHA-256)** | **21 pairs** (42 files) | **5 pairs** (train split) |
| **Cross-Split Leakage (Train vs Test)** | N/A | **12 EXACT duplicates** (16 near-duplicates) |
| **Max-to-Min Class Imbalance Ratio** | **36.2x** (5,507 vs 152 images) | **424.5x** (849 vs 2 objects) |
| **Gini Coefficient** | **0.4729** (Substantial inequality) | N/A |

### 6.3 Critical Research Finding: PlantDoc Train/Test Leakage
The automated duplicate audit uncovered **12 exact identical images** (and 16 near-duplicate images with Hamming distance $\le 6$) shared between the PlantDoc Train split and the PlantDoc Test split. In existing literature, authors evaluating models on the PlantDoc test set without deduplication have inadvertently contaminated test evaluations. **AgriTrust-AI explicitly catalogues and quarantines these leaked samples in `reports/data_audit/split_leakage_report.json`.**

---

## 7. Cross-Dataset Harmonization & Shared-Class Manifest

A primary scientific contribution of Phase 1 is **refusing to automatically merge classes based on lexical similarity**. Instead, candidate pairs were classified into three strict categories based on biological pathogen etiology:

### 1. Approved Harmonized Classes (12 Classes)
These 12 classes exhibit exact 1-to-1 biological pathogen correspondence and sufficient target test samples. They constitute the official `shared_classes.json` benchmark:

| Class ID | PlantVillage Source Class | PlantDoc Target Category | Canonical Pathogen Name | PV Images | PD Train | PD Test |
|:---:|---|---|---|---:|---:|---:|
| 0 | `Apple___Apple_scab` | `Apple Scab Leaf` | Apple scab (*Venturia inaequalis*) | 630 | 83 | 10 |
| 1 | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | `Corn Gray leaf spot` | Gray leaf spot (*Cercospora zeae-maydis*) | 513 | 64 | 4 |
| 2 | `Grape___Black_rot` | `grape leaf black rot` | Grape black rot (*Guignardia bidwellii*) | 1,180 | 56 | 8 |
| 3 | `Potato___Early_blight` | `Potato leaf early blight` | Potato early blight (*Alternaria solani*) | 1,000 | 111 | 8 |
| 4 | `Potato___Late_blight` | `Potato leaf late blight` | Potato late blight (*Phytophthora infestans*) | 1,000 | 98 | 8 |
| 5 | `Squash___Powdery_mildew` | `Squash Powdery mildew leaf` | Squash powdery mildew (*Podosphaera xanthii*) | 1,835 | 124 | 6 |
| 6 | `Tomato___Bacterial_spot` | `Tomato leaf bacterial spot` | Tomato bacterial spot (*Xanthomonas* spp.) | 2,127 | 104 | 9 |
| 7 | `Tomato___Early_blight` | `Tomato Early blight leaf` | Tomato early blight (*Alternaria solani*) | 1,000 | 81 | 9 |
| 8 | `Tomato___Late_blight` | `Tomato leaf late blight` | Tomato late blight (*Phytophthora infestans*) | 1,909 | 102 | 10 |
| 9 | `Tomato___Leaf_Mold` | `Tomato mold leaf` | Tomato leaf mold (*Passalora fulva*) | 952 | 85 | 6 |
| 10 | `Tomato___Septoria_leaf_spot` | `Tomato Septoria leaf spot` | Septoria leaf spot (*Septoria lycopersici*) | 1,771 | 140 | 11 |
| 11 | `Tomato___Tomato_mosaic_virus` | `Tomato leaf mosaic virus` | Tomato mosaic virus (ToMV) | 373 | 45 | 10 |
| **Total** | **12 Approved Harmonized Classes** | | | **14,290** | **1,093** | **99** |

### 2. Needs Review Classes (6 Candidate Classes)
Quarantined due to botanical granularity mismatches, ambiguous symptom terms, or 0 test samples:
- `Apple___Cedar_apple_rust` vs `Apple rust leaf` (specific rust vs broad gymnosporangium rusts).
- `Corn_(maize)___Common_rust_` vs `Corn rust leaf` (common rust vs southern corn rust *Puccinia polysora*).
- `Corn_(maize)___Northern_Leaf_Blight` vs `Corn leaf blight` (northern blight vs southern blight *Bipolaris maydis*).
- `Pepper,_bell___Bacterial_spot` vs `Bell_pepper leaf spot` (bacterial spot vs fungal Cercospora spot).
- `Tomato___Tomato_Yellow_Leaf_Curl_Virus` vs `Tomato leaf yellow virus` (TYLCV vs criniviruses/chlorosis).
- `Tomato___Spider_mites Two-spotted_spider_mite` vs `Tomato two spotted spider mites leaf` (**0 test images** in PlantDoc).

### 3. Rejected Mappings (11 Generic Leaf Classes)
All 11 candidate mappings equating `<crop>___healthy` with `<crop> leaf` are **REJECTED**. In field imagery, annotators annotate background or non-symptomatic foliage as generic leaf boxes. Such leaves are not certified pathogen-free controls and cannot serve as healthy ground truth.

---

## 8. Planned Research Methodology (Phases 2–7)

### Phase 2: Baseline Disease Classifier (Planned)
- **Primary Architecture:** EfficientNet-B0 (pretrained on ImageNet-1k, fine-tuned).
- **Secondary Architecture:** ResNet-50 baseline for inductive bias comparison.
- **Training Strategy:** Train strictly on the 12 approved source classes (14,290 images).
- **Imbalance Mitigation:** Class-balanced cross-entropy loss with effective number of samples weighting.
- **Validation:** 5-fold stratified cross-validation on source data.
- **Metrics:** Macro-F1, Balanced Accuracy, Top-1 Accuracy, Per-Class Precision/Recall.

### Phase 3: Unsupervised Domain Adaptation (Planned)
- **Method:** Deep CORAL (Correlation Alignment) minimizing distance between second-order statistics (covariance) of source and target feature representations:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{classification}}(X_S, Y_S) + \lambda \mathcal{L}_{\text{CORAL}}(X_S, X_T)$$
- **Target Isolation:** Only target *training* images (1,093 images) are used during unsupervised adaptation without labels. Target test split remains strictly isolated.

### Phase 4: Uncertainty Estimation & OOD Detection (Planned)
- **Probability Calibration:** Post-hoc Temperature Scaling minimizing negative log-likelihood on a validation set:
  $$\hat{p}_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$
- **Conformal Prediction:** Split-conformal prediction yielding adaptive prediction sets with theoretical guarantees: $P(Y \in C(X)) \ge 1 - \alpha$.
- **OOD Detection:** Free Energy scoring $E(x; T) = -T \log \sum_i \exp(z_i / T)$ to differentiate in-distribution crops from non-crop foliage or background clutter.

### Phase 5: Visual Explainability (Planned)
- **Method:** Gradient-weighted Class Activation Mapping (Grad-CAM) computed on the final convolutional feature maps.
- **Spatial Focus Audit:** Quantify whether maximum activation regions intersect annotated lesion bounding boxes in PlantDoc target samples.

### Phase 6: Reliability-Aware Decision Workflow (Planned)
- Decision policy integrating:
  1. OOD status (Energy score < threshold).
  2. Prediction confidence (Calibrated top-1 probability > threshold).
  3. Conformal set cardinality ($|C(x)| = 1$).
  4. Decision outputs: `Supported High Confidence`, `Tentative / Retake Suggested`, `Abstain / Expert Review Required`.

### Phase 7: Interactive Research Demonstration (Planned)
- Lightweight web inference interface allowing image uploads, interactive Grad-CAM visualization, confidence breakdown, and credible agricultural extension documentation for supported diseases.

---

## 9. Repository Structure

```text
CROP SIGHT/
│
├── configs/
│   └── dataset.yaml                         # Config-driven paths and pipeline hyperparameters
│
├── data/
│   ├── PlantVillage/                        # Source domain dataset (raw/color, 54,305 images)
│   ├── PlantDoc/                            # Target domain dataset (Hugging Face Arrow format, 2,578 images)
│   │
│   └── processed/
│       ├── manifests/
│       │   └── shared_classes.json          # Machine-readable approved 12-class manifest
│       └── mappings/
│           └── plantvillage_plantdoc_mapping.csv # Full 29-class semantic mapping review table
│
├── src/
│   └── agritrust/
│       ├── __init__.py                      # Package initialization
│       └── data/
│           ├── __init__.py                  # Data module exports
│           ├── audit_plantvillage.py        # PlantVillage source auditing & imbalance metrics
│           ├── audit_plantdoc.py            # PlantDoc target auditing & bbox integrity checks
│           ├── label_mapping.py             # Botanical harmonization & review status logic
│           ├── build_manifest.py            # Manifest builder for approved classes
│           ├── image_integrity.py           # PIL file verification and corruption checker
│           ├── duplicate_detection.py       # SHA-256 exact & pHash perceptual duplicate detection
│           ├── reporting.py                 # Matplotlib/Seaborn diagnostic figure & report generator
│           └── run_audit.py                 # Unified CLI pipeline entry point
│
├── reports/
│   └── data_audit/
│       ├── DATA_AUDIT_REPORT.md             # 16-section exhaustive audit documentation
│       ├── plantvillage_summary.json        # PlantVillage metrics summary
│       ├── plantvillage_class_distribution.csv # Per-class image counts and percentages
│       ├── plantvillage_crop_distribution.csv  # Per-crop image counts and class counts
│       ├── plantvillage_integrity_report.csv   # Per-file integrity check for 54,305 images
│       ├── plantdoc_summary.json            # PlantDoc metrics summary
│       ├── plantdoc_category_distribution.csv # Object counts, image counts, and train/test splits
│       ├── plantdoc_split_distribution.csv  # Split comparison table
│       ├── plantdoc_annotation_integrity.csv# Out-of-bounds bounding box records
│       ├── mapping_summary.json             # Reviewer status breakdown
│       ├── exact_duplicates.csv             # 21 PV duplicate pairs, 5 PD train pairs, 12 leakage pairs
│       ├── near_duplicates.csv              # pHash near-duplicate records
│       ├── split_leakage_report.json        # Detailed catalogue of train/test leakage pairs
│       └── figures/                         # 6 Publication-grade diagnostic charts
│           ├── plantvillage_class_distribution.png
│           ├── plantvillage_crop_distribution.png
│           ├── plantdoc_category_distribution.png
│           ├── plantdoc_train_test_comparison.png
│           ├── top_bottom_classes.png
│           └── image_dimension_distribution.png
│
├── tests/
│   ├── conftest.py                          # Pytest path and fixture configuration
│   └── test_data_audit.py                   # 10 Automated unit tests
│
├── init.ipynb                               # Preserved original exploratory notebook 1
├── init2.ipynb                              # Preserved original exploratory notebook 2
├── plantvillage_class_distribution.csv      # Preserved original distribution CSV
├── plantvillage_plantdoc_mapping.csv        # Preserved original candidate mapping CSV
├── pytest.ini                               # Pytest configuration
├── requirements.txt                         # Exact versioned project dependencies
├── .gitignore                               # Git ignore configuration
└── README.md                                # Master project documentation
```

---

## 10. Installation & Environment Setup

### Prerequisites
- Operating System: Windows 10/11, Ubuntu 20.04+, or macOS
- Python Version: **Python 3.10+** (tested on Python 3.10.11 AMD64)

### Setup Steps

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/agritrust-ai.git
   cd "CROP SIGHT"
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 11. How to Reproduce Phase 1

### Run the Unified Audit Pipeline
Execute the full Phase 1 dataset audit, duplicate scan, harmonization review, figure generation, and report compilation via a single command:

```bash
# Recommended quick mode (runs exact SHA-256, PlantDoc pHash leakage, and sampling):
python -m agritrust.data.run_audit --config configs/dataset.yaml --quick

# Full exhaustive mode (includes complete pairwise near-duplicate matrix checks):
python -m agritrust.data.run_audit --config configs/dataset.yaml --full
```

### Run the Automated Unit Test Suite
Verify that all folder parsing, bounding box validation, integrity checks, duplicate detection, and manifest filtering logic operate correctly:

```bash
pytest -v
```

All 10 unit tests execute in ~3 seconds using isolated mock fixtures.

---

## 12. 10–12 Week Research Project Roadmap

| Week | Phase | Key Milestones & Deliverables | Status |
|:---:|---|---|:---:|
| **Week 1–2** | **Phase 1: Dataset Auditing & Harmonization** | Audit 56k images, detect split leakage, harmonize 12 shared classes, build manifest and reports. | **COMPLETED** |
| **Week 3–4** | **Phase 2: Baseline Classifiers** | Train EfficientNet-B0 and ResNet-50 on source data; establish class-weighted loss baseline. | Planned |
| **Week 5–6** | **Phase 3: Domain Adaptation** | Implement Deep CORAL; adapt source model to target train domain; measure target gap reduction. | Planned |
| **Week 7–8** | **Phase 4: Calibration & OOD** | Temperature scaling, conformal prediction set generation, energy-based OOD benchmark. | Planned |
| **Week 9** | **Phase 5: Visual Explainability** | Implement Grad-CAM; validate lesion focus against target bounding boxes. | Planned |
| **Week 10** | **Phase 6: Reliability Workflow** | Integrate abstention logic, confidence gating, and expert-referral protocol. | Planned |
| **Week 11–12**| **Phase 7: Demonstration & Paper** | Build demonstration UI; write research paper and final project report. | Planned |

---

## 13. Team Workstreams & Responsibilities

- **Workstream 1 (Data Engineering & Auditing):** Dataset ingestion, storage optimization, duplicate detection, split isolation, annotation integrity validation.
- **Workstream 2 (Model Architecture & Adaptation):** Deep learning backbones, cross-entropy class-weighting, Deep CORAL domain adaptation implementation.
- **Workstream 3 (Uncertainty, OOD & Trust):** Temperature scaling calibration, conformal prediction, energy score filtering, risk-coverage analysis.
- **Workstream 4 (Interpretability & Evaluation):** Grad-CAM saliency extraction, intersection-over-lesion evaluation, benchmarking against target test set.
- **Workstream 5 (Application & Documentation):** User interface design, research report compilation, agronomist consultation, and paper drafting.

---

## 14. Known Limitations & Research Constraints

1. **Laboratory Artifacts:** PlantVillage leaves were detached and photographed under artificial lighting on flat backing paper. Models trained purely on this distribution risk learning leaf silhouette or background color as spurious shortcuts.
2. **PlantDoc Multi-Object Complexity:** PlantDoc images frequently contain multiple overlapping leaves. Evaluating a standard single-label classification model directly on whole PlantDoc images introduces label ambiguity unless bounding boxes are cropped or multi-label formulations are adopted.
3. **Severe Class Imbalance:** Some approved classes have over 2,000 source images (`Tomato___Bacterial_spot`), while others have under 400 images (`Tomato___Tomato_mosaic_virus`). Target test images per class range from 4 to 11 images.
4. **Target Train-Test Leakage:** 12 exact images exist in both PlantDoc train and test splits. These samples must be quarantined to avoid inflated evaluation scores.
5. **No Confirmed Agricultural Diagnoses:** The system outputs are statistical research estimates, not certified plant pathology diagnoses. No chemical treatments or pesticide dosages should be prescribed based on model outputs.

---

## 15. Research References & Attribution

1. **PlantVillage Dataset:** Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using deep learning for image-based plant disease detection.* Frontiers in Plant Science, 7, 1419.
2. **PlantDoc Dataset:** Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). *PlantDoc: A Dataset for Collaborative Computer Vision - Applications in Plant Pathology.* Proceedings of the 7th ACM IKDD CoDS and 25th COMAD, 249–256.
3. **Deep CORAL:** Sun, B., & Saenko, K. (2016). *Deep CORAL: Correlation alignment for deep domain adaptation.* European Conference on Computer Vision (ECCV) Workshops, 443–450.
4. **Grad-CAM:** Selvaraju, R. R., Cogswell, M., Das, A., Vedaldi, A., Parikh, D., & Batra, D. (2017). *Grad-CAM: Visual explanations from deep networks via gradient-based localization.* IEEE International Conference on Computer Vision (ICCV), 618–626.
5. **Probability Calibration:** Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On calibration of modern neural networks.* International Conference on Machine Learning (ICML), 1321–1330.
6. **Energy-based OOD:** Liu, W., Wang, X., Owens, J., & Li, Y. (2020). *Energy-based out-of-distribution detection.* Advances in Neural Information Processing Systems (NeurIPS), 33, 21464–21475.
7. **Conformal Prediction:** Angelopoulos, A. N., & Bates, S. (2021). *A gentle introduction to conformal prediction and distribution-free uncertainty quantification.* arXiv preprint arXiv:2107.07511.

---
*AgriTrust-AI Phase 1 Deliverable — Prepared and Validated by ML Research Engineering Team.*
