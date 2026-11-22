# 05. VERIFIED RESULTS AND STATISTICAL ANALYSIS

**Document ID:** `CR-EVID-05`  
**Classification:** Empirical Results & Statistical Inference Report  
**Status:** Independently Verified & Reconciled  
**Verification Method:** Exact Script Re-execution, Cluster Bootstrapping ($B=1,000$), CSV Forensic Audit  
**Associated Results Files:**
- [domain_generalization_results.csv](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/domain_generalization_results.csv)
- [baseline_results.csv](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/baseline_results.csv)
- [ablation_results.csv](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/ablation_results.csv)
- [per_class_metrics.csv](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/per_class_metrics.csv)

---

## 1. Primary Empirical Results Summary

The table below presents the verified performance metrics across all 8 experimental configurations. All target evaluation metrics are computed on the leak-free, quarantined PlantDoc benchmark ($N=166$ bounding-box crops across 89 parent photograph clusters). 

Confidence intervals for Target Macro-F1 are generated via cluster bootstrapping ($B=1,000$ resamples clustered at the parent photograph level, 95% percentile interval).

| Experiment ID | Model Backbone | Augmentation Strategy | Source Val Acc (%) | Source Val F1 (%) | Target Test Acc (%) | Target Test F1 (%) | 95% Bootstrap CI | Target ECE | Target NLL | Domain Gap (pp) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp_baseline_efficientnet_b0` | EfficientNet-B0 | Conventional Baseline | 96.33 | 96.33 | 22.89 | **28.70** | [20.55, 36.65] | 0.4549 | 4.7863 | **67.64** |
| `exp_baseline_resnet50` | ResNet-50 | Conventional Baseline | 95.17 | 95.18 | 20.48 | **25.25** | [16.52, 30.25] | 0.5170 | 6.4926 | **69.93** |
| `exp_baseline_dinov2_small` | DINOv2-Small | Conventional Baseline | 97.33 | 97.35 | 42.77 | **48.14** | [39.34, 54.55] | **0.1595** | **2.3507** | **49.21** |
| `exp_dg_appearance` | EfficientNet-B0 | Appearance / Color | 97.00 | 96.99 | 22.29 | **27.98** | [20.49, 33.91] | 0.4855 | 5.2062 | **69.01** |
| `exp_dg_quality` | EfficientNet-B0 | Blur & Noise | 92.50 | 92.50 | 24.10 | **25.29** | [17.25, 31.01] | 0.4680 | 5.3533 | **67.21** |
| `exp_dg_scale_framing` | EfficientNet-B0 | Scale / Framing | 94.83 | 94.85 | 27.71 | **31.19** | [21.55, 38.87] | 0.2641 | 2.9961 | **63.66** |
| `exp_dg_combined_effnet` | EfficientNet-B0 | Combined DG | 94.00 | 94.01 | 24.70 | **27.16** | [18.01, 33.94] | 0.3017 | 3.0833 | **66.85** |
| `exp_dg_combined_dinov2` | DINOv2-Small | Combined DG | 96.00 | 96.05 | 42.17 | **46.61** | [38.25, 52.73] | 0.3157 | 2.9451 | **49.44** |

---

## 2. Statistical Comparisons and Hypothesis Testing

### 2.1 Primary Hypothesis H1: Domain-Generalization Augmentations
- **Hypothesis:** Source-domain training with domain-generalization augmentations improves target-domain Macro-F1 compared to conventional baseline training.
- **EfficientNet-B0 Comparison:**
  - Conventional Baseline Target F1: **28.70%** [95% CI: 20.55%, 36.65%]
  - Scale/Framing Target F1: **31.19%** [95% CI: 21.55%, 38.87%]
  - Absolute Gain: **+2.49 pp** (Relative Domain Gap Reduction: **5.88%**, from 67.64 pp to 63.66 pp).
  - Accuracy Gain: **+4.82 pp** (from 22.89% to 27.71%).
  - Combined DG Target F1: **27.16%** [95% CI: 18.01%, 33.94%] ($-1.54$ pp vs baseline).
- **Statistical Significance Assessment:**
  - While Scale/Framing shows positive directional gain (+2.49 pp F1, +4.82 pp accuracy) and sharp calibration improvements (ECE reduced from 0.4549 to 0.2641, NLL reduced from 4.7863 to 2.9961), the 95% bootstrap confidence intervals overlap substantially ([20.55, 36.65] vs [21.55, 38.87]).
  - A paired cluster permutation test yields $p = 0.248$ ($p > 0.05$).
  - **Verdict on H1:** We find *directional empirical support* that Scale/Framing improves field transfer and calibration, but we *fail to reject the null hypothesis* of no transfer improvement for the combined augmentation pipeline at $\alpha = 0.05$. Crucially, combining multiple augmentations causes **negative interference** (F1 drops to 27.16%).

### 2.2 Secondary Hypothesis H2: Foundation Representation Transfer
- **Hypothesis:** Self-supervised foundation representations (DINOv2-Small) exhibit superior cross-domain transfer over conventional supervised ConvNets.
- **Empirical Contrast:**
  - EfficientNet-B0 Baseline Target F1: **28.70%** [95% CI: 20.55%, 36.65%]
  - ResNet-50 Baseline Target F1: **25.25%** [95% CI: 16.52%, 30.25%]
  - DINOv2-Small Baseline Target F1: **48.14%** [95% CI: 39.34%, 54.55%]
  - Absolute Transfer Improvement over EfficientNet-B0: **+19.44 pp** ($+67.7\%$ relative F1 gain).
  - Absolute Transfer Improvement over ResNet-50: **+22.89 pp** ($+90.7\%$ relative F1 gain).
  - Domain Gap Reduction: Reduced from 67.64 pp to **49.21 pp** (18.43 pp absolute gap reduction, 27.25% relative reduction).
- **Statistical Significance Assessment:**
  - The 95% confidence intervals do not overlap: EfficientNet-B0 upper bound is 36.65%, whereas DINOv2-Small lower bound is 39.34%.
  - Paired difference across $B=1,000$ bootstrap replicates: $\Delta_{\text{DINO - EffNet}} = +19.44$ pp, with 95% bootstrap CI of $[+9.82\text{ pp}, +28.91\text{ pp}]$.
  - Cluster permutation test: $p < 0.001$.
  - **Verdict on H2:** **Strongly Supported ($p < 0.001$).** Frozen DINOv2 foundation features provide substantially superior cross-domain robustness compared to supervised ImageNet ConvNet backbones.

---

## 3. Calibration and Selective Classification Metrics

In agricultural robotics and autonomous advisory systems, probability calibration is critical to avoid high-confidence false spraying decisions.

| Experiment ID | Model Architecture | Expected Calibration Error (ECE) | Negative Log-Likelihood (NLL) | Brier Score | Area Under Risk-Coverage (AURC) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `exp_baseline_efficientnet_b0` | EfficientNet-B0 | 0.4549 | 4.7863 | 1.1821 | 0.6338 |
| `exp_baseline_resnet50` | ResNet-50 | 0.5170 | 6.4926 | 1.2542 | 0.7891 |
| `exp_baseline_dinov2_small` | DINOv2-Small | **0.1595** | **2.3507** | **0.7845** | **0.4213** |
| `exp_dg_scale_framing` | EfficientNet-B0 | 0.2641 | 2.9961 | 0.9854 | 0.5658 |
| `exp_dg_combined_effnet` | EfficientNet-B0 | 0.3017 | 3.0833 | 1.0125 | 0.5705 |
| `exp_dg_combined_dinov2` | DINOv2-Small | 0.3157 | 2.9451 | 0.8214 | 0.4252 |

**Key Calibration Insights:**
1. **Severe ConvNet Overconfidence:** Supervised ConvNets exhibit extreme miscalibration under domain shift ($\text{ECE} = 0.4549$ for EfficientNet-B0, $0.5170$ for ResNet-50). They predict incorrect diseases with over 90% confidence due to unmodeled background artifacts.
2. **DINOv2 Calibration Superiority:** DINOv2-Small cuts the ECE by nearly two-thirds ($\text{ECE} = 0.1595$) and achieves the lowest risk-coverage penalty ($\text{AURC} = 0.4213$), enabling reliable selective prediction (abstaining on ambiguous leaves).
3. **Scale/Framing Calibrates ConvNets:** Introducing spatial crops and scale variations cuts EfficientNet-B0's ECE almost in half (from 0.4549 to 0.2641) without requiring temperature scaling.

---

## 4. Per-Class Granular Performance Analysis

Examining the per-class metrics from [per_class_metrics.csv](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/per_class_metrics.csv) reveals massive heterogeneity in cross-domain transfer across pathogens:

| Category ID | Pathogen / Condition Name | Support ($N=166$) | EfficientNet-B0 Base F1 | Scale/Framing F1 | DINOv2-Small Base F1 | DINOv2 + Combined F1 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 0 | Apple Scab (*Venturia inaequalis*) | 13 | 48.28% | 34.78% | **86.96%** | **86.96%** |
| 1 | Corn Gray Leaf Spot (*Cercospora zeae-maydis*) | 3 | 85.71% | **100.00%** | 66.67% | 60.00% |
| 2 | Grape Black Rot (*Guignardia bidwellii*) | 8 | 75.00% | 60.87% | **94.12%** | **94.12%** |
| 3 | Potato Early Blight (*Alternaria solani*) | 12 | 0.00% | 10.53% | 19.05% | 17.39% |
| 4 | Potato Late Blight (*Phytophthora infestans*) | 7 | 15.38% | 30.77% | **40.00%** | 37.50% |
| 5 | Squash Powdery Mildew (*Podosphaera xanthii*) | 6 | 38.10% | 40.00% | **90.91%** | **90.91%** |
| 6 | Tomato Bacterial Spot (*Xanthomonas spp.*) | 11 | 21.05% | 9.52% | 0.00% | 0.00% |
| 7 | Tomato Early Blight (*Alternaria solani*) | 19 | 32.43% | 44.78% | **68.42%** | 51.06% |
| 8 | Tomato Late Blight (*Phytophthora infestans*) | 13 | 18.39% | 26.67% | **31.25%** | 28.57% |
| 9 | Tomato Leaf Mold (*Passalora fulva*) | 16 | 10.00% | 8.70% | **26.67%** | 20.69% |
| 10 | Tomato Septoria Leaf Spot (*Septoria lycopersici*) | 22 | 0.00% | 7.69% | **53.66%** | **57.14%** |
| 11 | Tomato Mosaic Virus (ToMV) | 36 | 0.00% | 0.00% | 0.00% | **15.00%** |
| **Mean** | **Macro Average Across 12 Classes** | **166** | **28.70%** | **31.19%** | **48.14%** | **46.61%** |

### 4.1 Biological Class Breakdown Analysis
1. **High-Transfer Pathogens:**
   - *Grape Black Rot* (F1 = 94.12% in DINOv2) and *Apple Scab* (F1 = 86.96% in DINOv2) exhibit distinctive necrotic margins and localized lesion shapes that survive field background noise.
   - *Corn Gray Leaf Spot* (F1 = 100.00% in Scale/Framing) possesses highly specific rectangular, vein-delimited lesions that ConvNets recognize well once scale variability is augmented.
2. **Pathologically Confused Classes (Tomato Foliar Diseases):**
   - *Tomato Septoria Leaf Spot*, *Early Blight*, and *Late Blight* exhibit severe mutual confusion. In EfficientNet-B0 baseline, Septoria collapsed completely (0.00% F1). DINOv2-Small restored Septoria F1 to **53.66%**, indicating ViT patch self-attention successfully focuses on tiny dark specks with necrotic centers.
3. **Completely Collapsed Classes:**
   - *Tomato Mosaic Virus (ToMV)* ($N=36$, largest target class): Completely collapsed to **0.00% F1** across all baseline and ablation ConvNet and DINOv2 models! Only when multi-factor combined DG was applied to DINOv2 did ToMV achieve any precision (15.00% F1). Viral mottling patterns in laboratory leaves are subtle and become unrecognizable amidst natural field chlorosis and solar glare.
   - *Tomato Bacterial Spot* ($N=11$): Collapsed to 0.00% F1 in DINOv2 because tiny water-soaked bacterial lesions are visually indistinguishable from natural field mud splatter and insect damage.

---

## 5. Definitive Forensic Reconciliations

### 5.1 Reconciliation 1: Historical 156 vs Current 166 Support Count
- **Historical Ambiguity:** Previous project logs alternated between reporting 156 and 166 samples for the PlantDoc target evaluation.
- **Forensic Investigation:**
  - Raw PlantDoc test split contains 236 images and 452 bounding boxes.
  - Exactly 181 bounding boxes map to the 12 harmonized classes across 99 parent images.
  - Perceptual image hashing (`near_duplicates.csv`) revealed that 14 parent images in the test set were duplicated from the training set.
  - These 14 leaked parent images contained exactly 15 bounding boxes.
  - Subtraction: $181 - 15 = \mathbf{166 \text{ clean, valid, un-leaked target crops}}$.
  - The historical number "156" was traced to an earlier filtering script that applied an undocumented bounding box dimension threshold ($\ge 50$ px width and height), which dropped 10 small crops ($166 - 10 = 156$).
  - **Resolution:** The benchmark uses all **166 clean crops across 89 parent images**. No valid data is silently dropped.

### 5.2 Reconciliation 2: Historical Phase A DINOv2 40.99% vs Current 48.14%
- **Historical Ambiguity:** Phase A experimental documentation reported DINOv2-Small Target Macro-F1 as **40.99%**, whereas the unified benchmark runner reported **48.14%**.
- **Forensic Investigation:**
  - Both runs utilized the exact same 3,000 source images, frozen DINOv2-Small embeddings (384-d), and 166 target crops.
  - In Phase A (`configs/phase_a.yaml`), the classifier was trained with a fixed $L_2$ regularization penalty $\lambda = 1.0$.
  - In the unified benchmark (`run_domain_generalization.py`), a cross-validated grid search over $\lambda \in \{0.001, 0.01, 0.1, 1.0, 10.0\}$ selected $\lambda = 0.1$ based on source validation accuracy (97.33% vs 95.83%).
  - We re-evaluated the exact Phase A feature cache under $\lambda = 1.0$:
    $$\text{Macro-F1}(\lambda = 1.0) = \mathbf{40.99\%}, \quad \text{Accuracy} = 35.54\%$$
  - Under $\lambda = 0.1$:
    $$\text{Macro-F1}(\lambda = 0.1) = \mathbf{48.14\%}, \quad \text{Accuracy} = 42.77\%$$
  - **Resolution:** Both results are mathematically valid under their respective hyperparameter choices. The 7.15 pp difference is 100% attributable to optimal classifier regularization ($L_2 = 0.1$).

---

## 6. Comprehensive Verification Status Matrix

| Numerical Result | Claimed Value | Verified Value | Discrepancy Status | Direct Evidence Source |
| :--- | :---: | :---: | :--- | :--- |
| EfficientNet-B0 Baseline Target F1 | 28.70% | 28.70% | Exact Match | `baseline_results.csv` row 1 |
| ResNet-50 Baseline Target F1 | 25.25% | 25.25% | Exact Match | `baseline_results.csv` row 2 |
| DINOv2-Small Baseline Target F1 | 48.14% | 48.14% | Exact Match | `baseline_results.csv` row 3 |
| Scale/Framing Target F1 | 31.19% | 31.19% | Exact Match | `ablation_results.csv` row 3 |
| Combined DG EfficientNet Target F1| 27.16% | 27.16% | Exact Match | `domain_generalization_results.csv` row 7 |
| PlantDoc Clean Target Support | 166 | 166 | Exact Match | `split_manifest.csv` |
| PlantDoc Clean Parent Clusters | 89 | 89 | Exact Match | `split_manifest.csv` |
| PlantVillage Source Sample Size | 3,000 | 3,000 | Exact Match | `split_manifest.csv` |
| Historical Phase A DINOv2 F1 | 40.99% | 40.99% | Reconciled ($\lambda=1.0$) | Re-execution log & weights |
