# Phase A Experimental Protocol: Foundation Visual Representations

## 1. Research Context and Objective

**Project:** AgriTrust-AI  
**Workspace:** CROP SIGHT  
**Phase:** Phase A — Foundation Representations Benchmark  
**Author:** ML Research Engineer & Critical Research Collaborator  
**Date:** November 2026  

### 1.1 Central Research Question
Do stronger pretrained visual representations produce more transferable features for plant disease classification under laboratory-to-field domain shift?

Specifically:
1. How well do frozen self-supervised **DINOv2** representations separate the 12 approved plant disease classes compared to supervised modern convolutional representations (**ConvNeXt**)?
2. Do improvements on controlled laboratory validation data (PlantVillage) transfer to unstructured field photography (PlantDoc)?
3. Does the representation comparison provide empirical evidence supporting, weakening, or leaving unresolved the shortcut-learning hypothesis?

---

## 2. Experimental Models and Representation Families

To compare foundational representation alternatives under identical frozen feature extraction conditions, we benchmark two state-of-the-art vision architectures:

### 2.1 Model A: DINOv2 (Self-Supervised Vision Transformer)
- **Model Identifier:** `facebook/dinov2-small` (`dinov2_vits14`)
- **Pretrained Weights Source:** Hugging Face Hub (cached offline from Meta AI)
- **Architecture:** Vision Transformer (ViT-Small, patch size 14, 12 layers, 6 heads)
- **Parameter Count:** 22,056,576 parameters (frozen)
- **Embedding Dimension:** 384 (extracted from the `[CLS]` token)
- **Pretraining Objective:** Self-supervised learning (DINOv2 multi-crop, iBOT masked image modeling) on LVD-142M (142 million uncurated images without human class labels).

### 2.2 Model B: ConvNeXt (Modern Supervised Convolutional Network)
- **Model Identifier:** `torchvision.models.convnext_tiny`
- **Pretrained Weights Source:** TorchVision Hub (`ConvNeXt_Tiny_Weights.DEFAULT`)
- **Architecture:** Modernized Convolutional Network (7x7 depthwise convolutions, inverted bottleneck, LayerNorm, GELU)
- **Parameter Count:** 28,589,128 parameters (frozen)
- **Embedding Dimension:** 768 (extracted from the global spatial average pooling layer)
- **Pretraining Objective:** Supervised classification cross-entropy on ImageNet-1K (1.28 million labeled images).

### 2.3 Methodological Framing & Causal Attribution Warning
DINOv2 and ConvNeXt differ in three fundamental dimensions:
1. **Architecture:** Vision Transformer (multi-head self-attention) vs. ConvNet (large-kernel depthwise convolutions).
2. **Pretraining Data:** LVD-142M uncurated images vs. ImageNet-1K curated images.
3. **Pretraining Objective:** Self-supervised token distillation vs. Supervised 1000-class cross-entropy.

Therefore, an empirical difference in cross-domain transfer cannot be causally attributed solely to self-supervised learning over supervised learning. The primary experiment is rigorously framed as a comparison of **pretrained visual representation alternatives**.

---

## 3. Dataset Specifications and Leakage Constraints

### 3.1 Approved Harmonized Taxonomy (12 Classes)
The benchmark strictly enforces the 12 biologically approved classes formalized in `data/processed/manifests/shared_classes.json`:

| Class ID | Canonical Disease Name | PlantVillage Source Class | PlantDoc Target Category |
| :---: | :--- | :--- | :--- |
| **0** | Apple scab (*Venturia inaequalis*) | `Apple___Apple_scab` | `Apple Scab Leaf` |
| **1** | Corn Gray leaf spot (*Cercospora zeae-maydis*) | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | `Corn Gray leaf spot` |
| **2** | Grape Black rot (*Guignardia bidwellii*) | `Grape___Black_rot` | `grape leaf black rot` |
| **3** | Potato Early blight (*Alternaria solani*) | `Potato___Early_blight` | `Potato leaf early blight` |
| **4** | Potato Late blight (*Phytophthora infestans*) | `Potato___Late_blight` | `Potato leaf late blight` |
| **5** | Squash Powdery mildew (*Podosphaera xanthii*) | `Squash___Powdery_mildew` | `Squash Powdery mildew leaf` |
| **6** | Tomato Bacterial spot (*Xanthomonas spp.*) | `Tomato___Bacterial_spot` | `Tomato leaf bacterial spot` |
| **7** | Tomato Early blight (*Alternaria solani*) | `Tomato___Early_blight` | `Tomato Early blight leaf` |
| **8** | Tomato Late blight (*Phytophthora infestans*) | `Tomato___Late_blight` | `Tomato leaf late blight` |
| **9** | Tomato Leaf mold (*Passalora fulva*) | `Tomato___Leaf_Mold` | `Tomato mold leaf` |
| **10** | Tomato Septoria leaf spot (*Septoria lycopersici*) | `Tomato___Septoria_leaf_spot` | `Tomato Septoria leaf spot` |
| **11** | Tomato mosaic virus (*ToMV*) | `Tomato___Tomato_mosaic_virus` | `Tomato leaf mosaic virus` |

### 3.2 Source Domain (PlantVillage) Leakage Controls
- **Image Pool:** 14,290 images across the 12 approved classes.
- **Grouping Unit:** `specimen_tag` extracted from image filenames (e.g. `RS_HL 6271`). Multi-shot capture series of identical leaf specimens are grouped together.
- **Split Protocol:** Stratified Group 5-Fold Cross-Validation (`StratifiedGroupKFold`, seed=42). Images sharing identical specimen series or near-duplicate hashes cannot appear in both train and validation splits.
- **Primary Evaluation Split:** Fold 0 (Train: 11,432 images; Validation: 2,858 images).

### 3.3 Target Domain (PlantDoc) Benchmark Isolation
- **Dataset Format:** Local Hugging Face Arrow table (`data/PlantDoc/`).
- **Target Partition:** Clean Test Set extracted exclusively from the official PlantDoc test partition.
- **Leakage Quarantine Protocol:** As audited in `reports/data_audit/near_duplicates.csv`, 14 test parent images share exact perceptual hashes with PlantDoc train images (`PlantDoc_Train_Test_Leakage`). All bounding-box crops originating from these 14 parent images are strictly quarantined.
- **Sample Accounting:**
  - Total raw test crops matching shared categories: 181
  - Quarantined leaked crops: 15 (across 14 parent images)
  - **Clean Test Benchmark: Exactly 166 crops across 89 parent photograph clusters.**
- **Isolation Constraint:** Target test crops and labels are strictly isolated during training, model selection, hyperparameter tuning, and embedding standardization.

---

## 4. Linear Probe Training Protocol

To evaluate representation quality without altering backbone features:
1. **Backbone Status:** Frozen in inference mode (`torch.inference_mode()`, `model.eval()`).
2. **Feature Normalization:** Standardized using source training split mean and standard deviation:
   $$z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}} + \epsilon}$$
3. **Linear Architecture:** Single linear projection layer: $f(z) = W z + b$ where $W \in \mathbb{R}^{12 \times D}$.
4. **Optimization:** L-BFGS optimizer with strong Wolfe line search, maximum 500 iterations, tolerance gradient $10^{-5}$.
5. **Loss & Regularization:** Multinomial Cross-Entropy with balanced class weighting and L2 weight penalty:
   $$\mathcal{L}(W) = -\sum_{i=1}^N w_{y_i} \log \left(\frac{e^{w_{y_i}^T z_i + b_{y_i}}}{\sum_j e^{w_j^T z_i + b_j}}\right) + \frac{\lambda}{2} \|W\|_F^2$$
   Hyperparameter $\lambda = 1.0$ is verified via validation grid search.

---

## 5. Metrics and Statistical Methodology

### 5.1 Classification Metrics
- **Class-Balanced Macro-F1:** Arithmetic mean of F1 scores across all 12 classes (primary diagnostic metric):
  $$\text{Macro-F1} = \frac{1}{12} \sum_{c=0}^{11} \text{F1}_c$$
- **Balanced Accuracy:** Macro-averaged recall across classes.
- **Top-1 Accuracy:** Standard classification accuracy.
- **Per-Class Precision, Recall, F1, and Support.**

### 5.2 Prediction Reliability Metrics
- **Expected Calibration Error (ECE):** Evaluated over 10 equal-width confidence bins:
  $$\text{ECE} = \sum_{m=1}^{10} \frac{|B_m|}{N} |\text{acc}(B_m) - \text{conf}(B_m)|$$
- **Negative Log-Likelihood (NLL):** Multi-class cross-entropy on evaluation targets.
- **Brier Score:** Mean squared error between predicted softmax distribution and one-hot ground truth:
  $$\text{Brier} = \frac{1}{N} \sum_{i=1}^N \sum_{c=0}^{11} (p_{i,c} - y_{i,c})^2$$
- **Area Under Risk-Coverage Curve (AURC):** Measures selective classification risk under confidence-based abstention.

### 5.3 Cluster-Level Bootstrap and Paired Statistical Testing
Because multiple bounding-box crops in PlantDoc originate from the same parent photograph (sharing identical lighting, sensors, and soil backgrounds), naive crop-level bootstrapping violates independence assumptions and produces spuriously narrow intervals.

- **Cluster Bootstrapping:** We resample unique **parent photograph clusters** ($N=89$) with replacement over $B = 1,000$ iterations.
- **Paired Comparison:** For the difference $\Delta = \text{Metric}(\text{DINOv2}) - \text{Metric}(\text{ConvNeXt})$, paired cluster-level resampling computes the empirical 95% confidence interval $[\Delta_{0.025}, \Delta_{0.975}]$ and two-tailed empirical $p$-value.
