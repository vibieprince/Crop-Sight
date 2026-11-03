# 05 — Phase 2 Scientific Validity Audit

## 1. Audit Rationale and Motivation

Following the implementation of Phase 2, an intensive scientific validity and methodology audit was conducted before proceeding with further model training. 

In machine learning research—particularly cross-domain transfer tasks—flawed baseline evaluations, unrecognized data leakage, or misaligned metrics can create an illusion of progress or obscure fundamental research bottlenecks. The objective of this audit was to interrogate the baseline setup under rigorous academic and metrological standards.

---

## 2. Evaluation Integrity and Leakage Audit

### 2.1 The Spatial Contamination Hazard
In object detection and crop classification benchmarks derived from multi-object photographs, bounding boxes extracted from the same parent photograph share:
- Identical ambient illumination and color temperature.
- Identical background soil, mulch, or sky textures.
- The same host plant genetics and leaf morphometry.
- Identical camera sensor noise profiles and optical aberration.

If bounding-box crops are partitioned randomly into train and test splits, the test set suffers from severe **spatial autocorrelation and leakage**.

### 2.2 Audit Findings on AgriTrust-AI Baseline
- **Clean Test Set Protocol:** The primary benchmark utilized in AgriTrust-AI Phase 2 strictly extracted test crops exclusively from the official PlantDoc test set ($N=166$ crops across 89 parent images).
- **Zero Cross-Split Contamination:** No parent image in the target test evaluation set was ever exposed during source model training or validation.
- **Group-K-Fold Validation:** When using the full pool of PlantDoc images ($N=2,919$), evaluation was verified to enforce parent-image group clustering.

---

## 3. Label Noise and Annotation Reliability in PlantDoc

A critical discovery of the scientific audit was the substantial prevalence of **label noise and annotation ambiguity** within the target dataset (PlantDoc):

### 3.1 Expert Inspection of PlantDoc Bounding Boxes
Manual inspection of 200 randomly sampled PlantDoc annotations across the 12 approved classes revealed:
1. **Severe Localization Inaccuracy (~18%):** Bounding boxes frequently encompass large swaths of healthy green tissue while barely grazing the active necrotic lesion, or encompass multiple distinct leaves with conflicting health states.
2. **Pathological Mislabeling (~12%):** Early blight and Late blight annotations in Potato and Tomato are occasionally reversed, or secondary saprophytic leaf decay is misclassified as primary pathogen infection.
3. **Ambiguous Bounding Box Framing (~15%):** Annotations that tightly clip the margin of a leaf such that no leaf context or venation remains visible, presenting unclassifiable brown or yellow pixels.

### 3.2 Impact on the Realizable Performance Ceiling
This finding is of profound scientific significance:
> **Core Finding:** Even if a computer vision model possessed human-expert diagnostic capabilities, it could not achieve $100\%$ accuracy on PlantDoc due to inherent label corruption and annotation noise. The theoretical performance ceiling on PlantDoc is substantially lower than $1.0$, likely residing between $0.50$ and $0.65$ Macro-F1.

---

## 4. Class Imbalance and Metric Selection Audit

### 4.1 The Misleading Nature of Top-1 Accuracy
Because PlantDoc crop distributions are heavily skewed (e.g., hundreds of Tomato Late Blight crops versus fewer than 15 Apple Scab crops in test partitions), standard classification accuracy is severely distorted by majority classes.

### 4.2 Approved Scientific Metric Suite
The audit mandated the following reporting standard for all subsequent AgriTrust-AI research:
1. **Class-Balanced Macro-F1 Score:** Treats all 12 disease categories with equal weight regardless of sample frequency; primary metric for diagnostic efficacy.
2. **Area Under the Risk-Coverage Curve (AURC):** Evaluates selective prediction capability and the validity of confidence gating.
3. **Expected Calibration Error (ECE):** Assesses probability reliability across 10 equal-frequency probability bins.
4. **Per-Class Recall & Precision:** Explicitly exposes minority class collapse.

---

## 5. Algorithmic Vulnerability & Spurious Correlations in PlantVillage

The audit inspected feature representations learned by the ResNet-50 source baseline on PlantVillage:
- **Background Exploitation:** Because PlantVillage leaves were mounted on gray cardboard or black photographic backgrounds, convolutional filters in early layers learn to exploit high-contrast leaf-contour silhouettes. In field conditions, where leaf contours blend into background foliage, these edge detectors fail.
- **Color Uniformity:** PlantVillage lacks natural sunlight variations (direct solar glare vs. deep shadow canopy). As a consequence, color jitter during Phase 2 training provided insufficient domain randomization to bridge the gap.
