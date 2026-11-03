# 01 — Problem Statement and Objectives

## 1. Executive Summary & Context
Agricultural plant pathology increasingly relies on deep learning computer vision models to diagnose crop diseases early and mitigate catastrophic yield losses. However, the standard academic paradigm relies predominantly on controlled laboratory image datasets, most notably **PlantVillage** (Hughes & Salathé, 2015), which features excised plant leaves captured against homogeneous, sterile gray or black backgrounds under standardized diffuse lighting.

When models trained on such controlled datasets are evaluated in actual agronomic settings—or against natural field-photograph benchmarks like **PlantDoc** (Singh et al., 2019)—classification accuracy drops precipitously, frequently collapsing from over 98% in-domain to under 25% out-of-domain. 

The **AgriTrust-AI** project was established to systematically investigate this laboratory-to-field domain shift, understand its root causes, and develop reliable, explainable, and trustworthy computer vision frameworks for real-world agricultural deployment.

---

## 2. The Laboratory-to-Field Domain Shift Problem

### 2.1 The Two Visual Domains

| Domain Property | Source Domain (Laboratory / PlantVillage) | Target Domain (Field / PlantDoc) |
| :--- | :--- | :--- |
| **Capture Environment** | Controlled indoor laboratory setting | Uncontrolled outdoor fields, orchards, gardens |
| **Background Surface** | Monochromatic gray/black studio boards | Cluttered soil, weeds, sky, human hands, irrigation |
| **Specimen Condition** | Single excised leaf, flattened, centered | Whole plants, overlapping leaves, stems, fruits |
| **Illumination** | Diffuse, standardized indoor lighting | Harsh sunlight, deep shadows, specular glare, dusk |
| **Camera Geometry** | Standardized perpendicular planar angle | Variable angles, oblique perspectives, variable distances |
| **Symptom Presentation** | Centered, high resolution, isolated lesions | Scale-variant, partially occluded, multi-pathogen spots |

### 2.2 The Silent Failure Mode
Traditional convolutional neural networks (e.g., ResNet, ConvNeXt) and vision transformers (e.g., Swin, ViT) optimize empirical risk over their training distribution. In laboratory settings, high diagnostic accuracy can be attained by exploiting spurious shortcuts—such as leaf contour silhouettes, standardized lighting artifacts, or background coloration.

When deployed in field conditions:
1. **Accuracy Collapses:** Test performance drops catastrophically (as documented empirically in Phase 2, plunging from 92.04% source validation F1 to 20.18% field target F1).
2. **Pathological Overconfidence:** Softmax probabilities remain deceptively elevated ($>0.85$) even on blatantly incorrect predictions, defeating naive confidence thresholding.
3. **Unexplainable Attributions:** Gradient-based attribution heatmaps (Grad-CAM) frequently attend to background foliage, soil, or framing borders rather than pathological lesions.

---

## 3. Original Research Direction vs. The Critical Research Pivot

### 3.1 The Original Phase 1/Phase 2 Proposition
The original trajectory of AgriTrust-AI was structured around algorithmic remediation:
- **Hypothesis:** Applying unsupervised domain adaptation (UDA) methods—specifically Deep Correlation Alignment (Deep CORAL)—combined with post-hoc calibration (temperature scaling), energy-based out-of-distribution (OOD) detection, conformal prediction sets, and Grad-CAM visual explanations would bridge the domain gap.
- **Limitation of the Original Roadmap:** As revealed by critical literature review and Phase 2 empirical findings, applying off-the-shelf domain adaptation algorithms treats the domain gap as an abstract feature distribution mismatch. This ignores the physical and photographic reality of the agricultural image: does the model fail because the background changed, because the leaf is smaller, because the camera is tilted, or because the model never learned the symptom morphology in the first place?

### 3.2 The Methodological Pivot: Controlled Factorial Attribution
Rather than prematurely optimizing complex adaptation algorithms on noisy cross-dataset transfers, the research pivoted to an empirical decomposition question:

> **New Central Research Question:**  
> *"For models trained on controlled laboratory specimens (PlantVillage), how much of the performance degradation observed on natural field images (PlantDoc) is quantitatively attributable to:*
> 1. *Image framing and surrounding contextual background clutter?*
> 2. *Leaf scale and spatial downsampling resolution?*
> 3. *Background coloration and texture shortcuts?*
> 4. *Inherent target-domain annotation ambiguity and visual complexity?*
> 5. *True pathological feature distribution shift?"*

---

## 4. Formal Research Hypotheses

The AgriTrust-AI research baseline establishes four testable hypotheses:

1. **Hypothesis $H_1$ (Contextual Disentanglement):**  
   Cropping field images tightly around leaf lesions will improve out-of-domain transfer accuracy compared to uncropped parent images, because the elimination of background clutter removes non-leaf spurious features.  
   *(Result: Refuted empirically; tight crops actually decrease accuracy relative to loose crops due to loss of plant structure context).*

2. **Hypothesis $H_2$ (Scale-Resolution Dominance):**  
   A significant proportion of the laboratory-to-field performance drop is driven by the physical scale disparity between large, high-resolution laboratory leaves ($>1000\times1000$ px) and tiny field bounding-box crops downsampled to $224\times224$ px.  
   *(Result: Supported; scale downsampling accounts for roughly 19.8% of the total domain degradation).*

3. **Hypothesis $H_3$ (Domain Invariant Normalization via AdaBN):**  
   Recalibrating batch normalization statistics on target-domain data without modifying network weights will recover a substantial portion of the domain gap without risk of catastrophic forgetting.  
   *(Result: Supported; AdaBN yielded a $+30.8\%$ relative F1 improvement).*

4. **Hypothesis $H_4$ (In-Domain Complexity Ceiling):**  
   The performance ceiling on PlantDoc is severely constrained by label noise and visual ambiguity in the dataset itself, meaning even a target-trained model cannot exceed moderate accuracy.  
   *(Result: Supported; supervised target training reaches a ceiling of 50.88% F1).*

---

## 5. Scope Boundaries

To maintain rigorous scientific validity, the scope of the AgriTrust-AI research baseline is strictly bounded:

### In Scope
- Audited 12-class biologically harmonized taxonomy between PlantVillage and PlantDoc.
- Leakage-controlled spatial grouping (image-level clustering to prevent test contamination).
- Factorial decomposition of context, background, scale, and normalization shifts.
- Evaluation using reliability-aware metrics (AURC, ECE, Selective Risk, Class-balanced Macro-F1).
- Reproducible, automated dataset auditing and validation pipelines.

### Out of Scope
- Unvalidated 38-to-29 class mappings that conflate different pathogens or biological structures.
- Naive random splitting of bounding-box crops originating from identical source photographs.
- Black-box commercial API reliance.
- Front-end web development, mobile applications, or real-time edge hardware deployment prior to scientific validation.
