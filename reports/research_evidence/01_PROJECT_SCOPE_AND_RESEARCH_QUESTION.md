# 01 — Project Scope, Research Questions, and Hypotheses

**Project:** AgriTrust-AI / CROP SIGHT  
**Working Title:** *Evaluating Domain Generalization and Foundation Representations for Foliar Plant Disease Classification Under Laboratory-to-Field Distribution Shift*  
**Repository Working Directory:** `c:\Users\princ\ALL PROGRAMS\Crop Sight`  
**Document Series:** Academic Research Evidence Package (Document 01 of 09)  
**Date of Verification:** 20 November 2026  
**Status:** FORENSICALLY AUDITED & VERIFIED  

---

## 1. Project Title & Identity

- **Academic Project Name:** AgriTrust-AI (`CROP SIGHT`)
- **Primary Research Domain:** Agricultural Computer Vision / Applied Deep Learning in Plant Pathology
- **Core Investigation:** Laboratory-to-Field Out-of-Distribution Transfer
- **Source Domain (Laboratory):** PlantVillage (Standardized studio photography of detached leaves on neutral backgrounds)
- **Target Domain (Field):** PlantDoc (Unconstrained in-situ agricultural field photography)

---

## 2. Research Problem & Motivation

Foliar plant disease diagnostics via deep neural networks have consistently reported near-perfect classification accuracies ($>95\text{--}99\%$) when trained and evaluated on benchmark laboratory collections such as **PlantVillage**. In such datasets, leaves are detached, mounted flat against uniform white or grey backboards, illuminated by diffuse artificial light, and centrally framed.

However, real-world deployment on mobile cameras in natural fields (**PlantDoc**) causes standard deep classifiers to suffer severe diagnostic collapse. Real-world agricultural field photography presents visual confounders absent from laboratory conditions:
1. **Unconstrained Illumination:** Direct high-angle solar glare, variable color temperatures, and deep canopy shadow cast.
2. **Context Clutter & Foliar Backgrounds:** Co-occurring soil, weeds, wooden stakes, plastic mulch, and healthy canopy leaves.
3. **Sensor & Acquisition Variability:** Severe variation in camera sensors, focus distances, and perspective angles.
4. **Scale & Resolution Disparities:** In laboratory photography, a single leaf dominates $256 \times 256$ pixels. In natural field shots, individual infected leaves often occupy small sub-regions ($<15\%$ of total frame area), suffering massive loss of fine necrotic margin details when resized.
5. **Pathological Complexity:** Co-occurring infections, pesticide deposits, physiological yellowing, and natural abiotic leaf senescence.

Under standard empirical training, convolutional neural networks learn **spurious correlations and shortcuts**—such as relying on artificial background contours, silhouette edges, or color tones—rather than true pathological lesion morphology. When presented with field photographs, standard classifiers experience catastrophic accuracy collapse alongside dangerous, uncalibrated **high-confidence misclassifications**.

---

## 3. Investigated Research Gap

While numerous papers evaluate transfer learning between plant datasets, prior literature exhibits severe methodological shortcomings:
1. **Unchecked Data Leakage:** In multi-leaf object datasets like PlantDoc, multiple crops extracted from the same parent photograph share identical sensor noise, illumination, and background foliage. Random crop-level partitioning creates extreme spatial contamination across train and test sets.
2. **Label Misalignment:** Many benchmarks indiscriminately map generic field leaf categories (`Tomato leaf`, `Apple leaf`) to healthy laboratory controls (`<crop>___healthy`), which is phytopathologically invalid (non-symptomatic foliage from infected fields does not certify certified disease-free tissue).
3. **Unvalidated Augmentation Claims:** Stacking generic data augmentations without controlled ablation obscures whether specific transformation families actually alleviate physical distribution shifts or merely induce negative feature interference.
4. **Foundation Pretraining Transfer in Agriculture:** While self-supervised vision transformers (e.g., DINOv2) have demonstrated strong zero-shot and out-of-distribution transfer on general computer vision benchmarks, their comparative transfer efficacy against supervised CNN representations in foliar pathology under strict leakage controls remains insufficiently quantified.

*(Note: Comprehensive cross-literature positioning against competing published UDA benchmarks remains ongoing as formal literature review chapters are finalized).*

---

## 4. Formal Research Questions

### Primary Research Question (RQ1)
> *Can carefully designed, domain-generalization augmentations during source-domain training reduce the catastrophic performance degradation experienced by deep plant disease classifiers transferring from laboratory studio images to real-world field photographs, without access to target-domain data?*

### Secondary Research Question (RQ2)
> *How do individual domain-generalization transformation families (appearance/illumination, image quality/blur, scale/framing) contribute to target transfer, and does combining them yield complementary improvement or negative interference?*

### Tertiary Research Question (RQ3)
> *Does a frozen self-supervised foundation representation (DINOv2-Small ViT-S/14) provide fundamentally superior out-of-domain feature generalizability and prediction reliability compared to modern supervised convolutional backbones (EfficientNet-B0, ResNet-50)?*

---

## 5. Research Hypotheses

### Hypothesis 1 (H1 — Primary Hypothesis)
$$\text{H1: } \text{Macro-}F_1(\text{Source Model + Domain Generalization Augmentation}, \mathcal{D}_{\text{target}}) > \text{Macro-}F_1(\text{Source-Only Baseline}, \mathcal{D}_{\text{target}})$$
*Source-domain training with realistic domain-generalization augmentations improves target-domain diagnostic performance on unseen field images compared with conventional source-only baseline training.*

- **Experimental Outcome:** **SELECTIVELY SUPPORTED.**  
  Scale & Framing Augmentation improved target Macro-F1 on EfficientNet-B0 from **28.70% to 31.19%** ($+2.49$ percentage points) and Top-1 accuracy from **22.89% to 27.71%** ($+4.82$ pp), reducing the domain gap from $67.64$ pp to $63.66$ pp. However, photometric transformations (blur, noise, color jitter) did not improve transfer, and stacking all augmentations together resulted in negative interference (27.16% F1).

### Hypothesis 2 (H2 — Secondary Foundation Hypothesis)
$$\text{H2: } \text{Macro-}F_1(\text{Frozen DINOv2-Small}, \mathcal{D}_{\text{target}}) > \text{Macro-}F_1(\text{Supervised CNNs}, \mathcal{D}_{\text{target}})$$
*Self-supervised vision foundation representations (DINOv2-Small) provide superior out-of-domain feature invariance, higher field transfer Macro-F1, and lower calibration error than supervised convolutional backbones.*

- **Experimental Outcome:** **STRONGLY SUPPORTED.**  
  DINOv2-Small achieved **48.14%** target Macro-F1 and **42.77%** Top-1 Accuracy ($+19.44$ pp Macro-F1 over EfficientNet-B0 and $+22.89$ pp over ResNet-50), with Expected Calibration Error reduced from $0.4549$ down to $0.1595$ ($p < 0.001$).

---

## 6. Research Objectives & Deliverables

1. **Forensic Leakage & Label Harmonization:** Harmonize PlantVillage and PlantDoc to a strict subset of 12 biologically identical disease categories; quarantine 14 contaminated parent test photographs (15 crops); establish a clean evaluation benchmark ($N=166$ crops across 89 parent clusters).
2. **Reproducible Baseline Quantification:** Establish audited source-only baselines across EfficientNet-B0, ResNet-50, and DINOv2-Small, rigorously quantifying the laboratory-to-field performance drop.
3. **Controlled Augmentation Ablation Study:** Systematically isolate and evaluate three distinct transformation families (Appearance, Quality, Scale) alongside a combined strategy, holding model architecture and evaluation protocols strictly constant.
4. **Metrological & Uncertainty Evaluation:** Quantify performance using Macro-F1, Balanced Accuracy, Top-1 Accuracy, ECE, Brier score, NLL, AURC, and paired 1,000-iteration parent-cluster bootstrapping with 95% confidence intervals.
5. **Traceable Academic Evidence Package:** Produce complete, auditable research documentation, configuration files, dataset manifests, and CSV logs to enable third-party reproducibility.

---

## 7. Scope & Explicit Boundary Definition

### What This Project IS:
- A controlled empirical and statistical investigation into the components of laboratory-to-field domain shift in foliar computer vision.
- A rigorous comparison of inductive biases (convolutional feature extraction vs. self-supervised patch-level vision transformers) under distribution shift.
- An auditable benchmark establishing verified baselines and negative results on public agricultural datasets.

### What This Project IS NOT (Boundary Conditions):
- It is **NOT** a claim of commercial deployment readiness.
- It is **NOT** an algorithm claiming to have "solved" the domain shift problem (a $\sim 49$ pp domain gap remains even for DINOv2).
- It is **NOT** a generalizer to all global crop species, unrepresented pathogens, or diverse geographical regions (only 12 specific crop-disease classes across 5 crops are evaluated).
- It does **NOT** rely on synthetic leaf background masking during inference, having proven that artificial segmentation masks introduce high-frequency boundary artifacts that degrade CNN performance.
