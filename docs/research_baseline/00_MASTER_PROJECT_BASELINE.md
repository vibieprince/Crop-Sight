# AgriTrust-AI: Master Project Baseline & Research Synthesis
## Document 00: Unified Project Overview, Conceptual Architecture, and Navigation Index

**Project:** AgriTrust-AI (`CROP SIGHT`)  
**Working Title:** *Disentangling Context from Symptom in Laboratory-to-Field Plant Disease Transfer: A Leakage-Audited Factorial Study with Reliability Metrics*  
**Date of Synthesis:** November 2026  
**Auditor / Archivist:** Senior Research Software Engineer & ML Research Archivist  
**Repository State:** Post-Phase-1 Baseline Restoration & Consolidated Research Knowledge Base  

---

## 1. Project Identity & Purpose

**AgriTrust-AI** is a research framework investigating the diagnostic reliability and generalization of deep computer vision models for foliar crop disease classification under **laboratory-to-field domain shifts**.
 
### Why Does This Project Exist?
Modern deep learning classifiers achieve extraordinary top-1 accuracy (exceeding 98–99%) on curated laboratory leaf datasets such as **PlantVillage**. However, when these models are evaluated on in-the-wild agricultural field photography (e.g., **PlantDoc**), classification performance collapses drastically—in our empirically audited benchmark, from **92.04%** source validation Macro-$F_1$ down to **20.18%** on clean target test leaves.

Real-world field images present confounding visual artifacts absent from laboratory imagery:
- Variable, unconstrained solar illumination and cast shadows.
- Complex backgrounds containing soil, weeds, mulch, and neighboring plants.
- Multiple overlapping leaves at differing focal planes and distances.
- Severe occlusion and non-uniform camera sensor resolutions.
- Co-occurring physiological stressors (nutrient deficiencies mimicking fungal lesions).

Under these conditions, standard convolutional neural networks often exhibit **shortcut learning**—relying on background characteristics or illumination artifacts rather than genuine pathological lesion morphology—while producing severe, uncalibrated **overconfidence on incorrect predictions**.

AgriTrust-AI was conceived not merely to train another empirical classifier, but to systematically investigate why models fail under distribution shift, quantify the sources of failure, and develop an **uncertainty-aware, explainable decision workflow** that abstains from low-confidence predictions and recommends expert agronomist review.

---

## 2. Evolution of the Central Research Question

```
  Phase 1-2 Roadmap (Algorithmic Assumption)       Research Pivot (Factorial Causal Attribution)
┌──────────────────────────────────────────┐     ┌──────────────────────────────────────────────┐
│ Hypothesis: Standard UDA (Deep CORAL)   │     │ Hypothesis: Decompose domain gap into        │
│ + Temperature Scaling + Grad-CAM        │ ──► │ constituent physical & statistical factors:  │
│ + Abstention solves lab-to-field shift.  │     │ Context Clutter vs Leaf Scale vs             │
│ [Found to heavily overlap prior art]     │     │ Artificial Edge Artifacts vs Covariate Shift.│
└──────────────────────────────────────────┘     └──────────────────────────────────────────────┘
```

### Initial Central Question
> *"Can an uncertainty-aware and explainability-informed domain-adaptive workflow improve the reliability of multi-crop disease classification under laboratory-to-field domain shift compared with a source-only baseline?"*

### Revised Causal Research Question (Following Literature Review & Validity Audit)
> *"For PlantVillage-trained models, how much of the performance collapse observed on PlantDoc is causally attributable to: (1) surrounding contextual background clutter, (2) leaf scale and downsampling distortion, (3) background invariance, (4) test-time feature realignment, and (5) in-domain visual task complexity; and how do these factors influence probability calibration, overconfidence, and selective prediction risk?"*

---

## 3. High-Level Summary of Datasets & Benchmarks

1. **Source Domain — PlantVillage:**
   - **Path:** `data/PlantVillage/raw/color/`
   - **Audited Images:** 54,305 controlled photographs across 38 original classes and 14 crops.
   - **Characteristics:** Detached leaves, uniform backing boards (gray/white), fixed diffuse lighting.
   - **Role:** Supervised source training and 5-fold cross-validation.
2. **Target Domain — PlantDoc:**
   - **Path:** `data/PlantDoc/` (Hugging Face Dataset format stored in Arrow).
   - **Audited Images:** 2,578 parent images (2,342 train, 236 test), 3,127 bounding-box annotations across 29 categories.
   - **Characteristics:** In-situ agricultural field photography, complex background foliage, multiple leaves.
   - **Role:** Unsupervised target domain and out-of-domain evaluation.
3. **Cross-Dataset Label Harmonization:**
   - Harmonized to **12 approved shared classes** grounded in pathogen biology (4 Tomato, 2 Potato, 2 Corn, 3 Apple, 1 Grape).
   - Filtered 11 uninformative "generic leaf" categories (e.g., `Tomato leaf`, `Apple leaf`) to prevent false healthy associations.
   - Quarantined 10 leaked parent test images (15 crops) that shared near-duplicate pHash clusters with training images.

---

## 4. Key Empirical Discoveries from the Experimental Program

Across the completed audit, baseline, and factorial attribution stages, several counter-intuitive, foundational discoveries were established:

1. **Cross-Dataset Independence Proven:**
   Exhaustive SHA-256 and perceptual pHash auditing across all 14,290 approved PlantVillage images and 2,578 PlantDoc images established **zero exact duplicates** and **zero true perceptual near-duplicates**, confirming that PlantDoc is a genuinely independent external target benchmark.
2. **Context Clutter is Not the Degradation Vector:**
   Expanding bounding box margins (from 0% tight leaf crop to 10%, 25%, 50%, and full parent image) did **not** decrease performance. Macro-$F_1$ rose from **0.2018** (tight) to **0.2056** (50% margin) and **0.2492** (full parent image). Contextual foliage actually provides stabilizing spatial priors.
3. **Leaf Scale Downsampling is a Major Silent Confounder:**
   Isolating leaf scale by padding tight crops with neutral fill (Scale-Matched Control) caused Macro-$F_1$ to collapse from **0.2056** to **0.0598** ($\Delta = -0.1458$, $p = 0.0005$). In natural field photography, leaves occupy small sub-regions; downsampling field frames to $224 \times 224$ destroys fine lesion margins.
4. **Foliar Masking Fails Due to Convolutional Edge Artifacts:**
   Replacing non-foliar pixels with neutral gray collapsed Macro-$F_1$ to **0.0433** (worse than the unsegmented tight crop of 0.2018). Artificial segmentation boundaries generate high-frequency edge gradients that dominate CNN activations.
5. **Adaptive Batch Normalization (AdaBN) Delivers Immediate Gains:**
   Updating running Batch Normalization statistics using unlabeled target training crops boosted Macro-$F_1$ from **0.2018** to **0.2640** ($+0.0622$, a $+30.8\%$ relative gain) with zero backpropagation and strictly frozen weights.
6. **Empirical In-Domain Ceiling is Substantially Lower than Lab Accuracy:**
   An EfficientNet-B0 trained directly on target-domain PlantDoc crops achieved **0.5088** Macro-$F_1$ (51.20% Top-1 Accuracy), proving that roughly $41.2\%$ of the gap between lab ($92.04\%$) and transfer ($20.18\%$) is attributable to the inherent visual ambiguity and multi-symptom complexity of field photography.

---

## 5. Domain Gap Causal Decomposition

Synthesizing the experimental branches yields the following mathematical decomposition of the total **0.7186** Macro-$F_1$ laboratory-to-field performance gap ($0.9204 \to 0.2018$):

| Component | Share of Gap | Underlying Mechanism |
| :--- | :--- | :--- |
| **Residual Domain Feature Shift** | **57.3%** | Photometric, sensor, lighting, and morphology mismatch between lab and field leaves. |
| **Target Dataset Ambiguity / Inherent Noise** | **22.9%** | Multi-pathogen infections, physiological stress, and annotator uncertainty in PlantDoc. |
| **Leaf Scale & Downsampling Distortion** | **19.8%** | Resolution reduction when small leaf objects are resized to standard CNN inputs. |
| **Context Framing & Surrounding Clutter** | **0.0%** | Non-foliar background clutter does not degrade transfer; framing provides spatial continuity. |

---

## 6. Project Timeline & Phase Status

| Phase / Stage | Timeframe | Focus & Objectives | Status | Key Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | Nov 2026 | Dataset Auditing, Integrity, 12-Class Harmonization, Duplicate Detection | **Completed** | Commit `114dfc3`, `reports/data_audit/` |
| **Phase 2** | Nov 2026 | Source Baseline Modeling (EfficientNet/ResNet), Empirical Domain Gap Quantification | **Completed (Audited)** | Fold 0 Baseline ($F_1=0.9204 \to 0.2018$) |
| **Validity Audit** | Nov 2026 | Forensic audit of Phase 2 methodology, support counts, and cluster resampling | **Completed** | `PHASE2_SCIENTIFIC_VALIDITY_AUDIT.md` |
| **Research Pivot** | Nov 2026 | Factorial Context, Scale, Background & AdaBN Attribution Study | **Completed** | 10 Diagnostic Figures, Master Metrics |
| **Cleanup & Baseline** | Nov 2026 | Decommissioning obsolete artifacts, consolidating permanent research knowledge base | **Completed** | `docs/research_baseline/`, Lean Repo |
| **Phase A** | Nov 2026 | Foundation Pretrained Representations (DINOv2 vs ConvNeXt Linear-Probe Benchmark) | **Completed (Validated)** | DINOv2 F1: **0.4099** vs ConvNeXt: **0.2341** ($p < 0.0001$) |

---

## 7. Research Knowledge Base Navigation Index

The complete intellectual and empirical record of AgriTrust-AI is structured across 12 companion documents:

- **[`01_PROBLEM_STATEMENT_AND_OBJECTIVES.md`](01_PROBLEM_STATEMENT_AND_OBJECTIVES.md):** Formal problem definition, research questions, and scope evolution.
- **[`02_DATASETS_AND_PHASE1_AUDIT.md`](02_DATASETS_AND_PHASE1_AUDIT.md):** Provenance, statistics, dimensions, and audit findings for PlantVillage and PlantDoc.
- **[`03_LABEL_HARMONIZATION_AND_DATA_INTEGRITY.md`](03_LABEL_HARMONIZATION_AND_DATA_INTEGRITY.md):** Pathological harmonization of the 12 approved classes, rejection rules, and cross-dataset duplicate proof.
- **[`04_PHASE2_BASELINE_MODELLING_AND_RESULTS.md`](04_PHASE2_BASELINE_MODELLING_AND_RESULTS.md):** Deep learning baseline architectures, training dynamics, Effective-Number loss, and the observed 71.86% F1 collapse.
- **[`05_PHASE2_SCIENTIFIC_VALIDITY_AUDIT.md`](05_PHASE2_SCIENTIFIC_VALIDITY_AUDIT.md):** Forensic audit of Fold 0 vs 5-fold mean, cluster resampling, and target support reconciliation.
- **[`06_LITERATURE_REVIEW_AND_PRIOR_WORK.md`](06_LITERATURE_REVIEW_AND_PRIOR_WORK.md):** Systematic analysis of competing literature, UDA overlap, and contextual attribution positioning.
- **[`07_CONTEXT_ATTRIBUTION_RESEARCH.md`](07_CONTEXT_ATTRIBUTION_RESEARCH.md):** Factorial experimental design: context margins, scale-matched controls, background interventions, and AdaBN.
- **[`08_EXPERIMENTAL_FINDINGS_AND_HYPOTHESES.md`](08_EXPERIMENTAL_FINDINGS_AND_HYPOTHESES.md):** Quantitative results for E0–E7, calibration metrics, selective risk, and paired statistical tests.
- **[`09_LIMITATIONS_RISKS_AND_OPEN_QUESTIONS.md`](09_LIMITATIONS_RISKS_AND_OPEN_QUESTIONS.md):** Methodological limitations, target sample size constraints, and open scientific questions.
- **[`10_RESEARCH_DECISIONS_AND_NEXT_ROADMAP.md`](10_RESEARCH_DECISIONS_AND_NEXT_ROADMAP.md):** Strategic research decisions, prioritized roadmap, and transition criteria.
- **[`11_REPRODUCIBILITY_AND_PROVENANCE.md`](11_REPRODUCIBILITY_AND_PROVENANCE.md):** Exact reproduction instructions, environment specifications, random seeds, and artifact inventory.
- **[`12_PHASE_A_FOUNDATION_REPRESENTATIONS.md`](12_PHASE_A_FOUNDATION_REPRESENTATIONS.md):** Frozen linear-probe benchmark comparing DINOv2 vs ConvNeXt on the clean target benchmark.
