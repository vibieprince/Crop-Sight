# 10 — Research Decisions and Next Roadmap

## 1. Permanent Research Decisions

Based on the empirical findings, scientific audit, and factorial attribution studies, the following methodological decisions are codified as binding requirements for all subsequent AgriTrust-AI research:

1. **Abandon Naive Deep CORAL as Primary Pivot:**  
   Unsupervised covariance alignment between PlantVillage and PlantDoc without feature conditioning aligns non-pathological background features and fails to address the dominant $57.3\%$ residual feature shift. Off-the-shelf UDA without symptom localization is deprecated.
2. **Preserve Parent-Image Grouping for All Cross-Domain Splits:**  
   Random splitting of bounding boxes originating from the same photograph is strictly prohibited. Group-K-Fold based on parent image identifiers is mandatory.
3. **Mandate Reliability and Calibration Metrics in Evaluation:**  
   Accuracy and single-split F1 alone are unacceptable. All benchmark reports must include Macro-F1, ECE, NLL, and AURC (Risk-Coverage).
4. **Enforce the 12 Approved Harmonized Classes:**  
   Unvetted cross-dataset class mappings (such as 38-to-29 mappings) are prohibited due to biological conflation and severe label noise.
5. **Retain AdaBN as Standard Strong Baseline:**  
   Adaptive Batch Normalization must be reported as a standard comparison baseline for any future domain adaptation technique.

---

## 2. Decision Framework for Subsequent Work

Any new proposal or pull request must pass the following decision gating criteria before merging:

```
[Proposal Ingestion]
        │
        ▼
Is the dataset splitting leakage-controlled by parent image?
        ├── NO  ──► REJECT (Methodological contamination)
        └── YES ──► Continue
                     │
                     ▼
Does evaluation report class-balanced Macro-F1, ECE, and AURC?
        ├── NO  ──► REJECT (Insufficient reliability evaluation)
        └── YES ──► Continue
                     │
                     ▼
Does the method demonstrate statistical superiority over AdaBN (0.2640 Macro-F1)?
        ├── NO  ──► REJECT (Fails simple parameter-free baseline)
        └── YES ──► ACCEPT for peer review and candidate integration
```

---

## 3. Prioritized Next Experimental Roadmap

The next research cycle is organized into three phased thrusts:

### Phase A: Architecture and Foundation Representation Investigation
- **Objective:** Evaluate whether foundation visual representations (e.g., DINOv2-base, Swin-B, ConvNeXt-Base) inherently disentangle leaf pathology from background clutter without explicit domain adaptation.
- **Key Experiments:**
  - Zero-shot / linear-probe evaluation of DINOv2 features on the 12 approved classes.
  - Saliency and attention map comparison (ViT self-attention vs. ResNet Grad-CAM) on field photographs.
  - Assessment of whether multi-scale transformer patch embeddings resolve the $19.8\%$ scale downsampling deficit.

### Phase B: Test-Time Adaptation (TTA) and Lightweight Domain Calibration
- **Objective:** Expand on the success of AdaBN ($+30.8\%$ gain) using modern test-time adaptation methods that require zero target labels and minimal compute.
- **Key Methods to Benchmark:**
  - **TENT (Wang et al., 2021):** Test-time entropy minimization over target predictions by adapting affine batch norm or layer norm parameters.
  - **EATA (Niu et al., 2022):** Efficient anti-forgetting test-time adaptation with redundant sample filtering.
  - **SAR (Niu et al., 2023):** Sharpness-aware reliable test-time adaptation under severe distribution shift.

### Phase C: True Out-of-Domain Risk Monotonicity & Selective Prediction
- **Objective:** Overcome the complete breakdown of softmax confidence gating ($\text{AURC} = 0.7882$) by developing feature-space uncertainty estimators that exhibit true risk monotonicity.
- **Key Methods to Benchmark:**
  - **Mahalanobis Distance in Deep Feature Space:** Measuring Mahalanobis distance to source class centroids under tied covariance.
  - **Energy-Based Out-of-Distribution Scoring:** Replacing unnormalized softmax max-logits with Helmholtz free energy.
  - **Conformal Prediction with Covariate Shift Correction:** Establishing distribution-free prediction sets with guaranteed error rate bounds.

---

## 4. Resource Allocation and Workstation Readiness

All necessary compute, data paths, and validation manifests are prepared:
- **Datasets:** Raw datasets (`data/PlantVillage/`, `data/PlantDoc/`) are pristine and fully audited.
- **Data Manifests:** Approved 12 shared classes (`data/processed/manifests/shared_classes.json`) ready for immediate consumption.
- **Validation Pipeline:** Deterministic data auditing suite (`pytest tests/test_data_audit.py`) verified 100% passing.
