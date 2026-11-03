# 08 — Experimental Findings and Hypotheses Evaluation

## 1. Synthesis of Factorial Decomposition Findings

By synthesizing results across all factorial experimental arms (Baseline, Context Margins, Scale Matching, Background Interventions, AdaBN, and In-Domain Ceiling), AgriTrust-AI has produced an empirical breakdown of the laboratory-to-field domain gap.

### The Domain Gap Decomposition Budget

The total apparent performance drop from Source Validation F1 ($0.9204$) to Target Clean Test F1 ($0.2018$) represents an absolute delta of $\Delta = -0.7186$ ($-71.86$ percentage points).

```
Total Laboratory-to-Field Gap: Δ = -0.7186 (100.0%)
├── 1. Residual Pathological Feature Shift:   57.3%  (Δ ≈ -0.4118)
├── 2. Target Dataset Complexity / Noise:    22.9%  (Δ ≈ -0.1645)
├── 3. Scale Disparity & Downsampling Blur:  19.8%  (Δ ≈ -0.1423)
└── 4. Background Clutter vs Crop Framing:    0.0%  (Context removal does NOT explain gap)
```

1. **Residual Feature Shift (57.3%):** Genuine biological and optical distribution mismatch (differing symptom morphology, natural lighting, leaf angles, disease progression stages).
2. **Target Inherent Complexity & Noise (22.9%):** Intrinsic ceiling limitation of PlantDoc (unresolvable labels, blurry parent images, subjective multi-pathogen spots).
3. **Scale & Downsampling Disparity (19.8%):** Geometric resolution mismatch between large studio leaves and tiny bounding-box patches.
4. **Context Clutter (0.0%):** Background clutter alone does not explain the drop. In fact, removing context entirely slightly worsens transfer.

---

## 2. Formal Hypotheses Evaluation Table

| Hypothesis ID | Formal Hypothesis Description | Experimental Arm | Empirical Outcome | Status |
| :---: | :--- | :--- | :--- | :---: |
| **$H_1$** | **Context Removal:** Cropping tightly around lesions will improve out-of-domain transfer accuracy over loose framing. | Context Margins (0% vs 25% vs Full) | 0% crop = 0.2018 F1; 25% crop = 0.2182 F1; Full image = 0.2492 F1. Removing context degrades performance. | **REFUTED** |
| **$H_2$** | **Scale Dominance:** Scale disparity and spatial downsampling explain a significant fraction of domain degradation. | Scale-Matched Control | Scale-matched images degrade F1 from 0.2056 to 0.0598 ($\Delta = -0.1458, p = 0.0005$). Accounts for ~19.8% of gap. | **SUPPORTED** |
| **$H_3$** | **Normalization Recalibration:** Target-domain batch norm recalibration (AdaBN) will recover accuracy without retraining weights. | AdaBN Adaptation | Parameter-frozen AdaBN improves target test F1 from 0.2018 to 0.2640 ($+30.8\%$ relative gain). | **SUPPORTED** |
| **$H_4$** | **In-Domain Target Ceiling:** PlantDoc target performance is intrinsically bounded well below 100% due to data limitations. | Supervised In-Domain Target Model | Supervised training directly on PlantDoc achieves a maximum of 0.5088 Macro-F1. | **SUPPORTED** |

---

## 3. Detailed Failure Mode Taxonomy

Detailed error analysis on out-of-domain predictions revealed four recurring failure modes:

### Failure Mode 1: Host Plant Confusion (Species Inversion)
- **Manifestation:** A diseased leaf is predicted as the correct *pathology* on the wrong *crop* (e.g., *Tomato Early Blight* predicted as *Potato Early Blight*).
- **Underlying Cause:** Both diseases are caused by related *Alternaria* fungal species producing similar concentric ring target spots. On tight bounding-box crops, leaf shape cues (which differentiate Solanaceae species) are missing, so the classifier guesses the crop species randomly.

### Failure Mode 2: Abiotic Stress vs. Biotic Pathology
- **Manifestation:** Sun-scalded, drought-stressed, or naturally senescent yellowing leaves in PlantDoc are misclassified as *Bacterial spot* or *Late blight*.
- **Underlying Cause:** PlantVillage contains zero abiotic stress samples; every non-green discoloration is labeled as a biotic pathogen. The model therefore maps any chlorosis or necrosis to a biotic disease.

### Failure Mode 3: High-Frequency Edge Artifact Vulnerability
- **Manifestation:** Artificially masked or synthetic images trigger extreme out-of-distribution softmax distributions.
- **Underlying Cause:** Convolutional neural networks exhibit inductive bias toward high-frequency boundary textures. Sharp synthetic mask edges dominate the receptive field, blinding the model to internal leaf textures.

### Failure Mode 4: Minority Class Collapse
- **Manifestation:** Certain disease classes (e.g., *Potato Early Blight*, *Grape Black Rot*) achieve near-zero F1 scores ($<0.10$) across all target evaluations.
- **Underlying Cause:** Severe representation imbalance in PlantDoc test crops compounded by low base-rate prior probabilities.
