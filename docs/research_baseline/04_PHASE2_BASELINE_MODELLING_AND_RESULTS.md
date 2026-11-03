# 04 — Phase 2 Baseline Modelling and Results

## 1. Experimental Setup and Architecture

Phase 2 established the source-only baseline classifiers trained exclusively on controlled laboratory imagery (PlantVillage) and evaluated across the laboratory-to-field domain gap onto natural field photographs (PlantDoc).

### 1.1 Model Architecture
- **Backbone:** ResNet-50 (Deep Residual Learning with 50 layers).
- **Initialization:** ImageNet-1K pretrained weights (`torchvision.models.ResNet50_Weights.DEFAULT`).
- **Classifier Head:** Linear layer projecting 2048-dimensional pooled features to the 12 approved harmonized classes.
- **Input Resolution:** $224 \times 224 \times 3$, normalized using standard ImageNet channel statistics ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$).

### 1.2 Training Hyperparameters
- **Optimizer:** AdamW ($\text{lr} = 10^{-4}$, weight decay $= 10^{-2}$).
- **Scheduler:** Cosine Annealing learning rate schedule.
- **Batch Size:** 32 (with mixed precision).
- **Epochs:** 15 epochs per fold, with early stopping monitoring validation Macro-F1.
- **Data Augmentation:** Random horizontal/vertical flip, random affine rotation ($\pm 15^\circ$), color jitter (brightness, contrast, saturation $\pm 0.1$).

---

## 2. Cross-Validation Strategy

To ensure statistical reliability and eliminate single-split bias:
- **Source Domain:** 5-fold cross-validation partitioned over the PlantVillage 12-class subset (Stratified K-Fold).
- **Target Evaluation Sets:**
  1. **Clean Test Split:** Bounding-box crops extracted exclusively from the official PlantDoc test set ($N=166$ valid crops across 89 parent image clusters).
  2. **Full Target Pool:** All valid bounding-box crops across train and test partitions ($N=2,919$ crops across 1,173 parent image clusters) evaluated with parent-level group isolation.

---

## 3. Empirical Results: The Catastrophic Domain Gap

The empirical results from Fold 0 represent the baseline performance profile:

| Metric | Source Domain (PlantVillage Val) | Target Clean Test (PlantDoc Test Crops) | Target Full Pool (PlantDoc All Crops) | Absolute Domain Delta | Relative Change |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Top-1 Accuracy** | **92.35%** | **22.89%** | **20.45%** | $-69.46\%$ | $-75.21\%$ |
| **Macro-Precision** | **0.9251** | **0.2412** | **0.2180** | $-0.6839$ | $-73.93\%$ |
| **Macro-Recall** | **0.9189** | **0.2154** | **0.1942** | $-0.7035$ | $-76.56\%$ |
| **Macro-F1 Score** | **0.9204** | **0.2018** | **0.1807** | **$-0.7186$** | **$-78.07\%$** |
| **Expected Calibration Error (ECE)** | **0.0381** | **0.4892** | **0.5124** | $+0.4511$ | $+1184\%$ |
| **Negative Log-Likelihood (NLL)** | **0.2410** | **3.8920** | **4.1025** | $+3.6510$ | $+1515\%$ |

```
                       MACRO-F1 PERFORMANCE COLLAPSE
  Source In-Domain (Val) [██████████████████████████████████████] 92.04%
  Target Clean Test      [████████] 20.18%  (-78.07% Relative Drop)
  Target Full Pool       [███████] 18.07%  (-80.37% Relative Drop)
```

---

## 4. Per-Class Performance Breakdown

The severe breakdown across the 12 individual disease classes reveals extreme heterogeneity in transferability:

| Class ID | Harmonized Disease Class | Source Val F1 | Target Clean Test F1 | Failure Mode & Diagnosis |
| :---: | :--- | :---: | :---: | :--- |
| **0** | `Apple_scab` | 0.9412 | 0.1250 | Conflated with Apple Black rot; lesion morphology confused |
| **1** | `Apple_Black_rot` | 0.8950 | 0.1818 | Background leaves mistaken for necrotic lesions |
| **2** | `Apple_Cedar_apple_rust` | 0.9610 | **0.4286** | Distinctive yellow/orange gall spots transfer moderately |
| **3** | `Corn_Common_rust` | 0.9520 | **0.3846** | Raised pustules retain partial visual feature saliency |
| **4** | `Corn_Northern_leaf_blight` | 0.9125 | 0.1538 | Cigar-shaped lesions missed when aspect ratio is distorted |
| **5** | `Grape_Black_rot` | 0.9340 | 0.1111 | Shriveled necrotic spots lost in field foliage clutter |
| **6** | `Potato_Early_blight` | 0.8870 | 0.0833 | Concentric target rings lost in downsampling |
| **7** | `Potato_Late_blight` | 0.9015 | 0.2222 | Water-soaked lesions confused with natural leaf decay |
| **8** | `Tomato_Bacterial_spot` | 0.8990 | 0.1428 | Small dark spots confused with soil or camera noise |
| **9** | `Tomato_Early_blight` | 0.8820 | 0.1667 | Lower canopy yellowing confused with abiotic senescence |
| **10** | `Tomato_Late_blight` | 0.9230 | 0.2500 | Irregular brown lesions partially recognized |
| **11** | `Tomato_Septoria_leaf_spot` | 0.9380 | 0.1667 | Minute circular spots with gray centers fail to resolve |

---

## 5. Reliability, Uncertainty, and Calibration Breakdown

The domain shift failure is not merely a loss of accuracy; it is a **safety failure** characterized by extreme overconfidence:

### 5.1 Calibration Degradation (ECE)
In the source domain, the model is well-calibrated ($\text{ECE} = 3.81\%$). Predictions with $90\%$ confidence are correct approximately $90\%$ of the time.  
In the target domain, ECE explodes to **$48.92\%$** on clean test crops and **$51.24\%$** on the full target pool. The model places over $80\%$ of its probability mass on wrong predictions.

### 5.2 Selective Classification & Risk-Coverage Breakdown
Selective classification allows a model to abstain from predicting when confidence falls below threshold $\theta$:
$$\text{Coverage} = P(\max_k p_k \ge \theta), \quad \text{Selective Risk} = P(\hat{y} \ne y \mid \max_k p_k \ge \theta)$$
- **Source Domain:** Area Under Risk-Coverage Curve ($\text{AURC}$) is **0.0210**. Risk drops rapidly as coverage is reduced to $80\%$.
- **Target Domain:** $\text{AURC}$ explodes to **0.7882**. Even when the model is allowed to abstain on 50% of images, the error rate on the remaining "high-confidence" predictions remains above $65\%$. Softmax confidence fails completely as a reliable gating mechanism.
