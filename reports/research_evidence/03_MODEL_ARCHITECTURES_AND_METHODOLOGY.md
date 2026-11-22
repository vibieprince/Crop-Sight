# 03 — Model Architectures and Methodology

**Project:** AgriTrust-AI / CROP SIGHT  
**Document Series:** Academic Research Evidence Package (Document 03 of 09)  
**Date of Verification:** 20 November 2026  
**Status:** FORENSICALLY VERIFIED AGAINST SOURCE CODE  
**Primary Code Artifacts:**  
- [`src/agritrust/representations/encoders.py`](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/src/agritrust/representations/encoders.py)
- [`src/agritrust/representations/linear_probe.py`](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/src/agritrust/representations/linear_probe.py)
- [`src/agritrust/experiments/run_domain_generalization.py`](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/src/agritrust/experiments/run_domain_generalization.py)
- [`experiments/domain_generalization/experiment_config.yaml`](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/experiment_config.yaml)

---

## 1. Evaluated Model Architectures

Three primary backbones representing distinct architectural families and pretraining paradigms were benchmarked:

| Architecture | Model Family | Pretraining Paradigm | Source / Checkpoint ID | Embedding Dimension | Total Parameters | Trainable Parameters | Backbone Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **EfficientNet-B0** | Compact CNN (MBConv) | Supervised (ImageNet-1K) | `torchvision.models.efficientnet_b0` (`EfficientNet_B0_Weights.DEFAULT`) | 1,280 | 5.29M | 15,372 (Head only) | **Frozen** |
| **ResNet-50** | Deep Residual CNN | Supervised (ImageNet-1K) | `torchvision.models.resnet50` (`ResNet50_Weights.DEFAULT`) | 2,048 | 25.56M | 24,588 (Head only) | **Frozen** |
| **DINOv2-Small** | Vision Transformer (ViT-S/14) | Self-Supervised (DINOv2 on LVD-142M) | `facebook/dinov2-small` (Hugging Face Hub) | 384 | 22.06M | 4,620 (Head only) | **Frozen** |

```mermaid
flowchart LR
    subgraph Input ["Input Image (224x224x3)"]
        Raw["Foliar Photograph"]
    end
    
    subgraph Backbone ["Frozen Pretrained Backbone (requires_grad = False)"]
        direction TB
        B1["EfficientNet-B0 (1280-d)"]
        B2["ResNet-50 (2048-d)"]
        B3["DINOv2-Small ViT-S/14 (384-d [CLS])"]
    end
    
    subgraph Norm ["Feature Processing"]
        L2Norm["L2-Normalization (unit hypersphere)"]
    end
    
    subgraph Head ["Trained Classification Head"]
        LinearProbe["Multinomial Linear Probe (L2-Regularized Logistic Loss, L-BFGS)"]
        Softmax["Softmax Probability Output (12 Disease Classes)"]
    end
    
    Raw --> B1 & B2 & B3
    B1 & B2 & B3 --> L2Norm --> LinearProbe --> Softmax
```

---

## 2. Parameter Status & Feature Extraction Methodology

### 2.1 Frozen Backbone Protocol
In accordance with standard representation learning benchmarks (e.g. Linear Probing under Distribution Shift):
- **All backbone parameters are frozen** (`param.requires_grad = False`).
- The native classifier layers are severed:
  - **EfficientNet-B0:** `self.model.classifier = nn.Identity()`
  - **ResNet-50:** `self.model.fc = nn.Identity()`
  - **DINOv2-Small:** The patch encoder is executed in inference mode (`torch.inference_mode()`), and the 384-dimensional `[CLS]` token from `outputs.last_hidden_state[:, 0, :]` is extracted.
- **Evaluation Preprocessing:**
  - Standard ImageNet channel normalization: $\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$.
  - Input resolution: $224 \times 224$ pixels, bilinear interpolation.

### 2.2 Feature Normalization
Extracted embedding vectors $\mathbf{z} \in \mathbb{R}^D$ are $L_2$-normalized prior to classification head fitting:
$$\hat{\mathbf{z}} = \frac{\mathbf{z}}{\|\mathbf{z}\|_2}$$
Projecting embeddings onto the unit hypersphere ensures numerical stability, decouples feature magnitude from directional semantics, and standardizes regularization across architectures with differing embedding dimensions ($384$ vs. $1,280$ vs. $2,048$).

---

## 3. Classifier Head & Optimization Procedure

The classification head is an $L_2$-regularized multinomial logistic regression model (linear probe) implemented in [`src/agritrust/representations/linear_probe.py`](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/src/agritrust/representations/linear_probe.py) using `sklearn.linear_model.LogisticRegression`:

### 3.1 Loss Function & Class Weighting
$$\min_{\mathbf{W}, \mathbf{b}} \left\{ -\sum_{i=1}^N \sum_{c=1}^C w_c \cdot \mathbb{I}(y_i = c) \log \left( \frac{\exp(\mathbf{w}_c^\top \hat{\mathbf{z}}_i + b_c)}{\sum_{k=1}^C \exp(\mathbf{w}_k^\top \hat{\mathbf{z}}_i + b_k)} \right) + \frac{\lambda}{2} \sum_{c=1}^C \|\mathbf{w}_c\|_2^2 \right\}$$
- **Class Balancing:** $w_c = \frac{N}{C \cdot N_c}$ (`class_weight='balanced'`), ensuring that minority categories receive proportional gradient emphasis.
- **Optimization Solver:** Limited-memory Broyden–Fletcher–Goldfarb–Shanno (`solver='lbfgs'`).
- **Convergence Parameters:** `max_iter = 500`, `tol = 1e-4`.

### 3.2 Hyperparameter Tuning & Model Selection
Rather than arbitrarily fixing the regularization parameter $\lambda$, the runner performs a **strictly isolated validation grid search** across:
$$\lambda \in \{0.01, 0.1, 1.0, 10.0\}$$
- The optimal $\lambda^*$ is selected strictly based on **Source Validation Macro-F1** on the held-out 600 PlantVillage validation images.
- **Target Clean Test crops ($N=166$) are never exposed during hyperparameter selection**, preserving target-domain evaluation integrity.

---

## 4. Domain-Generalization Augmentation Pipelines

To rigorously test **Hypothesis H1**, five distinct transformation pipelines were implemented in PyTorch (`torchvision.transforms`):

### A. Conventional Baseline (`conventional_baseline`)
- Resize to $224 \times 224$.
- Random Horizontal Flip ($p = 0.5$).
- Standard ImageNet channel normalization.

### B. Appearance & Illumination Family (`appearance_illumination`)
- Resize to $224 \times 224$.
- Random Horizontal Flip ($p = 0.5$).
- `ColorJitter`: Brightness $\pm 0.35$, Contrast $\pm 0.35$, Saturation $\pm 0.35$, Hue $\pm 0.10$.
- Standard ImageNet channel normalization.
- *Physical Rationale:* Simulates variable natural sunlight, overcast skies, and sensor color rendering differences.

### C. Image Quality & Degradation Family (`image_quality`)
- Resize to $224 \times 224$.
- Random Horizontal Flip ($p = 0.5$).
- `GaussianBlur`: Kernel size $(3, 5)$, $\sigma \in [0.2, 2.0]$.
- `AddGaussianNoise`: Zero-mean Gaussian noise with $\sigma = 0.05$ injected into pixel values.
- Standard ImageNet channel normalization.
- *Physical Rationale:* Simulates field camera optical defocus, low-cost smartphone sensor noise, and downsampling compression artifacts.

### D. Scale & Framing Family (`scale_framing`)
- `RandomResizedCrop`: Target size $224 \times 224$, scale range $[0.5, 1.0]$, aspect ratio range $[0.75, 1.33]$.
- `RandomRotation`: Uniform angle $\pm 15^\circ$.
- Random Horizontal Flip ($p = 0.5$).
- Standard ImageNet channel normalization.
- *Physical Rationale:* Simulates unconstrained handheld camera perspectives, variable distance from leaf to lens, and non-centered leaf positioning.

### E. Combined Domain-Generalization Pipeline (`combined_domain_generalization`)
- `RandomResizedCrop`: Scale $[0.6, 1.0]$, aspect ratio $[0.8, 1.25]$.
- `RandomRotation`: Angle $\pm 15^\circ$.
- Random Horizontal Flip ($p = 0.5$).
- `ColorJitter`: Brightness $\pm 0.25$, Contrast $\pm 0.25$, Saturation $\pm 0.25$, Hue $\pm 0.08$.
- `GaussianBlur`: Kernel $(3, 5)$, $\sigma \in [0.1, 1.5]$.
- Standard ImageNet channel normalization.
- *Physical Rationale:* Evaluates composite robustness when geometric and photometric variations occur simultaneously.

---

## 5. Implementation Truthfulness Declaration

- **Backbones Were Frozen:** The current code implements linear probing over frozen representations. It does **not** backpropagate gradients into earlier convolutional or attention layers during augmentation training.
- **Augmentation Application:** Data augmentations were applied directly to the source images during the feature extraction stage for training the linear classification head.
- **Target Evaluation Transform:** The target test set was evaluated strictly with deterministic evaluation preprocessing (Resize $224 \times 224$ + standard normalization), with zero test-time augmentation.
