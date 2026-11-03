# 09 — Limitations, Risks, and Open Questions

## 1. Methodological and Experimental Limitations

While AgriTrust-AI's baseline and context-attribution studies established unprecedented empirical control, several limitations must be acknowledged:

### 1.1 Single Backbone Architecture Constraint
- **Limitation:** The baseline experiments predominantly utilized ResNet-50.
- **Risk:** ResNet architectures utilize batch normalization and standard $7\times7$ / $3\times3$ convolutions. Modern vision architectures—such as Vision Transformers (ViT, Swin) or modern ConvNets (ConvNeXt) with Layer Normalization and larger effective receptive fields—might exhibit differing sensitivity to background clutter or scale downsampling.

### 1.2 Limited Evaluation Sample Size in Clean Test Set
- **Limitation:** The official PlantDoc test set provides only $N=166$ bounding box crops across the 12 approved classes (89 parent images).
- **Risk:** For minority classes like *Potato Early Blight* or *Apple Scab*, sample sizes are small ($N < 15$). While the full pool of $N=2,919$ crops supports the direction of the clean test findings, individual per-class statistical confidence intervals remain wide.

### 1.3 Synthetic Nature of Background Interventions
- **Limitation:** Inpainting and masking experiments (blurring, neutral gray fill) rely on automated bounding-box segmentation heuristics rather than pixel-perfect semantic instance masks.
- **Risk:** Some foreground leaf pixels may be clipped by the rectangular bounding box, and some background pixels may bleed into the margin, creating artificial edge discontinuities.

---

## 2. Inherent Dataset Quality Bottlenecks

### 2.1 The PlantDoc Quality Ceiling
As demonstrated by Experiment 7 (supervised in-domain ceiling of $0.5088$ F1), PlantDoc is not an optimal "gold standard" ground truth. It contains:
- Severe label noise and inter-annotator disagreement.
- Bounding boxes that crop out critical morphological context.
- Uncontrolled optical compression artifacts.
- Low-resolution web-scraped images.

### 2.2 The PlantVillage Simplification Artifact
PlantVillage presents detached leaves on uniform studio boards. This eliminates:
- Natural canopy depth, foliage occlusion, and self-shadowing.
- Normal ontological leaf aging (senescence).
- Co-infection by multiple pathogens on the same leaf.

---

## 3. Deployment and Safety Risks

Deploying a model trained under this domain gap in actual agricultural production presents severe economic and environmental risks:

1. **Catastrophic Misdiagnosis:** A farmer relying on an uncalibrated model that outputs $95\%$ confidence for *Tomato Late Blight* when the plant actually suffers from non-pathogenic nutrient deficiency may apply expensive, ecologically damaging chemical fungicides unnecessarily.
2. **False Reassurance:** Conversely, predicting *Healthy* on an early-stage viral or bacterial outbreak allows the disease to propagate across an entire commercial orchard before detection.
3. **Overconfidence Illusion:** Standard softmax probability cannot be used as an operational threshold for human-expert escalation, because the model remains equally overconfident on incorrect predictions out-of-domain ($\text{ECE} \approx 49\%$).

---

## 4. Unresolved Scientific Questions

The findings raise several high-priority open questions for subsequent research cycles:

1. **Can Multi-Scale Feature Pyramid Networks Mitigate Scale Disparity?**  
   Since scale downsampling accounts for roughly $19.8\%$ of the domain gap, would architectures with Feature Pyramid Networks (FPN) or multi-resolution patch embeddings inherently reduce this degradation?
2. **Does Foundation Model Pretraining (e.g., DINOv2, CLIP) Bypass Shortcut Learning?**  
   Do self-supervised foundation vision models pretrained on massive natural imagery attend to true symptom morphology rather than background shortcuts compared to supervised ImageNet models?
3. **What is the Minimum Viable Target Data for Reliable Test-Time Adaptation?**  
   Since AdaBN achieved $+30.8\%$ relative gain with zero weight updates, can few-shot target calibration or test-time entropy minimization (e.g., TENT) further close the gap without supervised target retraining?
4. **How Can Selective Classification Be Restructured for Out-of-Domain Safety?**  
   Given that softmax confidence fails to distinguish correct from incorrect out-of-domain predictions (AURC $= 0.7882$), what auxiliary uncertainty metrics (e.g., Mahalanobis feature distance, energy scores, ensemble variance) provide true risk monotonicity?
