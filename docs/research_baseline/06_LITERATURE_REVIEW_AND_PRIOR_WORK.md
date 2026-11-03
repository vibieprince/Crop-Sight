# 06 — Literature Review and Prior Work

## 1. Landmark Datasets in Plant Pathology Vision

The literature on deep learning for crop disease diagnosis is organized around several benchmark datasets spanning controlled and unconstrained domains:

### 1.1 PlantVillage (Hughes & Salathé, 2015)
- **Citation:** Hughes, D., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060.
- **Characteristics:** 54,305 images of detached leaves on flat laboratory backgrounds across 38 classes.
- **Significance:** Served as the initial catalyst for ML in plant pathology; hundreds of papers report $>99\%$ classification accuracy using standard architectures (AlexNet, VGG, ResNet).
- **Limitation:** Widely criticized for producing models that completely fail when tested on field images (Mohanty et al., 2016; Barbedo, 2018).

### 1.2 PlantDoc (Singh et al., 2019)
- **Citation:** Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2019). *PlantDoc: A Dataset for Visual Plant Disease Detection in the Wild.* CoDS-COMAD '20.
- **Characteristics:** 2,578 Internet-scraped field images with 3,127 bounding boxes covering 29 classes.
- **Significance:** The primary public benchmark for evaluating "in the wild" agricultural computer vision. Models trained on PlantVillage drop dramatically (by $50-75\%$) when tested on PlantDoc.

---

## 2. Cross-Domain Generalization and Methodological Studies

Two critical studies directly influenced the AgriTrust-AI research pivot:

### 2.1 Study 1 — Cross-Domain Reliability & Domain Gaps (Frontiers in Plant Science)
- **Reference:** Academic study evaluating cross-dataset generalization across PlantVillage, PlantDoc, and local field surveys.
- **Core Insights:**
  - Demonstrated that deep models achieve near-perfect scores on PlantVillage by learning the background, capture geometry, and leaf boundary silhouettes rather than pathological symptoms.
  - Confirmed that standard data augmentations (flips, slight rotations, color jitter) fail to bridge the laboratory-to-field domain gap.
  - Showed that unsupervised domain adaptation techniques often align non-pathological background features across domains, resulting in negative transfer for actual disease symptoms.

### 2.2 Study 2 — Visual Shortcut Learning and Context Attribution (ArXiv)
- **Reference:** Comprehensive attribution and shortcut learning investigation in agricultural vision.
- **Core Insights:**
  - Used saliency maps and feature attribution techniques to show that deep models attend heavily to image backgrounds (soil, sky, shadows) when predicting crop diseases.
  - Introduced synthetic background interventions to prove that swapping backgrounds between healthy and diseased leaves reverses model predictions.
  - Highlighted the necessity of isolating symptom context from background clutter before attempting domain adaptation.

---

## 3. Domain Adaptation Methodologies in Vision

The literature presents several paradigms for addressing domain shift:

### 3.1 Unsupervised Domain Adaptation (UDA)
- **Deep CORAL (Sun & Saenko, 2016):** Minimizes the Frobenius norm of the covariance distance between source and target deep feature representations. Simple and computationally efficient, but assumes target domain marginal label distributions mirror the source domain.
- **Adversarial Domain Adaptation (DANN / CDAN):** Uses a domain discriminator in a minimax game to encourage domain-invariant features. Vulnerable to mode collapse and negative transfer when target domains possess severe label noise or class imbalance.

### 3.2 Target Statistics Alignment: Adaptive Batch Normalization (AdaBN)
- **Reference:** Li, Y., Wang, N., Shi, J., Liu, J., & Hou, X. (2016). *Revisiting Batch Normalization for Practical Domain Adaptation.* Pattern Recognition.
- **Mechanism:** Retains all trained model weights (convolutional kernels, linear classifier) frozen, and only re-estimates batch normalization mean ($\mu$) and variance ($\sigma^2$) on unlabeled target domain batches.
- **Advantages:** Zero optimization risk, immune to gradient explosion, parameter-free adaptation, highly effective at correcting global illumination, color shift, and sensor scale differences.

---

## 4. Uncertainty Estimation and Selective Classification

In safety-critical agricultural diagnosis, a model must know when it does not know:

### 4.1 Calibration & Expected Calibration Error (ECE)
- **Guo et al. (2017):** *On Calibration of Modern Neural Networks.* ICML.
- Demonstrated that modern neural networks with batch normalization and depth are poorly calibrated, outputting high confidence on wrong predictions. Temperature scaling offers simple post-hoc calibration on in-domain validation sets, but often fails under severe covariate shift.

### 4.2 Selective Classification & Risk-Coverage (Geifman & El-Yaniv, 2017)
- Formulates classification with an abstention option (selective prediction).
- Evaluated via the Risk-Coverage curve and the Area Under the Risk-Coverage Curve (AURC). A trustworthy model maintains near-zero risk at reasonable coverage levels ($>70\%$).
