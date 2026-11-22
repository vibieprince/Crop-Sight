# 06. RESEARCH FINDINGS, LIMITATIONS, AND CLAIMS

**Document ID:** `CR-EVID-06`  
**Classification:** Scientific Claims, Methodological Limitations, and Guardrails  
**Status:** Scientifically Audited & Approved  
**Related Documents:**
- [01_PROJECT_SCOPE_AND_RESEARCH_QUESTION.md](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/research_evidence/01_PROJECT_SCOPE_AND_RESEARCH_QUESTION.md)
- [05_VERIFIED_RESULTS_AND_STATISTICAL_ANALYSIS.md](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/research_evidence/05_VERIFIED_RESULTS_AND_STATISTICAL_ANALYSIS.md)

---

## 1. Classification of Scientific Findings

To uphold the highest standards of scientific integrity in the academic major project report and research manuscript, all findings from the AgriTrust-AI study are formally categorized into four rigorous evidentiary tiers.

```
+------------------------------------------------------------------------+
|                          EVIDENTIARY TAXONOMY                          |
+------------------------------------------------------------------------+
|  Tier A: Experimentally Verified Findings                              |
|          Directly measured, statistically tested, cluster-bootstrapped |
+------------------------------------------------------------------------+
|  Tier B: Findings Requiring Additional Validation                      |
|          Directional trends, pending broader agro-ecological samples   |
+------------------------------------------------------------------------+
|  Tier C: Scientifically Critical Negative Findings                     |
|          Hypotheses tested and empirically refuted or compromised      |
+------------------------------------------------------------------------+
|  Tier D: Unestablished / Discarded Hypotheses                          |
|          Unproven assumptions or non-reproducible historical claims    |
+------------------------------------------------------------------------+
```

---

## 2. Detailed Evidentiary Findings

### Tier A: Experimentally Verified Findings
1. **Severe Laboratory-to-Field Domain Collapse:**
   Standard supervised ConvNets trained on pristine laboratory specimens experience catastrophic performance collapse when deployed on in-situ agricultural field leaves. EfficientNet-B0 drops from **96.33% source validation Macro-F1 to 28.70% target field Macro-F1** (domain gap = 67.64 pp). ResNet-50 drops from 95.18% to 25.25% (domain gap = 69.93 pp).
2. **Foundation Representation Superiority (H2 Confirmed):**
   Self-supervised representations extracted from frozen DINOv2-Small ViT-S/14 transfer significantly better across domains than supervised ConvNets ($p < 0.001$). DINOv2-Small achieves **48.14% Target Macro-F1** [95% CI: 39.34%, 54.55%], an absolute improvement of **+19.44 pp** over EfficientNet-B0 and **+22.89 pp** over ResNet-50.
3. **Severe ConvNet Overconfidence & ViT Calibration Advantage:**
   Supervised ConvNets are severely miscalibrated under domain shift ($\text{ECE} = 0.4549$ for EfficientNet-B0, $0.5170$ for ResNet-50). DINOv2-Small achieves an ECE of **0.1595** and an AURC of **0.4213**, demonstrating that self-supervised ViT patch tokens retain calibrated uncertainty when encountering field background noise.
4. **Scale/Framing as the Primary Physical Augmentation Driver:**
   Among input-space augmentation ablations, spatial scale/framing perturbations (random resized cropping and aspect ratio jitter) provide the only positive transfer gain for EfficientNet-B0, improving target Macro-F1 from **28.70% to 31.19%** (+2.49 pp) and target accuracy from **22.89% to 27.71%** (+4.82 pp), while reducing ECE from 0.4549 to 0.2641.

### Tier B: Findings Requiring Additional Validation
1. **Full-Backbone End-to-End Fine-Tuning Transfer:**
   Linear probing on frozen representations was evaluated due to compute and stability considerations. Whether LoRA (Low-Rank Adaptation) or low-learning-rate fine-tuning of the final Transformer blocks yields higher field accuracy without catastrophic forgetting remains an open research question.
2. **Transfer Across Unseen Botanical Families:**
   The benchmark evaluated 12 classes across 5 crop species (Apple, Corn, Grape, Potato, Tomato, Squash). Transfer behavior to monocot cereal rusts (wheat, rice) or woody perennial orchards requires additional target evaluation datasets.

### Tier C: Critical Negative Findings (Publishable Insights)
1. **Augmentation Interference Effect:**
   Combining multiple domain-generalization augmentations (photometric jitter, Gaussian blur, sensor noise, spatial cropping, rotation) simultaneously degrades target performance compared to spatial scale/framing alone. EfficientNet-B0 with combined DG achieves **27.16% Macro-F1**, which is **1.54 pp lower than baseline (28.70%)** and **4.03 pp lower than scale/framing alone (31.19%)**.
2. **Failure of Synthetic Sensor Noise and Blur:**
   Applying synthetic Gaussian noise and blur (`exp_dg_quality`) reduces target Macro-F1 to **25.29%** ($-3.41$ pp vs baseline). In plant pathology, high-frequency spatial gradients define diagnostic necrotic ring boundaries and fungal fruiting bodies; synthetic blur destroys these pathognomonic margins without effectively modeling real camera lens defocus.
3. **Pathology Failure on Non-Necrotic Viral Symptoms:**
   Tomato Mosaic Virus (ToMV, $N=36$) completely collapsed to **0.00% precision and recall** across all single-factor models. Systemic viral mosaic symptoms manifest as diffuse leaf chlorosis, which source-trained models consistently confuse with natural leaf aging or nitrogen deficiency.

### Tier D: Unestablished / Discarded Hypotheses
1. **"High ConvNet Capacity Overcomes Domain Shift":**
   Refuted. ResNet-50 has nearly 5x the parameters of EfficientNet-B0 (25.6M vs 5.3M), yet achieved *worse* field generalization (25.25% vs 28.70% F1, and an ECE of 0.5170). Parameter scale without representation shift exacerbates overconfidence on laboratory background artifacts.
2. **Historical Phase A "40.99% DINOv2 Performance Ceiling":**
   Discarded. Proved to be an artifact of an arbitrary $L_2 = 1.0$ regularization hyperparameter.

---

## 3. Explicit Methodological Limitations

Every academic research study must acknowledge its structural boundaries:

1. **Target Benchmark Support Cardinality ($N=166$):**
   While 166 clean crops across 89 parent images represent the maximum leak-free evaluation available in PlantDoc for these 12 categories, small per-class support (e.g., Corn Gray Leaf Spot has $N=3$, Squash Powdery Mildew has $N=6$) results in wider bootstrap confidence intervals.
2. **Absence of Dedicated Negative / Background Leaf Class:**
   All evaluation samples belong to one of the 12 disease categories. The benchmark measures closed-set 12-way diagnostic transfer, not open-set leaf detection or weed rejection.
3. **Frozen Backbone Linear Probing Protocol:**
   Due to multi-threaded CPU hardware constraints and strict reproducibility requirements, features were extracted from frozen pretrained backbones. This evaluates *representation transferability*, which is standard in foundation model research, but differs from end-to-end backpropagation.
4. **Annotation Crop Artifacts in PlantDoc:**
   PlantDoc bounding boxes are hand-drawn by human annotators in complex canopies. Minor variations in bounding box tight-cropping vs loose-cropping introduce framing variance.

---

## 4. Academic Integrity Guardrails: Permitted vs. Forbidden Claims

To prevent academic over-claiming in the report, paper draft, and presentation defense, adhere strictly to the following boundaries:

```
+-------------------------------------------------------------------------+
|                  ACADEMIC INTEGRITY BOUNDARIES                          |
+-------------------------------------------------------------------------+
|  PERMITTED (EVIDENCE-BACKED)           FORBIDDEN (UNSUPPORTED OVER-CLAIM)
|  ---------------------------           ---------------------------------
|  - "DINOv2-Small improves field        - "DINOv2 solves the laboratory-
|    transfer by +19.44 pp over            to-field domain shift problem."
|    EfficientNet-B0 (p < 0.001)."
|
|  - "Scale/framing augmentations        - "Our model is fully ready for
|    yield directional gains (+2.49 pp     commercial field deployment
|    F1, +4.82 pp accuracy)."              in smart agricultural sprayers."
|
|  - "Combining all augmentations        - "Data augmentation universally
|    causes negative interference          improves cross-domain accuracy."
|    (dropping F1 to 27.16%)."
|
|  - "Tomato Mosaic Virus completely     - "High laboratory validation accuracy
|    collapsed (0.00% F1) across           guarantees robust disease detection
|    baseline models."                     in working farms."
+-------------------------------------------------------------------------+
```

### Detailed Permitted Claims (Safe to Publish)
- *"Laboratory-trained plant disease classifiers suffer severe domain collapse when tested on in-situ field leaves, with macro-F1 dropping by over 67 percentage points."*
- *"Self-supervised foundation models (DINOv2) provide significantly stronger cross-domain transfer (+19.44 pp macro-F1, p < 0.001) and superior calibration (ECE 0.1595 vs 0.4549) compared to supervised ConvNets."*
- *"Spatial scale and framing variations are the primary input-space augmentation driver mitigating laboratory leaf framing bias."*
- *"Naive combination of photometric, blur, and noise augmentations induces destructive interference, degrading target performance."*

### Detailed Forbidden Claims (Do Not Write in Report)
- **NEVER CLAIM:** *"The domain shift problem is solved."* (Target F1 of 48.14% means more than half of field samples are misdiagnosed).
- **NEVER CLAIM:** *"The model is ready for commercial or autonomous deployment."* (A 48% target F1 cannot guide real chemical application without severe crop damage risk).
- **NEVER CLAIM:** *"Augmentations alone overcome laboratory bias."* (Augmentations only improved EfficientNet from 28.70% to 31.19%, leaving a 63.66 pp domain gap).
- **NEVER CLAIM:** *"All 12 diseases can be monitored equally."* (Per-class transfer varies drastically from 100% down to 0%).
