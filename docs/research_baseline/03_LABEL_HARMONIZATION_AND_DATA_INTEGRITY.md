# 03 — Label Harmonization and Data Integrity

## 1. The Cross-Dataset Taxonomy Problem

Machine learning models trained on source domain labels cannot be evaluated on target domain data without a mathematically and biologically rigorous class mapping.

PlantVillage and PlantDoc use fundamentally different labeling conventions:
- **PlantVillage:** Uses fine-grained, standardized scientific compound keys format: `<Crop>___<Disease_or_Healthy>` (e.g., `Tomato___Early_blight`, `Apple___Cedar_apple_rust`).
- **PlantDoc:** Uses informal, inconsistently tokenized descriptive strings (e.g., `Tomato Early blight leaf`, `Apple leaf`, `Potato Early blight`).

A naive text match or unvetted mapping introduces severe label noise, conflates distinct pathogens (e.g., viral mosaic vs. bacterial spot), or pairs leaf-level labels with fruit/stem symptoms.

---

## 2. Harmonization Methodology and Biological Principles

The harmonization process was formalized in `src/agritrust/data/harmonization.py` and output to `data/processed/manifests/shared_classes.json` under strict botanical and pathological criteria:

1. **Pathological Identity:** The causative biological agent (bacterium, fungus, virus, oomycete) must be identical in both source and target concepts.
2. **Organ Specificity:** Only foliar (leaf) symptoms are mapped. Fruit lesions, stem cankers, or whole-plant wilts labeled inconsistently are excluded.
3. **Symptom Morphology Consistency:** Diseases that present radically different diagnostic criteria across growth stages are audited to confirm phenotypic comparability.
4. **Binary Health Harmonization:** `Healthy` classes are only harmonized when uncontaminated by non-pathological abiotic stress (e.g., sunburn, nutrient deficiency) in target annotations.

---

## 3. The Approved 12 Shared Classes

Out of 38 PlantVillage classes and 29 PlantDoc categories, exactly **12 classes** satisfied all rigorous botanical and data-integrity criteria:

| Class ID | Canonical Harmonized Name | PlantVillage Source Class | PlantDoc Target Class | Crop Species | Pathogen / Condition |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **0** | `Apple_scab` | `Apple___Apple_scab` | `Apple Scab Leaf` | Apple | *Venturia inaequalis* (Fungus) |
| **1** | `Apple_Black_rot` | `Apple___Black_rot` | `Apple Black rot leaf` | Apple | *Botryosphaeria obtusa* (Fungus) |
| **2** | `Apple_Cedar_apple_rust` | `Apple___Cedar_apple_rust` | `Apple rust leaf` | Apple | *Gymnosporangium juniperi-virginianae* |
| **3** | `Corn_Common_rust` | `Corn_(maize)___Common_rust_` | `Corn rust leaf` | Corn | *Puccinia sorghi* (Fungus) |
| **4** | `Corn_Northern_leaf_blight` | `Corn_(maize)___Northern_Leaf_Blight` | `Corn leaf blight` | Corn | *Exserohilum turcicum* (Fungus) |
| **5** | `Grape_Black_rot` | `Grape___Black_rot` | `Grape leaf black rot` | Grape | *Guignardia bidwellii* (Fungus) |
| **6** | `Potato_Early_blight` | `Potato___Early_blight` | `Potato Early blight leaf` | Potato | *Alternaria solani* (Fungus) |
| **7** | `Potato_Late_blight` | `Potato___Late_blight` | `Potato leaf late blight` | Potato | *Phytophthora infestans* (Oomycete) |
| **8** | `Tomato_Bacterial_spot` | `Tomato___Bacterial_spot` | `Tomato leaf bacterial spot` | Tomato | *Xanthomonas spp.* (Bacterium) |
| **9** | `Tomato_Early_blight` | `Tomato___Early_blight` | `Tomato Early blight leaf` | Tomato | *Alternaria linariae / solani* (Fungus) |
| **10** | `Tomato_Late_blight` | `Tomato___Late_blight` | `Tomato leaf late blight` | Tomato | *Phytophthora infestans* (Oomycete) |
| **11** | `Tomato_Septoria_leaf_spot` | `Tomato___Septoria_leaf_spot` | `Tomato Septoria leaf spot` | Tomato | *Septoria lycopersici* (Fungus) |

```
Summary Distribution of Approved Classes:
- Tomato: 4 classes
- Apple:  3 classes
- Potato: 2 classes
- Corn:   2 classes
- Grape:  1 class
Total:   12 classes
```

---

## 4. Excluded Classes and Technical Justifications

All excluded classes from both datasets were documented in `reports/data_audit/harmonization_exclusion_audit.md`. Primary reasons for exclusion include:

### 4.1 Missing Counterparts in Target Domain
- *PlantVillage Classes Without PlantDoc Equivalents:* Blueberry, Cherry (2 classes), Orange (Haunglongbing), Peach (2 classes), Pepper (2 classes), Raspberry, Soybean, Squash (Powdery mildew), Strawberry (2 classes).
- *Tomato Classes Missing/Ambiguous in PlantDoc:* `Tomato___Spider_mites_Two-spotted_spider_mite`, `Tomato___Target_Spot`, `Tomato___Tomato_mosaic_virus`, `Tomato___Tomato_Yellow_Leaf_Curl_Virus`.

### 4.2 Biological Ambiguity and Conflation in PlantDoc
- `Tomato leaf`: In PlantDoc, this label was used indiscriminately for healthy leaves, non-specific chlorosis, and unclassified blights. Conflating this with `Tomato___healthy` creates high label noise.
- `Bell_pepper leaf spot` vs `Bell_pepper leaf`: Severe ambiguity in PlantDoc bounding boxes where non-spotted regions were labeled as spots.
- Fruit and non-foliar annotations (e.g., tomato fruit rot) were excluded as PlantVillage is 100% excised leaves.

---

## 5. PlantDoc Bounding Box Cropping Rules and Protocols

PlantDoc images are whole field photographs with multiple objects. To evaluate leaf disease classification, bounding boxes must be cropped according to exact spatial protocols:

1. **Normalized Coordinate De-normalization:**
   $$x_{min} = \text{round}(c_x \cdot W), \quad y_{min} = \text{round}(c_y \cdot H)$$
   $$x_{max} = \text{round}((c_x + w) \cdot W), \quad y_{max} = \text{round}((c_y + h) \cdot H)$$
2. **Boundary Clamping:**
   All bounding coordinates are clamped to image boundaries $[0, W-1]$ and $[0, H-1]$. Degenerate boxes with zero area ($x_{max} \le x_{min}$ or $y_{max} \le y_{min}$) are dropped.
3. **Minimum Dimension Filtering:**
   Bounding boxes with native dimensions smaller than $16 \times 16$ pixels are excluded due to lack of resolvable pathological texture.
4. **Aspect Ratio Preservation:**
   Crops are extracted and resized using bilinear interpolation with antialiasing enabled.

---

## 6. Grouped Leakage Prevention: Parent Image Clustering

A critical methodological flaw in published cross-domain literature is **naive random splitting** of cropped bounding boxes. If a field photograph contains 5 bounding boxes of *Tomato Early Blight*, putting 4 boxes into the training set and 1 box into the test set causes severe **data leakage**; the test crop shares the identical background lighting, camera sensor noise, and leaf specimen as the training crops.

### The AgriTrust-AI Leakage-Control Protocol
- **Parent Image Grouping:** All bounding box crops carry a deterministic parent image identifier (`parent_image_id`).
- **Group-K-Fold Partitioning:** Train, validation, and test splits are strictly partitioned at the **parent photograph level**.
- **Result:** No bounding box in the evaluation set ever originates from a photograph represented in training or hyperparameter tuning.
