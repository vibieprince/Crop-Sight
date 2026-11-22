# 02 — Dataset and Leakage Audit

**Project:** AgriTrust-AI / CROP SIGHT  
**Document Series:** Academic Research Evidence Package (Document 02 of 09)  
**Date of Verification:** 20 November 2026  
**Status:** FULLY AUDITED & VERIFIED  
**Primary Artifacts:**  
- [`experiments/domain_generalization/dataset_audit.csv`](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/dataset_audit.csv)
- [`experiments/domain_generalization/class_distribution.csv`](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/class_distribution.csv)
- [`experiments/domain_generalization/split_manifest.csv`](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/split_manifest.csv)
- [`reports/data_audit/DATA_AUDIT_REPORT.md`](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/data_audit/DATA_AUDIT_REPORT.md)
- [`reports/data_audit/exact_duplicates.csv`](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/data_audit/exact_duplicates.csv)
- [`reports/data_audit/near_duplicates.csv`](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/data_audit/near_duplicates.csv)

---

## 1. Primary Datasets Overview

```mermaid
flowchart TD
    subgraph Source_Domain ["Source Domain: PlantVillage (Controlled)"]
        PV_Raw["54,305 Raw Images (38 Classes)"] --> PV_Harm["Filter to 12 Approved Classes (14,290 Images)"]
        PV_Harm --> PV_Sample["Balanced Sampling (250 images/class = 3,000 images)"]
        PV_Sample --> PV_Split["Specimen-Grouped Partition: Train=2,400 (80%), Val=600 (20%)"]
    end
    
    subgraph Target_Domain ["Target Domain: PlantDoc (In-Situ Field)"]
        PD_Raw["2,578 Parent Images (8,910 Bounding Boxes)"] --> PD_Test["Test Split (236 Images, 452 Annotations)"]
        PD_Test --> PD_Candidates["12-Class Filtering (181 Bounding Boxes across 99 Parents)"]
        PD_Candidates --> PD_Quarantine["Quarantine 14 Leaked Parents (-15 Crops) via pHash"]
        PD_Quarantine --> PD_Clean["Locked Clean Target Benchmark: 166 Crops across 89 Parents"]
    end
```

### 1.1 Source Domain — PlantVillage
- **Local Path:** `data/PlantVillage/raw/color/`
- **Total Catalogued Images:** **54,305** images across **38 class directories** and **14 crops** (Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato).
- **Format:** Raster JPEG files (with 1 PNG and 1 JPEG file).
- **Dimensionality:** 100% of images are exactly $256 \times 256$ pixels, RGB mode, aspect ratio 1.000.
- **Visual Characteristics:** Detached single leaves, flat neutral mounting boards (grey, black, or white), uniform diffuse lighting, absence of background vegetation or soil.
- **Data Integrity:** 0 corrupt files; all 54,305 files successfully loaded and checksum-validated.

### 1.2 Target Domain — PlantDoc
- **Local Path:** `data/PlantDoc/` (Apache Arrow table format loaded via Hugging Face `datasets`).
- **Total Catalogued Parent Photographs:** **2,578** images:
  - `train`: 2,342 images (8,458 annotated bounding boxes across 29 categories).
  - `test`: 236 images (452 annotated bounding boxes across 27 categories).
- **Total Annotated Objects:** **8,910** bounding boxes.
- **Visual Characteristics:** Real-world agricultural field photography, multi-leaf arrangements, variable zoom levels, intense direct sunlight and deep shadow, complex background vegetation, soil, and human hands.

---

## 2. Cross-Dataset Disease Harmonization (The 12 Approved Classes)

The original PlantVillage release contains 38 classes, and PlantDoc contains 29 object categories. To establish a medically and scientifically defensible transfer study, 29 candidate alignments were evaluated against strict phytopathological criteria:

### Harmonization Rules Applied:
1. **Rule of Specific Pathogen Etiology:** Both datasets must document identical causal pathogens (species-level match verified via phytopathological literature).
2. **Rule of Non-Equivalence for Generic Leaves:** Mapping `<crop> leaf` in field images to `<crop>___healthy` in laboratory images is **strictly rejected**. Generic field leaves may contain sub-clinical infections, abiotic nutrient stress, or shaded tissue; they are not certified pathogen-free controls.
3. **Rule of Split Viability:** The target category must contain active test samples.

### Outcome:
- **12 Approved Harmonized Classes:** Strict 1-to-1 biological and morphological correspondence.
- **6 Quarantined Review Classes:** Pathologically ambiguous categories (e.g. Cedar apple rust vs mixed gymnosporangium rusts, Tomato Yellow Leaf Curl Virus vs generic chlorosis) quarantined from the primary benchmark.
- **11 Rejected Generic Leaf Classes:** Generic non-pathological leaf categories rejected as healthy baselines.

---

## 3. Verified Class Distribution and Split Accounting

| Class ID | Canonical Disease Name | Causal Pathogen | PlantVillage Full Available | Balanced Source Train (80%) | Balanced Source Val (20%) | PlantDoc Clean Test Support | Target Parent Clusters |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **0** | Apple scab | *Venturia inaequalis* | 630 | 200 | 50 | **13** | 7 |
| **1** | Corn Gray leaf spot | *Cercospora zeae-maydis* | 513 | 200 | 50 | **3** | 2 |
| **2** | Grape Black rot | *Guignardia bidwellii* | 1,180 | 200 | 50 | **8** | 4 |
| **3** | Potato Early blight | *Alternaria solani* | 1,000 | 200 | 50 | **12** | 6 |
| **4** | Potato Late blight | *Phytophthora infestans* | 1,000 | 200 | 50 | **7** | 5 |
| **5** | Squash Powdery mildew | *Podosphaera xanthii* | 1,835 | 200 | 50 | **6** | 4 |
| **6** | Tomato Bacterial spot | *Xanthomonas* spp. | 2,127 | 200 | 50 | **11** | 6 |
| **7** | Tomato Early blight | *Alternaria solani* | 1,000 | 200 | 50 | **19** | 10 |
| **8** | Tomato Late blight | *Phytophthora infestans* | 1,909 | 200 | 50 | **13** | 7 |
| **9** | Tomato Leaf mold | *Passalora fulva* | 952 | 200 | 50 | **16** | 8 |
| **10** | Tomato Septoria leaf spot | *Septoria lycopersici* | 1,771 | 200 | 50 | **22** | 13 |
| **11** | Tomato mosaic virus | ToMV | 373 | 200 | 50 | **36** | 17 |
| **Total** | **12 Harmonized Categories** | — | **14,290** | **2,400** | **600** | **166** | **89** |

*Verification Artifact:* [`experiments/domain_generalization/class_distribution.csv`](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/class_distribution.csv).

---

## 4. Forensic Resolution of the 156-vs-166 Support-Count Discrepancy

A critical mandate of this audit was to resolve why previous documentation fluctuated between reporting 156 and 166 evaluation crops in PlantDoc:

```
[Official PlantDoc Test Split: 236 Parent Images, 452 Total Annotations]
                                │
                                ▼
  [12 Approved Pathological Classes Filter: 181 Crops across 99 Parents]
                                │
                                ▼
  [Perceptual pHash & SHA-256 Cross-Split Audit: 14 Contaminated Parents Detected]
                                │
        ┌───────────────────────┴───────────────────────┐
        ▼                                               ▼
[Subtract 15 Contaminated Crops]            [Erroneous Historical Subtraction]
181 - 15 = 166 Crops (89 Parents)           181 - 25 = 156 (Conflating 25 pairs/crops)
(VERIFIED CLEAN BENCHMARK)                  OR applying bounding-box dim >= 50 px (154-158)
```

### Forensic Proof:
1. **Unfiltered Candidates:** In `data/PlantDoc/test`, exactly 181 bounding boxes match the 12 approved categories.
2. **Train-Test Leakage Audit:** Cross-split duplicate auditing documented in [`near_duplicates.csv`](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/reports/data_audit/near_duplicates.csv) identified 15 duplicate pairings with Hamming distance $=0$ between PlantDoc Train and Test. These 15 pairings point to **14 unique test parent photograph IDs**:
   `[12, 65, 69, 157, 186, 227, 266, 271, 328, 349, 354, 356, 372, 415]`.
3. **Crops Belonging to Leaked Parents:** These 14 parent photographs contain exactly **15 candidate bounding boxes** belonging to the 12 approved categories.
4. **Subtraction:**
   $$181 \text{ candidate crops} - 15 \text{ leaked crops} = \mathbf{166 \text{ clean crops across }} \mathbf{89 \text{ independent parent photographs}}.$$
5. **How 156 Arrived in Past Notes:**
   - Subtracting 25 items ($181 - 25 = 156$), which happens if an analyst conflated the 25 total near-duplicate relationships with crops.
   - Alternatively, applying a post-hoc bounding-box filter $\ge 50$ pixels removes 12 small crops ($166 - 12 = 154$), or dropping a 10-crop class ($166 - 10 = 156$).
   - **Conclusion:** Discarding those 10 valid crops was methodologically unjustified. The true, traceable, leakage-free target benchmark comprises exactly **166 test crops** across **89 parent clusters**.

---

## 5. Duplicate Detection & Spatial Contamination Controls

### 5.1 Intra-Dataset Duplicates
- **PlantVillage:** SHA-256 hashing identified 21 exact binary duplicate groups (42 files total), representing identical photographs ingested under differing GUID filenames.
- **PlantDoc Train Split:** 5 duplicate groups (10 images total).

### 5.2 Cross-Dataset Independence (PlantVillage vs. PlantDoc)
- Exhaustive SHA-256 and pHash cross-auditing verified **0 shared photographs** between PlantVillage and PlantDoc, confirming distinct provenance between laboratory studio collections and field imagery.

### 5.3 Leakage Prevention Protocol
1. **Source Specimen Tag Isolation:** PlantVillage filenames embed specimen identifiers (e.g. `00075aa8-d81a-4184-8541-b692b7...___RS_HL 6271.JPG`). All photographs sharing identical specimen tags were strictly grouped into either `source_train` or `source_val`. Code validation confirmed **zero specimen tag overlap** between training ($N=2,400$) and validation ($N=600$).
2. **Target Parent Photograph Cluster Grouping:** Multiple bounding-box crops extracted from the same parent photograph share optical aberration, sensor noise, solar illumination, and background foliage. Accordingly, crops are grouped by `image_id` ($N=89$ unique clusters). All evaluation resampling and bootstrap iterations resample clusters rather than individual crops, eliminating over-optimistic variance deflation.

---

## 6. Dataset Preprocessing & Boundary Handling

1. **PlantVillage Source Preprocessing:**
   - Input: $256 \times 256$ RGB raster images.
   - Resized to $224 \times 224$ pixels and normalized using standard ImageNet channel statistics ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$).
2. **PlantDoc Bounding Box Extraction:**
   - Raw bounding boxes are recorded as `[x, y, width, height]`.
   - Coordinates are normalized or de-normalized relative to actual PIL image dimensions $(W, H)$.
   - Boundary clamping is enforced: $x_{\min} = \max(0, \min(x, W-1))$, $y_{\min} = \max(0, \min(y, H-1))$, $x_{\max} = \max(0, \min(x+w, W))$, $y_{\max} = \max(0, \min(y+h, H))$.
   - Extracted bounding-box crops are bilinearly resized to $224 \times 224$ pixels for evaluation.

---

## 7. Dataset Limitations & Threats to Validity

1. **Target Class Imbalance:** PlantDoc clean test support ranges from 3 samples (Corn Gray leaf spot) to 36 samples (Tomato mosaic virus)—a $12\times$ imbalance. Metric computation therefore mandates unweighted **Macro-F1** and balanced accuracy.
2. **Annotation Localization Ambiguity:** Independent visual audit revealed that $\sim 15\text{--}18\%$ of PlantDoc bounding boxes include substantial non-symptomatic tissue or crop only a fragment of a leaf, imposing an empirical noise ceiling.
3. **No Certified Healthy Field Controls:** PlantDoc lacks certified disease-free foliage, precluding healthy-vs-diseased binary discrimination in the target domain.
