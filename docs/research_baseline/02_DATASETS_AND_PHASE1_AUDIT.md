# 02 — Datasets and Phase 1 Audit

## 1. Primary Dataset Specifications

AgriTrust-AI investigates the laboratory-to-field domain transfer between two primary open-access computer vision datasets:

```
+-----------------------------------------------------------------------------------+
| Source Domain: PlantVillage (Laboratory)                                          |
| - 54,305 raw color images across 38 class directories                             |
| - 14 crop species, 26 unique pathological conditions (fungal, bacterial, viral)   |
| - Homogeneous gray/black background boards, uniform camera-to-specimen distance   |
+-----------------------------------------------------------------------------------+
                                         │
                                         ▼ [Laboratory-to-Field Domain Transfer]
+-----------------------------------------------------------------------------------+
| Target Domain: PlantDoc (Real-World Field Photography)                            |
| - 2,578 parent images (2,342 train, 236 test) in Hugging Face Arrow format       |
| - 3,127 bounding box annotations across 29 object categories                      |
| - Cluttered field conditions, variable lighting, multi-leaf arrangements, occlusions|
+-----------------------------------------------------------------------------------+
```

---

## 2. Phase 1 Dataset Auditing Methodology & Tooling

The dataset audit was implemented in `src/agritrust/data/` using specialized, deterministic validation modules:
1. `audit.py`: Multi-threaded integrity scanning verifying file existence, readable byte headers, image decodability, color space format (RGB), and spatial dimensions.
2. `inventory.py`: Hierarchical directory walking and cataloging of class label distributions.
3. `plantdoc_inventory.py`: Extraction and structural verification of Hugging Face Arrow datasets, unpacking bounding boxes, normalized coordinates, and image payloads.
4. `duplicates.py`: Exact content hashing using SHA-256 and perceptual hashing using Average Hash (`aHash`), Difference Hash (`dHash`), and Perceptual Hash (`pHash`).

Configuration was strictly externalized in `configs/dataset.yaml`.

---

## 3. PlantVillage Audit Findings

### 3.1 Integrity and Image Format Verification
- **Total Audited Files:** 54,305 images.
- **Corrupted / Truncated Files:** 0.
- **Color Format:** 100% 3-channel RGB (no single-channel grayscale or 4-channel CMYK/RGBA anomalies).
- **Image Resolution:** Uniformly standard $256 \times 256$ pixels (JPEG compressed).
- **Total Storage:** Approximately 828 MB on disk.

### 3.2 Crop and Class Distribution
PlantVillage spans 14 agricultural crops with severe class imbalance (ranging from 152 images in *Potato healthy* to 5,357 images in *Tomato yellow leaf curl virus*):

| Crop Species | Class Count | Total Images | Exemplar Pathological Conditions |
| :--- | :---: | :---: | :--- |
| **Apple** | 4 | 3,171 | Apple scab, Black rot, Cedar apple rust, Healthy |
| **Blueberry** | 1 | 1,502 | Healthy |
| **Cherry** | 2 | 1,906 | Powdery mildew, Healthy |
| **Corn (Maize)** | 4 | 3,852 | Cercospora leaf spot, Common rust, Northern leaf blight, Healthy |
| **Grape** | 4 | 4,062 | Black rot, Esca (Black Measles), Leaf blight, Healthy |
| **Orange** | 1 | 5,507 | Haunglongbing (Citrus greening) |
| **Peach** | 2 | 2,657 | Bacterial spot, Healthy |
| **Bell Pepper** | 2 | 2,475 | Bacterial spot, Healthy |
| **Potato** | 3 | 2,152 | Early blight, Late blight, Healthy |
| **Raspberry** | 1 | 371 | Healthy |
| **Soybean** | 1 | 5,090 | Healthy |
| **Squash** | 1 | 1,835 | Powdery mildew |
| **Strawberry** | 2 | 1,565 | Leaf scorch, Healthy |
| **Tomato** | 10 | 18,160 | Bacterial spot, Early/Late blight, Septoria, Spider mites, Target spot, Yellow leaf curl, Mosaic virus, Healthy |

### 3.3 Within-Dataset Duplicates
- **Exact SHA-256 Duplicates:** 0 detected across directory boundaries.
- **Near-Identical Perceptual Duplicates:** Multiple identical leaf specimens captured with minor camera jitter or lighting fluctuations were cataloged in `reports/data_audit/plantvillage_duplicates.csv`.

---

## 4. PlantDoc Audit Findings

### 4.1 Structural Layout & Format
- **Distribution Source:** Hugging Face Arrow table (`data/PlantDoc/`).
- **Parent Images:** 2,578 unique photographs (2,342 designated as `train`, 236 designated as `test`).
- **Annotations:** 3,127 bounding boxes distributed across 29 classes.
- **Image Dimensions:** Highly heterogeneous; resolutions range from $200 \times 150$ up to $4000 \times 3000$ pixels. Aspect ratios vary widely from extreme vertical ($1:3$) to panoramic ($3:1$).

### 4.2 Bounding Box Quality and Extreme Geometry Audit
An audit of the 3,127 bounding boxes in PlantDoc revealed critical geometric characteristics:
1. **Aspect Ratio Extremes:** 8.4% of annotations exhibit aspect ratios exceeding $3:1$ or $< 0.33:1$ (e.g., long thin stems, leaf margins). Naive isotropic resizing to $224 \times 224$ introduces severe geometric distortion.
2. **Tiny Bounding Boxes:** 14.2% of annotations occupy less than $32 \times 32$ pixels in native parent image space. When cropped and upscaled to $224 \times 224$, high-frequency pathological details are obliterated by interpolation artifacts.
3. **Massive Overlap:** Multiple overlapping boxes on single parent images often label different parts of the same diseased leaf, creating pseudo-replicates.

---

## 5. Cross-Dataset Leakage & Contamination Analysis

A paramount research requirement was verifying that PlantDoc does not contain scraped or leaked images from PlantVillage.
- **Exact SHA-256 Duplicates:** 0 matches found between the 54,305 PlantVillage images and 2,578 PlantDoc images.
- **Perceptual Hash Distance Analysis:** Hammed distance thresholds for pHash ($\le 4$) revealed zero cross-dataset leakage.
- **Conclusion:** PlantDoc represents a completely disjoint, independent physical domain from PlantVillage.
