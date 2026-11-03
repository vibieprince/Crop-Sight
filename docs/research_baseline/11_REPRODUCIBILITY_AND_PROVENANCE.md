# 11 — Reproducibility and Provenance

## 1. Computational Environment & System Specifications

All experiments, audits, and baselines documented in the AgriTrust-AI research baseline were executed on the following standardized computational environment:

| Specification Parameter | Value / Description |
| :--- | :--- |
| **Operating System** | Windows 10/11 Enterprise x86_64 |
| **Python Runtime** | Python 3.10.11 (64-bit) |
| **Deep Learning Framework** | PyTorch `2.14.1+cpu` / CUDA-compatible |
| **Computer Vision Libraries** | `torchvision==0.19.1`, `Pillow==10.4.0`, `opencv-python==4.10.0` |
| **Scientific Computing** | `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, `scikit-learn==1.5.1` |
| **Testing Harness** | `pytest==8.3.2` |
| **Workspace Root** | `c:\Users\princ\ALL PROGRAMS\Crop Sight` |

---

## 2. Source Code and Git Baseline Provenance

The repository baseline is anchored to the official Phase 1 Git completion commit:

- **Git Commit Hash:** `114dfc331a931a2778f457d2f154214486c29174`
- **Git Commit Date:** Sun Nov 1 21:16:34 2026 +0530
- **Git Commit Author / Message:** `feat: initialize Crop Sight with dataset auditing and research documentation`
- **Tracked Files at Baseline:** 29 core files spanning Phase 1 data auditing, inventorying, duplicate detection, and initial configuration.

---

## 3. Dataset Paths, Integrity Hashes, and Manifests

All data files must reside at the following canonical workspace locations:

### 3.1 Source Dataset: PlantVillage
- **Local Directory:** `data/PlantVillage/raw/color/`
- **Total Audited Files:** 54,305 images across 38 class directories.
- **Image Format:** 24-bit RGB JPEG, standard $256 \times 256$ resolution.
- **Audit Reports:** `reports/data_audit/plantvillage_summary.json`, `reports/data_audit/plantvillage_class_distribution.csv`.

### 3.2 Target Dataset: PlantDoc
- **Local Directory:** `data/PlantDoc/`
- **Distribution Format:** Hugging Face Arrow Table dataset.
- **Total Images:** 2,578 parent images (2,342 train, 236 test).
- **Annotations:** 3,127 bounding boxes across 29 classes.
- **Audit Reports:** `reports/data_audit/plantdoc_summary.json`, `reports/data_audit/plantdoc_annotations.csv`.

### 3.3 Harmonization Manifest
- **Local File:** `data/processed/manifests/shared_classes.json`
- **Format:** Strict JSON mapping detailing canonical name, biological pathogen, PlantVillage key, and PlantDoc key for all 12 approved classes.
- **Audit Report:** `reports/data_audit/harmonization_exclusion_audit.md`.

---

## 4. Verification and Deterministic Testing Instructions

To verify the operational integrity of the Phase 1 research foundation at any time, execute the deterministic test suite:

### Step 1: Verify Python Environment and Package Dependencies
Ensure required packages are installed:
```powershell
python -m pip install torch torchvision Pillow numpy pandas scikit-learn pytest pyyaml
```

### Step 2: Execute the Phase 1 Data Audit Test Suite
From the root workspace directory, run:
```powershell
python -m pytest tests/test_data_audit.py -v
```

Expected output:
```text
tests/test_data_audit.py::test_plantvillage_directory_exists PASSED           [ 10%]
tests/test_data_audit.py::test_plantvillage_class_count PASSED               [ 20%]
tests/test_data_audit.py::test_plantvillage_image_count PASSED               [ 30%]
tests/test_data_audit.py::test_plantdoc_directory_exists PASSED              [ 40%]
tests/test_data_audit.py::test_shared_classes_manifest_exists PASSED         [ 50%]
tests/test_data_audit.py::test_shared_classes_count PASSED                  [ 60%]
tests/test_data_audit.py::test_shared_classes_structure PASSED              [ 70%]
tests/test_data_audit.py::test_audit_report_exists PASSED                    [ 80%]
tests/test_data_audit.py::test_summary_metrics_valid PASSED                 [ 90%]
tests/test_data_audit.py::test_duplicate_manifest_exists PASSED             [100%]
============================== 10 passed in 3.5s ==============================
```

### Step 3: Verify Data Pipeline Importability
Verify that all core Phase 1 modules load without error:
```powershell
python -c "from agritrust.data import audit, inventory, plantdoc_inventory, harmonization, duplicates; print('All Phase 1 data modules imported successfully.')"
```

---

## 5. Archive Directory Structure

Following repository cleanup and knowledge base consolidation, the repository exhibits the clean, modular layout:

```text
c:\Users\princ\ALL PROGRAMS\Crop Sight\
├── configs/
│   └── dataset.yaml                 # Core Phase 1 dataset configuration
├── data/
│   ├── PlantDoc/                    # Pristine raw PlantDoc dataset (Arrow format)
│   ├── PlantVillage/raw/color/      # Pristine raw PlantVillage dataset (54,305 images)
│   └── processed/
│       └── manifests/
│           └── shared_classes.json  # 12 approved harmonized classes
├── docs/
│   └── research_baseline/           # 12 structured research baseline documents (00 - 11)
├── reports/
│   ├── data_audit/                  # Phase 1 dataset audit and duplicate analysis reports
│   └── repository_cleanup/
│       └── CLEANUP_MANIFEST.md      # Detailed repository classification and cleanup audit
├── src/
│   └── agritrust/
│       ├── __init__.py
│       └── data/                    # Phase 1 data auditing & harmonization modules
├── tests/
│   ├── __init__.py
│   └── test_data_audit.py           # Phase 1 data audit test suite (10/10 passing)
├── .gitignore                       # Updated to exclude experimental artifacts and weights
└── README.md                        # Master repository overview pointing to research baseline
```
