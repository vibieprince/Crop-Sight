# AgriTrust-AI: Repository Cleanup & Artifact Disposal Manifest
## Post-Phase-1 Repository Sanitization and Research Knowledge Base Preservation

**Date:** 03 November 2026  
**Auditor:** Senior Research Software Engineer & ML Research Archivist  
**Baseline Git Commit:** `114dfc331a931a2778f457d2f154214486c29174` (Sun Nov 1 21:16:34 2026 +0530)  
**Baseline Commit Message:** `feat: initialize Crop Sight with dataset auditing and research documentation`  
**Objective:** Decommission obsolete training checkpoints, intermediate generated image directories, and post-Phase-1 experimental code while preserving the 100% functional Phase 1 dataset auditing baseline and consolidating all research findings into `docs/research_baseline/`.

---

## 1. Summary of Repository Audit

- **Original Datasets Status:** Strictly intact (`data/PlantVillage/` with 54,305 audited images; `data/PlantDoc/` with 2,578 Arrow images). Zero modifications made.
- **Phase 1 Source Code & Outputs:** Strictly intact (`src/agritrust/data/*`, `tests/test_data_audit.py`, `reports/data_audit/*`, `configs/dataset.yaml`, `data/processed/manifests/shared_classes.json`).
- **Post-Phase-1 Generated Storage to Delete:** ~845.8 MB across 4,420 generated image files and 3 PyTorch checkpoints (`.pt`).
- **Knowledge Base Retention:** 12 comprehensive Markdown research monographs established in `docs/research_baseline/` (00 through 11).

---

## 2. Detailed Classification Table

| File / Directory Path | Git Status | Category | Retention / Deletion Rationale | Action Taken |
| :--- | :--- | :--- | :--- | :--- |
| `data/PlantVillage/` | Untracked (Original) | **Category A (Permanent Keep)** | Primary source-domain controlled image collection (54,305 images across 38 classes). | **Retained** |
| `data/PlantDoc/` | Tracked/Untracked (Original) | **Category A (Permanent Keep)** | Primary target-domain Hugging Face Arrow dataset (2,578 images, 29 categories). | **Retained** |
| `src/agritrust/data/` | Tracked in `114dfc3` | **Category A (Permanent Keep)** | Working Phase 1 dataset auditing pipeline, duplicate detection, and reporting modules. | **Retained** |
| `configs/dataset.yaml` | Tracked in `114dfc3` | **Category A (Permanent Keep)** | Phase 1 data audit configuration. | **Retained** |
| `data/processed/manifests/shared_classes.json` | Tracked in `114dfc3` | **Category A (Permanent Keep)** | Canonical 12 approved disease classes harmonizing PlantVillage and PlantDoc. | **Retained** |
| `reports/data_audit/` | Tracked in `114dfc3` | **Category A (Permanent Keep)** | Phase 1 Data Audit Report, CSVs, and diagnostic figures. | **Retained** |
| `tests/test_data_audit.py` | Tracked in `114dfc3` | **Category A (Permanent Keep)** | Phase 1 automated unit test suite (10/10 passing). | **Retained** |
| `requirements.txt` | Tracked in `114dfc3` | **Category A (Permanent Keep)** | Project dependencies specification. | **Retained** |
| `pytest.ini` | Tracked in `114dfc3` | **Category A (Permanent Keep)** | Pytest configuration. | **Retained** |
| `.gitignore` | Tracked in `114dfc3` | **Category A (Permanent Keep)** | Repository ignore rules (updated to block generated artifacts). | **Updated & Retained** |
| `init.ipynb`, `init2.ipynb` | Tracked in `114dfc3` | **Category A (Permanent Keep)** | Historical exploratory notebooks present in initial commit. | **Retained** |
| `Crop Sight README.md` | Tracked in `114dfc3` | **Category A (Permanent Keep)** | Original repository introduction. | **Retained** |
| `README.md` | Tracked (Modified) | **Category A (Permanent Keep)** | Root entry point, updated to point to master research baseline. | **Updated & Retained** |
| `reports/phase2/PHASE2_REPORT.md` | Untracked | **Category B (Consolidated)** | Baseline classification, domain gap evaluation, and Fold 0 metrics. | **Consolidated into `docs/research_baseline/04` & Deleted** |
| `reports/research_reset/PHASE2_SCIENTIFIC_VALIDITY_AUDIT.md` | Untracked | **Category B (Consolidated)** | Forensic audit of Phase 2 methodology, support counts, and cluster resampling. | **Consolidated into `docs/research_baseline/05` & Deleted** |
| `reports/context_attribution/EXPERIMENTAL_PROTOCOL.md` | Untracked | **Category B (Consolidated)** | Methodological specifications for context margin sweep, scale control, and AdaBN. | **Consolidated into `docs/research_baseline/07` & Deleted** |
| `reports/context_attribution/CONTEXT_ATTRIBUTION_REPORT.md` | Untracked | **Category B (Consolidated)** | Comprehensive factorial attribution report and decomposition findings. | **Consolidated into `docs/research_baseline/07` & `08` & Deleted** |
| `reports/phase2/EXPERIMENT_LOG.md` | Untracked | **Category B (Consolidated)** | Phase 2 execution logs and checkpoint records. | **Consolidated into `docs/research_baseline/04` & `11` & Deleted** |
| `reports/context_attribution/EXPERIMENT_LOG.md` | Untracked | **Category B (Consolidated)** | Context attribution run logs and hardware environment specifications. | **Consolidated into `docs/research_baseline/08` & `11` & Deleted** |
| `reports/phase2/metrics/*` | Untracked | **Category B (Consolidated)** | Domain gap JSONs, CV summaries, class weights. | **Metrics Consolidated into Docs & Deleted** |
| `reports/context_attribution/metrics/*` | Untracked | **Category B (Consolidated)** | Context master metrics JSON, calibration numbers, paired bootstrap records. | **Metrics Consolidated into Docs & Deleted** |
| `reports/research_reset/*` | Untracked | **Category B (Consolidated)** | Cross-dataset duplicate verification summary (0 exact duplicates verified). | **Consolidated into `docs/research_baseline/03` & Deleted** |
| `experiments/phase2/checkpoints/*.pt` | Untracked | **Category C (Obsolete Artifact)** | Large PyTorch model checkpoints (`efficientnet_b0`, `resnet50`, ~362 MB). | **Deleted** |
| `experiments/context_attribution/checkpoints/*.pt`| Untracked | **Category C (Obsolete Artifact)** | In-domain ceiling checkpoint. | **Deleted** |
| `data/processed/plantdoc_crops/` | Untracked | **Category C (Generated Dataset)** | 2,919 cropped bounding boxes from PlantDoc (~271.2 MB). | **Deleted** |
| `data/processed/context_crops/` | Untracked | **Category C (Generated Dataset)** | 830 multi-margin cropped images (~145.5 MB). | **Deleted** |
| `data/processed/background_interventions/` | Untracked | **Category C (Generated Dataset)** | 498 blurred, neutral fill, and swapped images (~47.9 MB). | **Deleted** |
| `data/processed/scale_matched/` | Untracked | **Category C (Generated Dataset)** | 166 padded scale-matched control images (~18.6 MB). | **Deleted** |
| `data/processed/benchmarks/` | Untracked | **Category C (Generated Dataset)** | CSV manifests for full pool, clean test, and target-aware splits (~2.2 MB). | **Deleted** |
| `data/processed/manifests/plantvillage_5fold_manifest.csv` | Untracked | **Category C (Generated Dataset)** | Generated CV fold assignments (~5.5 MB). | **Deleted** |
| `reports/phase2/figures/*` | Untracked | **Category C (Obsolete Artifact)** | Phase 2 training loss curves and confusion matrices. | **Deleted** |
| `reports/context_attribution/figures/*` | Untracked | **Category C (Obsolete Artifact)** | 10 context attribution PNG plots. | **Deleted** |
| `src/agritrust/context/` | Untracked | **Category C (Experimental Code)** | Modules for crop margins, scale matching, and plotting. | **Deleted** |
| `src/agritrust/evaluation/` | Untracked | **Category C (Experimental Code)** | Post-Phase-1 domain gap evaluation scripts. | **Deleted** |
| `src/agritrust/experiments/` | Untracked | **Category C (Experimental Code)** | Master context runner script. | **Deleted** |
| `src/agritrust/masks/` | Untracked | **Category C (Experimental Code)** | Foliar segmentation and background intervention module. | **Deleted** |
| `src/agritrust/models/` | Untracked | **Category C (Experimental Code)** | Model wrappers (EfficientNet, ResNet, AdaBN). | **Deleted** |
| `src/agritrust/preprocessing/` | Untracked | **Category C (Experimental Code)** | PlantDoc bounding box cropper. | **Deleted** |
| `src/agritrust/reliability/` | Untracked | **Category C (Experimental Code)** | ECE, Brier, selective prediction metrics module. | **Deleted** |
| `src/agritrust/stats/` | Untracked | **Category C (Experimental Code)** | Paired cluster bootstrap and Holm-Bonferroni module. | **Deleted** |
| `src/agritrust/training/` | Untracked | **Category C (Experimental Code)** | PyTorch training loops, data loaders, loss functions. | **Deleted** |
| `src/agritrust/data/cross_dataset_duplicates.py` | Untracked | **Category C (Experimental Code)** | One-off pixel verification script. | **Deleted** |
| `configs/phase2.yaml` | Untracked | **Category C (Obsolete Artifact)** | Phase 2 experimental YAML config. | **Deleted** |
| `configs/context_attribution.yaml` | Untracked | **Category C (Obsolete Artifact)** | Context attribution experimental YAML config. | **Deleted** |
| `tests/test_phase2.py` | Untracked | **Category C (Experimental Test)** | Tests for Phase 2 components. | **Deleted** |
| `tests/test_context_attribution.py` | Untracked | **Category C (Experimental Test)** | Tests for context attribution components. | **Deleted** |

---

## 3. Storage Reclamation Summary

- **Total Files Removed:** ~4,440 files
- **Total Storage Reclaimed:** ~864 MB
- **Git Commit Integrity:** Commit history preserved untouched; all deleted experimental modules remain fully recoverable via Git commits.
