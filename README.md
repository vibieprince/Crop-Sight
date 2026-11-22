# AgriTrust-AI: Crop Sight

[![Research Status: Baseline Consolidated](https://img.shields.io/badge/Research%20Status-Baseline%20Consolidated-blue.svg)](docs/research_baseline/00_MASTER_PROJECT_BASELINE.md)
[![Phase 1 Integrity: Verified](https://img.shields.io/badge/Phase%201%20Audit-Verified%20(10%2F10)-brightgreen.svg)](tests/test_data_audit.py)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-informational.svg)](https://www.python.org/)

**AgriTrust-AI** is an academic machine learning research project investigating the reliability of deep learning computer vision models for multi-crop plant disease classification under **laboratory-to-field domain shift**.

The research critically examines the diagnostic collapse observed when models trained on standardized studio leaf imagery (**PlantVillage**) are evaluated on real-world agricultural photographs (**PlantDoc**).

---

## 📚 Comprehensive Research Knowledge Base

All empirical findings, methodological audits, literature reviews, and experimental results have been consolidated into structured research baseline documentation:

| Document | Focus Area |
| :--- | :--- |
| **[00 — Master Baseline Index](docs/research_baseline/00_MASTER_PROJECT_BASELINE.md)** | Master index, project architecture, research timeline, and executive summary. |
| **[01 — Problem Statement & Objectives](docs/research_baseline/01_PROBLEM_STATEMENT_AND_OBJECTIVES.md)** | Laboratory-to-field domain shift, research questions, and the research pivot. |
| **[02 — Datasets & Phase 1 Audit](docs/research_baseline/02_DATASETS_AND_PHASE1_AUDIT.md)** | PlantVillage (54,305 images) & PlantDoc (2,578 images) structural auditing. |
| **[03 — Label Harmonization & Data Integrity](docs/research_baseline/03_LABEL_HARMONIZATION_AND_DATA_INTEGRITY.md)** | 12 approved cross-dataset classes, bounding-box protocols, and leakage controls. |
| **[04 — Phase 2 Baseline Results](docs/research_baseline/04_PHASE2_BASELINE_MODELLING_AND_RESULTS.md)** | Source-only ResNet-50 baseline ($92.04\%$ source F1 $\to 20.18\%$ field F1). |
| **[05 — Phase 2 Scientific Validity Audit](docs/research_baseline/05_PHASE2_SCIENTIFIC_VALIDITY_AUDIT.md)** | Spatial leakage audit, annotation noise, and metric selection criteria. |
| **[06 — Literature Review & Prior Work](docs/research_baseline/06_LITERATURE_REVIEW_AND_PRIOR_WORK.md)** | Review of benchmark datasets, UDA techniques (Deep CORAL, AdaBN), and calibration. |
| **[07 — Context Attribution Research](docs/research_baseline/07_CONTEXT_ATTRIBUTION_RESEARCH.md)** | Factorial experiments: context margins, scale-matching, background interventions, AdaBN ($+30.8\%$). |
| **[08 — Experimental Findings & Hypotheses](docs/research_baseline/08_EXPERIMENTAL_FINDINGS_AND_HYPOTHESES.md)** | Synthesis of domain gap decomposition ($57.3\%$ feature shift, $22.9\%$ noise, $19.8\%$ scale). |
| **[09 — Limitations, Risks & Open Questions](docs/research_baseline/09_LIMITATIONS_RISKS_AND_OPEN_QUESTIONS.md)** | Inherent dataset limitations, agricultural deployment safety risks, open questions. |
| **[10 — Research Decisions & Next Roadmap](docs/research_baseline/10_RESEARCH_DECISIONS_AND_NEXT_ROADMAP.md)** | Formal research gating rules and 3-phased roadmap (DINOv2, Test-Time Adaptation, Uncertainty). |
| **[11 — Reproducibility & Provenance](docs/research_baseline/11_REPRODUCIBILITY_AND_PROVENANCE.md)** | Environment specs, Git provenance (`114dfc3`), and step-by-step verification commands. |
| **[12 — Phase A: Foundation Representations](docs/research_baseline/12_PHASE_A_FOUNDATION_REPRESENTATIONS.md)** | Frozen linear-probe benchmark comparing DINOv2 vs ConvNeXt on the clean target benchmark. |

For detailed experimental protocol and raw metric reports, consult:
- **[Phase A Protocol](reports/phase_a/PHASE_A_PROTOCOL.md)**
- **[Phase A Results Report](reports/phase_a/PHASE_A_RESULTS.md)**
- **[Repository Cleanup Manifest](reports/repository_cleanup/CLEANUP_MANIFEST.md)**

---

## 🔬 Key Empirical Discoveries

- **Severe Out-of-Domain Collapse:** ResNet-50 baseline drops from **$92.04\%$** in-domain validation Macro-F1 to **$20.18\%$** on clean field target crops ($\Delta = -71.86$ percentage points, an $78.07\%$ relative drop).
- **Domain Gap Decomposition:** Factorial attribution experiments revealed that the apparent domain gap is composed of:
  - **$57.3\%$:** Genuine residual pathological feature distribution shift.
  - **$22.9\%$:** Inherent target dataset complexity and label ambiguity (supervised target ceiling is $50.88\%$).
  - **$19.8\%$:** Scale downsampling and resolution disparity.
  - **$0.0\%$:** Background clutter alone (removing context actually reduces performance).
- **AdaBN Superiority:** Re-estimating batch normalization statistics on target data without changing weights achieves **$26.40\%$** Macro-F1 ($+30.8\%$ relative gain), outperforming unguided unsupervised domain adaptation.
- **Phase A Foundation Representation Advantage:** Frozen self-supervised **DINOv2** achieves **$40.99\%$** target Macro-F1 (95% CI: `[0.3197, 0.4696]`), statistically outperforming modern supervised **ConvNeXt** (**$23.41\%$**, $\Delta = +0.1761$, $p < 0.0001$) and recovering over $67\%$ of the gap to the supervised target ceiling with zero target-domain training.

---

## 🛠️ Repository Structure (Phase 1 Baseline Clean)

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
├── .gitignore                       # Clean configuration ignoring experimental outputs
└── README.md                        # Master repository overview
```

---

## 🧪 Verification & Testing

To verify the operational integrity of the Phase 1 dataset foundation and audit suite:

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
