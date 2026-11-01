# AgriTrust-AI
## An Explainable, Uncertainty-Aware, Domain-Adaptive Crop Disease Detection Research Project

> **Project status:** Dataset acquisition completed; dataset auditing and label harmonization are in progress.  
> **Current workspace shown in VS Code:** `CROP SIGHT`  
> **Research/project name:** `AgriTrust-AI`  
> **Primary scope:** Multi-crop plant disease image classification under real-world domain shift.

---

## 1. Executive summary

AgriTrust-AI is a research-oriented crop disease detection system. The project investigates whether a deep-learning model trained on controlled plant-leaf images can remain reliable when it encounters images captured in natural agricultural environments.

Many plant disease classifiers report strong results on curated datasets, but their performance can fall when image conditions change. Field photographs may contain cluttered backgrounds, variable lighting, occlusion, different camera distances, multiple leaves, and visual differences not represented in laboratory-style images.

Our project therefore goes beyond building a conventional image classifier. We aim to investigate a pipeline that combines:

1. **Multi-crop disease classification** for supported crop/disease categories.
2. **Domain adaptation** to reduce the gap between controlled source images and real-world target images.
3. **Uncertainty and out-of-distribution (OOD) assessment** so the system can identify predictions it should not confidently present.
4. **Visual explanations** such as Grad-CAM to show image regions that influenced a prediction.
5. **A reliability-aware decision workflow** that can request a better photograph or recommend expert review when evidence is insufficient.
6. **Evidence-based agricultural information** for supported diseases, sourced from credible agricultural authorities and clearly separated from model predictions.

The project will be evaluated experimentally. No improvement, novelty, clinical/agronomic correctness, or patentability is assumed in advance.

## 2. Problem statement

Plant disease identification from images is challenging outside controlled environments. A model trained on clean, centered leaf images may learn background, lighting, camera, or dataset-specific cues instead of disease symptoms. This can lead to unreliable predictions when deployed in the field.

**Research problem:** How can a multi-crop plant disease recognition system improve its reliability and generalization when evaluated on real-world plant images that differ from its training data?

### Research question

Can an uncertainty-aware, explainability-informed domain-adaptation workflow improve the reliability of multi-crop disease classification under a laboratory-to-field domain shift compared with a source-only baseline?

### Research hypothesis

A carefully evaluated domain-adaptation approach, combined with calibration/OOD checks and explanation-based quality signals, may improve field-domain performance and help identify unreliable predictions. This is a hypothesis to test, not a result already established.

## 3. Intended final system

The intended prototype will accept a plant image and produce a structured result containing:

- predicted crop/disease class, when within the supported label set;
- confidence or calibrated confidence information;
- uncertainty/OOD status;
- a Grad-CAM visual explanation;
- a reliability status such as `supported`, `low confidence`, `unfamiliar input`, or `retake/review recommended`;
- carefully curated educational/management information for supported diseases, with source references.

The system must not present a model prediction as a confirmed diagnosis. It must not prescribe pesticide dosage or chemical treatment. If the image is unfamiliar, poor quality, ambiguous, or unsupported, the system should communicate that limitation and recommend a clearer image or qualified local agricultural expert.

### Expected user workflow

1. User uploads a leaf/plant photograph.
2. Input validation checks file type, dimensions, readability, and basic image quality.
3. The model predicts among supported classes.
4. Calibration and OOD logic assess whether the input is sufficiently similar to known training data.
5. Grad-CAM provides a visual explanation.
6. Reliability logic determines whether to show a tentative result, request a retake, or recommend expert review.
7. If a supported disease is identified, the application displays reviewed educational information with sources.

## 4. Current project workspace and dataset structure

The VS Code screenshot shows this current structure:

```text
CROP SIGHT/
├── data/
│   ├── PlantDoc/
│   │   ├── train/
│   │   ├── test/
│   │   └── dataset_dict.json
│   │
│   └── PlantVillage/
│       └── raw/
│           ├── color/
│           ├── grayscale/
│           └── segmented/
│
├── init.ipynb
├── init2.ipynb
├── plantvillage_class_distribution.csv
└── plantvillage_plantdoc_mapping.csv
```

This is the structure visible at the time this README was prepared. The actual contents of `train/`, `test/`, and `dataset_dict.json` should be inspected by the dataset-audit scripts before assumptions are made.

The project name is AgriTrust-AI; `CROP SIGHT` is the workspace folder name currently visible in the screenshot. The team may decide later whether to rename the workspace or retain it.

## 5. Datasets acquired

### 5.1 PlantVillage — source-domain dataset

- Source repository/dataset: [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset)
- Local path currently used: `data/PlantVillage/raw/color/`
- Audited classes: **38**
- Audited crops: **14**
- Audited images: **54,305**
- Intended role: source-domain training and controlled baseline experiments.

The class folders use names such as:

```text
Apple___Apple_scab
Apple___healthy
Corn_(maize)___Common_rust_
Potato___Early_blight
Tomato___Late_blight
Tomato___healthy
```

The current audit found a one-image difference from the commonly cited 54,306-image PlantVillage total. This should be checked for unreadable, missing, unsupported, or otherwise excluded files. Do not silently modify the reported count.

PlantVillage is imbalanced. Tomato has 18,160 images in the current audit, while some classes have fewer than 400 images. Training and evaluation should therefore report macro-F1, balanced accuracy, per-class support, and confusion matrices, not accuracy alone.

**Important label-coverage limitation:** some crops have only healthy labels in this extracted subset (Blueberry, Raspberry, Soybean), while Orange and Squash have only disease labels. Therefore, do not claim that all 14 crops support a healthy-versus-diseased evaluation. A fair binary healthy/disease evaluation should be restricted to crops with both types of examples and verified labels.

### 5.2 PlantDoc — target/field-domain dataset

- Hugging Face dataset loaded with: `load_dataset("agyaatcoder/PlantDoc")`
- Saved locally with Hugging Face `save_to_disk` (as indicated by the current `train/`, `test/`, and `dataset_dict.json` structure).
- Reported splits:
  - Train: **2,342 images**
  - Test: **236 images**
  - Total: **2,578 images**
- Feature structure observed in the loaded dataset:

```python
{
    "image_id": Value("int64"),
    "image": Image(mode=None, decode=True),
    "width": Value("int64"),
    "height": Value("int64"),
    "objects": {
        "id": List(Value("int64")),
        "area": List(Value("int64")),
        "bbox": List(List(Value("float32"))),
        "category": List(Value("string"))
    }
}
```

- Intended role: real-world target-domain data for domain-shift evaluation and, where methodologically justified, domain adaptation.
- The annotations are object-detection style: each image may contain multiple objects, bounding boxes, and category strings.

The current category audit found **29 unique category strings**. The counts previously printed by the notebook were:

| PlantDoc category | Annotated objects | Images containing category |
|---|---:|---:|
| Blueberry leaf | 849 | 117 |
| Tomato leaf yellow virus | 829 | 76 |
| Peach leaf | 620 | 112 |
| Raspberry leaf | 556 | 119 |
| Strawberry leaf | 492 | 96 |
| Tomato Septoria leaf spot | 436 | 151 |
| Tomato leaf | 396 | 72 |
| Corn leaf blight | 370 | 192 |
| Potato leaf early blight | 327 | 119 |
| Bell_pepper leaf | 323 | 61 |
| Tomato mold leaf | 293 | 91 |
| Tomato leaf bacterial spot | 280 | 113 |
| Soyabean leaf | 266 | 65 |
| Bell_pepper leaf spot | 264 | 71 |
| Tomato leaf mosaic virus | 261 | 55 |
| Squash Powdery mildew leaf | 254 | 130 |
| Potato leaf late blight | 250 | 106 |
| Apple leaf | 247 | 91 |
| Cherry leaf | 240 | 57 |
| Tomato leaf late blight | 221 | 112 |
| grape leaf | 220 | 69 |
| Tomato Early blight leaf | 214 | 90 |
| Apple rust leaf | 179 | 89 |
| Apple Scab Leaf | 171 | 93 |
| grape leaf black rot | 133 | 64 |
| Corn rust leaf | 127 | 116 |
| Corn Gray leaf spot | 79 | 68 |
| Potato leaf | 11 | 3 |
| Tomato two spotted spider mites leaf | 2 | 2 |

**Interpretation warning:** “annotated objects” and “images containing category” are different statistics. One image may contain several objects. The table is based on the category-audit output and must be regenerated from the saved dataset for reproducibility.

Some PlantDoc categories appear to be disease labels; others appear to be generic leaf/object labels. A generic label such as `Tomato leaf` must not automatically be treated as `Tomato healthy`. Confirm label semantics from dataset documentation and representative images before mapping.

### 5.3 Candidate cross-dataset label matches

The following are initial semantic candidates only. They are **not approved ground-truth mappings** until the team checks label definitions and image examples.

| PlantVillage class | Candidate PlantDoc category |
|---|---|
| Apple___Apple_scab | Apple Scab Leaf |
| Apple___Cedar_apple_rust | Apple rust leaf |
| Corn_(maize)___Common_rust_ | Corn rust leaf |
| Corn_(maize)___Northern_Leaf_Blight | Corn leaf blight |
| Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | Corn Gray leaf spot |
| Potato___Early_blight | Potato leaf early blight |
| Potato___Late_blight | Potato leaf late blight |
| Tomato___Early_blight | Tomato Early blight leaf |
| Tomato___Late_blight | Tomato leaf late blight |
| Tomato___Bacterial_spot | Tomato leaf bacterial spot |
| Tomato___Septoria_leaf_spot | Tomato Septoria leaf spot |
| Tomato___Tomato_mosaic_virus | Tomato leaf mosaic virus |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | Tomato leaf yellow virus |
| Tomato___Leaf_Mold | Tomato mold leaf |
| Tomato___Spider_mites Two-spotted_spider_mite | Tomato two spotted spider mites leaf |
| Squash___Powdery_mildew | Squash Powdery mildew leaf |
| Grape___Black_rot | grape leaf black rot |
| Pepper,_bell___Bacterial_spot | Bell_pepper leaf spot |

The candidate table is not proof that the categories are equivalent. In particular, naming differences, annotation granularity, and visual ambiguity must be investigated. The mapping CSV in the workspace should be treated as provisional until each mapping has a documented decision and evidence.

### 5.4 Dataset governance and reproducibility

Before model training:

- record dataset source URLs, download date, license, version/commit where available, and any terms of use;
- preserve original dataset directories; do not edit or overwrite source images;
- create derived data and manifests separately;
- record file paths relative to the project root, labels, split, dimensions, file size, and checksums;
- check unreadable files, duplicate hashes, and possible near-duplicates;
- ensure no source image or near-duplicate leaks across train/validation/test;
- keep PlantDoc's supplied test split locked until final evaluation;
- document any exclusions and never silently discard records;
- follow the licenses and attribution requirements of both datasets.

## 6. Research objectives

1. Establish a reproducible multi-crop image dataset audit.
2. Establish a defensible shared label set across PlantVillage and PlantDoc.
3. Train a source-only baseline on PlantVillage.
4. Measure performance on held-out PlantVillage data and the untouched PlantDoc test split for shared classes.
5. Quantify the laboratory-to-field domain gap.
6. Evaluate a small number of domain-adaptation methods.
7. Measure confidence calibration and OOD detection.
8. Evaluate Grad-CAM explanations and their limitations.
9. Test a reliability-aware workflow that can abstain, request a retake, or recommend expert review.
10. Build a working prototype and report limitations honestly.

## 7. Proposed experimental plan

The team should start with a simple, reproducible baseline and add complexity only when the baseline and data are sound.

### Stage A — Dataset and label audit

- inspect dataset structure and metadata;
- count images and annotations by split and category;
- verify image readability and dimensions;
- inspect representative examples per category;
- produce a human-reviewed cross-dataset mapping;
- check exact duplicates and likely near-duplicates;
- freeze a versioned shared-class manifest.

### Stage B — Source-only baseline

Candidate initial model: EfficientNet-B0, with ResNet-50 as an optional secondary baseline if time and compute permit.

- use only approved shared labels for cross-domain comparison;
- create group-aware validation splits where source identifiers permit;
- apply standard, documented image preprocessing and augmentation;
- address imbalance with class weights or balanced sampling only after inspecting the distribution;
- record seeds, hyperparameters, software versions, and checkpoints.

### Stage C — Domain-shift evaluation and adaptation

1. Train on PlantVillage training data.
2. Evaluate on a PlantVillage validation/test partition.
3. Evaluate on PlantDoc's untouched test split for approved shared categories.
4. Report the source-to-target performance gap.
5. Try a limited adaptation method, such as CORAL, only after the baseline is reproducible.
6. If using PlantDoc training images without labels, document the method as unsupervised domain adaptation and ensure the test labels are never used for adaptation or tuning.

A small dataset does not justify trying many methods indiscriminately. Choose a method based on the baseline results and available compute.

### Stage D — Reliability and explanations

- calibration: temperature scaling as a first method;
- uncertainty: evaluate a suitable approach such as calibrated probabilities or conformal prediction;
- OOD: investigate an energy-score baseline if appropriate;
- explanations: Grad-CAM;
- reliability workflow: test whether low confidence, OOD status, or poor image quality should trigger abstention or a retake/review message.

Grad-CAM is a visualization, not proof that the model reasons correctly. Any explanation-based gate must be validated and ablated before being claimed as a contribution.

### Stage E — Prototype

A feasible prototype may use:

- Python and PyTorch for modelling;
- FastAPI for inference APIs;
- Streamlit for a fast research demo, or React for a more complete interface;
- a lightweight database only if feedback/history persistence is needed;
- MLflow or structured experiment logs for reproducibility.

Do not build a large production platform before the research pipeline works.

## 8. Evaluation metrics

### Classification

- accuracy;
- macro-F1;
- balanced accuracy;
- per-class precision, recall, F1, and support;
- confusion matrix.

### Calibration and uncertainty

- Expected Calibration Error (ECE);
- Brier score;
- Negative Log-Likelihood (NLL);
- risk-coverage curve and area under the risk-coverage curve, where suitable.

### OOD detection

- AUROC;
- AUPR;
- FPR at a stated TPR, such as FPR95, where sample size permits.

### Domain adaptation

- source-domain score;
- target-domain score before adaptation;
- target-domain score after adaptation;
- absolute and relative change;
- repeated-seed results and uncertainty intervals where feasible.

Because PlantDoc's supplied test split contains only 236 images, per-class support may be small. Avoid broad claims based on one overall score. Report confidence intervals and limitations.

## 9. Potential research contribution

The project’s potential contribution is not simply “using CNNs for plant disease classification.” That area is well explored.

The proposed contribution to investigate is a **reliability-aware, domain-adaptive crop disease recognition workflow** that combines:

- cross-domain evaluation;
- uncertainty/OOD assessment;
- visual explanation checks;
- abstention or retake/expert-review decisions.

A possible experimental question is whether adding reliability checks reduces the rate of confidently wrong predictions, even if it increases the number of cases sent for review.

This must be tested against clear baselines and ablations. Do not claim novelty until a literature and prior-art review supports it.

## 10. Scope boundaries

### Included in the initial project

- supported crop/disease image classification;
- source-to-target domain-shift evaluation;
- a limited domain-adaptation experiment;
- uncertainty and OOD assessment;
- Grad-CAM visualizations;
- reliability-aware abstention/retake/review workflow;
- sourced educational disease information;
- research report and demonstrable prototype.

### Explicitly out of scope for the first version

- pest detection beyond labels actually supported by the datasets;
- outbreak forecasting;
- satellite/GIS monitoring;
- IoT sensor hardware;
- automatic pesticide dosage or chemical prescriptions;
- claims of field-ready agronomic diagnosis;
- claims of patentability without a formal prior-art and legal assessment.

## 11. Team roles

For a team of three (adjust if the actual team has two members):

| Workstream | Main responsibilities |
|---|---|
| Member 1 — Data and baseline | Dataset audit, class mapping, splits, baseline model, training logs |
| Member 2 — Research methods | Domain adaptation, calibration, OOD, Grad-CAM, ablation and metrics |
| Member 3 — Application and integration | API/UI, inference workflow, result presentation, testing, documentation |

All members should review the label mapping and experimental protocol. The guide should be able to inspect the data provenance, methods, metrics, and limitations.

## 12. Suggested 10–12 week execution plan

| Period | Milestone | Deliverable |
|---|---|---|
| Weeks 1–2 | Data audit and label mapping | Audit reports, approved shared-class manifest |
| Weeks 3–4 | Baseline model | Reproducible training and evaluation |
| Weeks 5–6 | Domain-shift analysis and adaptation | Before/after adaptation comparison |
| Weeks 7–8 | Calibration, OOD and explanations | Reliability evaluation and visual examples |
| Weeks 6–9 (parallel) | Prototype development | Upload-to-result research demo |
| Weeks 9–10 | Integration and ablation | Complete experiment table and demo |
| Weeks 11–12 | Report and presentation | Paper-style report, presentation, final repository |

This is a planning estimate, not a guarantee. The team should reduce method breadth rather than compromise data quality.

## 13. Immediate next milestone: controlled dataset-audit phase

**Current phase:** Phase 1 — reproducible dataset audit, label harmonization, and integrity checks.

The phase is complete only when the repository contains:

- a script that can reproduce the PlantVillage and PlantDoc audits;
- a machine-readable class-distribution report;
- an annotation/category report for PlantDoc;
- a provisional mapping with explicit `approved`, `rejected`, or `needs_review` status;
- duplicate and unreadable-file reports;
- a shared-class manifest created only from approved mappings;
- a human-readable audit report;
- tests for the audit and mapping logic;
- documentation of assumptions and limitations.

No model training should begin until the shared label set and split protocol are reviewed by the team.

## 14. Repository roadmap

The following is the proposed code structure. It is not a claim that all these files already exist.

```text
AgriTrust-AI/
├── data/
│   ├── PlantVillage/                 # Original source data; do not modify
│   ├── PlantDoc/                     # Original target data; do not modify
│   └── processed/                    # Generated manifests/derived metadata
├── configs/
│   ├── dataset.yaml
│   └── experiment.yaml
├── src/
│   └── agritrust/
│       ├── data/
│       │   ├── audit_plantvillage.py
│       │   ├── audit_plantdoc.py
│       │   ├── build_label_mapping.py
│       │   ├── check_duplicates.py
│       │   └── build_manifest.py
│       ├── models/
│       ├── adaptation/
│       ├── uncertainty/
│       ├── explainability/
│       └── evaluation/
├── reports/
│   └── data_audit/
├── tests/
├── notebooks/
├── app/
├── experiments/
├── requirements.txt
├── README.md
└── .gitignore
```

Do not commit large raw datasets, credentials, private user data, or generated model checkpoints unless the team has explicitly decided how to store them. Use `.gitignore` and document download instructions.

## 15. Risks and mitigation

| Risk | Mitigation |
|---|---|
| PlantDoc label semantics differ from PlantVillage | Human-reviewed mapping and evidence log |
| Small target test set | Per-class support, intervals, cautious conclusions |
| Class imbalance | Macro metrics; carefully selected weighting/sampling |
| Duplicate or near-duplicate images | Hash checks and source-aware splits |
| Domain adaptation overfits target test | Keep target test locked |
| Model learns backgrounds | Augmentation, explanation inspection, controlled ablations |
| Unsupported crop/disease input | OOD/abstention and explicit unsupported status |
| Misleading agricultural advice | Curated authoritative sources and expert review |
| Excessive project scope | Disease classification first; defer forecasting, IoT and pest modules |

## 16. Research integrity and safety

- Never fabricate dataset counts, model results, citations, expert approvals, or field validation.
- Keep raw data unchanged and preserve dataset licenses and attribution.
- Record all preprocessing, exclusions, random seeds, and experiment configurations.
- Keep the PlantDoc test split isolated from training and tuning.
- Distinguish object counts from image counts.
- Distinguish a leaf/object annotation from a healthy-disease diagnosis.
- Present predictions as model outputs, not confirmed diagnoses.
- Do not provide pesticide dosage or chemical application instructions.
- Human feedback must not be used as ground truth for retraining until verified by a qualified reviewer.
- Conduct a literature and patent prior-art review before claiming novelty or discussing patentability. Patentability is a legal determination, not a project-team assumption.

## 17. Initial references and dataset links

1. **PlantVillage dataset repository:** https://github.com/spMohanty/PlantVillage-Dataset
2. **PlantVillage dataset paper:** Mohanty, S. P., Hughes, D. P., and Salathé, M. (2016). *Using Deep Learning for Image-Based Plant Disease Detection.* Frontiers in Plant Science. https://doi.org/10.3389/fpls.2016.01419
3. **PlantDoc dataset repository (original cropped classification dataset):** https://github.com/pratikkayal/PlantDoc-Dataset
4. **PlantDoc object-detection dataset:** https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset
5. **PlantDoc paper:** Singh, D. et al. (2020). *PlantDoc: A Dataset for Visual Plant Disease Detection.* https://doi.org/10.1145/3371158.3371196
6. **PlantDoc Hugging Face dataset used in the current workspace:** https://huggingface.co/datasets/agyaatcoder/PlantDoc

Check each source's current license and terms before redistribution or publication. The original PlantDoc repository README states CC BY 4.0; verify the exact license of the Hugging Face dataset and any repackaged annotations independently.

## 18. What success looks like

At the end of the project, the team should be able to demonstrate:

1. A reproducible, documented dataset pipeline.
2. A defensible shared label set and leakage-aware evaluation protocol.
3. A working multi-crop disease classifier for the classes genuinely supported by the data.
4. A measured source-to-field performance gap.
5. A controlled comparison showing whether the selected adaptation method helps.
6. Calibration/OOD results that explain when the model should abstain.
7. Grad-CAM examples with limitations clearly stated.
8. A functional research prototype that communicates uncertainty responsibly.
9. A paper-style report with baselines, ablations, metrics, limitations, and references.
10. A clear demonstration to the project guide and teammates of what was built, how it was evaluated, and what evidence supports the conclusions.

**The project is progressing in the right direction because both datasets have been acquired, their structures and counts have been inspected, and the team has identified the key research challenge: reliable generalization from controlled images to field images.** The next proof of progress is a reproducible audit and verified label mapping—not a high training accuracy number.
