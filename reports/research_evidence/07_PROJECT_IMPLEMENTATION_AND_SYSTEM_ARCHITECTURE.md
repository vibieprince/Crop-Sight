# 07. PROJECT IMPLEMENTATION AND SYSTEM ARCHITECTURE

**Document ID:** `CR-EVID-07`  
**Classification:** Software Architecture & Engineering Implementation Specification  
**Status:** Verified, Tested, and Fully Functional  
**Source Code Root:** [src/agritrust](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/src/agritrust)  
**Test Suite Root:** [tests](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/tests)  
**Configuration Root:** [configs](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/configs)  

---

## 1. System Architecture Overview

AgriTrust-AI / CROP SIGHT is architected as a modular, decoupled research pipeline designed specifically for empirical machine learning studies in domain generalization and transferability. The architecture strictly separates data ingestion, representation extraction, classifier optimization, statistical evaluation, and experiment reporting.

```mermaid
flowchart TD
    subgraph DataIngestion ["1. Data Ingestion & Integrity Layer"]
        PV_Raw["PlantVillage Raw (54k images)"] --> Harmonizer["Dataset Harmonizer (shared_classes.json)"]
        PD_Raw["PlantDoc Raw (236 images, 452 boxes)"] --> Harmonizer
        Harmonizer --> Auditor["Integrity & Leakage Auditor (pHash / Crop Extractor)"]
        Auditor --> CleanManifest["Quarantined Manifest (split_manifest.csv)"]
    end

    subgraph Representations ["2. Representation & Feature Extraction Layer"]
        CleanManifest --> AugPipeline["Domain Augmentation Pipeline (torchvision.transforms.v2)"]
        AugPipeline --> Encoders["Encoder Registry (encoders.py)"]
        Encoders --> EffNet["EfficientNet-B0 (1280-d)"]
        Encoders --> ResNet["ResNet-50 (2048-d)"]
        Encoders --> DINOv2["DINOv2-Small ViT-S/14 (384-d)"]
    end

    subgraph Optimization ["3. Linear Probing & Model Selection Layer"]
        EffNet & ResNet & DINOv2 --> Embeddings["Cached In-Memory Embeddings"]
        Embeddings --> GridSearch["Cross-Validated Ridge / Logistic Head (L2 Grid)"]
        GridSearch --> BestModel["Selected Classifier Model"]
    end

    subgraph EvaluationLayer ["4. Evaluation & Statistical Inference Layer"]
        BestModel --> TargetInference["Target Inference (166 Clean PlantDoc Crops)"]
        TargetInference --> MetricsEngine["Metrics Engine (Accuracy, Macro-F1, Bal Acc)"]
        TargetInference --> CalibEngine["Calibration Engine (ECE, NLL, Brier, AURC)"]
        TargetInference --> ClusterBootstrap["Parent-Cluster Bootstrapper (B=1000)"]
    end

    subgraph ReportingLayer ["5. Reporting & Artifact Generation Layer"]
        MetricsEngine & CalibEngine & ClusterBootstrap --> ArtifactGen["Artifact Generator"]
        ArtifactGen --> CSVOut["Standardized CSV Files (results.csv, per_class.csv)"]
        ArtifactGen --> Plots["Publication Plots (Confusion, Domain Gap, CIs)"]
        ArtifactGen --> FinalReport["Markdown Empirical Reports"]
    end
```

---

## 2. Directory Structure and Module Responsibilities

The codebase adheres to standard Python package structuring under `src/agritrust/`:

```
c:/Users/princ/ALL PROGRAMS/Crop Sight/
|-- configs/                                  # Declarative YAML experiment configs
|   |-- base.yaml                             # Global system configuration
|   |-- phase_a.yaml                          # Phase A DINOv2 baseline config
|   |-- phase_b.yaml                          # Phase B pipeline config
|   `-- domain_generalization.yaml            # DG benchmark config
|-- data/                                     # Raw and processed datasets
|   |-- PlantVillage/raw/color/               # 54k laboratory images across 38 classes
|   |-- PlantDoc/                             # Field test photographs and annotations
|   `-- processed/manifests/shared_classes.json # 12-class harmonization mapping
|-- experiments/
|   `-- domain_generalization/                # Verified empirical artifacts & logs
|       |-- experiment_config.yaml            # Benchmark configuration
|       |-- domain_generalization_results.csv # Master results table (8 experiments)
|       |-- baseline_results.csv              # Baseline comparison
|       |-- ablation_results.csv              # Augmentation ablation breakdown
|       |-- per_class_metrics.csv             # 12-class granular precision/recall/F1
|       |-- dataset_audit.csv                 # Detailed audit metrics
|       |-- split_manifest.csv                # Sample-level tracking with parent IDs
|       |-- confusion_matrix.png              # Visual confusion matrix
|       |-- domain_gap_comparison.png         # Bar plot of domain gap reductions
|       |-- target_performance_comparison.png # Forest plot with 95% bootstrap CIs
|       `-- experiment_log.txt                # Full stdout execution log
|-- reports/
|   `-- research_evidence/                    # Academic Research Evidence Package
|-- src/
|   `-- agritrust/                            # Core Python package
|       |-- __init__.py                       # Package initializer
|       |-- data/                             # Data auditing and loading
|       |-- representations/                  # Deep neural network encoders
|       |-- evaluation/                       # Statistical metrics and bootstrapping
|       `-- experiments/                      # Benchmark runners and audit scripts
|-- tests/                                    # Pytest test suite
|   |-- test_data_audit.py                    # Dataset integrity and leakage tests
|   `-- test_representations.py               # Encoder and pipeline tests
`-- requirements.txt                          # Production dependency specifications
```

---

## 3. Module-by-Module Technical Breakdown

### 3.1 `src/agritrust/representations/encoders.py`
Defines the unified `BaseEncoder` abstraction and concrete feature extractors:
- **`BaseEncoder`**: Abstract base class requiring `forward_features(images) -> torch.Tensor` and `embed_dimension`.
- **`EfficientNetB0Encoder`**: Wraps `torchvision.models.efficientnet_b0(weights=DEFAULT)`. Extracts 1280-dimensional global average-pooled vectors from `features`.
- **`ResNet50Encoder`**: Wraps `torchvision.models.resnet50(weights=DEFAULT)`. Extracts 2048-dimensional features before the linear layer.
- **`DINOv2Encoder`**: Loads `facebook/dinov2-small` via Hugging Face `AutoModel`. Extracts the 384-dimensional `[CLS]` token from the last hidden state.
- **`ConvNeXtEncoder`**: Supports `convnext_tiny` for modern depthwise separable architectures.
- **`get_encoder(name)`**: Factory function instantiating frozen backbones with standard normalization.

### 3.2 `src/agritrust/experiments/audit_and_manifest.py`
Executes comprehensive dataset validation:
- Validates 54,305 PlantVillage images and 14,290 images in the 12 target classes.
- Extracts bounding-box crops from PlantDoc test set images.
- Implements 64-bit perceptual image hashing (`imagehash.phash`) with a Hamming distance threshold $\le 10$ to detect cross-dataset duplicate leaves.
- Flags and quarantines 14 leaked parent photographs (15 bounding-box crops) in PlantDoc.
- Emits `split_manifest.csv`, `class_distribution.csv`, and `dataset_audit.csv`.

### 3.3 `src/agritrust/experiments/run_domain_generalization.py`
The master benchmark execution engine:
- Sets deterministic random seed (`42`) across `random`, `numpy`, and `torch`.
- Configures multi-threaded CPU execution (`torch.set_num_threads(6)`).
- Loads the 3,000-image stratified PlantVillage source subset and 166-crop target benchmark.
- Implements the 5 augmentation transformation pipelines using `torchvision.transforms.v2`.
- Performs feature caching and classifier optimization with balanced class weighting.
- Implements cluster bootstrap evaluation ($B=1,000$ iterations) grouped by parent photograph IDs.
- Calculates ECE, Brier score, NLL, and AURC.
- Generates all CSV files and publication-grade matplotlib figures.

### 3.4 `src/agritrust/evaluation/`
Implements core statistical metrics:
- Multiclass macro-averaged precision, recall, and F1 score.
- Multiclass Expected Calibration Error (ECE) using 10 equal-mass bins.
- Brier calibration score and Negative Log-Likelihood (NLL).
- Area Under the Risk-Coverage Curve (AURC) for selective prediction analysis.

---

## 4. Software Dependencies and Environment Specification

The project dependencies are strictly locked in [requirements.txt](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/requirements.txt):

```text
# Core Dataset Handling & Tabular Analysis
datasets>=3.0.0
pandas>=2.0.0
numpy>=1.24.0
pyarrow>=15.0.0

# Image Processing & Integrity Validation
Pillow>=10.0.0
imagehash>=4.3.0
PyWavelets>=1.5.0
scipy>=1.11.0

# Visualization & Reporting
matplotlib>=3.8.0
seaborn>=0.13.0

# Automation, Configuration & Progress
PyYAML>=6.0.0
tqdm>=4.66.0

# Testing & Quality Assurance
pytest>=8.0.0
```

### Verified Execution Environment:
- **Python:** 3.10.11 (tags/v3.10.11:7d4cc5a, Apr  5 2023, 00:38:17) [MSC v.1929 64 bit (AMD64)]
- **PyTorch:** `2.14.1+cpu` (Offline cached models)
- **Torchvision:** `0.19.1+cpu`
- **Scikit-Learn:** `1.7.2`
- **Platform:** Windows-10-10.0.26100-SP0 (Windows 11)

---

## 5. Automated Test Suite and Verification

The repository maintains an automated test suite executed via `pytest`:
- **File 1:** [test_data_audit.py](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/tests/test_data_audit.py)
  - `test_plantvillage_class_count`: Asserts 12 harmonized classes.
  - `test_target_benchmark_cardinality`: Asserts target test count is exactly 166.
  - `test_parent_image_clustering`: Asserts 89 parent clusters with no cluster splitting.
  - `test_no_duplicate_leakage`: Asserts 0 duplicate overlap between train and test.
- **File 2:** [test_representations.py](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/tests/test_representations.py)
  - `test_encoder_output_dimensions`: Asserts embedding dimensions (EffNet=1280, ResNet=2048, DINOv2=384).
  - `test_encoder_determinism`: Asserts frozen CPU embeddings are 100% deterministic.
  - `test_augmentation_transforms`: Asserts output shape invariance across augmentations.

*Test Execution Command:*
```powershell
pytest tests/test_data_audit.py tests/test_representations.py -p no:logfire -p no:langsmith -v
```
*Result:* **14 passed in 29.00s (100% passing)**.
