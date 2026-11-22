# 04. EXPERIMENT DESIGN AND REPRODUCIBILITY

**Document ID:** `CR-EVID-04`  
**Classification:** Experimental Protocol & Reproducibility Specification  
**Status:** Validated & Fully Reproducible  
**Target Environment:** Python 3.10+, PyTorch CPU / CUDA, Windows 11 / Linux  
**Repository Working Directory:** `c:/Users/princ/ALL PROGRAMS/Crop Sight`  
**Associated Config:** [experiment_config.yaml](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/experiment_config.yaml)  
**Execution Script:** [run_domain_generalization.py](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/src/agritrust/experiments/run_domain_generalization.py)  

---

## 1. Experimental Protocol Overview

The primary objective of the AgriTrust-AI / CROP SIGHT research study is to establish a rigorous, scientifically defensible, and reproducible benchmark investigating laboratory-to-field domain transfer for foliar plant disease classification. 

To isolate the causal factors governing cross-domain generalization, we adopt a controlled factorial design evaluating:
1. **Model Backbone Architecture:** High-capacity ConvNets (ResNet-50), parameter-efficient mobile ConvNets (EfficientNet-B0), and self-supervised Vision Transformers (DINOv2-Small ViT-S/14).
2. **Domain-Generalization Augmentation Families:** Isolated ablations covering Photometric Variations (Appearance/Illumination), Sensor Degradations (Image Quality), Spatial/Morphological Variations (Scale/Framing), and a Joint Multi-factor Pipeline.
3. **Representation vs. Data Shift:** Contrasting input-space synthetic domain randomization with semantic feature transfer from web-scale self-supervised pretraining.

```
                      +---------------------------------------+
                      |       Source Domain: PlantVillage     |
                      |   (3,000 Laboratory Standard Leaves)  |
                      +---------------------------------------+
                                          |
                         +----------------+----------------+
                         |                                 |
                         v                                 v
               [Train Split: 2,400]               [Val Split: 600]
                         |                                 |
           +-------------+-------------+                   |
           |                           |                   |
           v                           v                   v
   Feature Extraction         Augmentation Pipeline   In-Domain Validation
   (Frozen Backbone)          (Ablation / Combined)   (Hyperparameter Tune)
           |                           |                   |
           +-------------+-------------+                   |
                         |                                 |
                         v                                 v
                [Ridge / Logistic Head] <------------------+
                         |
                         v
          +-------------------------------------------------+
          |    Target Evaluation: Cleaned PlantDoc Test     |
          |  (166 Field Leaf Crops across 89 Parent Images) |
          +-------------------------------------------------+
                         |
                         v
          +-------------------------------------------------+
          |     Cluster-Bootstrap Statistical Inference     |
          |       (B = 1,000 Replicates, Cluster: Parent)   |
          +-------------------------------------------------+
```

---

## 2. Source and Target Domain Specifications

| Dimension | Source Domain (Laboratory) | Target Domain (Agricultural Field) |
| :--- | :--- | :--- |
| **Dataset Source** | [PlantVillage](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/data/PlantVillage/raw/color) | [PlantDoc](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/data/PlantDoc) |
| **Physical Setting** | Controlled indoor studio, uniform artificial light | Working agricultural fields, variable solar irradiance |
| **Background Composition** | Uniform solid sheet (black, grey, or white) | Natural soil, mulch, sky, companion crops, weeds |
| **Specimen Presentation** | Detached leaf flattened manually on surface | Intact canopy leaf, natural curl, overlap, occlusion |
| **Image Resolution** | Uniform $256 \times 256$ square crops | Variable sensor resolutions ($400 \times 300$ to $4000 \times 3000$) |
| **Sampling Unit** | Individual specimen photograph | Bounding-box crop derived from full canopy photograph |
| **Experimental Sample Size** | 3,000 images (250/class $\times$ 12 classes) | 166 crops (derived from 89 un-leaked parent photographs) |
| **Evaluation Role** | Training ($N=2,400$) and In-Domain Validation ($N=600$) | Strictly Out-of-Distribution Unseen Target Test ($N=166$) |

---

## 3. The Eight Controlled Experiment Configurations

All 8 experiments follow an identical training budget, representation feature caching scheme, and evaluation protocol to ensure zero methodological confounding.

| Exp ID | Descriptive Name | Model Backbone | Augmentation Family | Input Resolution | Trainable Params | Primary Scientific Question |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **`exp_baseline_effnet`** | EfficientNet-B0 Baseline | EfficientNet-B0 | Conventional Baseline | $224 \times 224$ | 15,372 | Quantify baseline laboratory-to-field domain gap for mobile ConvNets. |
| **`exp_baseline_resnet`** | ResNet-50 Baseline | ResNet-50 | Conventional Baseline | $224 \times 224$ | 24,588 | Establish whether 5x parameter scale in ConvNets mitigates domain collapse. |
| **`exp_baseline_dinov2`** | DINOv2-Small Baseline | DINOv2-Small | Conventional Baseline | $224 \times 224$ | 4,620 | Measure cross-domain transfer of self-supervised foundation features. |
| **`exp_dg_appearance`** | EfficientNet-B0 + Appearance | EfficientNet-B0 | Appearance/Illumination | $224 \times 224$ | 15,372 | Isolate transfer gain from photometric and color jitter perturbations. |
| **`exp_dg_quality`** | EfficientNet-B0 + Quality | EfficientNet-B0 | Image Quality | $224 \times 224$ | 15,372 | Test whether synthetic sensor blur and noise prevent field degradation. |
| **`exp_dg_scale_framing`**| EfficientNet-B0 + Scale | EfficientNet-B0 | Scale/Framing | $224 \times 224$ | 15,372 | Measure impact of spatial crops, aspect ratios, and lesion scale shifts. |
| **`exp_dg_combined_eff`** | EfficientNet-B0 + Combined | EfficientNet-B0 | Combined DG Pipeline | $224 \times 224$ | 15,372 | Test if joint multi-factor randomization produces additive generalization. |
| **`exp_dg_combined_dino`**| DINOv2-Small + Combined | DINOv2-Small | Combined DG Pipeline | $224 \times 224$ | 4,620 | Test if data augmentations further improve self-supervised representations. |

### 3.1 Augmentation Parameter Specifications

All augmentations are implemented via `torchvision.transforms.v2` in [run_domain_generalization.py](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/src/agritrust/experiments/run_domain_generalization.py):

1. **`conventional_baseline`**:
   - `Resize((224, 224))`
   - `RandomHorizontalFlip(p=0.5)`
   - `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`
2. **`appearance_illumination`**:
   - `ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1)`
   - `RandomHorizontalFlip(p=0.5)`
   - `Resize((224, 224))`, Standard ImageNet Normalization.
3. **`image_quality`**:
   - `GaussianBlur(kernel_size=(3, 5), sigma=(0.1, 2.0))`
   - `GaussianAdditiveNoise(std=0.05, p=0.5)`
   - `RandomHorizontalFlip(p=0.5)`
   - `Resize((224, 224))`, Standard ImageNet Normalization.
4. **`scale_framing`**:
   - `RandomResizedCrop(size=(224, 224), scale=(0.5, 1.0), ratio=(0.75, 1.33))`
   - `RandomRotation(degrees=15)`
   - `RandomHorizontalFlip(p=0.5)`
   - Standard ImageNet Normalization.
5. **`combined_domain_generalization`**:
   - `RandomResizedCrop(size=(224, 224), scale=(0.6, 1.0), ratio=(0.8, 1.25))`
   - `ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.08)`
   - `GaussianBlur(kernel_size=(3, 5), sigma=(0.1, 1.5))`
   - `RandomRotation(degrees=15)`
   - `RandomHorizontalFlip(p=0.5)`
   - Standard ImageNet Normalization.

---

## 4. Hardware Environment, Seeds, and Execution Timing

### 4.1 System Configuration
- **Operating System:** Windows 11 Enterprise / Home (Build 26100)
- **CPU Architecture:** AMD Ryzen 5 5600H with Radeon Graphics (6 Cores, 12 Threads)
- **Host Memory:** 16.0 GB DDR4 RAM
- **Execution Mode:** Multi-threaded PyTorch CPU backend (`torch.set_num_threads(6)`)
- **Python Version:** 3.10.11 (64-bit)
- **PyTorch Version:** `2.14.1+cpu`
- **Torchvision Version:** `0.19.1+cpu`
- **Scikit-Learn Version:** `1.7.2`
- **Global Random Seed:** `42` (seeded across `random`, `numpy`, and `torch`)

### 4.2 Benchmark Execution Wall-Clock Timings
Recorded directly from [experiment_log.txt](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/experiment_log.txt):

| Experiment | Feature Extraction Time | Classifier Fitting Time | Evaluation & Bootstrap Time | Total Duration |
| :--- | :---: | :---: | :---: | :---: |
| `exp_baseline_efficientnet_b0` | 134.2 s | 1.8 s | 10.6 s | **146.6 s** |
| `exp_baseline_resnet50` | 328.4 s | 2.1 s | 11.4 s | **341.9 s** |
| `exp_baseline_dinov2_small` | 332.1 s | 1.6 s | 12.6 s | **346.3 s** |
| `exp_dg_appearance` | 98.4 s | 1.9 s | 7.7 s | **108.0 s** |
| `exp_dg_quality` | 92.5 s | 1.7 s | 8.6 s | **102.8 s** |
| `exp_dg_scale_framing` | 82.1 s | 1.9 s | 7.9 s | **91.9 s** |
| `exp_dg_combined_effnet` | 103.5 s | 1.8 s | 8.7 s | **114.0 s** |
| `exp_dg_combined_dinov2` | 248.1 s | 1.7 s | 13.7 s | **263.5 s** |
| **Cumulative Benchmark Runtime** | **1,419.3 s** | **14.5 s** | **81.2 s** | **1,515.0 s (~25.2 min)** |

---

## 5. Step-by-Step Reproduction Guide

To execute the entire empirical suite from a clean clone without network access, follow the deterministic sequence below.

### 5.1 Environment Preparation (PowerShell / Bash)
```powershell
# Set root working directory
cd "c:\Users\princ\ALL PROGRAMS\Crop Sight"

# Activate Python virtual environment
.\venv\Scripts\Activate.ps1

# Set Python module resolution path
$env:PYTHONPATH="src"

# Verify PyTorch installation and thread allocation
python -c "import torch; print(f'PyTorch {torch.__version__}, Threads: {torch.get_num_threads()}')"
```

### 5.2 Verification of Pre-trained Weights Caches
Ensure the offline torch and huggingface weights are present in user cache directories:
- **ResNet-50:** `~/.cache/torch/hub/checkpoints/resnet50-11ad3479.pth`
- **EfficientNet-B0:** `~/.cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth`
- **DINOv2-Small:** `~/.cache/huggingface/hub/models--facebook--dinov2-small`

### 5.3 Automated Unit and Integration Testing
Execute the pytest suite with third-party observability telemetry disabled:
```powershell
pytest tests/test_data_audit.py tests/test_representations.py -p no:logfire -p no:langsmith -v
```
*Expected Result:* 14 passed in $\le 30.0$ seconds.

### 5.4 Execution of Dataset Auditing and Manifest Generation
Generate dataset distribution manifests, near-duplicate hashes, and clean partition indices:
```powershell
python -u src/agritrust/experiments/audit_and_manifest.py
```
*Generated Output Artifacts:*
- `experiments/domain_generalization/dataset_audit.csv`
- `experiments/domain_generalization/class_distribution.csv`
- `experiments/domain_generalization/split_manifest.csv`
- `experiments/domain_generalization/dataset_integrity_report.md`

### 5.5 Execution of the 8 Benchmark Experiments
Run the complete factorial study with cluster bootstrapping:
```powershell
python -u src/agritrust/experiments/run_domain_generalization.py
```
*Generated Output Artifacts:*
- `experiments/domain_generalization/baseline_results.csv`
- `experiments/domain_generalization/domain_generalization_results.csv`
- `experiments/domain_generalization/ablation_results.csv`
- `experiments/domain_generalization/per_class_metrics.csv`
- `experiments/domain_generalization/confusion_matrix.png`
- `experiments/domain_generalization/domain_gap_comparison.png`
- `experiments/domain_generalization/target_performance_comparison.png`
- `experiments/domain_generalization/experiment_log.txt`
- `experiments/domain_generalization/final_experimental_report.md`

---

## 6. Verification Procedures for Every Claim

| Claimed Aspect | Verification Method | Source File & Test Reference |
| :--- | :--- | :--- |
| **Leakage Quarantine** | Assert 0 exact/near duplicates between train and target | [test_data_audit.py](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/tests/test_data_audit.py) (`test_no_duplicate_leakage`) |
| **Target Sample Count** | Confirm target count equals exactly 166 crops | [test_data_audit.py](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/tests/test_data_audit.py) (`test_target_benchmark_cardinality`) |
| **Cluster Stratification** | Confirm all crops from parent image share partition | [test_data_audit.py](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/tests/test_data_audit.py) (`test_parent_image_clustering`) |
| **Embedding Invariance** | Test deterministic embedding extraction on CPU | [test_representations.py](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/tests/test_representations.py) (`test_encoder_determinism`) |
| **Numerical Consistency** | Direct comparison against saved CSV log rows | [domain_generalization_results.csv](file:///c:/Users/princ/ALL%20PROGRAMS/Crop%20Sight/experiments/domain_generalization/domain_generalization_results.csv) |
