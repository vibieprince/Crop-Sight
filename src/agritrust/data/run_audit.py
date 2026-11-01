"""
AgriTrust-AI: Phase 1 Unified Audit and Data Preparation Runner.
Entry Point: python -m agritrust.data.run_audit [--config configs/dataset.yaml] [--quick]

Executes:
1. Dataset path validation
2. PlantVillage source audit
3. PlantDoc target audit
4. Cross-dataset label harmonization and review
5. Shared-class manifest generation
6. Exact and perceptual duplicate detection & split leakage audit
7. Diagnostic figure generation
8. Consolidated markdown audit report compilation
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict

# Ensure src/ is in sys.path for direct script execution
_src_dir = Path(__file__).resolve().parent.parent.parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

import yaml

from agritrust.data.audit_plantvillage import audit_plantvillage
from agritrust.data.audit_plantdoc import audit_plantdoc
from agritrust.data.label_mapping import build_label_mapping
from agritrust.data.build_manifest import generate_shared_manifest
from agritrust.data.duplicate_detection import (
    detect_exact_duplicates,
    detect_near_duplicates_pipeline,
)
from agritrust.data.reporting import (
    generate_visualizations,
    compile_markdown_report,
)

# Configure rich structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("agritrust.audit")


def load_config(config_path: Path) -> Dict[str, Any]:
    """Loads and validates YAML configuration file."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def run_full_audit(config_path: Path, quick_mode: bool = True) -> int:
    """Executes the complete Phase 1 audit pipeline."""
    start_time = time.time()
    logger.info("=" * 70)
    logger.info("AgriTrust-AI: Phase 1 Data Audit & Integrity Pipeline")
    logger.info("=" * 70)

    config = load_config(config_path)

    pv_cfg = config["datasets"]["plantvillage"]
    pd_cfg = config["datasets"]["plantdoc"]
    out_cfg = config["output"]
    dup_cfg = config.get("duplicate_detection", {})
    rep_cfg = config.get("reporting", {})

    # Resolve paths
    pv_source_dir = Path(pv_cfg["source_dir"])
    pd_dataset_dir = Path(pd_cfg["dataset_dir"])
    
    reports_dir = Path(out_cfg["reports_dir"])
    figures_dir = Path(out_cfg["figures_dir"])
    mappings_dir = Path(out_cfg["mappings_dir"])
    manifests_dir = Path(out_cfg["manifests_dir"])

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    mappings_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    max_workers = dup_cfg.get("max_workers", 8)
    hamming_threshold = dup_cfg.get("phash_hamming_threshold", 4)
    figure_dpi = rep_cfg.get("figure_dpi", 300)

    # 1. Path Validation
    logger.info("STEP 1: Validating dataset directory paths...")
    if not pv_source_dir.exists():
        logger.error(f"PlantVillage path does not exist: {pv_source_dir}")
        return 1
    if not pd_dataset_dir.exists():
        logger.error(f"PlantDoc path does not exist: {pd_dataset_dir}")
        return 1
    logger.info("Dataset directories successfully validated.")

    # 2. PlantVillage Audit
    logger.info("STEP 2: Executing PlantVillage source-domain audit...")
    pv_summary = audit_plantvillage(
        source_dir=pv_source_dir,
        output_reports_dir=reports_dir,
        supported_extensions=pv_cfg.get("supported_extensions"),
        max_workers=max_workers,
    )

    # 3. PlantDoc Audit
    logger.info("STEP 3: Executing PlantDoc target-domain audit...")
    pd_summary = audit_plantdoc(
        dataset_dir=pd_dataset_dir,
        output_reports_dir=reports_dir,
    )

    # 4. Cross-Dataset Class Harmonization & Label Mapping
    logger.info("STEP 4: Harmonizing cross-dataset labels and evaluating candidates...")
    pv_class_csv = reports_dir / "plantvillage_class_distribution.csv"
    pd_cat_csv = reports_dir / "plantdoc_category_distribution.csv"
    mapping_df = build_label_mapping(
        pv_class_csv=pv_class_csv,
        pd_category_csv=pd_cat_csv,
        output_mappings_dir=mappings_dir,
        output_reports_dir=reports_dir,
    )

    # 5. Shared-Class Manifest Generation
    logger.info("STEP 5: Generating official shared-class manifest from approved mappings...")
    manifest_path = manifests_dir / "shared_classes.json"
    manifest = generate_shared_manifest(
        mapping_csv_or_df=mapping_df,
        output_manifest_path=manifest_path,
    )

    # 6. Duplicate Detection and Split Leakage Audit
    logger.info("STEP 6: Scanning for exact duplicates, perceptual near-duplicates, and split leakage...")
    df_exact, exact_summary = detect_exact_duplicates(
        pv_source_dir=pv_source_dir,
        pd_dataset_dir=pd_dataset_dir,
        output_reports_dir=reports_dir,
        max_workers=max_workers,
    )
    df_near = detect_near_duplicates_pipeline(
        pv_source_dir=pv_source_dir,
        pd_dataset_dir=pd_dataset_dir,
        output_reports_dir=reports_dir,
        quick_mode=quick_mode,
        hamming_threshold=hamming_threshold,
        max_workers=max_workers,
    )

    # 7. Diagnostic Figures Generation
    if rep_cfg.get("generate_figures", True):
        logger.info("STEP 7: Generating publication-grade diagnostic figures...")
        figures = generate_visualizations(
            reports_dir=reports_dir,
            figures_dir=figures_dir,
            dpi=figure_dpi,
        )

    # 8. Markdown Report Compilation
    logger.info("STEP 8: Compiling comprehensive DATA_AUDIT_REPORT.md...")
    final_report = reports_dir / "DATA_AUDIT_REPORT.md"
    compile_markdown_report(
        reports_dir=reports_dir,
        manifest_path=manifest_path,
        output_report_file=final_report,
    )

    elapsed = time.time() - start_time
    logger.info("=" * 70)
    logger.info(f"Phase 1 Audit Pipeline Successfully Completed in {elapsed:.2f}s!")
    logger.info("=" * 70)
    logger.info(f"Source Images (PlantVillage): {pv_summary['total_images']} across {pv_summary['total_classes']} classes")
    logger.info(f"Target Images (PlantDoc):      {pd_summary['total_images']} ({pd_summary['total_objects']} annotated objects)")
    logger.info(f"Approved Shared Classes:      {manifest['num_shared_classes']} classes")
    logger.info(f"Exact Duplicate File Pairs:   PlantVillage={exact_summary['plantvillage_duplicate_hash_groups']}, PlantDoc={exact_summary['plantdoc_train_duplicate_groups']}")
    logger.info(f"CRITICAL Split Leakage:       {exact_summary['plantdoc_exact_split_leakage_count']} exact images shared between PlantDoc Train and Test!")
    logger.info(f"Manifest Generated:           {manifest_path}")
    logger.info(f"Consolidated Report:          {final_report}")
    logger.info("=" * 70)

    return 0


def main():
    parser = argparse.ArgumentParser(description="AgriTrust-AI Phase 1 Data Audit Pipeline")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/dataset.yaml"),
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        default=True,
        help="Run in fast mode (recommended for large perceptual duplicate checks)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run exhaustive checks",
    )

    args = parser.parse_args()
    quick_mode = not args.full if args.full else args.quick
    sys.exit(run_full_audit(args.config, quick_mode=quick_mode))


if __name__ == "__main__":
    main()
