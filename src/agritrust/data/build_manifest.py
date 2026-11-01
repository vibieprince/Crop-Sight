"""
AgriTrust-AI: Shared-Class Manifest Builder Module.
Constructs the official machine-readable manifest of harmonized classes
strictly from approved cross-dataset mappings. Prevents unverified classes
from entering experimental pipelines.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def generate_shared_manifest(
    mapping_csv_or_df: Any,
    output_manifest_path: Path,
) -> Dict[str, Any]:
    """
    Generates data/processed/manifests/shared_classes.json from approved mappings only.
    
    Args:
        mapping_csv_or_df: DataFrame or Path to mapping CSV
        output_manifest_path: Destination path for shared_classes.json
    
    Returns:
        Manifest dictionary structure
    """
    output_manifest_path = Path(output_manifest_path)
    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(mapping_csv_or_df, (str, Path)):
        df = pd.read_csv(mapping_csv_or_df)
    elif isinstance(mapping_csv_or_df, pd.DataFrame):
        df = mapping_csv_or_df.copy()
    else:
        raise ValueError("mapping_csv_or_df must be a DataFrame or path to CSV.")

    # Strictly filter for approved reviewer status
    approved_df = df[df["reviewer_status"] == "approved"].reset_index(drop=True)
    
    classes_list: List[Dict[str, Any]] = []
    total_pv_images = 0
    total_pd_train_images = 0
    total_pd_test_images = 0

    for idx, row in approved_df.iterrows():
        pv_imgs = int(row.get("plantvillage_images", 0))
        pd_tr = int(row.get("plantdoc_train_images", 0))
        pd_te = int(row.get("plantdoc_test_images", 0))

        total_pv_images += pv_imgs
        total_pd_train_images += pd_tr
        total_pd_test_images += pd_te

        classes_list.append({
            "class_id": idx,
            "plantvillage_class": str(row["plantvillage_class"]),
            "plantdoc_category": str(row["plantdoc_category"]),
            "canonical_disease_name": str(row["canonical_name"]),
            "crop_name": str(row["crop"]),
            "disease_name": str(row["disease"]),
            "num_plantvillage_images": pv_imgs,
            "num_plantdoc_train_images": pd_tr,
            "num_plantdoc_test_images": pd_te,
            "mapping_review_status": "approved",
            "semantic_match_status": str(row.get("semantic_match_status", "exact_pathogen_match")),
        })

    manifest = {
        "manifest_version": "1.0.0",
        "research_project": "AgriTrust-AI",
        "description": "Approved harmonized classes shared between PlantVillage source and PlantDoc target domains.",
        "num_shared_classes": len(classes_list),
        "total_source_images (PlantVillage)": total_pv_images,
        "total_target_train_images (PlantDoc)": total_pd_train_images,
        "total_target_test_images (PlantDoc)": total_pd_test_images,
        "classes": classes_list,
    }

    if len(classes_list) == 0:
        manifest["warning"] = "Zero classes met the strict approval criteria. No classes are cleared for cross-dataset training/evaluation."

    with open(output_manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info(
        f"Shared manifest generated at {output_manifest_path} with {len(classes_list)} approved classes."
    )
    return manifest
