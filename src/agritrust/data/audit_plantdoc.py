"""
AgriTrust-AI: PlantDoc Target Dataset Audit Module.
Reads local Hugging Face dataset, audits object detection annotations,
validates bounding boxes, assesses train/test split coverage and class balance.
"""

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from datasets import load_from_disk

logger = logging.getLogger(__name__)


def validate_bounding_box(
    bbox: List[float],
    meta_w: int,
    meta_h: int,
    actual_w: Optional[int] = None,
    actual_h: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Validates a bounding box [x, y, w, h].
    Checks for positive dimensions and whether it fits inside the image boundaries.
    """
    x, y, w, h = bbox
    issues: List[str] = []
    
    if w <= 0 or h <= 0:
        issues.append("non_positive_dimension")
    if x < 0 or y < 0:
        issues.append("negative_coordinates")

    # Assess bounds against metadata dimensions
    exceeds_meta = False
    if meta_w > 0 and meta_h > 0:
        if (x + w) > meta_w or (y + h) > meta_h:
            exceeds_meta = True
            issues.append("exceeds_metadata_dimensions")
    elif meta_w == 0 or meta_h == 0:
        issues.append("zero_metadata_dimensions")

    # Assess bounds against actual PIL dimensions if available
    exceeds_actual = False
    if actual_w is not None and actual_h is not None and actual_w > 0 and actual_h > 0:
        if (x + w) > actual_w or (y + h) > actual_h:
            exceeds_actual = True
            issues.append("exceeds_actual_dimensions")

    return {
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "is_valid": len(issues) == 0,
        "issues": issues,
        "exceeds_meta": exceeds_meta,
        "exceeds_actual": exceeds_actual,
    }


def audit_plantdoc(
    dataset_dir: Path,
    output_reports_dir: Path,
) -> Dict[str, Any]:
    """
    Audits the PlantDoc dataset stored on disk.
    
    Args:
        dataset_dir: Path to data/PlantDoc
        output_reports_dir: Directory where reports will be saved
    
    Returns:
        Audit summary dictionary
    """
    dataset_dir = Path(dataset_dir)
    output_reports_dir = Path(output_reports_dir)
    output_reports_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_dir.exists():
        raise FileNotFoundError(f"PlantDoc dataset directory not found: {dataset_dir}")

    logger.info(f"Loading PlantDoc dataset from disk: {dataset_dir}")
    ds = load_from_disk(str(dataset_dir))
    
    splits = list(ds.keys())
    split_summaries: Dict[str, Any] = {}
    
    total_images_all = sum(len(ds[s]) for s in splits)
    all_categories_set: Set[str] = set()

    # Data structures for tracking distributions
    category_object_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {s: 0 for s in splits})
    category_image_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {s: 0 for s in splits})
    representative_samples: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    annotation_integrity_records: List[Dict[str, Any]] = []

    for split_name in splits:
        split_ds = ds[split_name]
        n_images = len(split_ds)
        logger.info(f"Processing PlantDoc '{split_name}' split ({n_images} images)...")

        # Select columns without triggering unnecessary full image decompression
        meta_ds = split_ds.select_columns(["image_id", "width", "height", "objects"])
        
        objects_per_image: List[int] = []
        zero_anno_images = 0
        multi_anno_images = 0
        split_objects_total = 0
        split_invalid_boxes = 0
        split_out_of_bounds_meta = 0
        split_out_of_bounds_actual = 0
        zero_dim_metadata_images = 0

        for idx, row in enumerate(meta_ds):
            img_id = row["image_id"]
            meta_w = row["width"]
            meta_h = row["height"]
            objs = row["objects"]

            categories = objs["category"]
            bboxes = objs["bbox"]
            num_objs = len(categories)
            split_objects_total += num_objs
            objects_per_image.append(num_objs)

            if num_objs == 0:
                zero_anno_images += 1
            elif num_objs > 1:
                multi_anno_images += 1

            if meta_w == 0 or meta_h == 0:
                zero_dim_metadata_images += 1

            # Check if actual image dimension lookup is needed (only if 0x0 or out of bounds)
            actual_w, actual_h = None, None
            if meta_w == 0 or meta_h == 0:
                full_sample = split_ds[idx]
                actual_w, actual_h = full_sample["image"].size

            unique_cats_in_image = set(categories)
            for cat in unique_cats_in_image:
                category_image_counts[cat][split_name] += 1
                all_categories_set.add(cat)
                if len(representative_samples[cat]) < 3:
                    representative_samples[cat].append({
                        "split": split_name,
                        "index": idx,
                        "image_id": img_id,
                    })

            for b_idx, (cat, bbox) in enumerate(zip(categories, bboxes)):
                category_object_counts[cat][split_name] += 1
                
                # Check bounding box
                # If bbox seems out of bounds, also check actual image size
                v_res = validate_bounding_box(bbox, meta_w, meta_h, actual_w, actual_h)
                if v_res["exceeds_meta"] and actual_w is None:
                    # Retrieve actual image size to verify if it's truly out of bounds
                    full_sample = split_ds[idx]
                    actual_w, actual_h = full_sample["image"].size
                    v_res = validate_bounding_box(bbox, meta_w, meta_h, actual_w, actual_h)

                if not v_res["is_valid"]:
                    split_invalid_boxes += 1
                    if v_res["exceeds_meta"]:
                        split_out_of_bounds_meta += 1
                    if v_res["exceeds_actual"]:
                        split_out_of_bounds_actual += 1

                    annotation_integrity_records.append({
                        "split": split_name,
                        "index": idx,
                        "image_id": img_id,
                        "category": cat,
                        "box_index": b_idx,
                        "bbox_x": v_res["x"],
                        "bbox_y": v_res["y"],
                        "bbox_w": v_res["w"],
                        "bbox_h": v_res["h"],
                        "meta_width": meta_w,
                        "meta_height": meta_h,
                        "actual_width": actual_w if actual_w else meta_w,
                        "actual_height": actual_h if actual_h else meta_h,
                        "issues": "; ".join(v_res["issues"]),
                    })

        split_summaries[split_name] = {
            "image_count": n_images,
            "total_objects": split_objects_total,
            "unique_categories": len([c for c, counts in category_object_counts.items() if counts[split_name] > 0]),
            "images_zero_annotations": zero_anno_images,
            "images_multiple_annotations": multi_anno_images,
            "images_with_zero_meta_dims": zero_dim_metadata_images,
            "annotations_per_image": {
                "mean": round(float(np.mean(objects_per_image)), 2) if objects_per_image else 0.0,
                "median": float(np.median(objects_per_image)) if objects_per_image else 0.0,
                "min": int(np.min(objects_per_image)) if objects_per_image else 0,
                "max": int(np.max(objects_per_image)) if objects_per_image else 0,
                "std": round(float(np.std(objects_per_image)), 2) if objects_per_image else 0.0,
            },
            "invalid_boxes_count": split_invalid_boxes,
            "boxes_exceeding_metadata_dims": split_out_of_bounds_meta,
            "boxes_exceeding_actual_dims": split_out_of_bounds_actual,
        }

    # Identify split discrepancies (categories present in only one split)
    train_cats = {c for c, cnts in category_object_counts.items() if cnts.get("train", 0) > 0}
    test_cats = {c for c, cnts in category_object_counts.items() if cnts.get("test", 0) > 0}
    train_only = sorted(list(train_cats - test_cats))
    test_only = sorted(list(test_cats - train_cats))

    # Build category distribution dataframe
    cat_records: List[Dict[str, Any]] = []
    for cat in sorted(list(all_categories_set)):
        train_objs = category_object_counts[cat].get("train", 0)
        test_objs = category_object_counts[cat].get("test", 0)
        total_objs = train_objs + test_objs

        train_imgs = category_image_counts[cat].get("train", 0)
        test_imgs = category_image_counts[cat].get("test", 0)
        total_imgs = train_imgs + test_imgs

        cat_records.append({
            "category": cat,
            "total_objects": total_objs,
            "train_objects": train_objs,
            "test_objects": test_objs,
            "total_images": total_imgs,
            "train_images": train_imgs,
            "test_images": test_imgs,
            "train_only": cat in train_only,
            "test_only": cat in test_only,
            "is_generic_leaf": " leaf" in cat and not any(
                d in cat.lower() for d in [
                    "scab", "rust", "spot", "blight", "mildew", "virus", "mold", "mites"
                ]
            ),
        })

    df_cat = pd.DataFrame(cat_records).sort_values(by="total_images", ascending=False).reset_index(drop=True)
    df_cat.to_csv(output_reports_dir / "plantdoc_category_distribution.csv", index=False)

    # Split distribution comparison table
    df_split = pd.DataFrame([
        {"split": s, **split_summaries[s]} for s in splits
    ])
    df_split.to_csv(output_reports_dir / "plantdoc_split_distribution.csv", index=False)

    # Annotation integrity issues dataframe
    df_integrity = pd.DataFrame(annotation_integrity_records)
    df_integrity.to_csv(output_reports_dir / "plantdoc_annotation_integrity.csv", index=False)

    total_objects_all = sum(s["total_objects"] for s in split_summaries.values())
    summary = {
        "dataset_name": "PlantDoc",
        "dataset_dir": str(dataset_dir),
        "total_images": total_images_all,
        "total_objects": total_objects_all,
        "total_unique_categories": len(all_categories_set),
        "split_summary": split_summaries,
        "split_discrepancies": {
            "categories_in_train_only": train_only,
            "categories_in_test_only": test_only,
        },
        "total_integrity_issues_found": len(annotation_integrity_records),
        "representative_sample_indices": representative_samples,
    }

    with open(output_reports_dir / "plantdoc_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        f"PlantDoc audit complete: {total_images_all} images, {total_objects_all} objects across {len(all_categories_set)} categories."
    )
    return summary
