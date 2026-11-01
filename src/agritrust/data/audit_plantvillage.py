"""
AgriTrust-AI: PlantVillage Source Dataset Audit Module.
Inspects folder structure, validates file integrity, computes class/crop distribution,
evaluates class imbalance, and records image dimensions.
"""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

logger = logging.getLogger(__name__)


def parse_plantvillage_folder_name(folder_name: str) -> Tuple[str, str]:
    """
    Parses class folder name of form <Crop>___<Disease>.
    
    Examples:
        'Tomato___Early_blight' -> ('Tomato', 'Early_blight')
        'Pepper,_bell___healthy' -> ('Pepper,_bell', 'healthy')
        'Cherry_(including_sour)___healthy' -> ('Cherry_(including_sour)', 'healthy')
    """
    if "___" not in folder_name:
        return folder_name, "unknown"
    parts = folder_name.split("___", 1)
    return parts[0], parts[1]


def compute_gini_coefficient(values: List[int]) -> float:
    """Computes the Gini coefficient for a list of counts to measure imbalance."""
    if not values:
        return 0.0
    arr = np.array(values, dtype=np.float64)
    if np.all(arr == 0):
        return 0.0
    arr = np.sort(arr)
    n = len(arr)
    index = np.arange(1, n + 1)
    return float((np.sum((2 * index - n - 1) * arr)) / (n * np.sum(arr)))


def inspect_single_image(file_path: Path) -> Dict[str, Any]:
    """Inspects an individual image file for format, dimensions, mode, and corruption."""
    rel_path = str(file_path)
    res = {
        "file_path": rel_path,
        "file_name": file_path.name,
        "extension": file_path.suffix.lower(),
        "is_readable": True,
        "is_corrupt": False,
        "error_message": "",
        "width": 0,
        "height": 0,
        "channels": 0,
        "mode": "",
        "aspect_ratio": 0.0,
    }
    try:
        with Image.open(file_path) as img:
            res["width"], res["height"] = img.size
            res["mode"] = img.mode
            res["channels"] = len(img.getbands()) if hasattr(img, "getbands") else 3
            if res["height"] > 0:
                res["aspect_ratio"] = round(res["width"] / res["height"], 4)
            img.verify()
    except Exception as e:
        res["is_readable"] = False
        res["is_corrupt"] = True
        res["error_message"] = str(e)
    return res


def audit_plantvillage(
    source_dir: Path,
    output_reports_dir: Path,
    supported_extensions: Optional[List[str]] = None,
    max_workers: int = 8,
) -> Dict[str, Any]:
    """
    Performs comprehensive audit of PlantVillage source dataset.
    
    Args:
        source_dir: Path to data/PlantVillage/raw/color
        output_reports_dir: Directory to store generated reports
        supported_extensions: List of allowed file extensions
        max_workers: ThreadPoolExecutor worker count
    
    Returns:
        Summary dictionary containing audit metrics
    """
    if supported_extensions is None:
        supported_extensions = [".jpg", ".jpeg", ".png"]

    source_dir = Path(source_dir)
    output_reports_dir = Path(output_reports_dir)
    output_reports_dir.mkdir(parents=True, exist_ok=True)

    if not source_dir.exists():
        raise FileNotFoundError(f"PlantVillage directory not found: {source_dir}")

    logger.info(f"Scanning PlantVillage classes in {source_dir}...")
    class_folders = sorted([d for d in source_dir.iterdir() if d.is_dir()])
    total_classes = len(class_folders)

    class_records: List[Dict[str, Any]] = []
    crop_counts: Dict[str, int] = {}
    crop_classes: Dict[str, List[str]] = {}
    all_files: List[Path] = []
    empty_folders: List[str] = []
    unsupported_files: List[Dict[str, str]] = []

    for c_dir in class_folders:
        class_name = c_dir.name
        crop, disease = parse_plantvillage_folder_name(class_name)
        
        c_files = [f for f in c_dir.iterdir() if f.is_file()]
        count = len(c_files)

        if count == 0:
            empty_folders.append(class_name)

        if crop not in crop_counts:
            crop_counts[crop] = 0
            crop_classes[crop] = []
        crop_counts[crop] += count
        crop_classes[crop].append(class_name)

        for f in c_files:
            ext = f.suffix.lower()
            if ext not in supported_extensions:
                unsupported_files.append({"file": str(f.relative_to(source_dir)), "extension": ext})
            all_files.append(f)

        class_records.append({
            "class_name": class_name,
            "crop": crop,
            "disease": disease,
            "image_count": count,
        })

    total_images = len(all_files)
    total_crops = len(crop_counts)
    counts = [r["image_count"] for r in class_records]

    logger.info(f"Auditing {total_images} image files with {max_workers} worker threads...")
    inspection_results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for res in executor.map(inspect_single_image, all_files):
            inspection_results.append(res)

    corrupt_files = [r for r in inspection_results if r["is_corrupt"]]
    dimension_counter: Dict[str, int] = {}
    aspect_ratios: List[float] = []
    for r in inspection_results:
        dim_key = f"{r['width']}x{r['height']}"
        dimension_counter[dim_key] = dimension_counter.get(dim_key, 0) + 1
        if r["aspect_ratio"] > 0:
            aspect_ratios.append(r["aspect_ratio"])

    # Imbalance statistics
    min_count = int(np.min(counts)) if counts else 0
    max_count = int(np.max(counts)) if counts else 0
    mean_count = float(np.mean(counts)) if counts else 0.0
    median_count = float(np.median(counts)) if counts else 0.0
    std_count = float(np.std(counts)) if counts else 0.0
    imbalance_ratio = round(max_count / min_count, 2) if min_count > 0 else 0.0
    gini = round(compute_gini_coefficient(counts), 4)

    # Convert class records to DataFrame
    df_classes = pd.DataFrame(class_records)
    df_classes["percentage"] = (df_classes["image_count"] / total_images * 100).round(2)
    df_classes = df_classes.sort_values(by="image_count", ascending=False).reset_index(drop=True)
    df_classes.to_csv(output_reports_dir / "plantvillage_class_distribution.csv", index=False)

    # Convert crop records to DataFrame
    crop_records = []
    for crop, count in crop_counts.items():
        crop_records.append({
            "crop": crop,
            "total_images": count,
            "total_classes": len(crop_classes[crop]),
            "percentage": round(count / total_images * 100, 2),
            "classes": "; ".join(sorted(crop_classes[crop])),
        })
    df_crops = pd.DataFrame(crop_records).sort_values(by="total_images", ascending=False).reset_index(drop=True)
    df_crops.to_csv(output_reports_dir / "plantvillage_crop_distribution.csv", index=False)

    # Integrity report
    df_integrity = pd.DataFrame(inspection_results)
    df_integrity.to_csv(output_reports_dir / "plantvillage_integrity_report.csv", index=False)

    extension_counts = {}
    for r in inspection_results:
        ext = r["extension"]
        extension_counts[ext] = extension_counts.get(ext, 0) + 1

    summary = {
        "dataset_name": "PlantVillage (color)",
        "source_directory": str(source_dir),
        "total_images": total_images,
        "total_classes": total_classes,
        "total_crops": total_crops,
        "extension_distribution": extension_counts,
        "unsupported_extensions_count": len(unsupported_files),
        "unsupported_files": unsupported_files,
        "empty_class_folders_count": len(empty_folders),
        "empty_class_folders": empty_folders,
        "corrupt_images_count": len(corrupt_files),
        "corrupt_files": [f["file_path"] for f in corrupt_files],
        "imbalance_metrics": {
            "min_class_images": min_count,
            "max_class_images": max_count,
            "mean_class_images": round(mean_count, 2),
            "median_class_images": round(median_count, 2),
            "std_class_images": round(std_count, 2),
            "max_to_min_ratio": imbalance_ratio,
            "gini_coefficient": gini,
        },
        "dimension_distribution": dimension_counter,
        "aspect_ratio_summary": {
            "mean": round(float(np.mean(aspect_ratios)), 4) if aspect_ratios else 0.0,
            "min": round(float(np.min(aspect_ratios)), 4) if aspect_ratios else 0.0,
            "max": round(float(np.max(aspect_ratios)), 4) if aspect_ratios else 0.0,
        },
    }

    with open(output_reports_dir / "plantvillage_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        f"PlantVillage audit complete: {total_images} images across {total_classes} classes and {total_crops} crops."
    )
    return summary
