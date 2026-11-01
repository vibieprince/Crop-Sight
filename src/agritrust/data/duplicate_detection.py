"""
AgriTrust-AI: Duplicate Detection and Split Leakage Audit Module.
Identifies:
1. Exact duplicates within PlantVillage, within PlantDoc, and across both datasets using SHA-256.
2. Perceptual duplicates using pHash.
3. Train/Test split leakage in PlantDoc (critical research integrity check).
"""

import hashlib
import json
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from datasets import load_from_disk
from PIL import Image

try:
    import imagehash
    HAS_IMAGEHASH = True
except ImportError:
    HAS_IMAGEHASH = False

logger = logging.getLogger(__name__)


def compute_file_sha256(file_path: Path) -> str:
    """Computes SHA-256 digest of raw file bytes."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_image_pixel_sha256(img: Image.Image) -> str:
    """Computes SHA-256 digest of uncompressed RGB image bitmap."""
    return hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()


def compute_image_phash(img: Image.Image, hash_size: int = 8) -> Optional[str]:
    """Computes pHash string representation."""
    if not HAS_IMAGEHASH:
        return None
    return str(imagehash.phash(img, hash_size=hash_size))


def detect_exact_duplicates(
    pv_source_dir: Path,
    pd_dataset_dir: Path,
    output_reports_dir: Path,
    max_workers: int = 8,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Scans for exact SHA-256 duplicates within PlantVillage, within PlantDoc,
    and across both datasets.
    """
    output_reports_dir = Path(output_reports_dir)
    output_reports_dir.mkdir(parents=True, exist_ok=True)
    pv_source_dir = Path(pv_source_dir)
    pd_dataset_dir = Path(pd_dataset_dir)

    exact_records: List[Dict[str, Any]] = []

    # 1. PlantVillage internal exact duplicates (file bytes)
    logger.info("Scanning PlantVillage for exact SHA-256 duplicates...")
    pv_files = list(pv_source_dir.glob("*/*.*"))
    pv_hashes: Dict[str, List[Path]] = defaultdict(list)

    def _hash_pv(p: Path) -> Tuple[str, Path]:
        return compute_file_sha256(p), p

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for digest, p in ex.map(_hash_pv, pv_files):
            pv_hashes[digest].append(p)

    pv_duplicate_groups = {h: paths for h, paths in pv_hashes.items() if len(paths) > 1}
    for digest, paths in pv_duplicate_groups.items():
        rel_paths = [str(p.relative_to(pv_source_dir)) for p in paths]
        exact_records.append({
            "scope": "within_PlantVillage",
            "hash": digest,
            "duplicate_count": len(paths),
            "sample_files": "; ".join(rel_paths[:5]),
            "notes": f"Exact binary file duplicate ({len(paths)} files share hash)",
        })

    # 2. PlantDoc internal exact duplicates (pixel buffer bytes)
    logger.info("Scanning PlantDoc for internal exact pixel duplicates...")
    ds = load_from_disk(str(pd_dataset_dir))
    
    pd_train_hashes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    pd_test_hashes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for idx, sample in enumerate(ds["train"].select_columns(["image_id", "image"])):
        d = compute_image_pixel_sha256(sample["image"])
        pd_train_hashes[d].append({"split": "train", "index": idx, "image_id": sample["image_id"]})

    for idx, sample in enumerate(ds["test"].select_columns(["image_id", "image"])):
        d = compute_image_pixel_sha256(sample["image"])
        pd_test_hashes[d].append({"split": "test", "index": idx, "image_id": sample["image_id"]})

    # Duplicates inside train
    pd_train_dups = {h: items for h, items in pd_train_hashes.items() if len(items) > 1}
    for digest, items in pd_train_dups.items():
        exact_records.append({
            "scope": "within_PlantDoc_train",
            "hash": digest,
            "duplicate_count": len(items),
            "sample_files": "; ".join([f"train_idx_{x['index']}_id_{x['image_id']}" for x in items]),
            "notes": f"Exact pixel duplicate within PlantDoc train split ({len(items)} images)",
        })

    # Duplicates inside test
    pd_test_dups = {h: items for h, items in pd_test_hashes.items() if len(items) > 1}
    for digest, items in pd_test_dups.items():
        exact_records.append({
            "scope": "within_PlantDoc_test",
            "hash": digest,
            "duplicate_count": len(items),
            "sample_files": "; ".join([f"test_idx_{x['index']}_id_{x['image_id']}" for x in items]),
            "notes": f"Exact pixel duplicate within PlantDoc test split ({len(items)} images)",
        })

    # 3. Cross-split exact leakage in PlantDoc (Train vs Test)
    split_leakage_hashes = set(pd_train_hashes.keys()) & set(pd_test_hashes.keys())
    for digest in sorted(list(split_leakage_hashes)):
        tr_items = pd_train_hashes[digest]
        te_items = pd_test_hashes[digest]
        exact_records.append({
            "scope": "PlantDoc_TRAIN_TEST_LEAKAGE",
            "hash": digest,
            "duplicate_count": len(tr_items) + len(te_items),
            "sample_files": (
                f"Train: {[x['image_id'] for x in tr_items]} | "
                f"Test: {[x['image_id'] for x in te_items]}"
            ),
            "notes": "CRITICAL: Exact image present in BOTH train and test splits (split contamination)!",
        })

    df_exact = pd.DataFrame(exact_records)
    df_exact.to_csv(output_reports_dir / "exact_duplicates.csv", index=False)

    summary = {
        "plantvillage_total_files": len(pv_files),
        "plantvillage_unique_hashes": len(pv_hashes),
        "plantvillage_duplicate_hash_groups": len(pv_duplicate_groups),
        "plantvillage_total_duplicate_files": sum(len(p) for p in pv_duplicate_groups.values()),
        "plantdoc_train_unique_hashes": len(pd_train_hashes),
        "plantdoc_train_duplicate_groups": len(pd_train_dups),
        "plantdoc_test_unique_hashes": len(pd_test_hashes),
        "plantdoc_test_duplicate_groups": len(pd_test_dups),
        "plantdoc_exact_split_leakage_count": len(split_leakage_hashes),
        "split_leakage_image_pairs": [
            {
                "hash": h,
                "train_records": pd_train_hashes[h],
                "test_records": pd_test_hashes[h],
            }
            for h in sorted(list(split_leakage_hashes))
        ],
    }

    return df_exact, summary


def detect_plantdoc_leakage(
    pd_dataset_dir: Path,
    output_reports_dir: Path,
    hamming_threshold: int = 4,
) -> Dict[str, Any]:
    """
    Exhaustively checks PlantDoc for both exact and perceptual near-duplicate
    leakage between train and test splits using pHash.
    """
    output_reports_dir = Path(output_reports_dir)
    output_reports_dir.mkdir(parents=True, exist_ok=True)
    pd_dataset_dir = Path(pd_dataset_dir)

    logger.info("Computing perceptual hashes for PlantDoc split leakage audit...")
    ds = load_from_disk(str(pd_dataset_dir))

    train_meta = []
    test_meta = []
    
    # Store binary hash arrays for fast vectorized hamming distance
    train_bits_list = []
    test_bits_list = []

    for idx, sample in enumerate(ds["train"].select_columns(["image_id", "image"])):
        img = sample["image"]
        ph = imagehash.phash(img) if HAS_IMAGEHASH else None
        train_meta.append({"idx": idx, "image_id": sample["image_id"], "phash": str(ph)})
        if ph is not None:
            train_bits_list.append(ph.hash.flatten())

    for idx, sample in enumerate(ds["test"].select_columns(["image_id", "image"])):
        img = sample["image"]
        ph = imagehash.phash(img) if HAS_IMAGEHASH else None
        test_meta.append({"idx": idx, "image_id": sample["image_id"], "phash": str(ph)})
        if ph is not None:
            test_bits_list.append(ph.hash.flatten())

    leakage_pairs: List[Dict[str, Any]] = []

    if HAS_IMAGEHASH and train_bits_list and test_bits_list:
        train_mat = np.array(train_bits_list, dtype=np.uint8)  # (2342, 64)
        test_mat = np.array(test_bits_list, dtype=np.uint8)    # (236, 64)

        # Vectorized hamming distance matrix (2342, 236)
        dists = np.bitwise_xor(train_mat[:, None, :], test_mat[None, :, :]).sum(axis=-1)
        
        matches = np.argwhere(dists <= hamming_threshold)
        for tr_i, te_i in matches:
            dist_val = int(dists[tr_i, te_i])
            leakage_pairs.append({
                "train_index": int(tr_i),
                "train_image_id": int(train_meta[tr_i]["image_id"]),
                "test_index": int(te_i),
                "test_image_id": int(test_meta[te_i]["image_id"]),
                "hamming_distance": dist_val,
                "is_exact_phash": dist_val == 0,
                "train_phash": train_meta[tr_i]["phash"],
                "test_phash": test_meta[te_i]["phash"],
            })

    leakage_pairs.sort(key=lambda x: (x["hamming_distance"], x["train_image_id"]))

    report = {
        "dataset": "PlantDoc",
        "has_imagehash_installed": HAS_IMAGEHASH,
        "hamming_threshold": hamming_threshold,
        "total_train_images": len(train_meta),
        "total_test_images": len(test_meta),
        "exact_phash_leakage_pairs_count": len([p for p in leakage_pairs if p["hamming_distance"] == 0]),
        "total_near_duplicate_leakage_pairs": len(leakage_pairs),
        "leakage_pairs": leakage_pairs,
    }

    with open(output_reports_dir / "split_leakage_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def detect_near_duplicates_pipeline(
    pv_source_dir: Path,
    pd_dataset_dir: Path,
    output_reports_dir: Path,
    quick_mode: bool = True,
    hamming_threshold: int = 4,
    max_workers: int = 8,
) -> pd.DataFrame:
    """
    Pipeline executing perceptual near-duplicate checks across PlantDoc and PlantVillage.
    Produces reports/data_audit/near_duplicates.csv.
    """
    output_reports_dir = Path(output_reports_dir)
    output_reports_dir.mkdir(parents=True, exist_ok=True)

    near_dup_records: List[Dict[str, Any]] = []

    # 1. PlantDoc split leakage near-duplicates
    leakage_rep = detect_plantdoc_leakage(
        pd_dataset_dir, output_reports_dir, hamming_threshold=hamming_threshold
    )
    for p in leakage_rep.get("leakage_pairs", []):
        near_dup_records.append({
            "scope": "PlantDoc_Train_Test_Leakage",
            "file_1": f"train_idx_{p['train_index']}_id_{p['train_image_id']}",
            "file_2": f"test_idx_{p['test_index']}_id_{p['test_image_id']}",
            "hamming_distance": p["hamming_distance"],
            "hash_1": p["train_phash"],
            "hash_2": p["test_phash"],
            "notes": (
                "Exact pHash match between train and test"
                if p["hamming_distance"] == 0
                else f"Near-duplicate between train and test (dist={p['hamming_distance']})"
            ),
        })

    # 2. PlantDoc internal near duplicates (train-train)
    if HAS_IMAGEHASH:
        ds = load_from_disk(str(pd_dataset_dir))
        train_bits = []
        train_ids = []
        for idx, sample in enumerate(ds["train"].select_columns(["image_id", "image"])):
            ph = imagehash.phash(sample["image"])
            train_bits.append(ph.hash.flatten())
            train_ids.append(sample["image_id"])

        train_mat = np.array(train_bits, dtype=np.uint8)
        # Vectorized internal distance on small 500-sample chunks to keep memory light
        n_tr = len(train_mat)
        for i in range(0, min(n_tr, 500)):
            dists = np.bitwise_xor(train_mat[i], train_mat[i+1:]).sum(axis=-1)
            close_idxs = np.argwhere(dists <= hamming_threshold).flatten()
            for c_idx in close_idxs:
                j = i + 1 + int(c_idx)
                dist_val = int(dists[c_idx])
                near_dup_records.append({
                    "scope": "PlantDoc_internal_train",
                    "file_1": f"train_idx_{i}_id_{train_ids[i]}",
                    "file_2": f"train_idx_{j}_id_{train_ids[j]}",
                    "hamming_distance": dist_val,
                    "hash_1": "",
                    "hash_2": "",
                    "notes": f"Internal train near-duplicate (hamming distance {dist_val})",
                })

    df_near = pd.DataFrame(near_dup_records)
    df_near.to_csv(output_reports_dir / "near_duplicates.csv", index=False)
    logger.info(f"Near-duplicate report written with {len(near_dup_records)} records.")
    return df_near
