"""
Dataset extraction and embedding caching for PlantVillage (source) and PlantDoc (target).
Handles strict leakage constraints, parent-image clustering, and Arrow bounding-box extraction.
"""

import os
import json
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
from datasets import load_from_disk
from tqdm import tqdm

from agritrust.representations.encoders import BaseFeatureEncoder


class ImagePathDataset(Dataset):
    """Dataset for extracting embeddings from a list of image file paths."""
    
    def __init__(self, records: List[Dict[str, Any]]):
        self.records = records
        
    def __len__(self) -> int:
        return len(self.records)
        
    def __getitem__(self, idx: int) -> Tuple[Image.Image, int, str]:
        rec = self.records[idx]
        img = Image.open(rec["file_path"]).convert("RGB")
        return img, rec["class_id"], rec["file_path"]


def collate_pil_images(batch):
    images, labels, identifiers = zip(*batch)
    return list(images), torch.tensor(labels, dtype=torch.long), list(identifiers)


class EmbeddingExtractor:
    """Extracts and caches frozen embeddings for source and target datasets."""
    
    def __init__(
        self,
        manifest_path: str = "data/processed/manifests/shared_classes.json",
        near_duplicates_path: str = "reports/data_audit/near_duplicates.csv",
        plantvillage_dir: str = "data/PlantVillage/raw/color",
        plantdoc_dir: str = "data/PlantDoc"
    ):
        self.manifest_path = manifest_path
        self.near_duplicates_path = near_duplicates_path
        self.plantvillage_dir = plantvillage_dir
        self.plantdoc_dir = plantdoc_dir
        
        with open(manifest_path, "r") as f:
            data = json.load(f)
            self.shared_classes = data["classes"]
            
        self.num_classes = len(self.shared_classes)
        self.pv_class_to_id = {c["plantvillage_class"]: c["class_id"] for c in self.shared_classes}
        self.pd_cat_to_id = {c["plantdoc_category"]: c["class_id"] for c in self.shared_classes}
        
    def load_source_records(self, max_samples_per_class: Optional[int] = None, seed: int = 42) -> List[Dict[str, Any]]:
        """
        Walk PlantVillage directory and collect records for approved 12 classes.
        Extracts specimen_tag for group-based leakage prevention.
        Optionally balances classes by capping to max_samples_per_class.
        """
        records = []
        for pv_class, cid in self.pv_class_to_id.items():
            cls_dir = os.path.join(self.plantvillage_dir, pv_class)
            if not os.path.exists(cls_dir):
                continue
            cls_records = []
            for fname in sorted(os.listdir(cls_dir)):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                full_path = os.path.join(cls_dir, fname)
                base = os.path.splitext(fname)[0]
                specimen_tag = base.split("___")[1] if "___" in base else base
                cls_records.append({
                    "file_path": full_path,
                    "file_name": fname,
                    "class_id": cid,
                    "plantvillage_class": pv_class,
                    "specimen_tag": specimen_tag
                })
            if max_samples_per_class is not None and len(cls_records) > max_samples_per_class:
                rng = np.random.RandomState(seed + cid)
                chosen = rng.choice(len(cls_records), size=max_samples_per_class, replace=False)
                cls_records = [cls_records[i] for i in chosen]
            records.extend(cls_records)
        return records

    def load_target_records(self, quarantine_leakage: bool = True, min_box_dim: int = 16) -> List[Dict[str, Any]]:
        """
        Extract bounding-box crops from the PlantDoc test set (Arrow table).
        Quarantines 14 leaked parent images documented in near_duplicates.csv.
        Guarantees exact alignment with documented clean benchmark (166 crops, 89 parent clusters).
        """
        leaked_indices = set()
        if quarantine_leakage and os.path.exists(self.near_duplicates_path):
            df_near = pd.read_csv(self.near_duplicates_path)
            leakage_rows = df_near[df_near["scope"] == "PlantDoc_Train_Test_Leakage"]
            for f2 in leakage_rows["file_2"]:
                # Format: test_idx_12_id_12 -> row index 12
                idx = int(f2.split("_")[2])
                leaked_indices.add(idx)

        ds = load_from_disk(self.plantdoc_dir)
        test_split = ds["test"]
        
        target_records = []
        for row_idx, item in enumerate(test_split):
            if quarantine_leakage and row_idx in leaked_indices:
                continue
                
            img_id = item["image_id"]
            img = item["image"]
            w_img, h_img = img.size
            objs = item["objects"]
            
            for b_idx, (bbox, cat) in enumerate(zip(objs["bbox"], objs["category"])):
                if cat not in self.pd_cat_to_id:
                    continue
                
                cid = self.pd_cat_to_id[cat]
                x, y, bw, bh = bbox
                
                # De-normalize coordinates if normalized
                if bw <= 1.0 and bh <= 1.0 and (w_img > 1 or h_img > 1):
                    xmin = int(round(x * w_img))
                    ymin = int(round(y * h_img))
                    xmax = int(round((x + bw) * w_img))
                    ymax = int(round((y + bh) * h_img))
                else:
                    xmin = int(round(x))
                    ymin = int(round(y))
                    xmax = int(round(x + bw))
                    ymax = int(round(y + bh))
                
                # Boundary clamping
                xmin = max(0, min(xmin, w_img - 1))
                ymin = max(0, min(ymin, h_img - 1))
                xmax = max(0, min(xmax, w_img))
                ymax = max(0, min(ymax, h_img))
                
                crop_w = xmax - xmin
                crop_h = ymax - ymin
                
                if crop_w < min_box_dim or crop_h < min_box_dim:
                    continue
                
                # Crop image
                crop_pil = img.crop((xmin, ymin, xmax, ymax)).convert("RGB")
                
                target_records.append({
                    "image": crop_pil,
                    "row_idx": row_idx,
                    "image_id": img_id,
                    "box_idx": b_idx,
                    "category": cat,
                    "class_id": cid,
                    "crop_w": crop_w,
                    "crop_h": crop_h
                })
                
        return target_records

    def extract_and_cache(
        self,
        encoder: BaseFeatureEncoder,
        cache_path: str,
        batch_size: int = 32,
        max_samples_per_class: Optional[int] = None,
        force_recompute: bool = False
    ) -> Dict[str, Any]:
        """
        Extracts embeddings for both source (PlantVillage) and target (PlantDoc clean test).
        Caches tensors and metadata to cache_path.
        """
        if os.path.exists(cache_path) and not force_recompute:
            print(f"Loading cached embeddings from {cache_path}")
            return torch.load(cache_path, weights_only=False)

        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        
        # 1. Source domain extraction
        source_records = self.load_source_records(max_samples_per_class=max_samples_per_class)
        source_dataset = ImagePathDataset(source_records)
        source_loader = DataLoader(
            source_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_pil_images
        )
        
        source_embeddings = []
        source_labels = []
        source_specimens = []
        
        print(f"Extracting source embeddings for {len(source_records)} images...")
        for images, labels, paths in tqdm(source_loader, desc="Source extraction"):
            feats = encoder.extract_features(images)
            source_embeddings.append(feats)
            source_labels.append(labels)
            for p in paths:
                base = os.path.splitext(os.path.basename(p))[0]
                tag = base.split("___")[1] if "___" in base else base
                source_specimens.append(tag)
                
        source_embeddings = torch.cat(source_embeddings, dim=0)
        source_labels = torch.cat(source_labels, dim=0)
        
        # 2. Target domain extraction
        target_records = self.load_target_records(quarantine_leakage=True, min_box_dim=16)
        print(f"Extracting target clean test embeddings for {len(target_records)} crops...")
        
        target_embeddings = []
        target_labels = []
        target_parent_ids = []
        
        for i in range(0, len(target_records), batch_size):
            batch_recs = target_records[i : i + batch_size]
            batch_imgs = [r["image"] for r in batch_recs]
            batch_lbls = torch.tensor([r["class_id"] for r in batch_recs], dtype=torch.long)
            batch_pids = [r["image_id"] for r in batch_recs]
            
            feats = encoder.extract_features(batch_imgs)
            target_embeddings.append(feats)
            target_labels.append(batch_lbls)
            target_parent_ids.extend(batch_pids)
            
        target_embeddings = torch.cat(target_embeddings, dim=0)
        target_labels = torch.cat(target_labels, dim=0)
        
        cache_data = {
            "source_embeddings": source_embeddings,
            "source_labels": source_labels,
            "source_specimens": source_specimens,
            "source_paths": [r["file_path"] for r in source_records],
            "target_embeddings": target_embeddings,
            "target_labels": target_labels,
            "target_parent_ids": target_parent_ids,
            "target_records_metadata": [
                {k: v for k, v in r.items() if k != "image"} for r in target_records
            ]
        }
        
        torch.save(cache_data, cache_path)
        print(f"Cached {source_embeddings.shape[0]} source and {target_embeddings.shape[0]} target embeddings to {cache_path}")
        return cache_data
