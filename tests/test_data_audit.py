"""
Unit Tests for AgriTrust-AI Phase 1 Data Audit Pipeline.
Tests folder parsing, integrity checking, bbox validation, duplicate detection,
label mapping logic, shared manifest generation, and edge cases with fast fixtures.
"""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from agritrust.data.audit_plantvillage import (
    parse_plantvillage_folder_name,
    compute_gini_coefficient,
    audit_plantvillage,
)
from agritrust.data.audit_plantdoc import validate_bounding_box
from agritrust.data.build_manifest import generate_shared_manifest
from agritrust.data.image_integrity import check_image_file_integrity
from agritrust.data.label_mapping import evaluate_candidate_mappings, RAW_MAPPING_DEFINITIONS


def test_parse_plantvillage_folder_name():
    """Tests robust parsing of PlantVillage class folder naming convention."""
    crop, disease = parse_plantvillage_folder_name("Tomato___Early_blight")
    assert crop == "Tomato"
    assert disease == "Early_blight"

    crop, disease = parse_plantvillage_folder_name("Cherry_(including_sour)___healthy")
    assert crop == "Cherry_(including_sour)"
    assert disease == "healthy"

    crop, disease = parse_plantvillage_folder_name("Pepper,_bell___Bacterial_spot")
    assert crop == "Pepper,_bell"
    assert disease == "Bacterial_spot"

    crop, disease = parse_plantvillage_folder_name("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot")
    assert crop == "Corn_(maize)"
    assert disease == "Cercospora_leaf_spot Gray_leaf_spot"

    # Edge case with no separator
    c_unknown, d_unknown = parse_plantvillage_folder_name("InvalidFolderName")
    assert c_unknown == "InvalidFolderName"
    assert d_unknown == "unknown"


def test_compute_gini_coefficient():
    """Tests Gini coefficient computation for balanced and imbalanced distributions."""
    # Perfectly balanced
    gini_balanced = compute_gini_coefficient([100, 100, 100, 100])
    assert pytest.approx(gini_balanced, abs=1e-4) == 0.0

    # Highly imbalanced
    gini_imbalanced = compute_gini_coefficient([10, 10, 10, 10000])
    assert gini_imbalanced > 0.7

    # Empty list
    assert compute_gini_coefficient([]) == 0.0


def test_bounding_box_validation():
    """Tests validation of bounding boxes including negative, non-positive, and out-of-bounds coords."""
    # Valid box
    res_valid = validate_bounding_box([10.0, 10.0, 50.0, 50.0], meta_w=100, meta_h=100)
    assert res_valid["is_valid"] is True
    assert res_valid["issues"] == []

    # Non-positive dimensions (w=0, h=-5)
    res_invalid_dim = validate_bounding_box([10.0, 10.0, 0.0, -5.0], meta_w=100, meta_h=100)
    assert res_invalid_dim["is_valid"] is False
    assert "non_positive_dimension" in res_invalid_dim["issues"]

    # Negative coordinates (x=-2, y=-1)
    res_neg_coords = validate_bounding_box([-2.0, -1.0, 20.0, 20.0], meta_w=100, meta_h=100)
    assert res_neg_coords["is_valid"] is False
    assert "negative_coordinates" in res_neg_coords["issues"]

    # Out of bounds (x + w > meta_w)
    res_oob = validate_bounding_box([80.0, 80.0, 30.0, 10.0], meta_w=100, meta_h=100)
    assert res_oob["is_valid"] is False
    assert "exceeds_metadata_dimensions" in res_oob["issues"]
    assert res_oob["exceeds_meta"] is True

    # 0x0 metadata dims but valid actual dimensions
    res_zero_meta = validate_bounding_box(
        [10.0, 10.0, 50.0, 50.0], meta_w=0, meta_h=0, actual_w=200, actual_h=200
    )
    assert res_zero_meta["exceeds_actual"] is False
    assert "zero_metadata_dimensions" in res_zero_meta["issues"]


def test_image_file_integrity(tmp_path):
    """Tests image integrity check on valid image, corrupt image, and empty file."""
    # 1. Valid PNG
    valid_file = tmp_path / "valid.png"
    img = Image.new("RGB", (64, 64), color="green")
    img.save(valid_file)
    res_valid = check_image_file_integrity(valid_file)
    assert res_valid["is_readable"] is True
    assert res_valid["is_corrupt"] is False
    assert res_valid["width"] == 64
    assert res_valid["height"] == 64
    assert res_valid["aspect_ratio"] == 1.0

    # 2. Corrupt / truncated file
    corrupt_file = tmp_path / "corrupt.jpg"
    with open(corrupt_file, "wb") as f:
        f.write(b"\xff\xd8\xff\xe0" + b"random garbage not a real jpeg")
    res_corrupt = check_image_file_integrity(corrupt_file)
    assert res_corrupt["is_readable"] is False
    assert res_corrupt["is_corrupt"] is True

    # 3. 0-byte file
    empty_file = tmp_path / "empty.jpg"
    empty_file.touch()
    res_empty = check_image_file_integrity(empty_file)
    assert res_empty["is_readable"] is False
    assert res_empty["is_corrupt"] is True
    assert "empty" in res_empty["error"].lower()

    # 4. Non-existent file
    missing_file = tmp_path / "missing.jpg"
    res_missing = check_image_file_integrity(missing_file)
    assert res_missing["exists"] is False
    assert res_missing["is_readable"] is False


def test_empty_class_directory_handling(tmp_path):
    """Tests that empty class directories are flagged properly in PlantVillage audit."""
    pv_dir = tmp_path / "PlantVillage"
    pv_dir.mkdir()
    
    # Class 1: has image
    c1 = pv_dir / "Tomato___healthy"
    c1.mkdir()
    img = Image.new("RGB", (32, 32), color="red")
    img.save(c1 / "img1.jpg")

    # Class 2: empty
    c2 = pv_dir / "Apple___Apple_scab"
    c2.mkdir()

    reports_dir = tmp_path / "reports"
    summary = audit_plantvillage(source_dir=pv_dir, output_reports_dir=reports_dir, max_workers=2)

    assert summary["total_images"] == 1
    assert summary["total_classes"] == 2
    assert summary["empty_class_folders_count"] == 1
    assert "Apple___Apple_scab" in summary["empty_class_folders"]


def test_missing_dataset_path_handling():
    """Tests that missing dataset paths raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        audit_plantvillage(
            source_dir=Path("non_existent_directory_xyz_123"),
            output_reports_dir=Path("tmp_reports"),
        )


def test_shared_manifest_generation_only_includes_approved(tmp_path):
    """Tests that build_manifest strictly filters for approved reviewer status."""
    dummy_data = [
        {
            "plantvillage_class": "Tomato___Early_blight",
            "plantdoc_category": "Tomato Early blight leaf",
            "canonical_name": "Tomato Early blight (Alternaria solani)",
            "crop": "Tomato",
            "disease": "Early blight",
            "reviewer_status": "approved",
            "plantvillage_images": 1000,
            "plantdoc_train_images": 81,
            "plantdoc_test_images": 9,
        },
        {
            "plantvillage_class": "Pepper,_bell___Bacterial_spot",
            "plantdoc_category": "Bell_pepper leaf spot",
            "canonical_name": "Bell pepper leaf spot",
            "crop": "Bell pepper",
            "disease": "Bacterial spot",
            "reviewer_status": "needs_review",
            "plantvillage_images": 997,
            "plantdoc_train_images": 62,
            "plantdoc_test_images": 9,
        },
        {
            "plantvillage_class": "Tomato___healthy",
            "plantdoc_category": "Tomato leaf",
            "canonical_name": "Tomato leaf (generic)",
            "crop": "Tomato",
            "disease": "healthy",
            "reviewer_status": "rejected",
            "plantvillage_images": 1591,
            "plantdoc_train_images": 64,
            "plantdoc_test_images": 8,
        },
    ]
    df = pd.DataFrame(dummy_data)
    manifest_file = tmp_path / "shared_classes.json"
    manifest = generate_shared_manifest(df, manifest_file)

    assert manifest["num_shared_classes"] == 1
    assert manifest["classes"][0]["plantvillage_class"] == "Tomato___Early_blight"
    assert manifest["classes"][0]["mapping_review_status"] == "approved"
    
    # Verify JSON content on disk
    with open(manifest_file, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["num_shared_classes"] == 1
    assert loaded["classes"][0]["disease_name"] == "Early blight"


def test_zero_approved_manifest_handling(tmp_path):
    """Tests manifest behavior when 0 classes are approved."""
    dummy_data = [
        {
            "plantvillage_class": "Tomato___healthy",
            "plantdoc_category": "Tomato leaf",
            "canonical_name": "Tomato leaf (generic)",
            "crop": "Tomato",
            "disease": "healthy",
            "reviewer_status": "rejected",
            "plantvillage_images": 1591,
            "plantdoc_train_images": 64,
            "plantdoc_test_images": 8,
        }
    ]
    df = pd.DataFrame(dummy_data)
    manifest_file = tmp_path / "empty_shared_classes.json"
    manifest = generate_shared_manifest(df, manifest_file)

    assert manifest["num_shared_classes"] == 0
    assert len(manifest["classes"]) == 0
    assert "warning" in manifest


def test_label_mapping_definitions():
    """Tests the static candidate mapping definitions for semantic consistency."""
    df_defs = pd.DataFrame(RAW_MAPPING_DEFINITIONS)
    eval_res = evaluate_candidate_mappings(df_defs)

    assert eval_res["by_reviewer_status"]["approved"] == 12
    assert eval_res["by_reviewer_status"]["needs_review"] == 6
    assert eval_res["by_reviewer_status"]["rejected"] == 11
    assert eval_res["usable_for_eval_count"] == 12


def test_sha256_duplicate_detection(tmp_path):
    """Tests exact duplicate detection logic using SHA-256."""
    file1 = tmp_path / "orig.jpg"
    file2 = tmp_path / "copy.jpg"
    file3 = tmp_path / "diff.jpg"

    content1 = b"identical content bytes"
    content2 = b"different content bytes"

    file1.write_bytes(content1)
    file2.write_bytes(content1)
    file3.write_bytes(content2)

    h1 = hashlib.sha256(file1.read_bytes()).hexdigest()
    h2 = hashlib.sha256(file2.read_bytes()).hexdigest()
    h3 = hashlib.sha256(file3.read_bytes()).hexdigest()

    assert h1 == h2
    assert h1 != h3
