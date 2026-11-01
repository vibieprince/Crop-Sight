"""
AgriTrust-AI Data Module
Phase 1: Dataset Auditing, Cross-Dataset Label Harmonization, Data Integrity Validation,
and Manifest Generation.
"""

from .audit_plantvillage import audit_plantvillage, parse_plantvillage_folder_name
from .audit_plantdoc import audit_plantdoc
from .label_mapping import build_label_mapping, evaluate_candidate_mappings
from .build_manifest import generate_shared_manifest
from .image_integrity import check_image_file_integrity
from .duplicate_detection import detect_exact_duplicates, detect_plantdoc_leakage

__all__ = [
    "audit_plantvillage",
    "parse_plantvillage_folder_name",
    "audit_plantdoc",
    "build_label_mapping",
    "evaluate_candidate_mappings",
    "generate_shared_manifest",
    "check_image_file_integrity",
    "detect_exact_duplicates",
    "detect_plantdoc_leakage",
]
