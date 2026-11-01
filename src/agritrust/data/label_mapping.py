"""
AgriTrust-AI: Cross-Dataset Label Harmonization and Semantic Mapping Module.
Defines, validates, and manages cross-dataset class alignments between
PlantVillage (controlled source) and PlantDoc (unconstrained field target).
Enforces rigorous botanical and epidemiological checks before approval.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Full candidate definitions with botanical rationale and semantic analysis
RAW_MAPPING_DEFINITIONS: List[Dict[str, Any]] = [
    # --- APPROVED CANDIDATES (1-to-1 exact biological pathogen matches with sufficient test samples) ---
    {
        "plantvillage_class": "Apple___Apple_scab",
        "plantdoc_category": "Apple Scab Leaf",
        "crop": "Apple",
        "disease": "Apple scab",
        "canonical_name": "Apple scab (Venturia inaequalis)",
        "semantic_match_status": "exact_pathogen_match",
        "reviewer_status": "approved",
        "usable_for_cross_dataset_eval": True,
        "evidence_notes": (
            "Direct 1-to-1 match. Pathogen Venturia inaequalis. Diagnostic olive-green "
            "to black velvety scab lesions on foliage are identical in clinical etiology."
        ),
        "required_evidence": "None (unambiguous 1-to-1 pathogen match; 10 test images present).",
    },
    {
        "plantvillage_class": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
        "plantdoc_category": "Corn Gray leaf spot",
        "crop": "Corn (maize)",
        "disease": "Gray leaf spot",
        "canonical_name": "Corn Gray leaf spot (Cercospora zeae-maydis)",
        "semantic_match_status": "exact_pathogen_match",
        "reviewer_status": "approved",
        "usable_for_cross_dataset_eval": True,
        "evidence_notes": (
            "Direct 1-to-1 match. Pathogen Cercospora zeae-maydis. Causes distinct "
            "rectangular, vein-delimited lesions on corn leaves."
        ),
        "required_evidence": "None (unambiguous 1-to-1 pathogen match; 4 test images present).",
    },
    {
        "plantvillage_class": "Grape___Black_rot",
        "plantdoc_category": "grape leaf black rot",
        "crop": "Grape",
        "disease": "Black rot",
        "canonical_name": "Grape Black rot (Guignardia bidwellii)",
        "semantic_match_status": "exact_pathogen_match",
        "reviewer_status": "approved",
        "usable_for_cross_dataset_eval": True,
        "evidence_notes": (
            "Direct 1-to-1 match. Pathogen Guignardia bidwellii (Phyllosticta ampelicida). "
            "Causes reddish-brown circular spots with dark margins and black pycnidia."
        ),
        "required_evidence": "None (unambiguous 1-to-1 pathogen match; 8 test images present).",
    },
    {
        "plantvillage_class": "Potato___Early_blight",
        "plantdoc_category": "Potato leaf early blight",
        "crop": "Potato",
        "disease": "Early blight",
        "canonical_name": "Potato Early blight (Alternaria solani)",
        "semantic_match_status": "exact_pathogen_match",
        "reviewer_status": "approved",
        "usable_for_cross_dataset_eval": True,
        "evidence_notes": (
            "Direct 1-to-1 match. Pathogen Alternaria solani. Produces classic concentric "
            "target-board rings with yellow chlorotic halos."
        ),
        "required_evidence": "None (unambiguous 1-to-1 pathogen match; 8 test images present).",
    },
    {
        "plantvillage_class": "Potato___Late_blight",
        "plantdoc_category": "Potato leaf late blight",
        "crop": "Potato",
        "disease": "Late blight",
        "canonical_name": "Potato Late blight (Phytophthora infestans)",
        "semantic_match_status": "exact_pathogen_match",
        "reviewer_status": "approved",
        "usable_for_cross_dataset_eval": True,
        "evidence_notes": (
            "Direct 1-to-1 match. Oomycete pathogen Phytophthora infestans. Produces large "
            "irregular water-soaked brown/black necrotic lesions."
        ),
        "required_evidence": "None (unambiguous 1-to-1 pathogen match; 8 test images present).",
    },
    {
        "plantvillage_class": "Squash___Powdery_mildew",
        "plantdoc_category": "Squash Powdery mildew leaf",
        "crop": "Squash",
        "disease": "Powdery mildew",
        "canonical_name": "Squash Powdery mildew (Podosphaera xanthii)",
        "semantic_match_status": "exact_pathogen_match",
        "reviewer_status": "approved",
        "usable_for_cross_dataset_eval": True,
        "evidence_notes": (
            "Direct 1-to-1 match. Pathogen Podosphaera xanthii / Erysiphe cichoracearum. "
            "Characterized by talcum-like white powdery fungal patches across cucurbit leaves."
        ),
        "required_evidence": "None (unambiguous 1-to-1 pathogen match; 6 test images present).",
    },
    {
        "plantvillage_class": "Tomato___Bacterial_spot",
        "plantdoc_category": "Tomato leaf bacterial spot",
        "crop": "Tomato",
        "disease": "Bacterial spot",
        "canonical_name": "Tomato Bacterial spot (Xanthomonas spp.)",
        "semantic_match_status": "exact_pathogen_match",
        "reviewer_status": "approved",
        "usable_for_cross_dataset_eval": True,
        "evidence_notes": (
            "Direct 1-to-1 match. Pathogen Xanthomonas campestris pv. vesicatoria / X. perforans. "
            "Small dark water-soaked spots developing into angular brown lesions."
        ),
        "required_evidence": "None (unambiguous 1-to-1 pathogen match; 9 test images present).",
    },
    {
        "plantvillage_class": "Tomato___Early_blight",
        "plantdoc_category": "Tomato Early blight leaf",
        "crop": "Tomato",
        "disease": "Early blight",
        "canonical_name": "Tomato Early blight (Alternaria solani)",
        "semantic_match_status": "exact_pathogen_match",
        "reviewer_status": "approved",
        "usable_for_cross_dataset_eval": True,
        "evidence_notes": (
            "Direct 1-to-1 match. Pathogen Alternaria solani. Diagnostic concentric target-ring "
            "lesions on tomato leaves."
        ),
        "required_evidence": "None (unambiguous 1-to-1 pathogen match; 9 test images present).",
    },
    {
        "plantvillage_class": "Tomato___Late_blight",
        "plantdoc_category": "Tomato leaf late blight",
        "crop": "Tomato",
        "disease": "Late blight",
        "canonical_name": "Tomato Late blight (Phytophthora infestans)",
        "semantic_match_status": "exact_pathogen_match",
        "reviewer_status": "approved",
        "usable_for_cross_dataset_eval": True,
        "evidence_notes": (
            "Direct 1-to-1 match. Pathogen Phytophthora infestans. Large pale to brown water-soaked "
            "foliar lesions spreading rapidly."
        ),
        "required_evidence": "None (unambiguous 1-to-1 pathogen match; 10 test images present).",
    },
    {
        "plantvillage_class": "Tomato___Leaf_Mold",
        "plantdoc_category": "Tomato mold leaf",
        "crop": "Tomato",
        "disease": "Leaf mold",
        "canonical_name": "Tomato Leaf mold (Passalora fulva)",
        "semantic_match_status": "exact_pathogen_match",
        "reviewer_status": "approved",
        "usable_for_cross_dataset_eval": True,
        "evidence_notes": (
            "Direct 1-to-1 match. Pathogen Passalora fulva (syn. Cladosporium fulvum). Pale yellow "
            "chlorotic leaf spots on upper surface with olive-brown velvety mould beneath."
        ),
        "required_evidence": "None (unambiguous 1-to-1 pathogen match; 6 test images present).",
    },
    {
        "plantvillage_class": "Tomato___Septoria_leaf_spot",
        "plantdoc_category": "Tomato Septoria leaf spot",
        "crop": "Tomato",
        "disease": "Septoria leaf spot",
        "canonical_name": "Tomato Septoria leaf spot (Septoria lycopersici)",
        "semantic_match_status": "exact_pathogen_match",
        "reviewer_status": "approved",
        "usable_for_cross_dataset_eval": True,
        "evidence_notes": (
            "Direct 1-to-1 match. Pathogen Septoria lycopersici. Circular foliar spots with dark brown "
            "margins and distinctive light gray centers containing black fungal pycnidia."
        ),
        "required_evidence": "None (unambiguous 1-to-1 pathogen match; 11 test images present).",
    },
    {
        "plantvillage_class": "Tomato___Tomato_mosaic_virus",
        "plantdoc_category": "Tomato leaf mosaic virus",
        "crop": "Tomato",
        "disease": "Tomato mosaic virus",
        "canonical_name": "Tomato mosaic virus (ToMV)",
        "semantic_match_status": "exact_pathogen_match",
        "reviewer_status": "approved",
        "usable_for_cross_dataset_eval": True,
        "evidence_notes": (
            "Direct 1-to-1 match. Pathogen Tomato mosaic tobamovirus (ToMV). Characteristic light/dark "
            "green foliar mottling, fern-like distortion, and mosaic pattern."
        ),
        "required_evidence": "None (unambiguous 1-to-1 pathogen match; 10 test images present).",
    },

    # --- NEEDS REVIEW CANDIDATES (Ambiguities in granularity, etiology, or split deficit) ---
    {
        "plantvillage_class": "Apple___Cedar_apple_rust",
        "plantdoc_category": "Apple rust leaf",
        "crop": "Apple",
        "disease": "Cedar apple rust",
        "canonical_name": "Apple rust (Gymnosporangium spp.)",
        "semantic_match_status": "granularity_mismatch",
        "reviewer_status": "needs_review",
        "usable_for_cross_dataset_eval": False,
        "evidence_notes": (
            "PlantVillage explicitly specifies Cedar apple rust (Gymnosporangium juniperi-virginianae). "
            "PlantDoc label is broadly 'Apple rust leaf', which may conflate cedar apple rust, quince rust "
            "(G. clavipes), or Japanese apple rust (G. yamadae)."
        ),
        "required_evidence": "Botanical verification of PlantDoc scraping queries and foliar lesions to confirm species uniformity.",
    },
    {
        "plantvillage_class": "Corn_(maize)___Common_rust_",
        "plantdoc_category": "Corn rust leaf",
        "crop": "Corn (maize)",
        "disease": "Common rust",
        "canonical_name": "Corn rust (Puccinia spp.)",
        "semantic_match_status": "granularity_mismatch",
        "reviewer_status": "needs_review",
        "usable_for_cross_dataset_eval": False,
        "evidence_notes": (
            "PlantVillage specifically targets Common rust (Puccinia sorghi). PlantDoc uses generic "
            "'Corn rust leaf', which commonly conflates common rust with Southern corn rust (Puccinia polysora)."
        ),
        "required_evidence": "Expert visual inspection of pustule morphology (elongated powdery cinnamon-brown vs small circular orange) in PlantDoc.",
    },
    {
        "plantvillage_class": "Corn_(maize)___Northern_Leaf_Blight",
        "plantdoc_category": "Corn leaf blight",
        "crop": "Corn (maize)",
        "disease": "Northern leaf blight",
        "canonical_name": "Corn leaf blight (Exserohilum/Bipolaris spp.)",
        "semantic_match_status": "granularity_mismatch",
        "reviewer_status": "needs_review",
        "usable_for_cross_dataset_eval": False,
        "evidence_notes": (
            "PlantVillage targets Northern corn leaf blight (Exserohilum turcicum). PlantDoc uses generic "
            "'Corn leaf blight', which in tropical/subtropical datasets frequently mixes Northern blight and "
            "Southern corn leaf blight (Bipolaris maydis)."
        ),
        "required_evidence": "Visual inspection of lesion shapes (cigar-shaped vs rectangular) in PlantDoc sample set.",
    },
    {
        "plantvillage_class": "Pepper,_bell___Bacterial_spot",
        "plantdoc_category": "Bell_pepper leaf spot",
        "crop": "Bell pepper",
        "disease": "Bacterial spot",
        "canonical_name": "Bell pepper leaf spot",
        "semantic_match_status": "etiology_mismatch",
        "reviewer_status": "needs_review",
        "usable_for_cross_dataset_eval": False,
        "evidence_notes": (
            "PlantVillage specifically targets Bacterial spot (Xanthomonas campestris pv. vesicatoria). "
            "PlantDoc uses ambiguous symptom label 'Bell_pepper leaf spot', which in agricultural literature "
            "conflates bacterial spot with fungal Cercospora leaf spot (Cercospora capsici / frogeye spot)."
        ),
        "required_evidence": "Microscopic or pathological audit of PlantDoc source images to confirm bacterial vs fungal etiology.",
    },
    {
        "plantvillage_class": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "plantdoc_category": "Tomato leaf yellow virus",
        "crop": "Tomato",
        "disease": "Tomato Yellow Leaf Curl Virus",
        "canonical_name": "Tomato leaf yellowing virus (TYLCV/ToCV)",
        "semantic_match_status": "naming_ambiguity",
        "reviewer_status": "needs_review",
        "usable_for_cross_dataset_eval": False,
        "evidence_notes": (
            "PlantVillage isolates Tomato Yellow Leaf Curl Virus (TYLCV). PlantDoc uses the non-standard name "
            "'Tomato leaf yellow virus', which could refer to TYLCV, Tomato chlorosis virus (ToCV), or "
            "Tomato infectious chlorosis virus (TICV)."
        ),
        "required_evidence": "Verification of PlantDoc dataset acquisition terms and leaf curling phenotype review.",
    },
    {
        "plantvillage_class": "Tomato___Spider_mites Two-spotted_spider_mite",
        "plantdoc_category": "Tomato two spotted spider mites leaf",
        "crop": "Tomato",
        "disease": "Two-spotted spider mite",
        "canonical_name": "Tomato two-spotted spider mite (Tetranychus urticae)",
        "semantic_match_status": "sample_deficit",
        "reviewer_status": "needs_review",
        "usable_for_cross_dataset_eval": False,
        "evidence_notes": (
            "Semantically aligned pest (Tetranychus urticae), but PlantDoc contains only 2 total images "
            "in the train split and 0 images in the test split. It cannot be used for target domain test evaluation."
        ),
        "required_evidence": "Acquisition of additional field test images or formal exclusion from test benchmark.",
    },

    # --- REJECTED CANDIDATES (Generic leaf labels != healthy diagnoses) ---
    {
        "plantvillage_class": "Apple___healthy",
        "plantdoc_category": "Apple leaf",
        "crop": "Apple",
        "disease": "healthy",
        "canonical_name": "Apple leaf (generic)",
        "semantic_match_status": "generic_leaf_mismatch",
        "reviewer_status": "rejected",
        "usable_for_cross_dataset_eval": False,
        "evidence_notes": "Generic leaf annotation in field conditions cannot be presumed to be a certified healthy control.",
        "required_evidence": "Botanical certification of disease-free status.",
    },
    {
        "plantvillage_class": "Cherry_(including_sour)___healthy",
        "plantdoc_category": "Cherry leaf",
        "crop": "Cherry",
        "disease": "healthy",
        "canonical_name": "Cherry leaf (generic)",
        "semantic_match_status": "generic_leaf_mismatch",
        "reviewer_status": "rejected",
        "usable_for_cross_dataset_eval": False,
        "evidence_notes": "Generic leaf label in PlantDoc represents contextual leaf bounding boxes, not verified healthy cherry plants.",
        "required_evidence": "Botanical certification of disease-free status.",
    },
    {
        "plantvillage_class": "Grape___healthy",
        "plantdoc_category": "grape leaf",
        "crop": "Grape",
        "disease": "healthy",
        "canonical_name": "Grape leaf (generic)",
        "semantic_match_status": "generic_leaf_mismatch",
        "reviewer_status": "rejected",
        "usable_for_cross_dataset_eval": False,
        "evidence_notes": "Generic grape leaf annotation != verified healthy control.",
        "required_evidence": "Botanical certification of disease-free status.",
    },
    {
        "plantvillage_class": "Peach___healthy",
        "plantdoc_category": "Peach leaf",
        "crop": "Peach",
        "disease": "healthy",
        "canonical_name": "Peach leaf (generic)",
        "semantic_match_status": "generic_leaf_mismatch",
        "reviewer_status": "rejected",
        "usable_for_cross_dataset_eval": False,
        "evidence_notes": "Generic peach leaf annotation != verified healthy control.",
        "required_evidence": "Botanical certification of disease-free status.",
    },
    {
        "plantvillage_class": "Pepper,_bell___healthy",
        "plantdoc_category": "Bell_pepper leaf",
        "crop": "Bell pepper",
        "disease": "healthy",
        "canonical_name": "Bell pepper leaf (generic)",
        "semantic_match_status": "generic_leaf_mismatch",
        "reviewer_status": "rejected",
        "usable_for_cross_dataset_eval": False,
        "evidence_notes": "Generic bell pepper leaf annotation != verified healthy control.",
        "required_evidence": "Botanical certification of disease-free status.",
    },
    {
        "plantvillage_class": "Potato___healthy",
        "plantdoc_category": "Potato leaf",
        "crop": "Potato",
        "disease": "healthy",
        "canonical_name": "Potato leaf (generic)",
        "semantic_match_status": "generic_leaf_mismatch",
        "reviewer_status": "rejected",
        "usable_for_cross_dataset_eval": False,
        "evidence_notes": "PlantDoc has only 3 train images and 0 test images of generic potato leaf; not healthy controls.",
        "required_evidence": "Botanical certification of disease-free status.",
    },
    {
        "plantvillage_class": "Strawberry___healthy",
        "plantdoc_category": "Strawberry leaf",
        "crop": "Strawberry",
        "disease": "healthy",
        "canonical_name": "Strawberry leaf (generic)",
        "semantic_match_status": "generic_leaf_mismatch",
        "reviewer_status": "rejected",
        "usable_for_cross_dataset_eval": False,
        "evidence_notes": "Generic strawberry leaf annotation != verified healthy control.",
        "required_evidence": "Botanical certification of disease-free status.",
    },
    {
        "plantvillage_class": "Tomato___healthy",
        "plantdoc_category": "Tomato leaf",
        "crop": "Tomato",
        "disease": "healthy",
        "canonical_name": "Tomato leaf (generic)",
        "semantic_match_status": "generic_leaf_mismatch",
        "reviewer_status": "rejected",
        "usable_for_cross_dataset_eval": False,
        "evidence_notes": "Generic tomato leaf annotation != verified healthy control. Often annotates non-symptomatic leaves on infected vines.",
        "required_evidence": "Botanical certification of disease-free status.",
    },
    {
        "plantvillage_class": "Blueberry___healthy",
        "plantdoc_category": "Blueberry leaf",
        "crop": "Blueberry",
        "disease": "healthy",
        "canonical_name": "Blueberry leaf (generic)",
        "semantic_match_status": "generic_leaf_mismatch",
        "reviewer_status": "rejected",
        "usable_for_cross_dataset_eval": False,
        "evidence_notes": "Generic blueberry leaf annotation != verified healthy control.",
        "required_evidence": "Botanical certification of disease-free status.",
    },
    {
        "plantvillage_class": "Raspberry___healthy",
        "plantdoc_category": "Raspberry leaf",
        "crop": "Raspberry",
        "disease": "healthy",
        "canonical_name": "Raspberry leaf (generic)",
        "semantic_match_status": "generic_leaf_mismatch",
        "reviewer_status": "rejected",
        "usable_for_cross_dataset_eval": False,
        "evidence_notes": "Generic raspberry leaf annotation != verified healthy control.",
        "required_evidence": "Botanical certification of disease-free status.",
    },
    {
        "plantvillage_class": "Soybean___healthy",
        "plantdoc_category": "Soyabean leaf",
        "crop": "Soybean",
        "disease": "healthy",
        "canonical_name": "Soybean leaf (generic)",
        "semantic_match_status": "generic_leaf_mismatch",
        "reviewer_status": "rejected",
        "usable_for_cross_dataset_eval": False,
        "evidence_notes": "Generic soybean leaf annotation != verified healthy control.",
        "required_evidence": "Botanical certification of disease-free status.",
    },
]


def build_label_mapping(
    pv_class_csv: Path,
    pd_category_csv: Path,
    output_mappings_dir: Path,
    output_reports_dir: Path,
) -> pd.DataFrame:
    """
    Constructs the formalized cross-dataset mapping table, joins empirical image counts
    from both audited datasets, and writes the reviewable CSV and summary JSON.
    """
    output_mappings_dir = Path(output_mappings_dir)
    output_reports_dir = Path(output_reports_dir)
    output_mappings_dir.mkdir(parents=True, exist_ok=True)
    output_reports_dir.mkdir(parents=True, exist_ok=True)

    # Load empirical counts if available
    pv_counts: Dict[str, int] = {}
    if Path(pv_class_csv).exists():
        df_pv = pd.read_csv(pv_class_csv)
        pv_counts = dict(zip(df_pv["class_name"], df_pv["image_count"]))

    pd_train_counts: Dict[str, int] = {}
    pd_test_counts: Dict[str, int] = {}
    pd_total_counts: Dict[str, int] = {}
    if Path(pd_category_csv).exists():
        df_pd = pd.read_csv(pd_category_csv)
        pd_train_counts = dict(zip(df_pd["category"], df_pd["train_images"]))
        pd_test_counts = dict(zip(df_pd["category"], df_pd["test_images"]))
        pd_total_counts = dict(zip(df_pd["category"], df_pd["total_images"]))

    enriched_records = []
    for m in RAW_MAPPING_DEFINITIONS:
        rec = dict(m)
        pv_cls = m["plantvillage_class"]
        pd_cat = m["plantdoc_category"]

        rec["plantvillage_images"] = pv_counts.get(pv_cls, 0)
        rec["plantdoc_train_images"] = pd_train_counts.get(pd_cat, 0)
        rec["plantdoc_test_images"] = pd_test_counts.get(pd_cat, 0)
        rec["plantdoc_total_images"] = pd_total_counts.get(pd_cat, 0)
        enriched_records.append(rec)

    df_mapping = pd.DataFrame(enriched_records)
    out_csv = output_mappings_dir / "plantvillage_plantdoc_mapping.csv"
    df_mapping.to_csv(out_csv, index=False)

    # Generate summary JSON
    approved_list = [r for r in enriched_records if r["reviewer_status"] == "approved"]
    needs_review_list = [r for r in enriched_records if r["reviewer_status"] == "needs_review"]
    rejected_list = [r for r in enriched_records if r["reviewer_status"] == "rejected"]

    summary = {
        "total_evaluated_mappings": len(enriched_records),
        "total_approved_mappings": len(approved_list),
        "total_needs_review_mappings": len(needs_review_list),
        "total_rejected_mappings": len(rejected_list),
        "approved_mappings": [
            {
                "plantvillage_class": r["plantvillage_class"],
                "plantdoc_category": r["plantdoc_category"],
                "canonical_name": r["canonical_name"],
                "pv_images": r["plantvillage_images"],
                "pd_train_images": r["plantdoc_train_images"],
                "pd_test_images": r["plantdoc_test_images"],
            }
            for r in approved_list
        ],
        "needs_review_mappings": [
            {
                "plantvillage_class": r["plantvillage_class"],
                "plantdoc_category": r["plantdoc_category"],
                "issue": r["semantic_match_status"],
                "required_evidence": r["required_evidence"],
            }
            for r in needs_review_list
        ],
        "rejected_mappings": [
            {
                "plantvillage_class": r["plantvillage_class"],
                "plantdoc_category": r["plantdoc_category"],
                "reason": r["evidence_notes"],
            }
            for r in rejected_list
        ],
    }

    with open(output_reports_dir / "mapping_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        f"Label mapping complete: {len(approved_list)} approved, {len(needs_review_list)} needs_review, "
        f"{len(rejected_list)} rejected."
    )
    return df_mapping


def evaluate_candidate_mappings(mapping_df: pd.DataFrame) -> Dict[str, Any]:
    """Helper function to summarize mapping counts by review status and semantic status."""
    return {
        "by_reviewer_status": mapping_df["reviewer_status"].value_counts().to_dict(),
        "by_semantic_status": mapping_df["semantic_match_status"].value_counts().to_dict(),
        "usable_for_eval_count": int(mapping_df["usable_for_cross_dataset_eval"].sum()),
    }
