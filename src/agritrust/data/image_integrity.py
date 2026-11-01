"""
AgriTrust-AI: Image Integrity Verification Module.
Performs file-level diagnostics, PIL validation, corruption detection,
channel mode checking, and dimension verification.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
from PIL import Image


def check_image_file_integrity(file_path: Path) -> Dict[str, Any]:
    """
    Checks whether an image file is readable, non-empty, and uncorrupted.
    
    Returns a dictionary of diagnostic properties.
    """
    p = Path(file_path)
    result = {
        "file_path": str(p),
        "file_name": p.name,
        "extension": p.suffix.lower(),
        "exists": p.exists(),
        "is_file": p.is_file(),
        "file_size_bytes": 0,
        "is_readable": False,
        "is_corrupt": False,
        "mode": "",
        "width": 0,
        "height": 0,
        "channels": 0,
        "aspect_ratio": 0.0,
        "error": "",
    }

    if not p.exists() or not p.is_file():
        result["error"] = "File does not exist or is not a regular file."
        return result

    try:
        size = p.stat().st_size
        result["file_size_bytes"] = size
        if size == 0:
            result["is_corrupt"] = True
            result["error"] = "File is 0 bytes (empty)."
            return result

        with Image.open(p) as img:
            result["width"], result["height"] = img.size
            result["mode"] = img.mode
            result["channels"] = len(img.getbands()) if hasattr(img, "getbands") else 3
            if result["height"] > 0:
                result["aspect_ratio"] = round(result["width"] / result["height"], 4)
            img.verify()
        
        # Test full re-read (verify closes file and marks it unusable)
        with Image.open(p) as img:
            img.load()

        result["is_readable"] = True

    except Exception as e:
        result["is_readable"] = False
        result["is_corrupt"] = True
        result["error"] = str(e)

    return result
