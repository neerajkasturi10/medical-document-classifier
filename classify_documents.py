"""
Document Image Classifier
==========================
Scans all images in the `dataset/` folder and classifies each one into a
downstream processing department using Google Gemini's multimodal
generate_content endpoint.

Categories:
    - patient_bills
    - claim_forms
    - kyc_documents
    - medical_reports
    - prescriptions
    - unknown

Usage:
    uv run classify_documents.py
"""

import os
import json
import argparse
import easyocr
import warnings
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Suppress specific EasyOCR/PyTorch warnings related to CPU usage
warnings.filterwarnings("ignore", message=".*pin_memory.*")

# ── Configuration ────────────────────────────────────────────────────────────

load_dotenv()

DATASET_DIR = Path(__file__).parent / "dataset"
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif"}
MODEL_NAME = "gemini-2.5-flash"

VALID_CATEGORIES = [
    "patient_bills",
    "claim_forms",
    "kyc_documents",
    "medical_reports",
    "prescriptions",
    "unknown",
]

CLASSIFICATION_PROMPT = f"""\
You are a document classification system for an insurance company's mailroom.

Examine the provided document image carefully and classify it into exactly ONE
of the following categories:

{chr(10).join(f"  - {cat}" for cat in VALID_CATEGORIES)}

Category definitions:
  - patient_bills    : Hospital or clinic invoices, billing statements, or
                       fee receipts for medical services rendered to a patient.
  - claim_forms      : Insurance claim submission forms, reimbursement request
                       forms, or TPA (Third-Party Administrator) claim forms.
  - kyc_documents    : Identity or address verification documents such as
                       Aadhaar cards, PAN cards, passports, driving licences,
                       voter IDs, or utility bills used for KYC purposes.
  - medical_reports  : Diagnostic reports, lab test results, radiology reports,
                       pathology reports, discharge summaries, or doctor notes
                       describing a patient's medical condition.
  - prescriptions    : Doctor-issued prescriptions listing medications, dosage,
                       and instructions for the patient.
  - unknown          : Any document that does not clearly fit into the above
                       categories.

RULES:
  1. Respond with ONLY the category name — no explanation, no punctuation, no
     extra whitespace.
  2. Your response must be exactly one of the category names listed above.
  3. If you are uncertain, respond with "unknown".
"""

MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".heic": "image/heic",
    ".heif": "image/heif",
}

# Filename-based rules for quick classification (skips OCR and LLM)
FILENAME_RULES = {
    "claim_forms": ["claim"],
    "kyc_documents": ["kyc", "aadhaar", "pan", "passport"],
    "medical_reports": ["report", "lab", "diagnostic", "discharge"],
    "prescriptions": ["prescription", "rx"],
    "patient_bills": ["bill", "invoice", "receipt"],
}

# OCR-based keywords (skips LLM)
OCR_RULES = {
    "claim_forms": ["claim form", "reimbursement", "tpa", "policy number", "claim no"],
    "kyc_documents": ["aadhaar", "pan card", "income tax", "passport", "identity"],
    "medical_reports": ["test results", "radiology", "pathology", "clinical", "diagnosis"],
    "prescriptions": ["rx", "dosage", "tablet", "capsule", "syrup", "prescribed", "medications"],
    "patient_bills": ["bill", "invoice", "receipt", "billing", "amount due", "fee receipt"],
}

# Global OCR reader instance
_READER = None

def get_ocr_reader():
    """Lazily initialize the EasyOCR reader."""
    global _READER
    if _READER is None:
        print("Initializing OCR Engine (EasyOCR)...")
        _READER = easyocr.Reader(['en'], gpu=False)
    return _READER


# ── Core logic ───────────────────────────────────────────────────────────────

def classify_by_filename(filename: str) -> str | None:
    """Check if the filename contains keywords that imply a category."""
    name_lower = filename.lower()
    for category, keywords in FILENAME_RULES.items():
        if any(kw in name_lower for kw in keywords):
            return category
    return None


def classify_by_ocr(image_path: Path) -> str | None:
    """Classify by extracting and searching for keywords in the image text."""
    try:
        reader = get_ocr_reader()
        results = reader.readtext(str(image_path), detail=0)
        full_text = " ".join(results).lower()
        
        for category, keywords in OCR_RULES.items():
            if any(kw in full_text for kw in keywords):
                return category
    except Exception as e:
        print(f"OCR Error for {image_path.name}: {e}")
    return None


def classify_image(client: genai.Client, image_path: Path) -> str:
    """Send an image to Gemini and return the predicted category."""
    mime_type = MIME_TYPES.get(image_path.suffix.lower(), "image/png")

    image_bytes = image_path.read_bytes()

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            CLASSIFICATION_PROMPT,
        ],
    )

    raw = response.text.strip().lower()

    # Validate against the allowed list
    if raw in VALID_CATEGORIES:
        return raw
    return "unknown"


def scan_and_classify(dataset_dir: Path, specific_files: list[str] = None, limit: int = None) -> list[dict]:
    """Scan dataset directory and classify images based on provided filters."""
    client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

    # Initial scan of all supported files
    image_files = sorted(
        f for f in dataset_dir.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_files:
        print(f"WARNING: No supported image files found in {dataset_dir}")
        return []

    # Filter by specific files if provided
    if specific_files:
        image_files = [f for f in image_files if f.name in specific_files]
        if not image_files:
            print(f"WARNING: None of the specified files {specific_files} were found in {dataset_dir}")
            return []

    # Apply limit if provided
    if limit is not None and limit > 0:
        image_files = image_files[:limit]

    print(f"Processing {len(image_files)} image(s) from {dataset_dir}\n")
    print(f"{'File':<35} {'Category':<20} {'Method'}")
    print("-" * 75)

    results = []
    for img in image_files:
        # Step 1: Filename Parsing
        category = classify_by_filename(img.name)
        method = "Filename Rule"

        # Step 2: OCR Parsing
        if not category:
            category = classify_by_ocr(img)
            if category:
                method = "Local OCR"

        # Step 3: LLM Multimodal
        if not category:
            category = classify_image(client, img)
            method = "Gemini LLM"

        results.append({
            "file": img.name, 
            "category": category,
            "method": method
        })
        print(f"{img.name:<35} {category:<20} {method}")

    return results


def print_summary(results: list[dict]) -> None:
    """Print a department-wise summary of classified documents."""
    print("\n" + "=" * 55)
    print("ROUTING SUMMARY")
    print("=" * 55)

    dept_map: dict[str, list[str]] = {}
    for r in results:
        dept_map.setdefault(r["category"], []).append(r["file"])

    for cat in VALID_CATEGORIES:
        files = dept_map.get(cat, [])
        if files:
            print(f"\n[Category] {cat} ({len(files)} document(s)):")
            for f in files:
                print(f"   * {f}")


# ── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Scan and classify document images.")
    parser.add_argument(
        "--files", 
        nargs="+", 
        help="List of specific file names to scan (e.g., file1.png file2.png)"
    )
    parser.add_argument(
        "--limit", 
        type=int, 
        help="Number of documents to scan from the start of the folder"
    )
    
    args = parser.parse_args()

    results = scan_and_classify(DATASET_DIR, specific_files=args.files, limit=args.limit)

    if results:
        print_summary(results)

        # Save structured output for downstream consumption
        output_path = Path(__file__).parent / "classification_results.json"
        with open(output_path, "w", encoding="utf-8") as fp:
            json.dump(results, fp, indent=2, ensure_ascii=False)
        print(f"\nSUCCESS: Results saved to {output_path}")


if __name__ == "__main__":
    main()
