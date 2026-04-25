"""
weapon_detector.py  (FREE VERSION — No API Key Required)
---------------------------------------------------------
Uses OpenAI CLIP (runs 100% locally, completely free) for
zero-shot weapon detection in crime-scene images.

How CLIP works here:
  - For each image, it compares the image against weapon text prompts
    like "a photo of a pistol", "a photo of a knife" etc.
  - Returns a confidence score for each weapon type
  - No internet needed after the first model download (~600MB, one-time)

Install:
    pip install transformers torch torchvision pillow

Run:
    python weapon_detector.py
"""

import csv
from pathlib import Path
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel

# ── CONFIG ────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).resolve().parent
IMAGE_FOLDER = BASE_DIR / "images_dataset"
OUTPUT_CSV   = BASE_DIR / "weapon_detections.csv"

# Confidence threshold — detections below this are ignored
WEAPON_THRESHOLD = 0.20

# CLIP model (downloads once ~600MB, then cached locally forever)
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"

# ── WEAPON PROMPTS ────────────────────────────────────────────────────────────
# CLIP compares the image against each of these text prompts.
# Add or remove prompts here to tune detection.
WEAPON_PROMPTS = [
    "a photo of a pistol",
    "a photo of a gun",
    "a photo of a rifle",
    "a photo of a revolver",
    "a photo of a shotgun",
    "a photo of a knife",
    "a photo of a blade",
    "a photo of a machete",
    "a photo of a sword",
    "a photo of a dagger",
    "a photo of an axe",
    "a photo of a bomb",
    "a photo of an explosive device",
    "a photo of a grenade",
    "a photo of a weapon",
    "a photo of a firearm",
    "a photo of a sharp weapon",
    "a photo of a blunt weapon",
    "a photo of a criminal holding a weapon",
    "a crime scene photo with a weapon",
]

# Non-weapon baseline prompts — helps CLIP calibrate
BASELINE_PROMPTS = [
    "a photo of a person",
    "a photo of a car",
    "a photo of a room",
    "a photo of a document",
    "a photo of food",
    "a safe everyday scene with no weapons",
]

ALL_PROMPTS = WEAPON_PROMPTS + BASELINE_PROMPTS

# Map each weapon prompt to a clean label for the CSV
PROMPT_TO_LABEL = {
    "a photo of a pistol":                          "pistol",
    "a photo of a gun":                             "gun",
    "a photo of a rifle":                           "rifle",
    "a photo of a revolver":                        "revolver",
    "a photo of a shotgun":                         "shotgun",
    "a photo of a knife":                           "knife",
    "a photo of a blade":                           "blade",
    "a photo of a machete":                         "machete",
    "a photo of a sword":                           "sword",
    "a photo of a dagger":                          "dagger",
    "a photo of an axe":                            "axe",
    "a photo of a bomb":                            "bomb",
    "a photo of an explosive device":               "explosive",
    "a photo of a grenade":                         "grenade",
    "a photo of a weapon":                          "weapon",
    "a photo of a firearm":                         "firearm",
    "a photo of a sharp weapon":                    "sharp_weapon",
    "a photo of a blunt weapon":                    "blunt_weapon",
    "a photo of a criminal holding a weapon":       "weapon_held",
    "a crime scene photo with a weapon":            "crime_scene_weapon",
}

THREAT_LEVELS = {
    "pistol": "high",   "gun": "high",       "rifle": "critical",
    "revolver": "high", "shotgun": "critical","knife": "medium",
    "blade": "medium",  "machete": "high",   "sword": "high",
    "dagger": "medium", "axe": "high",       "bomb": "critical",
    "explosive": "critical", "grenade": "critical", "firearm": "high",
    "weapon": "high",   "sharp_weapon": "medium", "blunt_weapon": "low",
    "weapon_held": "high", "crime_scene_weapon": "high",
}


# ── MODEL LOADER ──────────────────────────────────────────────────────────────
def load_clip_model():
    print(f"Loading CLIP model: {CLIP_MODEL_ID}")
    print("(First run downloads ~600MB — subsequent runs use local cache)\n")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model     = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device)
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    print(f"✅ CLIP loaded on {device.upper()}\n")
    return model, processor, device


# ── PER-IMAGE ANALYSIS ────────────────────────────────────────────────────────
def analyse_image(image_path: Path, model, processor, device) -> list[dict]:
    """
    Returns a list of weapon detections for one image.
    Each detection: {"label", "confidence", "threat_level", "prompt"}
    Returns empty list if nothing exceeds WEAPON_THRESHOLD.
    """
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"  ⚠️  Could not open {image_path.name}: {e}")
        return []

    inputs = processor(
        text=ALL_PROMPTS,
        images=image,
        return_tensors="pt",
        padding=True,
    ).to(device)

    with torch.no_grad():
        outputs   = model(**inputs)
        logits    = outputs.logits_per_image[0]          # shape: [num_prompts]
        probs     = logits.softmax(dim=0).cpu().tolist() # normalised probabilities

    # Map prompt → probability
    prompt_scores = dict(zip(ALL_PROMPTS, probs))

    # Filter: only weapon prompts above threshold
    detections = []
    for prompt in WEAPON_PROMPTS:
        score = prompt_scores[prompt]
        if score >= WEAPON_THRESHOLD:
            label = PROMPT_TO_LABEL[prompt]
            detections.append({
                "label":       label,
                "confidence":  round(score, 3),
                "threat_level": THREAT_LEVELS.get(label, "medium"),
                "prompt":      prompt,
            })

    # Sort by confidence descending
    detections.sort(key=lambda x: x["confidence"], reverse=True)

    # Deduplicate: if "gun" and "firearm" both fire, keep the higher-scored one
    seen_labels = set()
    unique = []
    for d in detections:
        if d["label"] not in seen_labels:
            seen_labels.add(d["label"])
            unique.append(d)

    return unique


def get_overall_threat(detections: list[dict]) -> str:
    if not detections:
        return "none"
    prio = ["critical", "high", "medium", "low", "none"]
    for level in prio:
        if any(d["threat_level"] == level for d in detections):
            return level
    return "none"


# ── BATCH RUNNER ──────────────────────────────────────────────────────────────
def run_weapon_detection_batch():
    if not IMAGE_FOLDER.exists():
        print(f"ERROR: Image folder not found → {IMAGE_FOLDER}")
        return

    model, processor, device = load_clip_model()

    image_files = sorted(
        f for f in IMAGE_FOLDER.iterdir()
        if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )

    if not image_files:
        print("No images found in", IMAGE_FOLDER)
        return

    print(f"Analysing {len(image_files)} images for weapons using CLIP...\n")
    print("=" * 60)

    fieldnames = [
        "image_name", "weapon_label", "confidence",
        "description", "location", "xmin", "ymin", "xmax", "ymax",
        "threat_level", "scene_summary",
    ]

    all_rows = []

    for img_path in image_files:
        print(f"  {img_path.name} ...", end=" ", flush=True)
        detections = analyse_image(img_path, model, processor, device)
        overall    = get_overall_threat(detections)

        if not detections:
            print("no weapons detected")
            all_rows.append({
                "image_name":   img_path.name,
                "weapon_label": "no_weapon",
                "confidence":   0.0,
                "description":  "No weapon detected by CLIP",
                "location": "", "xmin": 0, "ymin": 0, "xmax": 0, "ymax": 0,
                "threat_level": "none",
                "scene_summary": "",
            })
        else:
            print(f"{len(detections)} weapon(s) | Threat: {overall}")
            for d in detections:
                print(f"    → {d['label']} ({d['confidence']:.1%})")
                all_rows.append({
                    "image_name":   img_path.name,
                    "weapon_label": d["label"],
                    "confidence":   d["confidence"],
                    "description":  f"CLIP detected: {d['prompt']}",
                    "location":     "detected_in_image",
                    "xmin": 0, "ymin": 0, "xmax": 0, "ymax": 0,
                    "threat_level": d["threat_level"],
                    "scene_summary": f"Threat level: {overall}",
                })

    # Write CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    weapon_imgs = set(
        r["image_name"] for r in all_rows
        if r["weapon_label"] != "no_weapon"
    )

    print("\n" + "=" * 60)
    print(f"Done! Results saved → {OUTPUT_CSV.name}")
    print(f"  Total images    : {len(image_files)}")
    print(f"  Weapons found   : {len(weapon_imgs)} images")
    print(f"  Total rows      : {len(all_rows)}")


if __name__ == "__main__":
    run_weapon_detection_batch()
