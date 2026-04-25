"""
match.py  (v2 – Optimized)
--------------------------
Dual-engine object detection:
  1. YOLOv8  – fast COCO-class detection (person, car, knife, etc.)
  2. Claude Vision (weapon_detector.py) – deep weapon analysis for
     any weapon that COCO misses (pistol, gun, machete, bomb …)

Results are merged into vision_extracted.csv with a source column
so downstream code knows which engine fired each detection.

Run:
    python match.py
"""

import csv
from pathlib import Path
from ultralytics import YOLO

# ── CONFIG (cross-platform, auto-detects script location) ────────────────────
BASE_DIR      = Path(__file__).resolve().parent
IMAGE_FOLDER  = BASE_DIR / "images_dataset"
OUTPUT_CSV    = BASE_DIR / "vision_extracted.csv"

# COCO classes that are already weapon-adjacent — keep them regardless of conf
PRIORITY_COCO_LABELS = {"knife", "scissors", "baseball bat", "gun", "bottle"}

# Confidence thresholds
CONF_GENERAL = 0.30   # for generic COCO objects
CONF_WEAPON  = 0.15   # lower threshold so weapons are never missed


# ── MODEL SELECTION ───────────────────────────────────────────────────────────
def load_yolo_model(base_dir: Path) -> YOLO:
    """
    Priority order:
      1. weapon_model.pt  (custom fine-tuned weapon weights)
      2. yolov8x.pt       (large COCO model — best general accuracy)
      3. yolov8n.pt       (nano fallback if nothing else is available)
    """
    candidates = ["weapon_model.pt", "yolov8x.pt", "yolov8n.pt"]
    for name in candidates:
        path = base_dir / name
        if path.exists():
            print(f"[YOLO] Loading model: {path.name}")
            return YOLO(str(path))
    # Last resort: let ultralytics auto-download yolov8n
    print("[YOLO] No local .pt file found — downloading yolov8n from ultralytics hub.")
    return YOLO("yolov8n.pt")


# ── YOLO EXTRACTION ───────────────────────────────────────────────────────────
def run_yolo_extraction(model: YOLO, image_folder: Path) -> list[dict]:
    """Run YOLOv8 on all images and return a list of detection dicts."""

    print(f"\n[YOLO] Scanning: {image_folder}")
    rows: list[dict] = []

    results = model.predict(
        source=str(image_folder),
        imgsz=1280,          # higher resolution → better small-object recall
        conf=CONF_WEAPON,    # low global threshold; we filter per-label below
        save=True,           # annotated images saved to runs/detect/predict/
        stream=True,
        verbose=False,
    )

    for result in results:
        img_name = Path(result.path).name

        if not result.boxes or len(result.boxes) == 0:
            rows.append(_no_detection_row(img_name, source="yolo"))
            print(f"  [YOLO] {img_name}: nothing detected")
            continue

        found = 0
        for box in result.boxes:
            label = model.names[int(box.cls[0])]
            conf  = float(box.conf[0])

            # Apply label-aware threshold
            threshold = CONF_WEAPON if label in PRIORITY_COCO_LABELS else CONF_GENERAL
            if conf < threshold:
                continue

            coords = box.xyxy[0].tolist()
            rows.append({
                "image_name":   img_name,
                "object_label": label,
                "confidence":   round(conf, 2),
                "xmin": int(coords[0]),
                "ymin": int(coords[1]),
                "xmax": int(coords[2]),
                "ymax": int(coords[3]),
                "source":       "yolo",
                "description":  "",
                "threat_level": "",
                "scene_summary": "",
            })
            found += 1

        if found == 0:
            rows.append(_no_detection_row(img_name, source="yolo"))
        print(f"  [YOLO] {img_name}: {found} object(s) kept")

    return rows


# ── CLAUDE VISION WEAPON MERGE ────────────────────────────────────────────────
def merge_claude_weapon_detections(
    yolo_rows: list[dict],
    weapon_csv: Path,
) -> list[dict]:
    """
    Read weapon_detections.csv (produced by weapon_detector.py) and
    append Claude Vision rows that are NOT already covered by YOLO
    (we deduplicate by image_name + weapon_label).
    """
    if not weapon_csv.exists():
        print(f"\n[Claude Vision] {weapon_csv.name} not found — skipping merge.")
        print("  TIP: Run `python weapon_detector.py` first for deep weapon analysis.")
        return yolo_rows

    print(f"\n[Claude Vision] Merging detections from {weapon_csv.name}")

    # Build a set of (image_name, label) already detected by YOLO
    yolo_pairs = {(r["image_name"], r["object_label"]) for r in yolo_rows}

    new_rows = []
    with open(weapon_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["weapon_label"] in ("no_weapon", "error", ""):
                continue

            img   = row["image_name"]
            label = row["weapon_label"]

            # Skip if YOLO already caught this weapon class in this image
            if (img, label) in yolo_pairs:
                continue

            # Convert normalised bbox → pixel coords (unknown px → store as 0)
            new_rows.append({
                "image_name":    img,
                "object_label":  label,
                "confidence":    row["confidence"],
                "xmin": 0, "ymin": 0, "xmax": 0, "ymax": 0,  # normalised stored in desc
                "source":        "claude_vision",
                "description":   row.get("description", ""),
                "threat_level":  row.get("threat_level", ""),
                "scene_summary": row.get("scene_summary", ""),
            })

    print(f"  Added {len(new_rows)} unique Claude Vision weapon detections.")
    return yolo_rows + new_rows


# ── HELPERS ───────────────────────────────────────────────────────────────────
def _no_detection_row(img_name: str, source: str) -> dict:
    return {
        "image_name": img_name, "object_label": "no_object_detected",
        "confidence": 0.0,
        "xmin": 0, "ymin": 0, "xmax": 0, "ymax": 0,
        "source": source, "description": "", "threat_level": "", "scene_summary": "",
    }


# ── MAIN ──────────────────────────────────────────────────────────────────────
def run_extraction():
    print("=" * 60)
    print("  Multimodal Forensic Extraction  —  match.py v2")
    print("=" * 60)

    if not IMAGE_FOLDER.exists():
        print(f"ERROR: image folder not found → {IMAGE_FOLDER}")
        return

    # Step 1 – YOLO pass
    model     = load_yolo_model(BASE_DIR)
    yolo_rows = run_yolo_extraction(model, IMAGE_FOLDER)

    # Step 2 – Merge Claude Vision weapon detections (if available)
    weapon_csv = BASE_DIR / "weapon_detections.csv"
    all_rows   = merge_claude_weapon_detections(yolo_rows, weapon_csv)

    # Step 3 – Write merged CSV
    fieldnames = [
        "image_name", "object_label", "confidence",
        "xmin", "ymin", "xmax", "ymax",
        "source", "description", "threat_level", "scene_summary",
    ]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    # Summary
    total   = len(all_rows)
    weapons = [r for r in all_rows
               if any(w in r["object_label"].lower()
                      for w in ("knife","gun","pistol","weapon","machete",
                                "firearm","bomb","blade","rifle","dagger"))]
    print("\n" + "=" * 60)
    print(f"  Total detections saved : {total}")
    print(f"  Weapon detections      : {len(weapons)}")
    print(f"  Output                 : {OUTPUT_CSV.name}")
    print("=" * 60)


if __name__ == "__main__":
    run_extraction()
