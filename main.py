"""
main.py  —  Unified Pipeline (FREE VERSION — No API Key)
=========================================================
Runs all stages in order:

  Stage 1 │ real_cases.py          Download Indian court cases (HuggingFace)
  Stage 2 │ real_fact_extractor.py NLP zero-shot fact extraction from text
  Stage 3 │ weapon_detector.py     CLIP weapon detection (free, runs locally)
  Stage 4 │ match.py               YOLOv8 + CLIP results merged
  Stage 5 │ cross_modal_matcher.py Link text facts to vision detections
  Stage 6 │ report_generator.py    Generate final Markdown legal report

Run all:
    python main.py

Skip download (CSVs already exist):
    python main.py --skip-download

Run specific stages:
    python main.py --stage 3,4,5,6
"""

import argparse
import sys
import time
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

STAGES = [
    (1, "real_cases.py",            "Download Indian court cases from HuggingFace"),
    (2, "real_fact_extractor.py",   "NLP zero-shot fact extraction from case text"),
    (3, "weapon_detector.py",       "CLIP weapon detection on crime-scene images (FREE)"),
    (4, "match.py",                 "YOLOv8 detection + merge CLIP weapon results"),
    (5, "cross_modal_matcher.py",   "Cross-modal matching — text facts vs vision"),
    (6, "report_generator.py",      "Generate final Markdown legal evidence report"),
]

DIVIDER = "=" * 62


def run_stage(stage_num: int) -> bool:
    match = [(n, f, d) for n, f, d in STAGES if n == stage_num]
    if not match:
        print(f"  Unknown stage: {stage_num}")
        return False

    _, filename, desc = match[0]
    script = BASE_DIR / filename

    print(f"\n{DIVIDER}")
    print(f"  STAGE {stage_num}: {desc}")
    print(DIVIDER)

    if not script.exists():
        print(f"  ❌ Script not found: {filename}")
        print(f"     Make sure {filename} is in your project folder.")
        return False

    start = time.time()
    try:
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(BASE_DIR),
            check=True,
        )
        elapsed = time.time() - start
        print(f"\n  ✅ Stage {stage_num} complete in {elapsed:.1f}s")
        return True
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start
        print(f"\n  ❌ Stage {stage_num} FAILED after {elapsed:.1f}s (exit code {e.returncode})")
        return False
    except Exception as e:
        print(f"\n  ❌ Stage {stage_num} error: {e}")
        return False


def print_menu(stages_to_run: list[int]):
    print(f"\n{DIVIDER}")
    print("  Multimodal Legal Evidence Verifier — FREE Pipeline")
    print(DIVIDER)
    for n, _, desc in STAGES:
        marker = "▶" if n in stages_to_run else " "
        print(f"  {marker} Stage {n}: {desc}")
    print(DIVIDER)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", type=str, default="all",
        help="Stages to run: 'all', '3', or '3,4,5,6'"
    )
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Skip Stage 1 if real_indian_evidence.csv already exists"
    )
    args = parser.parse_args()

    if args.stage == "all":
        stages_to_run = [n for n, *_ in STAGES]
    else:
        try:
            stages_to_run = [int(s.strip()) for s in args.stage.split(",")]
        except ValueError:
            print(f"Invalid --stage: {args.stage}")
            sys.exit(1)

    # Skip download if CSV already present
    if args.skip_download and 1 in stages_to_run:
        if (BASE_DIR / "real_indian_evidence.csv").exists():
            print("\n  --skip-download: real_indian_evidence.csv exists, skipping Stage 1.")
            stages_to_run = [s for s in stages_to_run if s != 1]

    print_menu(stages_to_run)
    print(f"\n  Starting pipeline with {len(stages_to_run)} stage(s)...\n")

    total_start = time.time()
    failed = []

    for stage_num in stages_to_run:
        ok = run_stage(stage_num)
        if not ok:
            failed.append(stage_num)
            print(f"\n  ⚠️  Skipping remaining stages due to failure at Stage {stage_num}.")
            break

    total_elapsed = time.time() - total_start

    print(f"\n{DIVIDER}")
    if failed:
        print(f"  ❌ Pipeline stopped. Failed stage(s): {failed}")
    else:
        print(f"  ✅ Pipeline complete in {total_elapsed/60:.1f} minutes")
    print(DIVIDER)

    # Output file status
    outputs = [
        ("real_indian_evidence.csv",    "Raw court case snippets"),
        ("sanitized_evidence.csv",      "Privacy-masked case text"),
        ("real_nlp_extracted_facts.csv","NLP-extracted evidence labels"),
        ("weapon_detections.csv",       "CLIP weapon detections per image"),
        ("vision_extracted.csv",        "YOLOv8 + CLIP merged detections"),
        ("cross_modal_report.csv",      "Text ↔ Image match verdicts"),
        ("legal_evidence_report.md",    "Final legal evidence report"),
    ]
    print("\n  Output files:")
    for fname, label in outputs:
        exists = (BASE_DIR / fname).exists()
        icon   = "✅" if exists else "⬜"
        print(f"    {icon} {fname:45s} {label}")
    print()


if __name__ == "__main__":
    main()
