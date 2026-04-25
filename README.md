# ⚖️Multimodal-Legal-Evidence-Verifier


> An AI-powered forensic audit system that cross-validates witness testimony against visual evidence and detects semantic drift in court depositions.

---

## 📌 What This Project Does

This system solves two independent problems in the Indian legal system:

**1. Multimodal Evidence Audit**
Automatically checks whether what a witness *says* in their FIR matches what forensic imagery (CCTV / crime scene photos) *shows* — using NLP + Computer Vision + Cosine Similarity.

**2. Semantic Drift Detection**
Automatically detects whether a witness *changed their story* between their police statement and court testimony — using NLI entailment/contradiction scoring.

---

## 🧠 Pipeline Architecture

```
┌─────────────────────────────────────────────────────────┐
│              MULTIMODAL EVIDENCE AUDIT                  │
│                                                         │
│  Module 1A → BART-MNLI  → Extract evidence from FIR    │
│  Module 2  → YOLOv8     → Detect objects in images     │
│           + CLIP        → Detect weapons YOLO misses   │
│  Module 3  → MiniLM-L6  → Cosine Similarity Alignment  │
│                         → VERIFIED MATCH / CONFLICT    │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│           SEMANTIC DRIFT ANALYSIS (Independent)         │
│                                                         │
│  Module 1B → DeBERTa-v3 → NLI scoring                  │
│            → Police Statement vs Court Testimony        │
│            → HOSTILE WITNESS / CONSISTENT / NEUTRAL    │
└─────────────────────────────────────────────────────────┘
```

> ⚠️ The two pipelines are **completely independent**. They use separate databases and answer different questions.

---

## 🗂️ File Structure

```
project/
│
├── app.py                          # Flask backend — all API endpoints
├── index.html                      # Multimodal Audit UI (localhost:5000/)
├── drift.html                      # Semantic Drift UI (localhost:5000/drift)
│
├── match.py                        # Dual-engine vision extraction (YOLO + CLIP)
├── weapon_detector.py              # CLIP zero-shot weapon detection
├── real_fact_extractor.py          # BART-MNLI NLP fact extraction
├── hostile_witness_extractor.py    # DeBERTa-v3 semantic drift analysis
├── real_cases.py                   # Data sourcing from Hugging Face
│
├── real_nlp_extracted_facts.csv    # NLP extracted evidence claims per case
├── vision_extracted.csv            # YOLO + CLIP merged object detections
├── final_semantic_drift_report.csv # Paired statements + AI verdicts
│
├── images_dataset/                 # Crime scene / CCTV images
│   ├── CASE_1.jpg
│   ├── CASE_2.jpg
│   └── ...
│
└── yolov8n.pt                      # YOLOv8 model weights
```

---

## ⚙️ Installation

**Requirements:** Python 3.10+

**Step 1 — Clone the repository**
```bash
git clone https://github.com/yourusername/legalai-verifier.git
cd legalai-verifier
```

**Step 2 — Install dependencies**
```bash
pip install flask pandas sentence-transformers torch torchvision
pip install ultralytics transformers pillow datasets
```

**Step 3 — Run vision extraction** *(only needed when images change)*
```bash
python weapon_detector.py    # CLIP weapon detection → weapon_detections.csv
python match.py              # Merge YOLO + CLIP    → vision_extracted.csv
```

**Step 4 — Start the Flask server**
```bash
python app.py
```

**Step 5 — Open in browser**
```
http://localhost:5000        → Multimodal Evidence Audit
http://localhost:5000/drift  → Semantic Drift Analysis
```

---

## 🖥️ How to Use the UI

### Multimodal Evidence Audit (`index.html`)

1. Open `http://localhost:5000`
2. Select a **Case ID** from the dropdown in the sidebar
3. Click **▶ RUN AUDIT**
4. The system will display:
   - NLP extracted evidence claim from the FIR
   - YOLO + CLIP detected objects from the crime scene image
   - Best matching object highlighted in cyan
   - CLIP detections marked with 🔬 badge
   - Cosine similarity progress bar
   - **VERIFIED MATCH** ✅ or **CONFLICT DETECTED** 🚨 verdict

### Semantic Drift Analysis (`drift.html`)

1. Open `http://localhost:5000/drift`
2. Select a **Witness Case ID** from the dropdown
3. Click **▶ ANALYSE DRIFT**
4. The system will display:
   - Police Statement (Time 1) vs Court Testimony (Time 2)
   - NLI confidence score bar
   - **HOSTILE WITNESS** 🚨 / **CONSISTENT** ✅ / **NEUTRAL** ⚠️ verdict

---

## 🔬 Models Used

| Model | Purpose |
|---|---|
| `facebook/bart-large-mnli` | Zero-shot evidence extraction from FIR text |
| `microsoft/deberta-v3` | NLI entailment/contradiction for drift detection |
| `YOLOv8n` | Fast general object detection in forensic images |
| `openai/clip-vit-base-patch32` | Zero-shot weapon classification |
| `all-MiniLM-L6-v2` | Dense vector encoding for cosine similarity |

---

## 📊 Dataset

Case data was sourced from real Indian court judgements via the Hugging Face dataset `santoshtyss/indian_courts_cases`, which aggregates publicly available records from Indian Kanoon. All data was anonymised and sanitised before use.

---

## 🚀 Verdict Logic

**Multimodal:**
- Cosine Similarity > 0.5 → `VERIFIED MATCH`
- Cosine Similarity ≤ 0.5 → `CONFLICT DETECTED`

**Semantic Drift:**
- Contains CONTRADICT / DRIFT / HOSTILE → `HOSTILE_WITNESS`
- Contains NEUTRAL → `NEUTRAL`
- Otherwise → `CONSISTENT`

---

## 📝 Known Limitations

- Formal evaluation metrics (Precision, Recall, F1) not computed — no public ground truth labelled dataset exists for Indian forensic cases
- YOLOv8 weights not fine-tuned on India-specific forensic data
- System operates on pre-processed CSVs rather than live FIR ingestion

---

## 🔭 Future Scope

- Fine-tune YOLOv8 on Indian law enforcement datasets
- Integrate OCR for real-time FIR document ingestion
- Compute formal evaluation metrics once ground truth dataset is available
- Deploy as judicial decision support tool within Indian court infrastructure

---

*M.Tech Project — AI-powered Forensic Legal Verification*
