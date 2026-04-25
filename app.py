from flask import Flask, jsonify, send_from_directory
import pandas as pd
from sentence_transformers import SentenceTransformer, util
import os

app = Flask(__name__, static_folder="static")

# ── LOAD MODEL ────────────────────────────────────────────────────────────────
model = SentenceTransformer('all-MiniLM-L6-v2')

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
def load_data():
    nlp_df    = pd.read_csv("real_nlp_extracted_facts.csv")
    vision_df = pd.read_csv("vision_extracted.csv")
    # Keep only columns we need — prevents future column mismatch crashes
    keep = ["image_name", "object_label", "confidence", "source"]
    existing = [c for c in keep if c in vision_df.columns]
    vision_df = vision_df[existing].copy()
    try:
        drift_df = pd.read_csv("final_semantic_drift_report.csv")
    except FileNotFoundError:
        drift_df = pd.DataFrame(columns=[
            "Case","Police_Statement","Court_Statement","AI_Verdict","Confidence"
        ])
    return nlp_df, vision_df, drift_df
nlp_df, vision_df, drift_df = load_data()


# ── PAGE ROUTES ───────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/drift")
def drift_page():
    return send_from_directory(".", "drift.html")


# ── API: MULTIMODAL ───────────────────────────────────────────────────────────

@app.route("/api/cases")
def get_cases():
    cases = nlp_df['case_id'].dropna().unique().tolist()
    return jsonify({"cases": cases})


@app.route("/api/case/<case_id>")
def get_case(case_id):
    nlp_row = nlp_df[nlp_df['case_id'] == case_id]
    if nlp_row.empty:
        return jsonify({"error": f"Case '{case_id}' not found in NLP data."}), 404

    text_claim = str(nlp_row.iloc[0]['ai_extracted_fact'])

    vision_rows  = vision_df[vision_df['image_name'].str.contains(case_id, na=False)]
    image_exists = (os.path.exists(f"images_dataset/{case_id}.jpg") or
                    os.path.exists(f"images_dataset/{case_id}.png"))

    if not vision_rows.empty:
        raw_labels  = vision_rows['object_label'].dropna().tolist()
        all_objects = []
        for label in raw_labels:
            all_objects.extend([o.strip() for o in str(label).split(',')])

       
        seen, unique_objects, source_map = set(), [], {}
        for row in vision_rows.itertuples():
            label = str(row.object_label).strip()
            if label.lower() not in seen:
                seen.add(label.lower())
                unique_objects.append(label)
                source_map[label] = getattr(row, 'source', 'yolo')
                
        text_emb   = model.encode(text_claim, convert_to_tensor=True)
        best_score = 0.0
        best_match = unique_objects[0]
        scores     = {}

        for obj in unique_objects:
            obj_emb = model.encode(obj, convert_to_tensor=True)
            score   = util.pytorch_cos_sim(text_emb, obj_emb).item()
            scores[obj] = round(float(score), 4)
            if score > best_score:
                best_score = score
                best_match = obj

        verified = best_score > 0.5

        multimodal_result = {
            "text_claim"       : text_claim,
            "all_objects"      : unique_objects,
            "source_map"       : source_map,   
            "best_match"       : best_match,
            "similarity_score" : round(float(best_score), 4),
            "verified"         : verified,
            "verdict_label"    : "VERIFIED MATCH" if verified else "CONFLICT DETECTED",
            "all_scores"       : scores,
            "image_exists"     : image_exists,
            "image_path"       : f"/images/{case_id}"
        }
    else:
        multimodal_result = {
            "error"       : "No vision data available for this case.",
            "image_exists": image_exists,
            "image_path"  : f"/images/{case_id}"
        }

    return jsonify({"case_id": case_id, "multimodal": multimodal_result})


# ── API: SEMANTIC DRIFT ───────────────────────────────────────────────────────

@app.route("/api/drift/cases")
def get_drift_cases():
    cases = drift_df['Case'].dropna().unique().tolist()
    return jsonify({"cases": cases})


@app.route("/api/drift/<case_id>")
def get_drift(case_id):
    drift_row = drift_df[drift_df['Case'] == case_id]

    if drift_row.empty:
        return jsonify({
            "case_id"     : case_id,
            "data_found"  : False,
            "drift_status": "NOT_ANALYSED",
            "message"     : "This case has no entry in the semantic drift database."
        })

    d = drift_row.iloc[0]

    raw_verdict    = str(d.get('AI_Verdict', 'UNKNOWN')).strip().upper()
    raw_confidence = d.get('Confidence', 0)

    try:
        conf = float(raw_confidence)
        if conf > 1.0:
            conf = conf / 100.0
    except (ValueError, TypeError):
        conf = 0.0

    if "CONTRADICT" in raw_verdict or "DRIFT" in raw_verdict or "HOSTILE" in raw_verdict:
        drift_status = "HOSTILE_WITNESS"
    elif "NEUTRAL" in raw_verdict:
        drift_status = "NEUTRAL"
    else:
        drift_status = "CONSISTENT"

    return jsonify({
        "case_id"         : case_id,
        "data_found"      : True,
        "police_statement": str(d.get('Police_Statement', '')),
        "court_statement" : str(d.get('Court_Statement', '')),
        "raw_verdict"     : raw_verdict,
        "drift_status"    : drift_status,
        "confidence"      : round(conf, 4),
    })


# ── IMAGE SERVING ─────────────────────────────────────────────────────────────

@app.route("/images/<case_id>")
def serve_image(case_id):
    folder = os.path.abspath("images_dataset")
    for ext in ["jpg", "jpeg", "png"]:
        filename = f"{case_id}.{ext}"
        if os.path.exists(os.path.join(folder, filename)):
            return send_from_directory(folder, filename)
    return jsonify({"error": "Image not found"}), 404


if __name__ == "__main__":
    app.run(debug=True, port=5000)