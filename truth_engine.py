import pandas as pd
from transformers import pipeline
import torch

print("--- 🧠 DEBERTA-v3 TRUTH ENGINE: SEMANTIC DRIFT ANALYSIS ---")

# 1. Load the Model (Optimized for Entailment/Contradiction)
# This model is the gold standard for Natural Language Inference (NLI)
print("Loading AI Model (cross-encoder/nli-deberta-v3-small)...")
device = 0 if torch.cuda.is_available() else -1
nli_model = pipeline("text-classification", model="cross-encoder/nli-deberta-v3-small", device=device)

# 2. Load your 35 high-quality cases
df = pd.read_csv("hostile_witness_real_data_v2.csv")

results = []

print(f"🕵️‍♂️ Analyzing 35 cases for temporal deception...\n")

for index, row in df.iterrows():
    # We treat the Police Statement as the 'Premise' 
    # and the Court Testimony as the 'Hypothesis'
    police = str(row['time_1_police'])
    court = str(row['time_2_court'])
    
    # Run the NLI logic
    # It checks: Does 'Court' follow logically from 'Police'?
    prediction = nli_model([{"text": police, "text_pair": court}])[0]
    
    label = prediction['label'].lower()
    score = prediction['score']
    
    # Assign a 'Drift Alert' status
    status = "✅ CONSISTENT"
    if "contradiction" in label:
        status = "🚨 CONTRADICTION (STORY DRIFT)"
    elif "neutral" in label:
        status = "⚠️ NEUTRAL (EVALUATION NEEDED)"

    results.append({
        "Case": row['case_id'],
        "Police_Statement": police[:100] + "...",
        "Court_Statement": court[:100] + "...",
        "AI_Verdict": status,
        "Confidence": round(score, 4)
    })
    
    print(f"[{row['case_id']}] Verdict: {status} ({round(score*100, 2)}%)")

# 3. Save the final audit
report_df = pd.DataFrame(results)
report_df.to_csv("final_semantic_drift_report.csv", index=False)

print("\n📊 FINAL AUDIT COMPLETE!")
print("Results saved to: 'final_semantic_drift_report.csv'")