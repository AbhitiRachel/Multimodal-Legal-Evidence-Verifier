import pandas as pd
from transformers import pipeline

print("--- 🧠 REAL DATA FACT EXTRACTOR (ZERO-SHOT NLP) ---")

# 1. Load the sanitized, privacy-compliant data
try:
    df = pd.read_csv("sanitized_evidence.csv")
    print(f"✅ Loaded {len(df)} sanitized legal cases.")
except FileNotFoundError:
    print("❌ Error: Could not find 'sanitized_evidence.csv'.")
    exit()

# 2. Initialize the AI Brain (This might take a moment to load)
print("Loading BART-large-MNLI Zero-Shot Classifier...")
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

# The list of physical evidence we want the AI to look for
candidate_labels = ['knife', 'gun', 'pistol', 'motorcycle', 'car', 'vehicle', 'cctv', 'weapon', 'machete', 'truck']

extracted_facts = []

print("\n🔍 Analyzing masked legal texts for physical evidence...")

# 3. Read every paragraph and extract the top fact
for index, row in df.iterrows():
    text = str(row['masked_evidence_text'])
    case_id = row['case_id']
    
    # The AI reads the paragraph and ranks the labels by confidence
    result = classifier(text, candidate_labels)
    
    # We grab the #1 most likely piece of evidence it found
    top_fact = result['labels'][0]
    confidence = result['scores'][0]
    
    extracted_facts.append({
        'case_id': case_id,
        'ai_extracted_fact': top_fact,
        'confidence_score': round(confidence, 2)
    })
    
    print(f"[{case_id}] Extracted: '{top_fact}' (Confidence: {confidence:.2f})")

# 4. Save the final NLP facts
facts_df = pd.DataFrame(extracted_facts)
facts_df.to_csv("real_nlp_extracted_facts.csv", index=False)

print("\n📁 DONE! Saved extracted facts to 'real_nlp_extracted_facts.csv'")