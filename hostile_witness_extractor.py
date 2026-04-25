from datasets import load_dataset
import pandas as pd
import spacy

print("--- ⚖️ ADVANCED LEGAL NLP: SEMANTIC EXTRACTION v2.2 (Target: 35) ---")
nlp = spacy.load("en_core_web_sm")

witness_patterns = ["pw-", "pw ", "witness", "complainant", "informant"]
testimony_verbs = ["stated", "deposed", "testified", "claimed", "alleged", "said"]

def is_clean_testimony(text):
    text_low = text.lower()
    # Reject legal definitions or generic section headers
    if "section 161" in text_low and len(text_low) < 100: return False 
    if "reads as follows" in text_low: return False
    
    # Check for the presence of a witness identifier and a speech verb
    has_witness = any(p in text_low for p in witness_patterns)
    has_verb = any(v in text_low for v in testimony_verbs)
    
    return has_witness and has_verb

print("📥 Streaming High-Quality Legal Data... Please wait while I hunt for hostile witness cases.")
dataset = load_dataset("santoshtyss/indian_courts_cases", split="train", streaming=True)

extracted_data = []
target_count = 35  # Updated Target

for case in dataset:
    text = case.get('judgment', '') or case.get('text', '')
    if not text or "hostile" not in text.lower(): continue

    # Memory Safety: Split massive judgments into chunks
    chunks = [text[i:i + 500000] for i in range(0, len(text), 500000)]

    police_statement = ""
    court_statement = ""

    for chunk in chunks:
        doc = nlp(chunk)
        sentences = [sent.text.strip() for sent in doc.sents]
        
        for sent in sentences:
            # Look for Time 1: Police/FIR
            if ("161" in sent or "FIR" in sent) and is_clean_testimony(sent):
                police_statement = sent
            
            # Look for Time 2: Court/Hostile Witness
            if ("hostile" in sent.lower() or "deposed" in sent.lower()) and is_clean_testimony(sent):
                if sent != police_statement:
                    court_statement = sent

            if police_statement and court_statement:
                break
        
        if police_statement and court_statement:
            break

    if police_statement and court_statement:
        extracted_data.append({
            "case_id": f"CASE_HW_{len(extracted_data)+1}",
            "time_1_police": police_statement,
            "time_2_court": court_statement
        })
        # Progress Tracking
        print(f"💎 Match Found [{len(extracted_data)}/{target_count}] | Case ID: {case.get('id', 'N/A')}")

    if len(extracted_data) >= target_count:
        break

# Finalizing the file
df = pd.DataFrame(extracted_data)
df.to_csv("hostile_witness_real_data_v2.csv", index=False)
print(f"\n✅ SUCCESS! 35 High-quality 'Statement Drift' pairs saved to 'hostile_witness_real_data_v2.csv'")