from datasets import load_dataset
import pandas as pd
import re

print("--- ⚖️ HUGGING FACE LEGAL DATA EXTRACTOR ⚖️ ---")
print("📥 Downloading real Indian Court Cases from Hugging Face...")

# 1. Load a real dataset of Indian Court Cases from Hugging Face
# We are using 'santoshtyss/indian_courts_cases' which contains real Kanoon text
dataset = load_dataset("santoshtyss/indian_courts_cases", split="train", streaming=True)

extracted_data = []

# 2. The physical objects we want the AI to find
target_keywords = ['knife', 'gun', 'pistol', 'motorcycle', 'car', 'vehicle', 'cctv', 'weapon', 'machete', 'truck']
keyword_pattern = re.compile(r'\b(?:' + '|'.join(target_keywords) + r')\b', re.IGNORECASE)

print("🔍 Filtering for cases involving physical evidence...")

# 3. Stream the dataset and filter in real-time
for case in dataset:
    # Most Hugging Face legal datasets have a 'text' or 'judgment' column
    # We will safely grab the text block
    text_block = case.get('judgment', '') or case.get('text', '')
    
    if not text_block:
        continue
        
    # Check if the case mentions our keywords
    if keyword_pattern.search(text_block):
        # Clean it up: Just grab a 500-character snippet around the keyword so it's readable
        match = keyword_pattern.search(text_block)
        start = max(0, match.start() - 250)
        end = min(len(text_block), match.end() + 250)
        snippet = text_block[start:end].replace('\n', ' ')
        
        extracted_data.append({
            "case_id": case.get('id', f"CASE_{len(extracted_data)+1}"),
            "evidence_text": f"...{snippet}..."
        })
        
        print(f"✅ Found Match! Total saved: {len(extracted_data)}/50")
        
    # Stop exactly when we hit 50
    if len(extracted_data) >= 50:
        break

# 4. Save to CSV
df = pd.DataFrame(extracted_data)
df.to_csv("real_indian_evidence.csv", index=False)

print("\n📁 DONE! Saved 50 real Indian court snippets to 'real_indian_evidence.csv'")
print("🚨 Notice: This is REAL data. It contains actual names and must be masked next!")