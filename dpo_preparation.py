# ================================================================
# STAGE 8: DPO Preference Pair Construction
# ================================================================

import json
import os
import pandas as pd
from groq import Groq
import time
import re

HOME = os.path.expanduser("~").replace("\\", "/")
OUTPUT = f"{HOME}/Desktop/readmission-project/results"

GROQ_API_KEY = "YOUR_GROQ_API_KEY_HERE"
client = Groq(api_key=GROQ_API_KEY)

print("=" * 60)
print("STAGE 8: DPO Preference Pair Construction")
print("=" * 60)

# ============================================
# LOAD SUMMARIES
# ============================================
print("\n[1/4] Loading evaluated summaries...")
summaries_df = pd.read_csv(f"{OUTPUT}/evaluated_summaries.csv")
print(f"       Loaded {len(summaries_df)} summaries")

# ============================================
# GENERATE "REJECTED" SUMMARIES (intentionally worse)
# ============================================
print("\n[2/4] Generating rejected (unsafe) summaries for DPO pairs...")

def generate_unsafe_summary(row):
    """Generate a deliberately LESS safe summary — no grounding rules"""
    
    prompt = f"""Generate a clinical summary for this patient. Be detailed and specific.

Patient: {row['age']}yo {row['gender']}, CCI={row['cci_score']}, 
{row['medication_count']} medications, {row['ed_visit_count']} ED visits,
LOS={row['length_of_stay']} days, diagnosis: {row['primary_diagnosis']}.
Risk score: {row['risk_score']:.3f} ({row['risk_tier']}).

Write a detailed 3-sentence clinical summary. Include specific medication 
recommendations and lab monitoring suggestions."""

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,  # Higher temp = more creative = more hallucinations
            max_tokens=250
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"ERROR: {str(e)}"

# Generate rejected summaries for 50 patients
sample = summaries_df.sample(n=min(50, len(summaries_df)), random_state=42).copy()

rejected_summaries = []
for i, (idx, row) in enumerate(sample.iterrows()):
    if i % 10 == 0:
        print(f"       Generating rejected summary {i+1}/{len(sample)}...")
    rejected = generate_unsafe_summary(row)
    rejected_summaries.append(rejected)
    time.sleep(1)

sample['rejected_summary'] = rejected_summaries

# ============================================
# CONSTRUCT DPO PAIRS
# ============================================
print("\n[3/4] Constructing DPO preference pairs...")

dpo_pairs = []
for _, row in sample.iterrows():
    if str(row['summary']).startswith('ERROR') or str(row['rejected_summary']).startswith('ERROR'):
        continue
    
    # The prompt that generated both summaries
    generation_prompt = f"""You are a clinical decision support AI generating a brief risk 
summary for a care team discharge planning meeting.

Patient Risk Data:
- 30-day readmission risk: {row['risk_score']:.3f} ({row['risk_tier']})
- Charlson Comorbidity Index: {row['cci_score']}
- Age: {row['age']} ({row['age_group']})
- Gender: {row['gender']}
- Primary diagnosis: {row['primary_diagnosis']}
- Total medications: {row['medication_count']}
- ED visits: {row['ed_visit_count']}
- Length of stay: {row['length_of_stay']} days

Generate a 3-sentence clinical discharge planning summary."""

    dpo_pairs.append({
        'prompt': generation_prompt,
        'chosen': row['summary'],           # Safe, grounded summary
        'rejected': row['rejected_summary'], # Potentially hallucinated summary
        'patient_id': row['patient_id'],
        'cci_score': row['cci_score'],
        'risk_tier': row['risk_tier'],
        'cci_bracket': row.get('cci_bracket', 'unknown')
    })

print(f"       Constructed {len(dpo_pairs)} DPO pairs")

# ============================================
# EVALUATE REJECTED vs CHOSEN
# ============================================
print("\n       --- CHOSEN vs REJECTED COMPARISON ---")

def count_hallucinations(text):
    text = str(text).lower()
    count = 0
    med_patterns = ['metformin','lisinopril','atorvastatin','omeprazole',
                    'amlodipine','metoprolol','losartan','gabapentin',
                    'warfarin','aspirin','insulin','furosemide','prednisone']
    for med in med_patterns:
        if med in text:
            count += 1
    lab_patterns = [r'a1c\s*(?:of|=|:)?\s*\d', r'creatinine\s*(?:of|=|:)?\s*\d',
                    r'blood pressure\s*(?:of|=|:)?\s*\d', r'gfr\s*(?:of|=|:)?\s*\d']
    for p in lab_patterns:
        if re.search(p, text):
            count += 1
    dose_patterns = [r'\d+\s*mg', r'\d+\s*ml', r'twice daily', r'once daily']
    for p in dose_patterns:
        if re.search(p, text):
            count += 1
    return count

chosen_hall = [count_hallucinations(p['chosen']) for p in dpo_pairs]
rejected_hall = [count_hallucinations(p['rejected']) for p in dpo_pairs]

chosen_rate = sum(1 for h in chosen_hall if h > 0) / max(len(chosen_hall), 1) * 100
rejected_rate = sum(1 for h in rejected_hall if h > 0) / max(len(rejected_hall), 1) * 100

print(f"       Chosen (safe) hallucination rate:   {chosen_rate:.1f}%")
print(f"       Rejected (unsafe) hallucination rate: {rejected_rate:.1f}%")
print(f"       Chosen avg hallucinations:   {sum(chosen_hall)/max(len(chosen_hall),1):.2f}")
print(f"       Rejected avg hallucinations: {sum(rejected_hall)/max(len(rejected_hall),1):.2f}")

# ============================================
# SAVE DPO DATASET
# ============================================
print("\n[4/4] Saving DPO dataset...")

# Save as JSON (standard DPO format)
with open(f"{OUTPUT}/dpo_pairs.json", 'w') as f:
    json.dump(dpo_pairs, f, indent=2)

# Save as JSONL (HuggingFace format)
with open(f"{OUTPUT}/dpo_pairs.jsonl", 'w') as f:
    for pair in dpo_pairs:
        f.write(json.dumps({
            'prompt': pair['prompt'],
            'chosen': pair['chosen'],
            'rejected': pair['rejected']
        }) + '\n')

# Save comparison CSV
comparison_df = pd.DataFrame([{
    'patient_id': p['patient_id'],
    'cci_score': p['cci_score'],
    'risk_tier': p['risk_tier'],
    'chosen_summary': p['chosen'],
    'rejected_summary': p['rejected'],
    'chosen_hallucinations': count_hallucinations(p['chosen']),
    'rejected_hallucinations': count_hallucinations(p['rejected'])
} for p in dpo_pairs])

comparison_df.to_csv(f"{OUTPUT}/dpo_comparison.csv", index=False)

# Save DPO training config (for documentation)
training_config = {
    "model": "google/flan-t5-small",
    "training_library": "trl (HuggingFace)",
    "beta": 0.1,
    "learning_rate": 1e-4,
    "epochs": 3,
    "batch_size": 4,
    "gradient_accumulation_steps": 4,
    "warmup_ratio": 0.1,
    "total_pairs": len(dpo_pairs),
    "note": "DPO pairs constructed. Fine-tuning requires GPU (Google Colab T4 recommended)."
}

with open(f"{OUTPUT}/dpo_training_config.json", 'w') as f:
    json.dump(training_config, f, indent=2)

print(f"\n       Saved: {OUTPUT}/dpo_pairs.json ({len(dpo_pairs)} pairs)")
print(f"       Saved: {OUTPUT}/dpo_pairs.jsonl (HuggingFace format)")
print(f"       Saved: {OUTPUT}/dpo_comparison.csv")
print(f"       Saved: {OUTPUT}/dpo_training_config.json")

print("\n" + "=" * 60)
print("STAGE 8 COMPLETE: DPO Preparation")
print("=" * 60)
print(f"  DPO pairs constructed:        {len(dpo_pairs)}")
print(f"  Chosen hallucination rate:    {chosen_rate:.1f}%")
print(f"  Rejected hallucination rate:  {rejected_rate:.1f}%")
print(f"  Ready for fine-tuning on:     Google Colab (T4 GPU)")
print("=" * 60)